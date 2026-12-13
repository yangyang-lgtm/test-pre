# 双缓冲：pipeline 方言设计方案

本文说明 privateuse 后端引入双缓冲（多缓冲）的方言设计：为什么要新增一个
方言、它承载哪些抽象、调度与验证规则如何定义、以及它在编译管线中的位置。
实现细节（文件布局、TableGen、C++ 骨架、测试计划）见
[`double-buffering-impl.md`](./double-buffering-impl.md)。

阅读顺序建议：先看第 1 节的现状与目标，再看第 2 节的核心不变量（它是全部
设计取舍的来源），然后按需查第 4 节的方言定义与第 6 节的验证规则。

---

## 1. 背景与目标

### 1.1 现状

对 `third_party/privateuse/test/{cases,flaggems}` 下 648 个测试（373 个唯一
kernel）dump `make_bufferize` 之后的 IR，统计结果如下。

**所有 kernel 是同一个形态**——persistent kernel + grid-stride pid loop：

```mlir
tt.func @kernel(全局 memref<?xT>..., 标量..., %argN {pumem.num_grid = "x"/"y"/"z"})
  %pid = pumem.get_physical_id
  scf.for %iv = %pid to %total step %c32 {          // 373/373，下界都是 %pid
    // 每个 load：
    reinterpret_cast(全局) → alloc(space 128) → [scf.if 边界 fill] → subview → memref.copy(0→128)
    linalg.generic / matmul / fill                   // 都在 space 128
    // store：
    subview(128) → memref.copy(128→0)
  }
```

| 项 | 数值 | 说明 |
|---|---|---|
| 只有 pid loop | 346 kernel | 主流场景 |
| 有内层 reduction loop | 27 kernel | matmul / attention |
| `scf.for` 总数 | 401 | |
| 带 `iter_args` 的 `scf.for` | 14 | 全在 attention / softmax，携带 `memref<Nxf32, 128>` |
| copy 方向 load `0→128` | 681 | 双缓冲的目标 |
| copy 方向 store `128→0` | 358 | 需要延迟 wait |
| copy 方向 `128→128` | 435 | **必须排除**，是累加器初始化 / 临时缓冲 |
| `memref.dealloc` / `alloca` | 0 | 纯 bump 分配，alloc 可自由提升 |

三个直接影响设计的事实：

1. **load 模式高度规整**。`视图(全局) → alloc(space≠0) → [scf.if fill] → subview → copy`
   可以纯语法匹配，不需要数据流分析。
2. **pid loop 下界是 `pumem.get_physical_id`**，trip count 动态且可能为 1
   （`total ≤ 32` 时每核最多一次迭代）。prologue 与预取都必须带 guard。
3. **运行时已有异步 DMA，但编译器完全没用**。
   `backend/runtime/cpu_backend_runtime_async.h` 提供
   `copy_dram_to_sram_async` / `copy_sram_to_dram_async` / `pipe_wait`，且已链进
   kernel（`compiler.py:186`）。而 `pumem` dialect 只有同步的 `PUMem_CopyOp`，
   `privateuse` 下 grep 不到任何对这些 API 的引用。
   `PrivateUseOptions.num_stages`（`compiler.py:26`）声明了但从未使用。

运行时语义（决定了同步粒度怎么选）：

- `pipe_wait(handle)` 等的是 `handle->pending == 0`
  （`cpu_backend_runtime_async.cpp:202`），即该 handle 上**全部**在飞拷贝，
  没有 per-seq 等待。**一个 handle 恰好等于一个 buffer slot 的完成栅栏。**
- `pipe_max_handles()` 默认**不限**（`PIPE_MAX_HANDLES` 未设置时返回 0），只有显式
  设了环境变量才会超限 abort（`:139`）→ 深度不受固定上限约束。
- `pipe_meta_t` 是**每次拷贝一份**，且由工作线程写 `meta->done`（`:172`）
  → 不能跨迭代复用同一个 meta。
- async 与 sync 的 operand 布局完全一致（`sizes, dst_strides, src_strides`
  共 `3*rank`），两者最终都调 `detail::box_copy`，lowering 可复用 operand 拼装逻辑。

### 1.2 目标

1. 用一个独立的 MLIR 方言承载双缓冲抽象，使**栅栏位置与槽对应关系成为可静态
   验证的 IR 属性**，而不是 pass 内部的隐式约定。
2. 调度（prologue / steady state / epilogue、wait 位置、预取 guard）由方言定义，
   pass 只负责把现有 IR 改写成方言形式。
3. 降级路径与现有 `pumem` / `puc` 对接，最终落到已存在但未使用的 runtime async API。

### 1.3 非目标

- **不做合法性判定**。哪些循环适合双缓冲（trip count、别名、SRAM 预算、收益）
  由独立的标记 pass 决定，方言只表达"已经决定要缓冲的循环"。这一层分离让标记
  失败时可以静默跳过，不影响正确性。
- **不做收益判定**。多级流水（外层 pid loop 与内层 reduction loop 同时缓冲）已经
  支持，但"哪一层值得缓冲"由独立的标记 pass 决定，方言只保证嵌套的展开与栅栏
  仍然可验证。
- **不抽象计算**。`linalg` / `pumem` 照常工作，方言只在 buffer 与传输上。
- **不引入新的循环语义**。`pipeline.software_pipeline` 的展开产物就是 `scf.for`；方言的
  index 文法只接受 `scf.for` / `pumem.for` 的单位步长 IV 与 `scf.if` 作为 guard。

---

## 2. 核心不变量

所有双缓冲实现，无论语法多不同，都在维护同一条不变量：

> **对任意 slot `s` 和它的相邻两次使用（迭代 `i` 与 `i+N`），必须有一个全栅栏
> 把 `{compute(i), store(i)}` 与 `{load(s, i+N)}` 完全隔开；而 `load(s, i)`
> 必须在 `compute(i)` 之前完成。**

由此推出三条，所有具体设计都是它们的推论：

| 推论 | 含义 | 在本设计中的体现 |
|---|---|---|
| **一个 slot 一个 handle** | 栅栏粒度 = slot 粒度 | 同步按 slot 而非按 token；`pipeline.wait %m[%t]` |
| **重叠窗口 = 栅栏到使用点的距离** | wait 放早一格，重叠就少一格 | wait 由 `pipeline.software_pipeline` 统一放置，不由 region 手写 |
| **prologue/epilogue 数量 = depth − 1** | 循环边界上窗口不够，用额外的预取与等待补齐 | 由 `pipeline.software_pipeline` 展开时生成 |

这条不变量也是第 6 节验证规则 R5 / R6 / R7 的直接来源。

---

## 3. 设计取舍

### 3.1 按 slot 同步，不按 token 同步

mlir-air 走 token 路线（每个传输产 token，循环带 4 个 token iter_arg），其余
同类实现本质都是 slot 粒度：hexagon 的 dma tag、IREE 的 async group count、
AscendNPU 的 event id 轮转。

选 slot 粒度，因为不变量本身就是 slot 粒度的 —— "一个 slot 两次使用之间必须有
全栅栏"。token 路线要表达同一件事需要 4 个 iter_arg，且循环签名变得不可读。

**代价**：失去细粒度重叠能力（同一 slot 内多个传输共享一个栅栏）。这是双缓冲
本来就不需要的。

### 3.2 slot 身份显式暴露，不藏在 lowering 里

hexagon 把轮转藏进 `db_ping_kernel` / `db_pong_kernel` 两个 `scf.if` + `i1 toggle`；
IREE / AscendNPU 把 `%iv mod N` 藏在 `multiBuffer` / `multi_buffer_counter` 的
lowering 里。

**藏起来的代价是没法验证**。一旦 slot 身份不可见，"读之前等了吗""覆写之前等了
吗"只能靠人工检查。显式暴露后，这两条能用支配关系机械判定 —— 这是方言相对于
"在 memref op 上打属性"的主要收益。

### 3.3 `pipeline.slot` 返回普通 `memref`

不引入带深度的元素类型。`linalg` 及其他方言照常消费，零侵入。

### 3.4 深度放在类型里，不放在属性里

`!pipeline.mbuf<memref<...>, N>` 把深度作为类型参数。深度用错是类型错误，而不是
一个可能被中间 pass 丢掉的属性。

### 3.5 `pipeline.software_pipeline` 作为阶段性形式，不直接生成叶子 op

方言提供两个层次的表示：

```
标记 pass → pipeline.software_pipeline（紧凑）→ 展开 pass → 叶子 op（显式栅栏）→ pumem
```

`pipeline.software_pipeline` 不是叶子 op 的替代品，而是它的前一阶段。叶子形式照样存在、
照样被 verifier 把关、栅栏照样可以 review 和静态断言。

**这样做的关键收益**：展开器的正确性可以被叶子 verifier 静态判定。展开器忘发
reuse-slot 的 wait → R6 报错；忘发 epilogue → R7 报错；prologue 填错槽 →
R10 报错。这把"生成栅栏的代码是否正确"从一个测试覆盖率问题变成了一个可判定
问题。

如果标记 pass 直接生成 prologue / body / epilogue（即只有叶子 op 的方案），它
的栅栏位置错了没有任何结构检查能发现，只能靠数值测试兜底 —— 而数值测试无法
覆盖深度与 trip count 的全部组合。

**代价**：多一个 IR 形态与一个展开 pass（约 250 行）。这是本设计最主要的成本。

### 3.6 备选方案及其淘汰理由

| 备选 | 淘汰理由 |
|---|---|
| 在 `memref` op 上打属性（hexagon 路线） | slot 身份不可见，无法验证；且属性可能被中间 pass 丢弃 |
| token 依赖图（mlir-air 路线） | 需 4 个 iter_arg，循环签名不可读；privateuse 的 IR 规整度不需要这种通用性 |
| 只有叶子 op，无 `pipeline.software_pipeline` | 生成栅栏的正确性无法静态判定，见 3.5 |
| `pipeline.prologue` / `pipeline.epilogue` 标记 region | 只能补上"prologue 槽覆盖"一条规则，且被 `pipeline.software_pipeline` 完全覆盖 |
| 扩展 `PUMem` 而非新增方言 | PUMem 的 op 都要 `!pumem.ptr` 类型，只能在 `make_pumem` 之后出现，那时 `memref.copy` 已经不存在 |

---

## 4. 方言定义

### 4.1 类型

```mlir
!pipeline.mbuf<memref<256xf32, 128>, 2>
```

- 第 1 个参数：单个槽的 memref 类型
- 第 2 个参数：深度 `N`（槽数），`N ≥ 2`

### 4.2 资源层

| op | 语义 |
|---|---|
| `pipeline.alloc() {alignment} : !pipeline.mbuf<T, N>` | 分配 `N` 个等大的槽。槽一起分配、一起释放，单个槽用 `pipeline.slot` 寻址 |
| `pipeline.slot %m[%t] : !pipeline.mbuf<T, N> -> T` | 返回槽 `t mod N`，类型是普通 memref |

### 4.3 传输层

| op | 语义 |
|---|---|
| `pipeline.transfer %src, %dst : A to B` | 发起一次非阻塞拷贝。方向由内存空间推导，不写属性。至少一侧必须是 `pipeline.slot` 的结果 —— 这是把传输绑定到槽、进而绑定到栅栏的机制 |
| `pipeline.wait %m[%t] : !pipeline.mbuf<T, N>` | 等槽 `t mod N` 上**全部**在飞传输完成（load 与 store 一起收） |
| `pipeline.wait_all %m : !pipeline.mbuf<T, N>` | 等所有槽。epilogue drain 用，此时已无重叠窗口 |

**为什么不需要 per-transfer token**：`pipeline.wait` 的粒度是槽不是传输，这正是
"store 延迟到下一次复用该槽"得以表达的原因 —— 槽 `s` 的栅栏同时收掉它上一轮
的 load 和上一轮的 store。

### 4.4 结构层

```mlir
pipeline.software_pipeline (%iv = %lb to %ub step %s) buffers(%a, %b)
    init_args(...) -> (...) {
  fetch(%t: index, %iv: index) { ... }
  consume(%t: index, %iv: index, %acc...) { ... }
}
```

| 元素 | 语义 |
|---|---|
| `%iv`（op 的 IV） | 原始归纳变量，保持与原 `scf.for` 一致，标记 pass 不需要改写循环边界 |
| `buffers(...)` | 显式 operand。op 靠它决定等哪些 mbuf，verifier 靠它检查一致性，读者靠它一眼看出什么在被流水化 |
| `distance`（可选属性） | 预取距离：load 比它的消费者提前多少个迭代发出。缺省 `N-1`（槽数允许的最大值），要求 `1 ≤ d ≤ N-1` |
| `fetch(%t, %iv)` | 发出 tile `%t` 的 load，写入槽 `%t mod N`。同时包含该 tile 的边界填充（fill 必须排在 copy 之前） |
| `consume(%t, %iv, %acc...)` | 读槽 `%t mod N`，计算，发出 tile `%t` 的 store。循环携带状态只穿过这个 region |
| `pipeline.yield` | terminator；`consume` 用它 yield 新的循环携带状态 |

**两个 index 参数的分工**是本设计的关键细节：

- `%t` 是**归一化 tile 号**，`(%iv - lb) / step`。只用于 `pipeline.slot`
- `%iv` 是**原始 IV 值**。用于地址计算

这解决了"地址计算写几份"的问题：region 里的地址计算只写一次，op 在
prologue / body / epilogue 用不同的 `%iv` 实例化它。同时 `%t` 保证了槽对应
关系可以被 verifier 静态检查（见 R10–R12）。

> **为什么必须归一化**：若直接用原始 IV 对深度取模，步长 32、深度 2 时相邻
> 迭代会落到同一个槽，双缓冲根本不成立。

### 4.5 index 文法

`pipeline.slot`、`pipeline.wait`、`pipeline.slot_transfer` 的 index 必须是下列形式之一：

```
index ::= c
        | <scf.for 的单位步长 IV> + c
        | <pumem.for 的单位步长 IV> + c
        | <pipeline.software_pipeline 的 %t 块参数> + c          // c 为常量
```

guard 只允许 `scf.if`。这个文法是刻意的窄：它让"两个 index 是否指向同一个槽"
退化成"两个常量之差是否是深度的倍数"这一个可判定问题。

fence 会一直活到 `make_pumem`，中间跨过 `scf-to-pumem` 与 `arith-to-puarith`，
所以常量与 `addi` 用 arith 还是 puarith 写、循环是 `scf.for` 还是 `pumem.for`，
文法都要认。裸常量 `c` 来自展开后的 prologue：那里 `%t` 是字面量而不是块参数。

---

## 5. 调度

### 5.1 展开规则

设所有 buffer 深度为 `N`，预取距离为 `d`（`distance` 属性，缺省 `N-1`），
`trip = ceil((ub - lb) / step)`：

```
// ---- prologue：填 tile 0 .. d-1 ----
for t in 0 .. d-1:
  scf.if (t < trip) {
    clone fetch(%t = t, %iv = lb + t*step)
  }

// ---- body：归一化成单位步长循环 ----
%trip = ceildiv(ub - lb, step)
scf.for %t = 0 to %trip step 1 {
  %iv = lb + %t * step

  for B in buffers:  pipeline.wait B[%t + d]        // 复用栅栏：等该槽上一轮的 store

  scf.if (%t + d < trip) {
    clone fetch(%t = %t + d, %iv = lb + (%t + d) * step)
  }

  for B in buffers:  pipeline.wait B[%t]            // 等 tile t 的 load

  clone consume(%t = %t, %iv = %iv)
}

// ---- epilogue ----
for B in buffers:  pipeline.wait_all B
```

归一化成单位步长循环后，`%t` 直接就是 IV，不需要在循环体内做除法；原始 IV
用 `lb + %t * step` 重建。

### 5.2 两个 wait 的推导

每迭代每 buffer 需要两个 `pipeline.wait`：

| wait | 等的是 | 发出者 |
|---|---|---|
| `B[%t + d]` | 槽 `(t+d) mod N` 上一轮的内容，即 tile `t + d - N` 的 store | 迭代 `t + d - N` 的 consume |
| `B[%t]` | tile `t` 的 load | 迭代 `t-d` 的 fetch，或 prologue（当 `t < d`） |

第一条是 WAR 依赖：迭代 `t` 要覆写槽 `(t+d) mod N`，而该槽上一轮的内容是
tile `t + d - N`，其 store 在迭代 `t + d - N` 发出且尚未 wait。**漏掉它就是
静默的数据竞争**，这也是 R6 存在的理由。LD 与 ST 是两个独立 worker 线程
（`cpu_backend_runtime_async.cpp`），运行时不提供跨通道顺序，所以这条栅栏
无法靠入队顺序省掉。

`N = 2` 时两个 wait 覆盖全部两个槽，等价于 `wait_all`；`N > 2` 时更精确。
因此不需要 `schedule` option —— 逐槽 wait 在两种情况下都正确。

`%t = 0` 时 `B[d]` 是 no-op（prologue 只填了 `0..d-1`），无害。

**顺序**：复用栅栏必须在覆盖写之前，`B[%t]` 则放在预取**发出之后** —— 形状是
"发 next → 等当前预取 → 算"。把 `B[%t]` 提前到预取之前，主线程要先把当前
tile 等完才入队下一块，LD 通道在这段时间空转；放到预取之后，下一块在主线程
阻塞时就已经在 LD 队列里排队。两条栅栏仍然都支配各自的使用点，R5/R6 不变。

**距离决定重叠窗口**：tile `j` 的 store 在迭代 `j` 末尾入队，最早被迭代
`j + N - d` 的复用栅栏收掉，于是

- load 提前 `d` 个迭代发出；
- **store 的重叠窗口 = `N - d - 1` 个完整迭代**。

`d = N - 1`（缺省）时窗口为 0：复用栅栏等的永远是上一轮末尾刚入队的那个
store，等效于同步 store。`N = 2` 时 `d` 只能取 1，窗口恒为 0 —— 双槽给不了
store 重叠。要让 store 也有一个迭代的窗口，必须 `N ≥ 3` 且 `d ≤ N - 2`：
标记 pass 对**从轮转 tile 存回全局内存**的循环自动取 `N = 3, d = 1`（窗口
一个迭代），其余循环保持 `d = N - 1`（load 提前量最大）。`d ≥ N` 时预取写的
正是当前迭代要消费的槽，所以 verifier 要求 `1 ≤ d ≤ N - 1`。

### 5.3 guard 归属

预取的边界 guard `(%t + d < trip)` 与 prologue 的 `(t < trip)` **由 op
注入**，不出现在 `fetch` region 里。理由：op 持有 `lb`/`ub`/`step`，能算出
`trip`；region 里写 guard 需要把循环边界再传一遍。

代价是 `fetch` region 无法表达"这个 tile 的预取有时不该发"这类自定义条件。
第一版接受这个限制。

### 5.4 循环携带状态归属

`iter_args` 只穿过 `consume`，`fetch` 拿不到这些 block 参数；R14 在 op verifier 里
把这条查死。

实测 14 个 attention / softmax kernel 带 `iter_args`，携带
`memref<Nxf32, 128>`（online softmax 的 running max/sum 在自己轮转缓冲），
且是真实轮转而非 pass-through，无法规范化掉。因此 `pipeline.software_pipeline` 必须支持
`iter_args`，否则恰好排除掉最该做双缓冲的那批 kernel。

---

## 6. 验证规则

方言的核心价值在于这 14 条规则。违反时 IR 被拒绝，编译失败。

### 6.1 局部规则（op verifier）

| # | 规则 | 拦截的错误 |
|---|---|---|
| R1 | `pipeline.transfer` 至少一侧能追溯（穿过 view）到 `pipeline.slot` | 传输无法绑定到槽，同步无法验证 |
| R2 | `pipeline.transfer` 两侧内存空间不同 | 把 `128→128` 的局部拷贝当成 DMA（实测有 435 个） |
| R3 | `pipeline.slot` / `pipeline.wait` 的 index 符合 4.5 文法；`pipeline.slot` 结果类型等于 mbuf 的 memref 类型 | 槽对应关系不可判定 |
| R4 | `!pipeline.mbuf` 的 memref 参数是 `MemRefType`，深度 ≥ 2 | 退化路径错误 |

### 6.2 跨 op 规则（叶子形式）

需要支配信息，由独立函数 `verifyFences` 检查，由展开 pass 之后调用。

| # | 规则 | 拦截的错误 |
|---|---|---|
| R5 | 读槽的 op 之前，必须有同槽 `pipeline.wait` 支配 | RAW 竞争 |
| R6 | 写槽的 op 之前，必须有同槽 `pipeline.wait` 支配，或被一个既 drain 在飞的同槽写、又跑在 victim 之后的栅栏隔开 | WAR 竞争 —— **最容易漏的一条** |
| R7 | 每个 `pipeline.transfer` 之后，必须有一个**不深于它**的 `pipeline.wait_all` 落在同一 buffer 上 | 数据泄漏到 kernel 外 |

读/写按 **(op, operand)** 判定，而不是按 op 种类：`linalg.fill` 是写，
`linalg.generic` 的 dps input 是读、dps output 是读写，`memref.copy` 的 src 是读、
dst 是写，view op 两者都不是。槽身份要穿过 view 追到 `pipeline.slot` —— 真实 IR 里
transfer 和计算拿到的几乎总是槽的 `memref.subview`。

"同槽"按 `index mod depth` 归一化判定：`%t` 与 `%t + N` 是同一个槽。

**嵌套流水**：`pipeline.software_pipeline` 出现在另一个 `pipeline.software_pipeline` 的 `consume` 里是合法
的。内层 op 自带 buffers 与 `%t`，所以 R9–R13 的检查遇到嵌套的 `SoftwarePipelineOp` 就
停下；内层的 epilogue `wait_all` 落在外层 body 底部，R7 认可"同一层循环内、位于
transfer 之后"的 drain，R6 认可"内层 prologue 的填槽写"被该 drain 隔开。

R5 / R6 是全部价值所在：hexagon 靠人工保证延迟 wait 的正确性，IREE 靠 pass
内部的顺序保证，这里可以机械检查。

### 6.3 pipeline 形式规则

| # | 规则 |
|---|---|
| R8 | `fetch` / `consume` 各一个 block，前两个参数是 `(%t: index, %iv: index)` |
| R9 | region 内不得出现 `pipeline.wait` / `pipeline.wait_all` —— 调度归 op |
| R10 | `fetch` 内每个 `pipeline.transfer` 的 dst 必须追溯到 `pipeline.slot B[%t]`（**恰好 `%t`**，不能是 `%t + k`） |
| R11 | `consume` 内每个 `pipeline.slot` 必须是 `B[%t]` |
| R12 | `consume` 内每个 store `pipeline.transfer` 的 src 必须追溯到 `pipeline.slot B[%t]` |
| R13 | `buffers` 覆盖 region 内所有 `pipeline.slot` 用到的 mbuf，且深度一致 |
| R14 | `fetch` 不得引用 `consume` 的 `iter_args` |

R10–R12 合起来把槽对应关系锁死在 `%t` 上：prologue 填的槽、body 读的槽、body
写的槽必须是同一个 `%t`。这正是叶子形式查不出的那类错误 —— **"槽被读但从未被
写"**：R5 只查"读前有 wait"，不查"读前有写"，深度 2 下 prologue 填错槽会让
R5/R6/R7 全部通过而结果是错的。

---

## 7. 降级路径

```
pipeline.alloc            → N × memref.alloc（提升到 kernel 入口）
                         + pipeline.slots %s0..%sN-1 : !pipeline.mbuf<T, N>
pipeline.slot %m[%t]      → N 路 select on (%t mod N)
pipeline.transfer %a, %s  → pipeline.slot_transfer %a, %buf on %m[%t]      （7.1 末尾）
                     → pumem.copy_async(dst, src, handle, meta)   （7.2）
                     → copy_<dir>_async<Rank>(dst, src, handle, meta,
                         elem_size, sizes…, dst_strides…, src_strides…)（7.3）
pipeline.wait %m[%t]      → pumem.wait(handle[t mod N]) → pipe_wait(handle)
pipeline.wait_all %m      → 逐个 pipe_wait(handle[0..N-1])
pipeline.software_pipeline         → scf.for + 上述叶子 op（第 5.1 节）
```

**槽链接不能断**：7.2 要靠 `pipeline.transfer` operand 的 defining op 才知道该用哪个
handle，而 `pipeline.slot` 降成 `arith.select` 之后这条链接就没了；`pipeline.alloc` 降成
N 个 `memref.alloc` 之后 `!pipeline.mbuf` 值也没了，`pipeline.wait` / `pipeline.wait_all`
需要新载体。所以 7.1 只降"槽寻址"这一半，另加两个中间 op：`pipeline.slots`
重新给出 `!pipeline.mbuf`，`pipeline.slot_transfer` 把 `(buffer, tile index)` 显式写在
op 上。两侧都是 `pipeline.slot` 的 transfer 在 7.1 直接报错 —— 一个 handle 栅不住
两个槽。

**handle 分配**：每个 (mbuf, slot) 一个 `pumem.pipe_handle`，7.2 在 buffer 声明处
生成（7.3 翻成 `pipe_handle_t`）。`pipe_wait` 等 `pending == 0`，语义正好是
"该槽在飞传输清零" —— 这是选 slot 粒度的直接回报。

**预算检查**：handle 数量**默认不设上限**（`PIPE_MAX_HANDLES` 未设置时不限），
编译期也不检查 —— 需要的 handle 数是 kernel 自身的属性，固定上限只会把本来正确
的 kernel abort 掉。显式设置 `PIPE_MAX_HANDLES` 时，超限由运行时
`pipe_handle_acquire()` abort 并打印
`[pipe] too many live handles: N, configured PIPE_MAX_HANDLES=M`。

**`pipe_meta_t`**：每个 (transfer site, slot) 一份，因为工作线程会写
`meta->done`，不能共用。

---

## 8. 与同类实现的对应

| 概念 | hexagon | IREE | mlir-air | AscendNPU | 本方言 |
|---|---|---|---|---|---|
| 深度 | 固定 2 | `num-buffers` option | `unroll=2` | preload 距离推导 | `!pipeline.mbuf<..., N>` 类型参数 |
| 轮转 | `i1 toggle` + ping/pong `scf.if` | `%iv mod N` subview | token iter_args | `multi_buffer_counter` | `pipeline.slot %m[%t]` |
| 异步搬运 | `memref.dma_start` + tag | `device_async_copy` | `channel.put` | `SetWaitOp` + eventId | `pipeline.transfer` |
| 栅栏 | `dma_wait(tag)` | `async_wait(group N)` | `wait_all` | event wait | `pipeline.wait %m[%t]` |
| store 延迟 wait | 延迟到下一 kernel | epilogue group count | — | event 轮转 | `B[%t+d]` + epilogue |
| 结构标记 | `db_prologue`/`db_ping_kernel` 属性 | `kPipelining*Marker` | `async_front`/`async_back` | `preload_num` | `pipeline.software_pipeline` region |
| 合法性判定 | 语法模式匹配 | hard error | `isPingPongCandidate` | effect + preload 距离 | 独立标记 pass（不在方言内） |

参考实现中值得直接借鉴的三点：

1. **hexagon 的延迟 store wait**（`DoubleBufferGenericS2.cpp:211-247`）与
   **epilogue drain**（`:249-292`）—— 本设计 R6 / R7 的来源。
2. **mlir-air 的合法性判定谨慎度**（`AIRDependencyScheduleOpt.cpp:1970`）：
   trip count 必须整除、buffer 必须入口即死、L1 预算、只标最内层避免 4-buffer
   级联。这些落在标记 pass，不在方言内。
3. **IREE AMD 的 pre-flight 分析**（`ROCDLPrefetchSharedMemoryCopy.cpp:1326`）
   与 **AscendNPU 的 `revert()`**（`CVPipelining.cpp:2797`）—— 分析全部跑完
   再动 IR、改写失败要能回滚。双缓冲改写一旦做一半，IR 既不是原样也不是目标态，
   调试成本极高。

---

## 9. 已知缺口

诚实列出本设计**不**覆盖的部分：

1. **合法性判定**。哪些循环适合双缓冲（trip count、别名、SRAM 预算、收益）
   不在方言内，由独立标记 pass 负责。
2. **调度可替换性**。当前只有一种调度（5.1 节）。若将来要支持不同的 DMA 模型
   （handle 轮转 / event 轮转 / group commit），`pipeline.software_pipeline` 是替换点，但
   需要加 option。
3. **只存不取的循环**。循环里只有 store（`128→0`）而没有 load 时，标记 pass
   仍然跳过：没有要预取的 tile，缓冲没有收益。`pumem.tile_gather` 形态的 load
   同理，标记 pass 只认 `memref.copy`。

---

## 10. 决策记录

| 决策 | 理由 |
|---|---|
| 新增独立方言 `pipeline`，而非扩展 `PUMem` | PUMem 的 op 都要 `!pumem.ptr` 类型，只能在 `make_pumem` 之后出现，那时 `memref.copy` 已不存在 |
| 按 slot 同步，不按 token | 不变量本身是 slot 粒度的；token 路线需要 4 个 iter_arg |
| slot 身份显式暴露 | 藏起来就无法验证，R5 / R6 都失效 |
| 深度在类型里 | 深度用错是类型错误，不是可能丢失的属性 |
| `pipeline.slot` 返回普通 memref | `linalg` 等方言零侵入 |
| 采用 `pipeline.software_pipeline`（方案 C），而非只有叶子 op（方案 A） | 展开正确性可被叶子 verifier 静态判定；地址计算从 4 份降到 2 份；guard / prologue / epilogue 由 op 生成 |
| 不做 `pipeline.prologue` / `pipeline.epilogue` 标记 region | 被 `pipeline.software_pipeline` 完全覆盖 |
| index 文法限定为"单位步长 `scf.for` / `pumem.for` IV + 常量"与"pipeline `%t` + 常量" | 让"同槽"判定退化成常量整除问题；窄文法换来可判定性 |
| `iter_args` 只穿过 `consume` | 构造上不给 `fetch`，R14 再把这条查死；14 个 attention kernel 需要 `iter_args` 支持 |
| guard 由 op 注入 | op 持有循环边界；代价是 `fetch` 无法表达自定义预取条件，第一版接受 |
| 循环边界只认 `index`，非 index 整数由标记 pass 转换 | 真实 K 循环是 i32 边界的 `scf.for`；标记 pass 在三个边界与 region 内的 `%iv` 上各加一次 `arith.index_cast`，方言本身不必放宽 |
| 逐槽 wait，不加 `schedule` option | 对任意 `N ≥ 2` 都最小且正确 |
| 预取距离与深度解耦（`distance` 属性，缺省 `N-1`） | store 的重叠窗口是 `N-d-1` 个迭代；`d = N-1` 时窗口为 0，等效同步 store。标记 pass 对有 store 的循环取 `N=3, d=1` |
