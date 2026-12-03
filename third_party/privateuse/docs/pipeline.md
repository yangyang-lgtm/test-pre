# privateuse 流水层设计：pipe 方言 + 图分析 + 调度

状态：草案，未实现。
范围：`third_party/privateuse`，access lowering 之后到 pumem 之前。

## 1. 背景

pustream 已整体删除，当前后端里 `memref.copy` 是同步语义：每一轮循环
"填 → 拷 → 算 → 拷"，DMA 和 compute 完全串行。目标是把 copy 的**发起点**
和**消费点**在命令流里拉开，让 DMA 藏在 compute 下面。

硬件模型（已确认，不再讨论）：

- 单发射线程，按程序序向三条 FIFO 发命令：LD（dram→sram）、ST（sram→dram）、
  CP（dispatch / sram→sram）。
- 拷贝带 handle；`wait(handle)` 等该 handle 上**已发出**的最后一笔 load 和 store，
  无状态。同方向 in-order，反方向并行。
- compute 是发射线程上的内联 CPU 段，读 SRAM。

由此：overlap = 在阻塞前把拷贝发出去。IR 只需要能表达"发在哪、等在哪、用哪份
buffer"三件事。

## 2. 关键决策

| # | 决策 | 备选 | 理由 |
|---|---|---|---|
| D1 | 方言只编码 async 词汇（handle/slot/dma/wait），不编码图 | 显式 node/edge IR | SSA 已是 RAW 图；显式边要手工维护且让现有 pass 失效；这与 hardware 的 in-order 命令流一致 |
| D2 | 按 N 展开循环体，槽位和句柄静态化 | 动态 slot + scf.if / 句柄数组 | 动态槽位在 SSA 里无法表达带精度的 wait，verifier 也无法证明单写者 |
| D3 | 只有最内层环形化 + 展开；外层不展开 | 外层也展开 | 外层 body 含整个内层循环，展开会复制内层；代价与收益不成比例 |
| D4 | 图是符号分析（单 body + iterationOffset），方言是物化结果 | 图即 IR | 一份真相；改写只发生在物化一处 |
| D5 | 不写 stage 号、不做 `pipe.pipeline_for` 之类的 fat op | 声明式流水 op | stage 是 N 的函数，写死改 N 就要重写 IR；展开成普通 scf 后所有基础设施可用 |

## 3. 流水线位置

```
make_privateuse_ir  →  scf.for + memref.copy + linalg        ← 图的输入（当前形态）
make_bufferize      →  同上
make_transform      →  pipeline pass（wrap compute → 建图 → plan → 物化 pipe）  ← 第一个 pass
                       ↓
                       linalg_to_runtime_call / outline / convert_linalg_to_loops / scf_to_pumem
make_pumem          →  pipe.compute 内联；pipe.dma → pumem.copy + handle；pipe.slot → addptr
make_puc            →  handle → puc token → C++
```

放在 `make_transform` 的第一个 pass（bufferize 之后、`linalg_to_runtime_call` /
`outline_linalg_ops` 之前）：此时循环还是 `scf.for`、拷贝还是 `memref.copy`、compute 还是
linalg，都是标准 MLIR。图直接按 memref 取 buffer，不需要给 `pumem.runtime_call` 补
operand→buffer 映射。

## 4. pipe 方言

### 4.1 类型

```mlir
!pipe.handle    // 异步完成令牌，累积语义：一个 handle 可挂多笔拷贝
```

puc 里它是 kernel 里的一个**局部对象**（`cpu_backend_runtime_async.h` 定义）：内部是 pending 计数和同步原语，
异步接口一律收 `pipe_handle_t*`。

```cpp
pipe_handle_t h0;                       // pipe.create_handle 就是一条声明
pipe_meta_t   m0;                       // 每个 copy site 一份事件状态
copy_dram_to_sram_async<2>(dst, src, &h0, &m0, 4, sizes..., dst_strides..., src_strides...);
pipe_wait(&h0);                         // 这之后 m0 的字段才稳定
```

`pipe_meta_t` 是**一次拷贝事件的状态**，不是拷贝参数：`{handle, seq, dir, done}`（dir: 0 = LD，1 = ST）。
计算没有 meta。
copy_*_async 入队时填 handle / dir / seq，runtime 在事件完成时置 done；事件完成之前调用方不能改它。
拷贝参数（elem_size / sizes / dst_strides / src_strides）是函数入参，入队时按值捕获进任务。
每个 copy site 一份 meta，两个在飞的事件不能共享同一个。

所以没有 id 表、没有运行时分配；handle 的上限由环境变量 `PIPE_MAX_HANDLES` 配（必须 > 0，缺省 8），
构造时超过就直接报错。

槽位不引入新类型：ring 就是 `memref<Nx...xT, space>`，N 写在首维。

### 4.2 Ops

| op | 签名 | 语义 |
|---|---|---|
| `pipe.create_handle` | `() -> !pipe.handle` | 创建完成令牌 |
| `pipe.alloc_ring` | `(%bytes, %align) {slots = N} -> memref<Nx...xT, space>` | 旋转 buffer，N 写入类型 |
| `pipe.slot` | `(%ring, %idx) -> memref<...xT, space>`，idx 为常量 0..N-1 | 槽位视图 |
| `pipe.dma` | `(%dst, %src, %handle, %meta)` | 只入队；**只接受一边是 DRAM**（LD / ST），方向由此推导；meta 描述 sizes/strides |
| `pipe.wait` | `(%handle)` | 唯一阻塞点 |
| `pipe.compute` | `ins(%r...) outs(%w...)`（都是 memref），带一个 region | 计算块：region 里只放**对 buffer 有副作用的 op**（linalg on memref、memref.copy）；由 **CP 组件异步执行**（`pipe_compute_async(fn, args...)`，**不挂 handle**；`pipe_compute_wait()` 是全局 drain） |

- `pipe.dma` 实现 `MemoryEffectOpInterface`（写 dst、读 src），避免被 DCE/重排。
- `pipe.wait` 声明未知副作用，保证不被搬走或删除。
- `pipe.dma` 不带 sizes/strides 操作数：从 memref 类型和动态维推导，lowering 时展开。
- `pipe.wait` 在该 handle 上**没有任何已发命令时立即返回**。首轮的空 handle、尾部被谓词跳过的
  预取都依赖这一点，runtime 必须按同样语义实现。
- `pipe.compute` 的 ins/outs 是 region 内 op 实际读/写的**全部外部 buffer**；in-place 的 buffer
  同时出现在 ins 和 outs（和 linalg 的约定一致）。alloc 留在 region 外，所以不会有值逃逸，
  compute 也就没有结果。verifier 检查：region 内引用的每个 buffer 都必须在 ins/outs 里。
- region 里**不允许**出现 `pipe.dma`/`pipe.wait`（不嵌套调度）；sram→sram 的 copy 留在 region 内，
  作为计算实现。lowering 时整个 region 变成一个 dispatch 任务（`pipe.compute` 本身不再内联）。
- CP 只有一条 FIFO：compute 按发射序执行，所以循环携带的计算链（FA 的 m/l/acc）不需要额外 wait。
  等待是**全量 drain**（把此刻之前 dispatch 的计算全等掉），不是 per-event。
- 三个队列（LD / ST / CP）的长度由环境变量给：`PIPE_LD_QUEUE_DEPTH` / `PIPE_ST_QUEUE_DEPTH` /
  `PIPE_CP_QUEUE_DEPTH`，必须 > 0，缺省 64。**超过就报错（abort），不阻塞**——它是调度必须满足的
  约束，不是流控。

### 4.3 顺序形态（depth = 0）

所有 **DRAM↔SRAM** 的 `memref.copy` 先无脑降成下面三句；sram→sram 的 copy 原样留在
`pipe.compute` 的 region 里：

```mlir
%h = pipe.create_handle
pipe.dma %dst, %src handle %h
pipe.wait %h
```

语义等价于现状。这一步让方言从第一天覆盖所有 kernel，也是物化器的回归基线。

### 4.4 verifier（方言内，局部）

1. `pipe.dma` 的 src/dst 恰好一边是 DRAM（sram→sram 不合法，走 `pipe.compute` 内部的 copy）。
2. `pipe.wait` 的操作数必须被某个使用同一 handle 的 `pipe.dma` 按**祖先 region 语义**支配：
   `dma` 在 region `R_D`、`wait` 在 `R_W`；要求 `R_D == R_W` 且 dma 在 wait 之前，或 `R_D` 是
   `R_W` 的真祖先且 dma 支配包含 `R_W` 的那个 op（`scf.for`/`scf.if`）。实现用
   `DominanceInfo::dominates(dma, W->getParentOp())`，§9 校验 1 复用同一个 helper。
3. `pipe.slot` 的 idx 是常量且 `< slots`；ring 类型首维 == `slots`。
4. `pipe.alloc_ring` 的 bytes == 槽大小 × slots（静态时）。

## 5. 图分析

### 5.1 结构

```cpp
struct Node {
  NodeKind kind;                 // Copy | Fill | Compute | Wait | Alloc
  Operation* op;                 // Compute 为 outlined call / 一段 linalg
  SmallVector<BufferRef> reads, writes;   // Compute 直接取 pipe.compute 的 ins/outs，不扫 region
  CopyDir dir; Value handle;     // Copy
  bool dynamicExtent; int64_t staticBytes;
  unsigned region;               // 所属 region
  int iterationOffset = 0;       // 0 = 本轮，+d = 下一轮（仅分析用）
};
struct Edge { unsigned from, to; DepKind kind; BufferRef buffer; };
// DepKind: RAW | WAR | WAW | LoopCarried | Ctrl | Order(tiebreaker)
struct Region {
  Operation* op;                 // scf.for / scf.if / func
  SmallVector<unsigned> nodes, children;
  SmallVector<BufferRef> carried;
};
```

规则：**只有（传递地）包含 copy 的 region 才是流水 region**；纯计算的子循环折叠成
一个 Compute 节点。

### 5.2 建图五步

1. **region 树**：从 `tt.func` 走，`scf.for`/`scf.if` 各开子 region。
2. **资源归一**：剥 `memref.reinterpret_cast`/`subview`/`collapse_shape`/`expand_shape`，
   归到 `memref.alloc` 或 func 参数；静态 offset + extent 才判不相交，否则保守重叠。
3. **节点抽取**：先跑一遍 wrap——把每一段连续的 linalg/算术/sram copy 包成 `pipe.compute`（幂等），
   ins/outs 取 region 内 op 实际读写的外部 buffer，alloc 留在 region 外；然后 `pipe.compute` → Compute
   （region 整体一个节点，reads/writes 直接取 ins/outs）；DRAM↔SRAM 的 memref.copy → Copy；
   linalg.fill → Fill；`scf.if` → 子 region + Ctrl 边。
4. **连边**：程序序维护 lastWriter/lastReaders，连 RAW/WAR/WAW；region 结束时给
   iter_args 和"外层 alloc、内层写"的 buffer 补 LoopCarried 边。
5. **scope**：buffer 的 scope = 包含它**全部访问和全部填充分**（dma 写、fill）的最深 region；
   只能在该层版本化。访问侧的 slot view 允许出现在更深的 region——q 的 dma 在外层 body、
   QK 的读在内层，所以 q 的 ring 在外层。

### 5.3 三个难点

- **别名**：`qk_15`/`qk_78` 这类 collapse 别名必须归一，否则 WAR 漏边。
- **地址切片克隆**：旋转时把 copy 的 src/dst/sizes 的 def-chain（只依赖 IV 和
  循环不变量、无内存读）克隆并把 IV 换成 `iv + d*step`；含 `pumem.load`/`runtime_call`
  的 copy 不能旋转。
- **动态 trip**：统一用整段谓词（`scf.if`）；`trip < N` 时谓词把多余段变成空操作，不再保留
  “退化为非流水”这第二种机制。prologue 自身要带 `tid < total` 守卫。

## 6. 调度与改写

### 6.1 Plan

```cpp
struct Plan {
  DenseMap<ResourceId, unsigned> slots;
  DenseMap<unsigned, int> rotation;            // copy node -> 提前几轮
  DenseMap<unsigned, unsigned> waitBefore;     // copy node -> wait 插在哪个节点前
  SmallVector<std::pair<unsigned,unsigned>> hoists;
  unsigned peelDepth;
};
```

规则只改 Plan，`materialize(graph, plan)` 是唯一的 IR 改写点。

### 6.2 规则

| 规则 | 前置条件 | 物化 |
|---|---|---|
| `Version(b, N)` | scope(b) == 本 region；静态大小；`slots × static_bytes(b) ≤ SRAM 预算 − 常驻集`；所需 handle ≤ `PIPE_MAX_HANDLES` | alloc → alloc_ring，访问 → pipe.slot；超预算则该 buffer 退回 N=1（只禁用它的预取） |
| `Rotate(c, d)` | c 的地址切片是 IV 纯函数 | 克隆 def-chain 到 `iv+d*step`，包 `scf.if` |
| `PlaceWait(c, n, kind)` | use：存在 RAW 路径；drain：存在跨 FIFO WAR | n 前插 `pipe.wait`；去重键 = (handle, 插入点)，kind 只做日志 |
| `HoistIssue(c, R')` | R' 是祖先，槽归 R' | copy 移到父层 body |
| `Peel(d)` | 至少一个旋转的 copy | 生成 prologue，主循环 step × N |

### 6.3 展开与谓词

- 内层循环按 N 展开，每个展开副本用静态槽位和静态句柄。
- 每段的`scf.if %has(...)`必须包住**整段**（load + compute + store），
  不只是 copy：尾部残缺块用零填充的 V 更新 acc/m/l 会污染结果。
- prologue 在循环外发第 0 轮（带 `tid < total` 守卫）；主循环步长 = N × 原步长。

### 6.4 句柄顺序（累积语义）

硬件上 `wait(h)` 等的是该 handle 上**已发出**的最后一笔 load / store / compute。我们让**每个 handle 只挂一个方向**，wait 就退化成“等该方向的最后一笔”，于是“发到哪个 handle、等在哪”直接决定了它覆盖谁。

**含 ST 的循环（add 型）**：每段两个 wait，一个 drain、一个 use，缺一不可。

```
seg0: wait(hS1)                    <- drain：排空上一轮对 slot1 的 store-读
      if(pred) L(a1,b1 -> hL1)     <- 预取
      wait(hL0); C(a0); S(a0 -> hS0)
seg1: wait(hS0)                    <- drain：排空本段 seg0 对 slot0 的 store-读
      if(pred) L(a0,b0 -> hL0)
      wait(hL1); C(a1); S(a1 -> hS1)
```

- **每个槽两个 handle**：`hL[k]` 只挂 load，`hS[k]` 只挂 store（同槽的多条 load 可以共用，见 §7）。
  这样 use-wait 只等 load、drain 只等 store；代价是每槽 2 个句柄，handle 资源无上限。
- **drain 必须排在“第一个写者”之前**，而不只是排在 dma 之前：masked load 的路径是
  `fill(slot) -> copy`，fill 是 CP 上的事件，所以顺序是 `wait(hS[k]); fill; copy -> hL[k]`。
- **prologue 的第一笔也要 drain**：循环被外层反复进入时，槽位上可能还挂着上一轮外层留下的 ST。
- 每段 2 个 wait（drain + use），带 compute 的段再加一个 `wait(hC[k])`（每段 3 个、每个展开轮 6 个）。
  不要再写“一次 wait 同时解决 RAW 和 WAR”——
  那只在纯 load 的循环里成立。load/store 独立之后，drain 不会再被 use-wait 顺带满足，§9 校验 3 是唯一保证。

**纯 load 的循环（FA 内层）**：每段一个 use-wait 即可。写者只有 LD，同方向 FIFO 自动排序，没有 drain 的必要。

**外层（不展开、每资源一个 handle）**：**先等后发**——先 wait 本轮资源，再发下一轮；若先发再等，同一个 handle 会连新发的那笔一起等，预取失效。O 的 store 与下一轮 acc 的写是跨轮 WAR，用外层 body 顶部的一句 `wait hO` 解决（同一条 drain 规则）。

**计算（CP）事件**：compute 不挂 handle（`pipe_compute_async(fn, args...)`），等待是 `pipe_compute_wait()`——
把此刻之前 dispatch 的计算全部等掉（CP 只有一条 FIFO，按序执行）。调度上多两条约束：dispatch 前要等
它的输入（`wait(hL[k])`）；结果被 store 或下一轮 in-place 覆盖之前要 `pipe_compute_wait()`。

因为 drain 是全局的，**dispatch 点要贴着它的 drain 点**：不要把好几轮 compute 提前发出去再等其中一个，
一次 wait 会把它们全等掉。

add 的每段因此多一次 wait：

```
seg k: wait(hS[k]) -> 发 L -> wait(hL[k]) -> dispatch C[k] -> compute_wait -> 发 S(hS[k])
```

想让 compute 和下一段预取真正重叠，需要 ≥ 3 个槽位（2 槽时下一段预取要等本槽的 store，store 又等
compute）；P3 先用上面的顺序，P4 再加深。

**放置**：drain 就物化在“下一次写之前”。N = 2 时它与“store 发完立刻等”命令流逐条相同（两者之间没有别的命令），所以不做两套形态，审计也只对一张图。

## 7. 嵌套形态

```
func
└─ outer scf.for (pid)                    不展开
   │  ring: q[2], acc(单份)；handle: hQ (load), hO (store)
   ├─ wait hQ ; dma Q(pid+1) -> q[next] handle hQ
   ├─ wait hO                              drain 上一轮 O 的 store（acc 的 WAR）
   ├─ inner prologue: dma K0/V0 (blk 0)    ring: k[2], v[2]；handle: hK0/1, hV0/1
   ├─ inner scf.for (blk, step = N*64)     展开 N
   │   └─ seg k: [dma K/V(blk+k+1)]; wait hK[k]; A; wait hV[k]; B
   └─ normalize; dma O(pid) <- acc handle hO
```

三条嵌套规则：

1. **内层：drain（若本段写槽）→ 发预取 → use-wait；外层：先等后发**（见 6.4）。
2. **展开段整段谓词**。
3. **外层槽位选择用 `scf.if` 产出 memref**，不要为了静态槽位展开外层：

```mlir
%qcur, %qnext = scf.if %parity -> (memref<64x64xf32,128>, memref<64x64xf32,128>) {
  yield %q_ring[0], %q_ring[1]
} else {
  yield %q_ring[1], %q_ring[0]
}
```

v1 可以退化为"Q 单缓冲、本轮发本轮等"，先不做跨轮预取。

## 8. 降到 pumem / puc

| pipe | 目标 |
|---|---|
| `pipe.alloc_ring` | `pumem.alloc(bytes*slots)` |
| `pipe.slot %r[k]` | `pumem.addptr %r, k*slot_bytes` + `pumem.point_cast` |
| `pipe.dma` | `pumem.copy`（sizes/strides 从 memref 推）→ puc 的 `copy_*_async<Rank>(dst, src, &h, &m, elem, sizes..., strides...)` |
| `pipe.wait` | puc 的 **`wait(handle)`** |
| `pipe.compute` | `pipe_compute_async(outlined_xxx, buf0, buf1, ...)` + `pipe_compute_wait()`（sram→sram copy 在 outlined 函数里同步执行） |
| 平凡形（单用 handle 的 dma+wait） | 折叠成现有的同步 `copy_*`，不进异步接口 |
| `!pipe.handle` | 局部对象 `pipe_handle_t`（pending + mutex/condvar）；接口收 `pipe_handle_t*` |

**平凡形折叠**：`create_handle + dma + 紧随的 wait`（handle 只被一个 dma 和一个 wait 使用）在
lowering 时折回现有的同步 copy，不产生 handle。这既是 P0 “逐字节一致”的实现依据，也是任何
没能版本化的 copy 的降级路径。

## 9. 校验

方言 verifier（见 4.4）+ 全局校验 pass：

1. 每个 compute 读取的 slot 都被该 slot 句柄的 `pipe.wait` 支配（祖先 region 语义，见 4.4.2）。
2. **跨 FIFO hazard**（取代“同槽两次写之间要有 wait”）：所有访问都是三条 FIFO 上的事件
   （LD / ST / CP，fill 属于 CP 上的 compute）。规则一句话：
   - 发出事件 O 时，所有更早发出、**FIFO 与 O 不同**且触及同一 buffer 的事件，其 handle 必须在
     O 发出之前被 wait 覆盖；同 FIFO 内不需要（in-order 已排序）。
   - 三个方向两两无序，所以 LD 写 / ST 读 / CP 读写要逐对检查。
   - 这与估算器“同轮 store 读后被 load 填”（99b5ef6ea）是同一条 hazard 规则，直接复用那套判断。
3. 每个写（异步 dma 或 inline fill）之前，必须有对同槽更早异步读的 drain-wait（2 的特例，单列出来便于报错定位；load/store 独立 handle 后这条是唯一保证）。
4. kernel 返回前（`tt.return` 之前）由 IR 对每个 store handle 插 wait；此时 launcher 还不存在，
   drain 责任在 IR，不在 runtime。
5. 谓词覆盖空 trip 与 `trip < N`；prologue 有 `tid < total` 守卫。
6. 内层循环的每次进入都有 prologue（K0/V0 的 dma 在外层 body 内、内层循环之前）。
7. 同时存活的 handle 数 ≤ `PIPE_MAX_HANDLES`（缺省 8，运行时在构造处断言）；超了就把最内层的
   ring 退回 N=1。
8. 每个异步 copy 有自己的 meta；重写 meta 必须在上一个使用它的 copy 的 use-wait 之后（同一 meta 不能
   有两个事件同时在飞）。按现在的 schedule 成立：meta 与它所在的展开段绑定，下一次重写总在下一段。
9. `pipe_compute_wait()` 是全局 drain：两次 drain 之间不能有“还没打算等”的 compute，否则会被
   顺带等掉（算一次调度错误）。

## 10. 预期结果

### 10.1 各阶段的产物与判定

| 阶段 | 预期产物 | 判定方式 |
|---|---|---|
| P0 | 每个 `memref.copy` 变成 `pipe.dma` + `pipe.wait`；经平凡形折叠（§8）后生成的 C++ 逐字节不变 | 300 + 347 个 kernel 的 .cpp 与改动前 diff 为空 |
| P1 | C++ 里出现 handle 的创建和 wait 调用；命令顺序与 P0 完全一致 | 审计：wait 调用数 == dma 数；输出不变 |
| P2 | add / FA 的 dot 图和边表 | add：5 个节点、1 条 WAR；FA：内层 3 条 LoopCarried、1 条跨层 RAW、外层 2 条 WAR |
| P3 | 内层 C++ 中，预取的 copy 出现在 compute 之前 | 审计：下一块的 `copy_dram_to_sram` 行号 < 当前块的 `outlined_linalg_*`；300 / 347 全绿 |
| P4 | FA 外层 body 顶部出现 Q(pid+1) 的 copy，末尾出现 O 的 store | 审计：外层循环体首条命令是 Q 的 copy |
| P5 | 开关删除、文档更新 | 全绿 |

### 10.2 add 的预期 C++（简化）

现状：

```cpp
for (int64_t i = tid; i < total; i += 32) {
  copy_dram_to_sram(a_buf, a_src(i));
  copy_dram_to_sram(b_buf, b_src(i));
  outlined_add(a_buf, b_buf);
  copy_sram_to_dram(c_dst(i), a_buf);
}
```

P3 之后（N = 2）。带 handle/meta 的 copy 在生成代码里是 `copy_*_async(dst, src, &h, &m)`：

```cpp
if (tid < total) {                            // prologue 守卫
  copy_dram_to_sram(a[0], a_src(tid))  handle hL0;
  copy_dram_to_sram(b[0], b_src(tid))  handle hL0;
}
for (int64_t i = tid; i < total; i += 64) {
  if (i + 32 < total) {
    wait(hS1);                                // drain：排空上一轮对 slot1 的 store
    copy_dram_to_sram(a[1], a_src(i + 32))  handle hL1;   // 预取
    copy_dram_to_sram(b[1], b_src(i + 32))  handle hL1;
  }
  wait(hL0);                                  // use：slot0 的 load 到了
  outlined_add(a[0], b[0]);
  copy_sram_to_dram(c_dst(i), a[0])  handle hS0;
  if (i + 32 < total) {
    wait(hS0);                                // drain：排空 seg0 刚发的 store
    if (i + 64 < total) {
      copy_dram_to_sram(a[0], a_src(i + 64))  handle hL0;
      copy_dram_to_sram(b[0], b_src(i + 64))  handle hL0;
    }
    wait(hL1);                                // use
    outlined_add(a[1], b[1]);
    copy_sram_to_dram(c_dst(i + 32), a[1])  handle hS1;
  }
}
wait(hS0);                                    // 收尾：排空残留 store（校验 4）
wait(hS1);
```

### 10.3 FA 内层的预期 C++（简化）

现状：

```cpp
for (blk = 0; blk < trip; blk += 64) {
  copy_dram_to_sram(k_buf, K(blk));      // 16KB
  copy_dram_to_sram(v_buf, V(blk));      // 16KB
  outlined_qk(k_buf, q);                 // transpose + QK^T
  outlined_softmax_pv(v_buf, acc);
}
```

P3 之后：

```cpp
for (blk = 0; blk < trip; blk += 128) {
  if (blk + 64 < trip) {
    copy_dram_to_sram(k[1], K(blk + 64));
    copy_dram_to_sram(v[1], V(blk + 64));
  }
  wait(hK0);
  outlined_qk(k[0], q);                  // 这段计算覆盖 V(blk) 的一部分传输
  wait(hV0);                             // V 的等待后移
  outlined_softmax_pv(v[0], acc);
  // 第二段同理
}
```

> FA 的内层没有 ST，所以每段只需要一个 use-wait；add 那种“drain + use”的双 wait 不适用（见 6.4）。

### 10.4 可量化的结构指标

| 指标 | 现状 | P3 / P4 之后 | 判据 |
|---|---|---|---|
| 结构化访存回退 gather/scatter | 0（descriptor / FA 全为 copy） | 不变 | 代码生成审计 |
| add 每轮 copy 数 | 3 | 3 | 不变 |
| add wait 数（每原始轮 = 每 pid） | 3（每笔 copy 一等） | 2（drain + use） | 统计 wait 调用 |
| add wait 数（每展开轮 = 2 pid） | — | 4 | 同上 |
| add wait 数（kernel 收尾） | — | 2（hS0 / hS1） | 同上 |
| FA 每块 wait 数 | 2 | 2（K/V 分开），但 hV 的 wait 移到 QK 之后 | 统计 wait 调用与位置 |
| add 的 handle 数 | 3（每笔 copy 一个） | 4（静态：2 槽 × load/store，受 `PIPE_MAX_HANDLES` 约束） | 统计 create_handle |
| 预取 copy 与它的 compute 之间隔的 compute 数 | 0 | >= 1 | 行号比较 |
| 内层循环体展开倍数 | 1 | N = 2 | 循环体大小 |
| SRAM 占用（add / FA，P3） | 3KB / 约 150KB | 5KB / 约 182KB | alloc 统计 |
| SRAM 占用（add / FA，P4） | — | 6KB（c ring，可选）/ 约 198KB（q ring） | 同上 |

### 10.5 性能预期（以及为什么本地量不到）

- 本仓库 CPU runtime 里 `copy_dram_to_sram` 就是同步的 `box_copy`（memcpy），所以**本地墙钟时间不会变**；收益只在建模异步 DMA 的硬件或模拟器上出现。
- 理论上限（串行 T = 2L + S + C；含 drain 的循环流水后 T = max(2L, S + C)，纯 load 的循环 T = max(2L, C)）：
  - add：C→0、L = S 时从 3L 降到 2L，上限约 1.5x；
  - FA 内层：从 2L + C 降到 max(2L, C)，若 compute 已经大于 2 笔 16KB 传输，则收益接近 0；否则最多 2x。
- add 的 store 以 drain 形式进入关键路径（每段一次），所以 1.5x 是“store 不额外拖慢”的上限；想在 add 上
  接近它，可以把输出写到独立的 c ring（P4 可选），把该 WAR 的距离从 1 段拉到 N 段。
- 这两个数字只用于判断“收益是否存在”，不作为验收门槛。要真正验收，需要一个记录命令时间戳的 runtime，或直接在硬件上跑。

## 11. 里程碑

| 阶段 | 内容 | 验收 |
|---|---|---|
| P0 | 方言骨架 + 顺序形态（depth 0）+ verifier | 300 e2e、347 flaggems、lit 全绿，生成代码与今天逐字节一致 |
| P1 | pipe → pumem/puc lowering；handle 贯穿 runtime | 同上全绿；C++ 里出现 handle |
| P2 | 建图 + dump dot（不改写） | add / FA 的边与人工分析一致；无别名漏边 |
| P3 | 单层调度：Version(2) + Rotate(1) + 展开 + 谓词，仅最内层，加开关；load/store 独立 handle | 全绿；审计显示内层 copy 与 compute 交错；每段 wait 数与 6.4 一致 |
| P4 | 嵌套：外层 Q/O 的 hoist + wait | 全绿；FA 每轮 DMA 基本被隐藏 |
| P5 | 清理、删除开关、文档 | 全绿，无遗留 |

## 12. 测试计划

- 每阶段：`python3 -m pytest test/cases`（300）、`test/flaggems`（347）、`llvm-lit third_party/privateuse/test`。
- 代码生成审计：dump `make_puc` 的 C++，检查
  - 结构化访存没有回退成 `gather<`/`scatter<`；
  - 每轮 `copy_dram_to_sram` 的 issue 点与 compute 交错，而不是紧贴 `wait`；
  - 含 ST 的段有 drain + use 两个 wait，纯 load 的段只有一个 use-wait（与 6.4 对照）；
  - 每个异步写之前都有对同槽更早异步读的 drain（§9 校验 3 的产物级复核）。
- 新增 lit：`test/Transform/pipe_pipeline.mlir`，覆盖
  - 单层 N=2（含 prologue 谓词）；
  - 嵌套（Q 外层、K/V 内层）；
  - 谓词覆盖 `trip < N`；
  - verifier 的负例（wait 缺失、槽位冲突、**漏 drain**：上一段的 store 与下一段的预取之间没有 wait）。

### 12.1 异步模拟器（backend 多线程）

CPU backend 现在的 copy 是同步 `box_copy`，wait 放错位置测试也全绿。用一个线程化的 runtime 把语义补上：

- runtime 只**新增**异步接口：`copy_dram_to_sram_async` / `copy_sram_to_dram_async` + `wait(handle)`；
  现有的同步 `copy_dram_to_sram` 等一字不改，折叠路径和今天的代码继续走同步版本。
- `handle` 就是 kernel 里的局部对象（pending 计数 + mutex/condvar），worker 通过任务里捕获的指针回写；
- `meta` 是事件状态对象：入队时由 copy 调用填 handle / dir / seq，worker 完成时置 done；
  拷贝参数在入队时按值捕获进任务，不经过 meta。
  async 版本把任务按发射序推进本方向队列并把计数 +1；
  `wait(h)` 等到计数归零（没有已发命令时立即返回）。
- 三个组件：LD / ST / CP 各一个 worker。LD/ST 按 FIFO 执行 `box_copy`；CP 按发射序执行 compute
  任务（计划里是 `pipe_compute_async(outlined_xxx, ...)`），循环携带的计算链由这条 FIFO 的序保证。
  CP 上另有一个 pending 计数，`pipe_compute_wait` 等它归零（全局 drain）。
  三个通道的队列长度由环境变量给（缺省 64）：push 时检查 `pending >= depth` 就直接报错，不做流控。
- `pipe.compute` 仍在调用线程上内联执行，它内部的 sram→sram copy 也是同步的（与现在的
  `copy_sram_to_sram` 一致）。

**始终开启，没有开关**：异步接口就是多线程实现，不走环境变量。

- 线程池懒初始化（第一次 async copy 时才起两个 worker），P0–P2 全是折叠后的同步 copy，不会有线程，
  也就没有额外开销；P3 之后只有真正带 handle 的 kernel 才会走异步路径。
- worker 全局共享、每个方向一条 FIFO 队列：launcher 是“每物理线程顺序调一次 kernel”，
  同一 kernel 的命令天然按发射序入队；不同 kernel 之间共享队列也无害（buffer 不相交）。
- 正确性 ⇒ 结果确定；错误的 schedule ⇒ 结果随机错/崩。这是刻意的：漏 wait 不会再有“同步实现帮忙兜住”。
- data race 在 C++ 里是 UB，可能崩进程而不是让断言失败；调试时可以给 runtime 加 `-fsanitize=thread` 单独跑一组。
- kernel 退出前 §9.4 的收尾 wait 会把表项清零，所以编译期 id 跨调用复用不需要额外 reset。

`§9` 的静态校验仍是主门槛；可选再加一个“记录模式”（把 `(dir, buffer 范围, handle, seq)` 落盘、
kernel 结束做离线 hazard 检查），用于复现难抓的 race，不进 CI 门禁。

## 13. 风险

| 风险 | 处理 |
|---|---|
| 别名分析漏边导致 WAR 违例 | P2 只 dump 不改写，先用两个 kernel 对齐；加断言 |
| 跨 FIFO WAR（store 读 vs load 写）漏检 | §9 校验 2/3 跑在 P3 产物上；lit 加漏 drain 的负例 |
| 多线程模拟器始终开启，漏 wait 表现为随机错/崩 | §9 静态校验是主门槛；必要时用 trace 模式 + TSan 复现 |
| 地址切片含内存读，无法旋转 | 检测到就放弃该 copy 的旋转（退化，不报错） |
| 动态 extent 让 SRAM 预算无法静态算 | 槽位分配用静态 buffer 大小做上界 |
| runtime 不做 drain 导致末尾 store 丢失 | P1 在 kernel 返回前插 wait |
| 性能回退 | 每阶段跑同一组测试并对比时序；保留 **pipeline pass** 的开关（不是 runtime 开关，异步接口始终开） |

## 14. 待确认

1. 方言名字与前缀（本文用 `pipe`）。
2. ~~handle 在 puc 里的表示~~：已定——kernel 内的局部对象 `pipe_handle_t`，异步接口收指针。
   handle 上限由 `PIPE_MAX_HANDLES` 配（缺省 8），pass 选项与它对齐。
3. v1 是否跳过 Q 的跨轮预取（建议跳过）。
4. `pipe.alloc_ring` 是否直接复用 `pumem.alloc` 的语义（建议复用，只多一个 slots 属性）。
5. ~~`pipe.compute` 的 dispatch 语义~~：已定——compute 不挂 handle，`pipe_compute_async` 只下发，
   `pipe_compute_wait` 做全局 drain；CP FIFO 内按发射序执行。
6. ~~模拟器默认关~~：已定——异步接口始终多线程开启，无开关；trace 模式作为可选调试手段。
