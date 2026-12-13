# 双缓冲：实现文档

本文是 [`double-buffering-design.md`](./double-buffering-design.md) 的配套实现说明：
文件布局、管线改动、TableGen 与 C++ 骨架、测试计划、分阶段落地与验收标准。
设计理由（为什么是 slot 粒度、为什么需要 `pipeline.software_pipeline`、14 条验证规则的来源）
不在本文重复。

---

## 1. 文件布局

```
third_party/privateuse/
  include/privateuse/Dialect/Pipeline/
    IR/PipelineDialect.td          方言 + MBuf 类型
    IR/PipelineOps.td              8 个 op
    IR/PipelineDialect.h           C++ 声明（decomposeTileIndex / slotOf / verifyFences）
  include/privateuse/Transform/Pipeline/Passes.{td,h}      4 个 pass
  include/privateuse/Conversion/SlotAddressing/Passes.{td,h}
  lib/Dialect/Pipeline/IR/PipelineDialect.cpp     类型/op verifier、slotOf、dialect 初始化
  lib/Dialect/Pipeline/IR/CMakeLists.txt
  lib/Transform/Pipeline/
    MarkPipeline.cpp           标记 pass：scf.for → pipeline.software_pipeline（阶段 3）
    ExpandPipeline.cpp         展开 pass
    VerifyFences.cpp           跨 op verifier（R5–R7）
    LowerPipelineToPumem.cpp   slot_transfer/wait → pumem handle/meta（7.2）
    CMakeLists.txt
  lib/Conversion/SlotAddressing/LowerSlotAddressing.cpp   alloc/slot → memref.alloc/select
  lib/Conversion/ToPuc/PumemToPuc.cpp                  扩展：copy_async/wait → runtime call
  test/Dialect/Pipeline/           op verifier lit 测试
  test/Transform/Pipeline/         mark / expand / verify_fences / lower_pipeline_to_pumem lit 测试
  test/Conversion/{SlotAddressing,ToPuc}   降级 lit 测试
  docs/double-buffering-{design,impl}.md
```

## 2. 管线改动

现状（`backend/compiler.py`）：

```python
make_bufferize:  collapse_shape → empty_tensor_to_alloc_tensor → bufferize → canonicalizer
make_transform:  linalg_to_runtime_call → outline_linalg_ops → lower_linalg_reduce
                 → convert_linalg_to_loops → canonicalizer → scf_to_pumem
                 → arith_to_puarith → math_to_pumath → canonicalizer
make_pumem:      expand_strided_metadata → memref_expand → lower_affine
                 → memref_to_pumem → sink_constant_call_args → arith_to_puarith
                 → canonicalizer → cse
make_puc:        reconcile_unrealized_casts → to_puc → puc_localize_carried
                 → puc_simplify_assign → puc_void_ptr_args → cse
                 → puc_launch → canonicalizer → translate_puc_to_cpp
```

改动后（`software_pipeline` 是插在 `bufferize` 与 `transform` 之间的新阶段，
无条件执行）：

```python
make_bufferize:   ... → bufferize → canonicalizer
make_software_pipeline: mark_pipeline      # 新增：scf.for → pipeline.software_pipeline
                  → expand_pipeline         # 新增：pipeline → 叶子 op + verifyFences
                  → verify_fences           # 新增：按 R5-R7 复查展开结果
                  → lower_slot_addressing    # 新增：alloc/slot → memref.alloc/select
                  → canonicalizer
make_pumem:       ... → lower_pipeline_to_pumem   # 新增：slot_transfer/wait → pumem.copy_async/wait
                  → memref_to_pumem
make_puc:         ... → to_puc               # 扩展：copy_async/wait → pipe_copy_enqueue/pipe_wait
```

**关键约束 1**：`mark_pipeline` 与 `expand_pipeline` 之间**不得插入通用 pass**
（canonicalizer / cse / licm）。`pipeline.software_pipeline` 是双 region 的循环 op，通用 pass
对它的行为需要逐个验证；让它只存在于一个很窄的窗口是最省事的做法。

**关键约束 2**：pipeline op 会一直活到 `make_pumem`（`lower_pipeline_to_pumem` 排在
`memref_to_pumem` 之前），中间跨过 `scf-to-pumem` 与 `arith-to-puarith`。这两条
转换会把 fence 脚下的 index 运算换一种写法，于是：

- `decomposeTileIndex` 必须同时认 `arith` 与 `puarith` 的常量 / `addi`，
  以及 `scf.for` 与 `pumem.for` 的单位步长 IV（否则 `verify_each` 直接失败）；
- `slot` 降级出来的 select 链会变成 `puarith.select`，`memref_to_pumem` 的
  `SelectOpLowering` 必须同时覆盖两个方言。

## 3. TableGen

### 3.1 `PipelineDialect.td`

沿用 `PUMemDialect.td` 的基类风格。

```tablegen
#ifndef PIPELINE_DIALECT_TD
#define PIPELINE_DIALECT_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Pipeline_Dialect : Dialect {
  let name = "pipeline";
  let cppNamespace = "::mlir::pipeline";
  let summary = "Rotating multi-slot buffers with slot-scoped async fences";
  let useDefaultTypePrinterParser = 1;
}

class Pipeline_Op<string mnemonic, list<Trait> traits = []> :
    Op<Pipeline_Dialect, mnemonic, traits>;

class Pipeline_Type<string name, string typeMnemonic, list<Trait> traits = []> :
    TypeDef<Pipeline_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

// !pipeline.mbuf<memref<256xf32, 128>, 2>
def Pipeline_MBufType : Pipeline_Type<"MBuf", "mbuf"> {
  let summary = "A buffer of `depth` equally sized slots, addressed by tile index";
  let parameters = (ins "::mlir::Type":$memref, "unsigned":$depth);
  let assemblyFormat = "`<` $memref `,` $depth `>`";
  let genVerifyDecl = 1;
}

#endif
```

### 3.2 `PipelineOps.td`

```tablegen
#ifndef PIPELINE_OPS_TD
#define PIPELINE_OPS_TD

include "privateuse/Dialect/Pipeline/IR/PipelineDialect.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/LoopLikeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// 资源层
//===----------------------------------------------------------------------===//

def Pipeline_AllocOp : Pipeline_Op<"alloc", [MemoryEffects<[MemAlloc]>]> {
  let summary = "Allocate a rotating buffer of `depth` slots";
  let arguments = (ins I64Attr:$alignment);
  let results = (outs Pipeline_MBufType:$result);
  let assemblyFormat = "attr-dict `:` type($result)";
}

def Pipeline_SlotOp : Pipeline_Op<"slot", [Pure]> {
  let summary = "Resolve slot `index mod depth` as an ordinary memref";
  let description = [{
    `index` must be a normalized tile number: a unit-step `scf.for` or
    `pumem.for` induction variable, a `pipeline.software_pipeline` `%t` block argument, or
    one of those plus a constant.
    Raw induction variables with a non-unit step must not be used directly,
    since e.g. `iv mod 2` with step 32 maps consecutive iterations onto the
    same slot.
  }];
  let arguments = (ins Pipeline_MBufType:$mbuf, Index:$index);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = "$mbuf `[` $index `]` attr-dict `:` type($mbuf) `->` type($result)";
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// 传输层
//===----------------------------------------------------------------------===//

def Pipeline_TransferOp : Pipeline_Op<"transfer", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Issue a non-blocking copy between memory spaces";
  let description = [{
    Ordering is established only by `pipeline.wait` on the slot that `src` or `dst`
    belongs to; there is no per-transfer token. At least one side must be a
    `pipeline.slot` result, which ties the transfer to a slot and therefore to a
    fence. The direction is derived from the operand memory spaces and never
    written by hand.
  }];
  let arguments = (ins AnyMemRef:$src, AnyMemRef:$dst);
  let assemblyFormat = "$src `,` $dst attr-dict `:` type($src) `to` type($dst)";
  let hasVerifier = 1;
}

def Pipeline_WaitOp : Pipeline_Op<"wait", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Block until every in-flight transfer on one slot completes";
  let description = [{
    The fence granularity is the slot, not the transfer: this waits for every
    transfer issued into slot `index mod depth`, whether load or store. That is
    what lets a store issued in iteration `i` overlap the compute of `i + 1`.
  }];
  let arguments = (ins Pipeline_MBufType:$mbuf, Index:$index);
  let assemblyFormat = "$mbuf `[` $index `]` attr-dict `:` type($mbuf)";
  let hasVerifier = 1;
}

def Pipeline_WaitAllOp : Pipeline_Op<"wait_all", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Block until every in-flight transfer on every slot completes";
  let arguments = (ins Pipeline_MBufType:$mbuf);
  let assemblyFormat = "$mbuf attr-dict `:` type($mbuf)";
}

//===----------------------------------------------------------------------===//
// 结构层
//===----------------------------------------------------------------------===//

def Pipeline_SoftwarePipelineOp : Pipeline_Op<"pipeline", [
    SingleBlockImplicitTerminator<"pipeline::YieldOp">,
    DeclareOpInterfaceMethods<LoopLikeOpInterface>
  ]> {
  let summary = "A loop with a built-in fetch/consume software pipeline";
  let description = [{
    The op owns the schedule: it emits the prologue (`distance` fetches), the
    per-iteration fences, the prefetch guard, and the epilogue drain. The
    regions therefore contain no `pipeline.wait`, no boundary guard, and no
    duplicated address computation.

    Both regions receive two index arguments:
      %t   the normalized tile number, (iv - lb) / step -- use for pipeline.slot
      %iv  the raw induction variable value          -- use for address math

    Loop-carried state is threaded through `consume` only; `fetch` cannot
    observe or modify it.
  }];
  let arguments = (ins Index:$lowerBound, Index:$upperBound, Index:$step,
                       Variadic<Pipeline_MBufType>:$buffers,
                       Variadic<AnyType>:$initArgs,
                       OptionalAttr<I64Attr>:$distance);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$fetch, SizedRegion<1>:$consume);

  let assemblyFormat = [{
    `(` $lowerBound `to` $upperBound `step` $step `)`
    `buffers` `(` $buffers `)`
    (`init_args` `(` $initArgs^ `)` `->` `(` type($results) `)`)?
    attr-dict-with-keyword
    `fetch` $fetch
    `consume` $consume
  }];

  let hasVerifier = 1;
}

def Pipeline_YieldOp : Pipeline_Op<"yield", [Pure, ReturnLike, Terminator,
                                     ParentOneOf<["SoftwarePipelineOp"]>]> {
  let arguments = (ins Variadic<AnyType>:$operands);
  let assemblyFormat = "attr-dict ($operands^ `:` type($operands))?";
}

//===----------------------------------------------------------------------===//
// 降级中间层（只出现在 7.1 之后，不属于手写 IR）
//===----------------------------------------------------------------------===//

def Pipeline_SlotsOp : Pipeline_Op<"slots", [Pure]> {
  let summary = "Name the concrete slot memrefs of a rotating buffer";
  // pipeline.alloc 降成 N 个 memref.alloc 之后，!pipeline.mbuf 值由这个 op 重新给出，
  // pipeline.wait / pipeline.wait_all 才能继续引用这个 buffer。
  let arguments = (ins Variadic<AnyMemRef>:$slots);
  let results = (outs Pipeline_MBuf:$result);
  let assemblyFormat = "`(` $slots `)` attr-dict `:` type($slots) `->` qualified(type($result))";
  let hasVerifier = 1;
}

def Pipeline_SlotTransferOp : Pipeline_Op<"slot_transfer"> {
  let summary = "A pipeline.transfer whose slot has already been resolved to a memref";
  // pipeline.slot 降成 arith.select 之后，transfer 再也无法从 operand 的 defining op
  // 认出自己写的是哪个槽，所以 (buffer, tile index) 显式写在 op 上。
  let arguments = (ins Arg<AnyMemRef, "source buffer", [MemRead]>:$src,
                       Arg<AnyMemRef, "destination buffer", [MemWrite]>:$dst,
                       Pipeline_MBuf:$mbuf, Index:$index);
  let assemblyFormat = [{
    $src `,` $dst `on` $mbuf `[` $index `]` attr-dict `:`
    type($src) `to` type($dst) `in` qualified(type($mbuf))
  }];
  let hasVerifier = 1;
}

#endif
```

### 3.3 `Transform/Passes.td`

```tablegen
def MarkPipeline : Pass<"privateuse-mark-pipeline", "mlir::ModuleOp"> {
  let summary = "Rewrite eligible scf.for loops into pipeline.software_pipeline";
  let options = [
    Option<"depth", "depth", "int64_t", /*default=*/"2", "Number of slots per rotating buffer">,
    Option<"distance", "distance", "int64_t", /*default=*/"0",
           "Prefetch distance; 0 = automatic">
  ];
  let constructor = "mlir::triton::createMarkPipelinePass()";
}

def ExpandPipeline : Pass<"privateuse-expand-pipeline", "mlir::ModuleOp"> {
  let summary = "Expand pipeline.software_pipeline into leaf ops and verify fences";
  let constructor = "mlir::triton::createExpandPipelinePass()";
}

def LowerSlotAddressing : Pass<"privateuse-lower-slot-addressing", "mlir::ModuleOp"> {
  let summary = "Lower pipeline.alloc / pipeline.slot to memref.alloc and slot selection";
  let constructor = "mlir::triton::createLowerSlotAddressingPass()";
}

def LowerPipelineToPumem : Pass<"privateuse-lower-pipeline-to-pumem", "mlir::ModuleOp"> {
  let summary = "Replace the pipeline fences and transfers with pumem pipe handles";
  let constructor = "mlir::triton::createLowerPipelineToPumemPass()";
}
```

`depth` 复用 `PrivateUseOptions.num_stages`（`compiler.py`）。handle 数量**不设
上限**：编译期没有预算判定，运行时 `PIPE_MAX_HANDLES` 默认也返回 0（不限），两者
都不再因为"handle 太多"而拒绝或 abort 一个本来正确的 kernel。

`distance = 0`（缺省）表示自动：没有 store 的循环取 `depth - 1`（load 提前量最大），
从轮转 tile 存回全局内存的循环把 buffer 抬到 3 槽并取 `distance = 1`，让 store 也有
一个迭代的重叠窗口（见设计文档 5.2）。显式给值时要求 `1 ≤ distance ≤ depth - 1`，
否则 pass 直接报错，不静默 clamp。

---

## 4. C++：类型与 op verifier（R1–R4, R8–R14）

```cpp
// lib/Dialect/Pipeline/IR/PipelineDialect.cpp

// R4
LogicalResult MBufType::verify(function_ref<InFlightDiagnostic()> emitError,
                               Type memref, unsigned depth) {
  if (!isa<MemRefType>(memref))
    return emitError() << "expected a memref type for the slot element";
  if (depth < 2)
    return emitError() << "depth must be at least 2, got " << depth;
  return success();
}

static unsigned depthOf(Type t) { return cast<MBufType>(t).getDepth(); }

// 把 index 分解成 (base, const)。base 必须是单位步长 scf.for / pumem.for 的 IV、
// 或 pipeline.software_pipeline 的 %t 块参数；纯常量时 base 为空。pumem.for 也要认：fence 会
// 活过 scf-to-pumem，那时循环已经换成 pumem.for；puarith 也要认：fence 还会活过
// arith-to-puarith，那时常量与 addi 已经被克隆成 puarith 形式。
static FailureOr<int64_t> constantTileOffset(Value value) {
  if (auto c = value.getDefiningOp<arith::ConstantIndexOp>()) return c.value();
  auto c = value.getDefiningOp<puarith::ConstantOp>();
  if (!c) return failure();
  auto attr = dyn_cast<IntegerAttr>(c.getValueAttr());
  if (!attr || !isa<IndexType>(c.getType())) return failure();
  return attr.getInt();
}

FailureOr<TileIndex> mlir::pipeline::decomposeTileIndex(Value index) {
  // 展开后的 prologue 是直线代码，它的 %t 是字面常量而不是块参数。
  if (auto c = constantTileOffset(index); succeeded(c)) return TileIndex{Value(), *c};

  Operation *add = index.getDefiningOp();
  if (add && isa<arith::AddIOp, puarith::AddIOp>(add)) {
    for (Value operand : {add->getOperand(0), add->getOperand(1)}) {
      auto offset = constantTileOffset(operand);
      if (failed(offset)) continue;
      Value other = operand == add->getOperand(0) ? add->getOperand(1) : add->getOperand(0);
      auto inner = decomposeTileIndex(other);
      if (failed(inner)) return failure();
      return TileIndex{inner->base, inner->offset + *offset};
    }
    return failure();
  }

  auto arg = dyn_cast<BlockArgument>(index);
  if (!arg) return failure();
  Operation *parent = arg.getOwner()->getParentOp();

  if (auto forOp = dyn_cast<scf::ForOp>(parent))
    if (arg == forOp.getInductionVar() && isUnitStep(forOp.getStep()))
      return TileIndex{index, 0};

  if (auto forOp = dyn_cast<pumem::ForOp>(parent))
    if (arg == forOp.getInductionVar() && isUnitStep(forOp.getStep()))
      return TileIndex{index, 0};

  if (auto pipe = dyn_cast<SoftwarePipelineOp>(parent))
    if (arg.getArgNumber() == 0)   // %t
      return TileIndex{index, 0};

  return failure();
}

// 槽身份要穿过 view：transfer / 计算 op 通常拿到的是 slot 的 memref.subview。
SlotOp mlir::pipeline::slotOf(Value value) {
  while (value) {
    if (auto slot = value.getDefiningOp<SlotOp>()) return slot;
    auto view = value.getDefiningOp<ViewLikeOpInterface>();
    if (!view) return nullptr;
    value = view.getViewSource();
  }
  return nullptr;
}

// R3
LogicalResult SlotOp::verify() {
  auto mbuf = cast<MBufType>(getMbuf().getType());
  if (getResult().getType() != mbuf.getMemref())
    return emitOpError("result type must match the mbuf slot type");
  if (failed(decomposeTileIndex(getIndex())))
    return emitOpError("index must be a constant, a unit-step scf.for or pumem.for "
                       "induction variable, a pipeline.software_pipeline %t argument, or one of "
                       "those plus a constant");
  return success();
}

// R1 + R2
LogicalResult TransferOp::verify() {
  if (!slotOf(getSrc()) && !slotOf(getDst()))
    return emitOpError("at least one of src and dst must belong to a pipeline.slot");

  auto srcTy = cast<MemRefType>(getSrc().getType());
  auto dstTy = cast<MemRefType>(getDst().getType());
  if (srcTy.getMemorySpace() == dstTy.getMemorySpace())
    return emitOpError("src and dst must live in different memory spaces");
  return success();
}

// R3
LogicalResult WaitOp::verify() {
  if (failed(decomposeTileIndex(getIndex())))
    return emitOpError("index must be a constant, a unit-step scf.for or pumem.for "
                       "induction variable, a pipeline.software_pipeline %t argument, or one of "
                       "those plus a constant");
  return success();
}
```

`SoftwarePipelineOp::verify()` 实现 R8–R14。其中 R10–R12 需要确认槽 index **恰好是
`%t`**（常量偏移必须为 0）：

```cpp
// R8–R14
LogicalResult SoftwarePipelineOp::verify() {
  // 嵌套的 pipeline 自带 buffers 与 %t，下面每条规则遇到它就停。
  auto nested = [&](Operation *op) {
    for (Operation *p = op->getParentOp(); p && p != getOperation();
         p = p->getParentOp())
      if (isa<SoftwarePipelineOp>(p)) return true;
    return false;
  };

  for (Region *r : {&getFetch(), &getConsume()}) {
    if (!r->hasOneBlock())
      return emitOpError("fetch/consume must each have exactly one block");
    Block &b = r->front();
    if (b.getNumArguments() < 2 || !b.getArgument(0).getType().isIndex() ||
        !b.getArgument(1).getType().isIndex())
      return emitOpError("fetch/consume must start with (%t: index, %iv: index)");
  }

  Value fetchT = getFetch().front().getArgument(0);
  Value consumeT = getConsume().front().getArgument(0);

  // R9
  for (Region *r : {&getFetch(), &getConsume()})
    if (r->walk([&](Operation *op) {
          if (nested(op)) return WalkResult::advance();
          return isa<WaitOp, WaitAllOp>(op) ? WalkResult::interrupt()
                                            : WalkResult::advance();
        }).wasInterrupted())
      return emitOpError("regions must not contain pipeline.wait / pipeline.wait_all; "
                         "the schedule belongs to the op");

  // R10 / R12：fetch 的 dst、consume 的 store src 必须是 slot B[%t]
  for (Operation &op : getFetch().front()) {
    auto t = dyn_cast<TransferOp>(&op);
    if (!t || nested(t.getOperation())) continue;
    auto slot = slotOf(t.getDst());
    if (!slot || slot.getIndex() != fetchT)
      return t.emitOpError("fetch transfer must write slot B[%t] exactly");
  }

  // R11：consume 内所有 slot 都是 B[%t]
  for (Operation &op : getConsume().front())
    if (auto s = dyn_cast<SlotOp>(&op))
      if (!nested(s.getOperation()) && s.getIndex() != consumeT)
        return s.emitOpError("consume slot must be B[%t] exactly");

  // R13：buffers 覆盖所有用到的 mbuf，且深度一致
  DenseSet<Type> declared;
  for (Value b : getBuffers()) declared.insert(b.getType());
  unsigned depth = depthOf(getBuffers().front().getType());
  for (Value b : getBuffers())
    if (depthOf(b.getType()) != depth)
      return emitOpError("all buffers must have the same depth");

  WalkResult wr = getOperation()->walk([&](SlotOp s) -> WalkResult {
    if (nested(s.getOperation())) return WalkResult::advance();
    if (!declared.contains(s.getMbuf().getType()))
      return WalkResult::interrupt();
    return WalkResult::advance();
  });
  if (wr.wasInterrupted())
    return emitOpError("pipeline.slot references a buffer not listed in `buffers`");

  // R14：fetch 早一轮跑，看不到 consume 携带的状态
  DenseSet<Value> carried;
  for (BlockArgument a : getConsumeBlock()->getArguments().drop_front(2))
    carried.insert(a);
  if (!carried.empty()) {
    WalkResult uses = getFetch().walk([&](Operation *op) {
      if (nested(op)) return WalkResult::advance();
      for (Value operand : op->getOperands())
        if (carried.contains(operand)) return WalkResult::interrupt();
      return WalkResult::advance();
    });
    if (uses.wasInterrupted())
      return emitOpError("fetch must not use the state that consume carries");
  }

  return success();
}
```

`nested` 不能写成 `WalkResult::skip()`：默认 walk 是后序，post-order 下跳不过
整棵子树。

---

## 5. C++：跨 op verifier（R5–R7）

`lib/Transform/Pipeline/VerifyFences.cpp`。标记 pass 落地时 R5/R6 的判定从"看 op 种类"
改成"看 (op, operand) 是读还是写"——否则 `linalg.fill` 覆盖槽、`memref.load` 读
subview 这两类真实形状都判不出来。

```cpp
enum class Access { None, Read, Write, ReadWrite };

// operandIndex 指向的 memref operand 是否读/写槽。view op 与 terminator 两者都不是。
Access classifyAccess(Operation *op, unsigned operandIndex) {
  if (op->hasTrait<OpTrait::IsTerminator>()) return Access::None;
  if (isa<ViewLikeOpInterface>(op)) return Access::None;
  if (isa<TransferOp, SlotTransferOp, memref::CopyOp>(op))
    return operandIndex == 0 ? Access::Read : Access::Write;
  if (isa<linalg::FillOp>(op)) return Access::Write;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
    return operandIndex < linalgOp.getNumDpsInputs() ? Access::Read : Access::ReadWrite;
  return Access::Read;
}

struct SlotAccess {
  Operation *op;
  SlotOp slot;
  bool reads;
  bool writes;
  // transfer 可能仍在飞行中，只有它的写会和后面的 op 竞争。
  bool async;
};
```

槽身份：按 (mbuf, index mod depth) 归一化。`%t` 与 `%t + depth` 是同一个槽。

```cpp
struct SlotKey {
  Type mbuf;
  int64_t slot;
  bool operator==(const SlotKey &o) const { return mbuf == o.mbuf && slot == o.slot; }
};
struct SlotKeyHash {
  size_t operator()(const SlotKey &k) const {
    return llvm::hash_combine(k.mbuf, k.slot);
  }
};

static SlotKey keyOf(Value mbuf, Value index) {
  auto [base, c] = *decomposeTileIndex(index);
  unsigned depth = depthOf(mbuf.getType());
  int64_t slot = ((c % depth) + depth) % depth;
  return SlotKey{mbuf.getType(), slot};
}
```

`verifyFences` 收集所有 `slotOf(operand)` 命中的访问，然后：

```cpp
// R5：读槽必须被同槽 wait 支配
for (SlotAccess &access : accesses)
  if (access.reads && !fenced(access.slot, access.op))
    return access.op->emitError("slot read is not dominated by a pipeline.wait on the same slot");

// R6：写槽必须被同槽 wait 支配（上一轮同槽的 store）
//     inFlight = 同 buffer 同槽的 async 写，且不能证明在 victim 之前完成，
//     也没有一个栅栏把 other 与 victim 隔开
for (SlotAccess &victim : accesses) {
  if (!victim.writes) continue;
  bool inFlight = llvm::any_of(accesses, [&](SlotAccess &other) {
    if (!other.async || !other.writes) return false;
    if (other.slot.getMbuf() != victim.slot.getMbuf()) return false;
    if (!sameSlot(other.slot, victim.slot)) return false;
    if (definitelyBefore(victim.op, other.op)) return false;
    return !llvm::any_of(fences, [&](const Fence &fence) {
      return fencesSlot(fence, victim.slot.getMbuf(), victim.slot.getIndex()) &&
             drainedBetween(fence.op, other.op, victim.op);
    });
  });
  if (inFlight && !fenced(victim.slot, victim.op))
    return victim.op->emitError("slot overwritten before a pipeline.wait on the same slot");
}

// R7：每个 transfer 之后必须有一个不深于它的 wait_all
for (SlotAccess &access : accesses)
  if (access.async && !llvm::any_of(fences, [&](const Fence &fence) {
        return !fence.index && fence.mbuf == access.slot.getMbuf() &&
               drainsAfter(fence.op, access.op);
      }))
    return access.op->emitError("transfer is never drained: no pipeline.wait_all on the "
                                "buffer after it");
```

两个循环嵌套相关的辅助判定：

```cpp
// fence 把 access drain 掉：fence 在循环嵌套里不比 access 深（所以 access 所在的
// 每一层循环的每一轮里它都至少跑一次），且在两者最内层的公共 block 里位于 access 之后。
bool drainsAfter(Operation *fence, Operation *access);

// fence 让 other 对 victim 无害：它 drain 掉 other、在 victim 所在的每一层循环的
// 每一轮里都跑在 victim 之后，且同一轮里 other 不会先于 victim。于是唯一可能相遇的
// 是第 i 轮的 other 与第 i+1 轮的 victim，中间隔着第 i 轮的 fence —— 嵌套 pipeline
// 的形状：prologue 在外层 body 顶部填槽，epilogue 在底部 drain。
bool drainedBetween(Operation *fence, Operation *other, Operation *victim);
```

> **实现注意**：`keyOf` 的槽归一化只在两个 index 的 **base 相同**时才有意义。
> 若两个 index 来自不同的 base（例如一个是 `%t`，另一个是某个 `scf.for` 的 IV），
> 它们不能被当作同一个槽 —— 此时应视为"无法证明同槽"，按未加栅栏处理。
> `decomposeTileIndex` 的结果里带着 base 的身份，`sameSlot` 会一起比较。

---

## 6. C++：展开 pass

```cpp
// lib/Transform/Pipeline/ExpandPipeline.cpp

static void cloneRegionInto(Region &src, OpBuilder &b, ValueRange args) {
  IRMapping map;
  Block &srcBlock = src.front();
  for (auto [from, to] : llvm::zip(srcBlock.getArguments(), args))
    map.map(from, to);
  for (Operation &op : srcBlock.without_terminator())
    b.clone(op, map);
}

static LogicalResult expandPipeline(SoftwarePipelineOp op) {
  OpBuilder b(op);
  Location loc = op.getLoc();
  unsigned depth = depthOf(op.getBuffers().front().getType());
  // 预取距离：load 比它的消费者提前多少个迭代发出
  unsigned distance = op.getDistanceAttr() ? op.getDistanceAttr().getInt()
                                           : depth - 1;
  Value lb = op.getLowerBound(), ub = op.getUpperBound(), step = op.getStep();

  Value span = b.create<arith::SubIOp>(loc, ub, lb);
  Value trip = b.create<arith::CeilDivSIOp>(loc, span, step);
  Value c0 = b.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = b.create<arith::ConstantIndexOp>(loc, 1);

  auto ivAt = [&](OpBuilder &nb, Value t) {
    return nb.create<arith::AddIOp>(loc, lb,
               nb.create<arith::MulIOp>(loc, t, step));
  };

  // ---- prologue：填 tile 0 .. distance-1 ----
  for (unsigned t = 0; t < distance; ++t) {
    Value tVal = b.create<arith::ConstantIndexOp>(loc, t);
    Value cond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, tVal, trip);
    auto ifOp = b.create<scf::IfOp>(loc, cond, /*withElseRegion=*/false);
    OpBuilder pb(ifOp.getThenBodyBuilder(), ifOp.getThenBody()->begin());
    cloneRegionInto(op.getFetch(), pb, {tVal, ivAt(pb, tVal)});
  }

  // ---- body：归一化成单位步长循环 ----
  auto forOp = b.create<scf::ForOp>(loc, c0, trip, c1, op.getInitArgs());
  OpBuilder fb(forOp.getBody(), forOp.getBody()->begin());
  Value t = forOp.getInductionVar();
  Value iv = ivAt(fb, t);
  Value tNext = fb.create<arith::AddIOp>(loc, t,
                    fb.create<arith::ConstantIndexOp>(loc, distance));

  // 复用栅栏：tNext 槽上一轮存的是 tile tNext - depth，它的 store 还在 ST 通道里，
  // 必须在覆盖写之前排空（LD/ST 是两个独立 worker，运行时不保证跨通道顺序）
  for (Value buf : op.getBuffers())
    fb.create<WaitOp>(loc, buf, tNext);

  // 预取 tile t + distance，guard 由 op 注入
  Value hasNext = fb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, tNext, trip);
  auto prefetch = fb.create<scf::IfOp>(loc, hasNext, /*withElseRegion=*/false);
  {
    OpBuilder nb(prefetch.getThenBodyBuilder(), prefetch.getThenBody()->begin());
    cloneRegionInto(op.getFetch(), nb, {tNext, ivAt(nb, tNext)});
  }

  // 等 tile t 的 load：放在预取发出之后，下一块已经在 LD 队列里排队，
  // 主线程阻塞时通道不会空转
  for (Value buf : op.getBuffers())
    fb.create<WaitOp>(loc, buf, t);

  // 消费 tile t
  {
    OpBuilder cb(fb);
    IRMapping map;
    Block &src = op.getConsume().front();
    map.map(src.getArgument(0), t);
    map.map(src.getArgument(1), iv);
    for (auto [from, to] : llvm::zip(src.getArguments().drop_front(2),
                                     forOp.getRegionIterArgs()))
      map.map(from, to);
    for (Operation &o : src.without_terminator()) cb.clone(o, map);
    auto yield = cast<YieldOp>(src.getTerminator());
    cb.create<scf::YieldOp>(loc, yield.getOperands());
  }

  // ---- epilogue ----
  for (Value buf : op.getBuffers())
    b.create<WaitAllOp>(loc, buf);

  op.replaceAllUsesWith(forOp.getResults());
  op.erase();
  return success();
}

void ExpandPipelinePass::runOnOperation() {
  SmallVector<SoftwarePipelineOp> pipelines;
  getOperation().walk([&](SoftwarePipelineOp p) { pipelines.push_back(p); });
  for (SoftwarePipelineOp p : pipelines)
    if (failed(expandPipeline(p))) return signalPassFailure();

  // 展开后立刻用叶子 verifier 把关
  if (failed(verifyFences(getOperation()))) return signalPassFailure();
}
```

> **epilogue 位置**：上面的 `b.create<WaitAllOp>` 必须在 `scf.for` 之后、
> `op.erase()` 之前，且 `b` 的插入点要移到 `forOp` 之后。骨架里省略了
> `b.setInsertionPointAfter(forOp)`。

---

## 6.5 C++：标记 pass（阶段 3，`make_bufferize` 内）

`lib/Transform/Pipeline/MarkPipeline.cpp`。这是唯一"猜"用户意图的一步，所以判定
条件全部是**保守可证**的：任何一条说不清就整个循环不动，IR 与原实现逐字一致。

### 6.5.1 合法性判定

对每个 `scf.for`（`iter_args` 与嵌套循环都允许，外层先改写）：

1. 循环体内没有已存在的 pipeline op；循环本身不在某个 pipeline 的 `fetch` region 里
   （fetch 会被克隆进每个 prologue 槽，嵌在里面的 pipeline 会连 buffer 一起复制）。
2. body 顶层、形状静态、非全局 space 的 `memref.alloc` 视为候选 tile。
3. 轮转的 tile 不得逃逸：任何 `memref.dealloc` 只要有一个 operand 能追到轮转 tile
   就放弃 —— 它的 buffer 在 pipeline 之前就分配好了。内层循环对 tile 做的事都留在
   同一轮内，所以它仍然看到同一个槽，不构成逃逸。
4. load = 顶层 `memref.copy`，src 全局、dst 追到候选 tile；至少要有一个 load。
5. 某个 tile 的最后一次 load 之前，除了 view 与 `linalg.fill` 之外不许碰它
   （`scf.if` 里的 fill 算 fill）。
6. fetch 闭包：roots = tile + load + 覆盖 tile 的 fill，反向切片到 body 顶层；
   非 root 必须 `isMemoryEffectFree`，否则放弃。
7. fetch 闭包不得引用循环携带的状态（`iter_args`）—— 它早一轮跑，看不到这些值。

load 与 store 的 `memref.copy` 进 `pipeline.transfer`；**tile → tile 的本地拷贝保持
`memref.copy`**（它不是 DMA，交给调度器只会多一个它排不了序的传输）。

### 6.5.2 改写

```
pipeline.alloc 每个 tile（alignment 沿用 memref.alloc 的属性，缺省 64）
pipeline.software_pipeline buffers(%mbuf...) init_args(...) -> (...) {
  fetch(%t, %iv)   { 克隆 fetch 闭包；tile alloc → pipeline.slot %m[%t]；copy → pipeline.transfer }
  consume(%t, %iv, %acc...) { 克隆其余 op；tile alloc → pipeline.slot %m[%t]；copy → pipeline.transfer；
                              末尾 pipeline.yield 携带 loop-carried 值 }
}
```

tile → `pipeline.slot` 的替换在**两个 region 都要做**，且要先于 drop 过滤：consume 里
即使不再分配也要有槽可读。改写完成后对整棵子树调 `mlir::verify` —— **不是**
`pipeline.verify()`：带自定义 verifier 的 op 上 `verify()` 只跑自定义那几条，
看不到 ODS 的 operand 类型约束，不合法的 pipeline 会漏到 pass 外面把编译搞挂。
校验失败就回滚（删掉 pipeline、`pipeline.alloc` 与插入的 cast），保证失败时不留
半成品 IR。

**深度与距离的自动取值**：`Plan` 记一个 `storesTile`（是否存在 tile → 全局的 store
transfer）。`distance` option 为 0 时，有 store 的循环把 buffer 抬到
`max(depth, 3)` 并取 `distance = slots - 2`，让 store 有 `slots - distance - 1` 个
迭代的重叠窗口；其余循环保持 `depth` 并取 `distance = depth - 1`。距离等于缺省值
时不写进 op 的属性，IR 保持最简。显式给 `distance` 时不抬深度，直接照用。

循环用非 index 整数计数时（`for k in range(0, K, BLOCK_K)` 降下来就是 i32 边界的
`scf.for`，mm / attention 的内层 K 循环都是），`pipeline.software_pipeline` 的三个边界先
`arith.index_cast` 成 index，region 内部再把 `%iv` cast 回原类型 —— body 的地址
运算仍然跑在原来的 i32 上。

`runOnOperation` 每成功改写一个循环就重新收集候选（改写会擦掉 `scf.for`，事先
收集的句柄会悬空），按前序遍历从外层往里改；循环数严格递减，所以必然终止。嵌套
的 pipeline 由 `ExpandPipeline` 按后序（MLIR 默认 walk 顺序）先内后外展开。

---

## 7. C++：降级

### 7.1 `pipeline.alloc` / `pipeline.slot` → memref（第 2 阶段，`make_bufferize` 内）

```cpp
// alloc：N 个 memref.alloc，提升到 kernel 入口
// slot：N 路 select on (index mod depth)
```

`pipeline.slot` 的降级形态：

```mlir
// %t 归一化后
%slot = arith.remui %t, %c_depth : index
%is1  = arith.cmpi eq, %slot, %c1 : index
%buf  = arith.select %is1, %alloc1, %alloc0 : memref<256xf32, 128>
```

深度 > 2 时展开成 N 路 `cmpi`/`select` 链（AscendNPU `createNestedIndexModular`
风格），或者用 `scf.index_switch`。

**slot 降级会切断 transfer 的槽链接**，这一条设计文档没写，落地时补上：

- `pipeline.transfer` 今天是靠 operand 的 defining op（`pipeline.slot`）才知道自己写的是
  哪个 buffer 的哪个槽的；`pipeline.slot` 变成 `arith.select` 之后这条链接就没了，
  而 7.2 要靠它挑 handle 与 meta。
- 同理，`pipeline.alloc` 降成 N 个 `memref.alloc` 之后 `!pipeline.mbuf` 值消失，
  `pipeline.wait` / `pipeline.wait_all` 需要一个新的载体才能继续引用这个 buffer。

所以本阶段新增两个 op，并且只降"槽寻址"这一半：

| 阶段 0 叶子形态 | 7.1 之后 | 7.2 再降成 |
| --- | --- | --- |
| `pipeline.alloc {alignment}` | N × `memref.alloc {alignment}` + `pipeline.slots %s0..%sN-1` | handle 数组 |
| `pipeline.slot %m[%t]` | `arith.remui` + N 路 `cmpi`/`select` | ——（已无 op） |
| `pipeline.transfer %a, %slot` | `pipeline.slot_transfer %a, %buf on %m[%t]` | `pumem.copy_async` |
| `pipeline.wait %m[%t]` / `pipeline.wait_all %m` | 不变（`%m` 由 `pipeline.slots` 提供） | `pumem.wait` |

```mlir
// 7.1 之后的形态
%s0 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
%s1 = memref.alloc() {alignment = 64 : i64} : memref<256xf32, 128>
%m  = pipeline.slots %s0, %s1
       : (memref<256xf32, 128>, memref<256xf32, 128>) -> !pipeline.mbuf<memref<256xf32, 128>, 2>
%i  = arith.remui %t, %c2 : index
%b  = arith.select %is1, %s1, %s0 : memref<256xf32, 128>
pipeline.slot_transfer %src, %b on %m[%t]
  : memref<...> to memref<256xf32, 128> in !pipeline.mbuf<memref<256xf32, 128>, 2>
```

7.1 的 pass 是 `--privateuse-lower-slot-addressing`
（`lib/Conversion/SlotAddressing/`），两条硬性诊断：

- 两侧都是 `pipeline.slot` 的 transfer 直接报错 —— 一个 handle 无法同时栅住两个槽，
  与其悄悄挑一边不如在降级期失败；
- 槽类型含动态维度时报错 —— `pipeline.alloc` 没有 operand 可绑定。

### 7.2 `pipeline.slot_transfer` / `pipeline.wait` → `pumem`（`make_pumem`）

7.1 之后这条链上的 op 是 `pipeline.slot_transfer` / `pipeline.wait` / `pipeline.wait_all` /
`pipeline.slots`，`(mbuf, index)` 已经写在 `slot_transfer` 上，handle 与 meta 直接从
这两个 operand 推。

实现是独立 pass `--privateuse-lower-pipeline-to-pumem`
（`lib/Transform/Pipeline/LowerPipelineToPumem.cpp`），排在 `memref_to_pumem` 之前。它
**不是** conversion pattern，而是一段普通 walk（`lowerPipelineOps`）。原因：conversion
driver 按 block 内前序收集并擦除 op，`pipeline.slots` 一旦被 pattern 擦掉，还在引用它的
fence 与 transfer 就取不到值了。

PUMem 侧新增（`PUMemDialect.td`）：

| op / 类型 | 作用 |
| --- | --- |
| `!pumem.pipe_handle` / `!pumem.pipe_meta` | 专用类型，不复用 `!pumem.ptr`（否则 7.3 的类型转换会生成 `DRAM void*` 而不是 `!puc.opaque<...>`） |
| `pumem.pipe_handle` / `pumem.pipe_meta` | 在 buffer 声明处物化 handle / meta |
| `pumem.wait` | 对应 `pipe_wait(handle)` |
| `pumem.tile_copy_async` | 仍吃 memref 的桥接 op，交给 memref 转换展开 |
| `pumem.copy_async` | 已展开成 ptr/strides 的最终形态，带 `dir` 属性 |

降级规则：

- `pipeline.slots` → `depth` 个 `pumem.pipe_handle`（构造即 acquire），buffer op 本身删除；
- `pipeline.wait %m[%t]` → `selectBySlot(%t, handles)` + `pumem.wait`；
- `pipeline.wait_all %m` → `depth` 个 `pumem.wait`；
- `pipeline.slot_transfer %src, %dst on %m[%t]` → 每个 (transfer site, slot) 一个
  `pumem.pipe_meta`（工作线程会写 `meta->done`，两个在飞的拷贝不能共用一个），再生成
  `pumem.tile_copy_async`，由 `TileCopyAsyncOpLowering` 展开成 `pumem.copy_async`
  （`dir` 由 src/dst 的 space 推出，`CopyAsyncOp::verify` 复核）。
  例外：index 是常量的点（展开后的 prologue fetch）只会碰到一个槽，只分配一个 meta。

`selectBySlot` 生成 N 路 select 链、槽 0 作默认臂，所以 depth = 2 只产生一个
`arith.select`。handle 与 meta 的物化都插在 `pipeline.slots` 之前，生命周期覆盖整个
kernel。

两条硬性诊断：

- buffer 不是 `pipeline.slots` 定义的（7.1 没跑）→ `rotating buffer is not defined by
  pipeline.slots, run -privateuse-lower-slot-addressing first`；
- buffer 还有 `pipeline.wait` / `pipeline.wait_all` / `pipeline.slot_transfer` 之外的 user →
  `unexpected user of a rotating buffer after the pipeline lowering`。

顺带补了 `SelectOpLowering`：7.1 的槽寻址留下的 `arith.select` 吃 memref，
`MemrefToPumemPass` 视其为 illegal 且原先没有 pattern，现在按 tuple 分量逐个 select。

**handle 上限不在 lowering 期检查**：`pipe_max_handles()` 由环境变量
`PIPE_MAX_HANDLES` 决定，编译期拿不到；默认返回 0（不限），显式设了上限时运行时
`pipe_handle_acquire()` 超限会 abort 并打印
`[pipe] too many live handles: N, configured PIPE_MAX_HANDLES=M`。

### 7.3 `pumem.copy_async` / `pumem.wait` → runtime call（`make_puc`）

在 `PumemToPuc.cpp` 现有 `CopyOpConversion` 旁边加两个 pattern，operand 拼装沿用
同一套"dst, src, 三个 index 组"的扁平顺序：

```cpp
// copy_async → copy_<dir>_async<Rank>(dst, src, handle, meta, elem_size,
//                                    sizes…, dst_strides…, src_strides…)
// wait       → pipe_wait(handle)
```

callee 是 `copy_<dir>_async` 而不是 `pipe_copy_enqueue` 本身：后者收的是一块扁平
`const int64_t* indices`，C++ 侧没法从 SSA 标量直接拼出来，runtime 里那层
`copy_<dir>_async<Rank>` 模板正是干这个的（把 3×Rank 个标量打进 `values[]` 再交给
`pipe_copy_enqueue`）。`Rank` 作为 template arg 挂在 `puc.call` 上，与同步的
`copy_<dir>` 完全同构。

handle / meta 在 7.2 已经是 IR 层的 `pumem.pipe_handle` / `pumem.pipe_meta`，本阶段
把它们彻底关在 puc 之外：

- `ToPucPass` 的 `TypeConverter` 把 `!pumem.pipe_handle` / `!pumem.pipe_meta` 换成
  `!puc.opaque<"pipe_handle_t*">` / `!puc.opaque<"pipe_meta_t*">`（conversion 按添加
  顺序的逆序尝试，所以要加在 identity conversion 之后），两个 op 不再标 legal，由
  `PipeHandleOpConversion` / `PipeMetaOpConversion` 各自换成**两个 op**：
  `puc.local : !puc.opaque<"pipe_handle_t">` 声明对象，再
  `puc.addressof` 取地址并产出指针类型。puc 层因此只认"一个 C 类型的拼写"，
  emitter 打印成 `pipe_handle_t v0; pipe_handle_t* v1 = &v0;`。
- `typeString` 只多一个 `puc::OpaqueType` case，把参数原样打印。**是指针不是对象
  本身**：`pipe_handle_t` 不可拷贝，而 handle / meta 的 SSA 值要过 `scalar_select`
  （7.2 的槽选择），按值传递直接编译不过；指针还能顺带让 `puc.for` / `puc.if` 的
  loop-carried 赋值继续成立。
- emitter 不再决定 include：`cpu_backend_runtime.h` 自己 `#include
  "cpu_backend_runtime_async.h"`，生成代码里只有主头文件那一行。

生命周期：声明在 kernel 入口（7.2 把它们插在 `pipeline.slots` 处），在飞的拷贝由
`pipe_wait` 栅住之后才随 kernel 返回析构。

---

## 8. 注册与绑定

### 8.1 dialect 注册（`privateuse.cc`）

```cpp
#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

m.def("load_dialects", [](mlir::MLIRContext& context) {
  mlir::DialectRegistry registry;
  registry.insert<
      mlir::pipeline::PipelineDialect,      // 新增
      mlir::pumem::PUMemDialect,
      ...
```

### 8.2 pass 绑定（`privateuse.cc`）

已落地：

```cpp
m.def("add_mark_pipeline",
      [](PassManager& pm, int64_t depth, int64_t distance) {
        pm.addPass(triton::createMarkPipelinePass(depth, distance));
      },
      py::arg("pm"), py::arg("depth") = 2, py::arg("distance") = 0);

m.def("add_expand_pipeline", [](PassManager& pm) {
  pm.addPass(triton::createExpandPipelinePass());
}, py::arg("pm"));

m.def("add_verify_fences", [](PassManager& pm) {
  pm.addPass(triton::createVerifyFencesPass());
}, py::arg("pm"));

m.def("add_lower_slot_addressing", [](PassManager& pm) {
  pm.addPass(triton::createLowerSlotAddressingPass());
}, py::arg("pm"));

m.def("add_lower_pipeline_to_pumem", [](PassManager& pm) {
  pm.addPass(triton::createLowerPipelineToPumemPass());
}, py::arg("pm"));
```

### 8.3 `compiler.py`

双缓冲是一个**独立阶段** `make_software_pipeline`，排在 `bufferize` 之后、
`transform` 之前，**无条件执行**（没有开关，也没有环境变量旁路）：

```python
@staticmethod
def make_bufferize(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    privateuse.add_collapse_shape(pm)
    privateuse.add_empty_tensor_to_alloc_tensor(pm)
    privateuse.add_bufferize(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, 'make_bufferize')
    return mod

@staticmethod
def make_software_pipeline(mod, metadata, options):
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    privateuse.add_mark_pipeline(pm, options.num_stages)
    privateuse.add_expand_pipeline(pm)
    privateuse.add_verify_fences(pm)      # 展开后立刻按 R5-R7 复查
    privateuse.add_lower_slot_addressing(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, 'make_software_pipeline')
    return mod
```

```python
stages["bufferize"] = ...
stages["software_pipeline"] = ...
stages["transform"] = ...
```

`make_pumem` 在 `memref_to_pumem` 之前插一次 7.2 的 pass：

```python
privateuse.add_lower_affine(pm)
privateuse.add_lower_pipeline_to_pumem(pm)
privateuse.add_memref_to_pumem(pm)
```

`num_stages`（`compiler.py:26`）复用为深度来源；handle 数量不暴露给 Python，也没有上限。
`enable_double_buffering` 选项与 `PRIVATEUSE_DOUBLE_BUFFERING` 环境变量都已删除：
标记 pass 只改写它能证明安全的循环，其余循环原样通过，所以不需要总开关。

### 8.4 CMake

新增的库依赖都挂在各自的 `add_triton_library` 上，`add_triton_plugin` 的
`LINK_LIBS` 不需要改：

- `PipelineIR`：`MLIRViewLikeInterface`（`slotOf`）、`PuArithIR`（puarith 形式的 index）
- `PipelineTransform`：`MLIRLinalgDialect`、`MLIRMemRefDialect`、`MLIRViewLikeInterface`、`PUMemIR`（7.2 的 handle/meta）
- `PrivateUseMemrefToPumem`：`PuArithIR`（`puarith.select`）

---

## 9. 测试计划

### 9.1 verifier 负例测试（阶段 0，最重要）

每条规则一个 lit 测试，写一段**故意错误**的 IR，确认报错信息正确。这一步验证
的是 verifier 本身有效 —— 比直接写 pass 更值得先做。

```mlir
// RUN: privateuse-opt %s -verify-diagnostics

// R1：transfer 两侧都不是 slot
func.func @bad_no_slot(%g: memref<?xf32>, %l: memref<256xf32, 128>) {
  // expected-error @+1 {{at least one of src/dst must be a pipeline.slot result}}
  pipeline.transfer %g, %l : memref<?xf32> to memref<256xf32, 128>
  return
}

// R6：写槽前无同槽 wait
...
```

14 条规则各一个，外加 R10/R11/R12 的"恰好 `%t`"变体（`%t + 1` 应该报错），
以及 `distance` 越界（`distance ≥ depth` 会让预取写进当前迭代要消费的槽）。

已落地：`test/Dialect/Pipeline/verifiers.mlir`、`test/Dialect/Pipeline/ops.mlir`。

### 9.2 展开测试（阶段 1）

pipeline 形式 → 叶子形式，用 FileCheck 断言：
- prologue 的 `scf.if` 数量 = distance
- body 内每个 buffer 两个 `pipeline.wait`，顺序为「复用栅栏 `%t+distance` → 预取 →
  当前 tile 的 `%t`」
- 预取 guard 的存在
- epilogue 的 `wait_all` 数量
- 展开后 `verifyFences` 不报错

已落地：`test/Transform/Pipeline/expand_pipeline.mlir`、
`test/Transform/Pipeline/verify_fences.mlir`（含 `linalg.fill` 覆盖飞行中的槽、
经 subview 读槽、drain 在同一层循环内、drain 比 transfer 深四个新增用例）。
`@distance1` 覆盖显式 `distance` 属性：depth 3 + distance 1 时 prologue 只有一次
fetch，复用栅栏落在两个迭代之前发出的 store 上。

`%t` ↔ `%iv` 映射单独覆盖（`@index_mapping` / `@index_mapping_depth3`）：
`lb=4, step=3` 与 `lb=1, step=2` 两种非平凡下界/步长，断言 prologue 与 body 里
都是 `arith.muli` + `arith.addi` 重建 `%iv`，且 prologue 填的是 tile 号（常量
`0`/`1`）而不是原始 IV。嵌套流水由 `@nested` 覆盖：外层 pipeline 的 `consume`
里放一个内层 pipeline，展开后先内后外，产物里不残留 `pipeline.software_pipeline`。

### 9.3 降级测试（阶段 2）

- `pipeline.alloc` → N 个 `memref.alloc` + `pipeline.slots`（7.1）
- `pipeline.slot` → select 链，depth = 2 / 3 / 4（7.1）
- `pipeline.slot_transfer` → `pumem.copy_async`（7.2）→ `pipe_copy_enqueue` 调用（7.3）
- handle 数量 = depth；meta 数量 = 常量 index 的 site 各 1 个 + 其余 site × depth
- `dir` 与 src/dst 的 space 一致
- 负例：buffer 不是 `pipeline.slots` 定义的；buffer 上还有 `pipeline.slot`

已落地：`test/Conversion/SlotAddressing/lower_slot_addressing.mlir`（7.1）、
`test/Transform/Pipeline/lower_pipeline_to_pumem.mlir`（7.2，RUN 行把新 pass 与
`--privateuse-memref-to-pumem` 串起来，因为断言的是展开后的 `pumem.copy_async`）、
`test/Conversion/ToPuc/lower_pumem_async_to_puc.mlir`（7.3：handle / meta 断言成
`puc.local` + `puc.addressof` 与 `!puc.opaque<...>`，并用 `CHECK-NOT` 确认
`pumem.pipe_handle` / `pumem.pipe_meta` 不再出现；另有一个 `puarith.select` 选槽的
用例，断言 `puc.call @scalar_select` 的结果类型也是 opaque）。

### 9.4 标记测试（阶段 3）

`test/Transform/Pipeline/mark_pipeline.mlir`，10 个用例：

| 用例 | 断言 |
|---|---|
| `@load_compute_store` | 正例：两个 region 各自的 `pipeline.slot`、`pipeline.transfer`、无残留 `scf.for`；有 store，buffer 自动抬到 3 槽并带 `distance = 1` |
| `@loop_carried_state` | 正例：`init_args(...) -> (f32)`，`consume` 拿到 `%acc` 并 `pipeline.yield` |
| `@integer_bounds` | 正例：i32 边界的循环，边界与 `%iv` 各带一次 cast |
| `@load_in_inner_loop` | 外层不动，内层被标记 |
| `@two_levels` | 外层与内层都成为 pipeline，内层落在外层 `consume` 里 |
| `@tile_carried_by_inner_loop` | 内层循环带走的 tile 仍轮转 |
| `@tile_freed` | 负例：`memref.dealloc` |
| `@fetch_needs_carried_state` | 负例：fetch 闭包用到了 `iter_args`（R14） |
| `@many_tiles` | 5 个 tile 各自一个 buffer，没有数量上限 |
| `@local_move_stays_synchronous` | tile → tile 的本地拷贝保持 `memref.copy` |

### 9.5 端到端（阶段 4）

在现有 648 个测试上跑完整管线（`software_pipeline` 阶段无条件执行），逐位对比数值
（不是 `allclose`）。命令：

```bash
python3 -m pytest third_party/privateuse/test/cases \
                 third_party/privateuse/test/flaggems -q --tb=short
```

**648 passed**，数值与 torch 逐位一致（测试内部是 `assert_close` 精确比较，不是
`allclose` 近似）。

未被标记的 kernel 与不开双缓冲时**逐字节相同**（`ttir` → `puc` 全部阶段）。做法：
当时同一批测试文件分别以开关关闭与开启各 dump 一次（`TRITON_KERNEL_DUMP=1
TRITON_DUMP_DIR=... TRITON_ALWAYS_COMPILE=1`），按 `.ttir` 内容配对后逐文件比较。
`test_2d_load_store.py` / `test_memory_ops.py` / `flaggems/test_indexing.py`
三个文件共 33 个 kernel：**8 个未标记的逐字节一致**，其余 25 个被标记（差异从
`bufferize` 开始，一路到 `puc` 里的 `pipe_copy_enqueue` / `pipe_wait` /
`pipe_handle_acquire` / `pipe_handle_release`）。

全量 dump（373 个 kernel 的 `software_pipeline` 阶段）：**365 个被标记**，8 个整循环不动
（`fill2d_kernel` / `fill_kernel` 只存不取，`flip_kernel` 的 load 是
`pumem.tile_gather` 而不是 `memref.copy`）。该阶段里没有任何残留的
`pipeline.software_pipeline` —— 标记与展开在同一个 stage 内完成，与第 2 节关键约束 1 一致。

---

## 10. 分阶段落地与验收

| 阶段 | 内容 | 验收标准 | 状态 |
|---|---|---|---|
| **0** | td + 类型/op verifier + 跨 op verifier | 14 条规则的负例 lit 测试全部按预期报错；手写的正确 pipeline IR 全部通过 | 已落地 |
| **1** | 展开 pass | 展开后 `verifyFences` 零报错；**故意改坏展开器（去掉 reuse-slot wait）能被 R6 抓到** | 已落地 |
| **2** | 降级到 pumem / puc | lit 测试断言 handle / meta 数量；`Σ depth` 超预算时运行时 `pipe_handle_acquire()` 给出明确诊断 | 已落地 |
| **3** | 标记 pass（scf.for → pipeline.software_pipeline） | 在真实 kernel 上产出合法 pipeline IR；不满足合法性条件的循环静默跳过，IR 与原实现完全一致 | 已落地 |
| **4** | 端到端 | 648 个测试逐位一致；双缓冲阶段无条件执行 | 已落地 |

**阶段 1 的验收特别重要**：它验证的是"展开正确性可静态判定"这个设计承诺是否
真的成立。如果故意改坏的展开器没被 R6 抓到，说明 verifier 有漏洞，后续阶段
都会建立在沙上。

## 11. 风险与回滚

| 风险 | 缓解 |
|---|---|
| 通用 pass 对 `pipeline.software_pipeline` 行为未验证 | `mark` 与 `expand` 之间不插通用 pass（第 2 节） |
| 展开器的 `%t` ↔ `%iv` 映射算错（数据错但结构合法，verifier 抓不到） | `expand_pipeline.mlir` 的 `@index_mapping` / `@index_mapping_depth3` 专门断言（§9.2） |
| `Σ depth` 超过 `pipe_max_handles()` 导致 abort | 默认不限；显式设 `PIPE_MAX_HANDLES` 时由运行时 `pipe_handle_acquire()` 给出明确诊断 |
| `pipeline.slot` 槽归一化把不同 base 的 index 误判为同槽 | `keyOf` 必须比较 base 身份（第 5 节实现注意） |
| 改写做一半留下不可调试的 IR | 标记 pass 分析全部跑完再动 IR；改写后用 `mlir::verify` 自校验整棵子树，失败回滚 |
| fence 活过 `scf-to-pumem` / `arith-to-puarith`，index 文法被换写法 | `decomposeTileIndex` 同时认两个方言的常量 / `addi` 与两种 for；`SelectOpLowering` 同时覆盖 `arith.select` / `puarith.select`（第 2 节关键约束 2） |
| 标记 pass 误判可缓冲的循环（多缓冲了一层） | 判定条件全是保守可证的（第 6.5 节），任何一条说不清就整个循环不动 |
| 标记 pass 造出方言不合法的 pipeline | 回滚前用 `mlir::verify` 校验整棵子树；`pipeline.verify()` 只跑自定义 verifier，漏掉 ODS 的 operand 类型约束 |
| 数值回归 | 阶段 4 逐位对比；标记 pass 只改写可证明安全的循环，其余原样通过 |

**回滚**：双缓冲是 `bufferize` 之后的一个独立阶段，`add_stages` 里删掉
`stages["software_pipeline"]` 一行即可整体关掉，其余阶段的 IR 不受影响。
