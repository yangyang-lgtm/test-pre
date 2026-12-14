#include "privateuse/Transform/Pipeline/Passes.h"

#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#define GEN_PASS_DEF_VERIFYFENCES
#include "privateuse/Transform/Pipeline/Passes.h.inc"

using namespace mlir;
using namespace mlir::pipeline;

namespace {

int64_t depthOf(Value mbuf)
{
  return cast<MBufType>(mbuf.getType()).getDepth();
}

bool sameSlot(Value mbuf, Value lhs, Value rhs)
{
  auto a = decomposeTileIndex(lhs);
  auto b = decomposeTileIndex(rhs);
  if (failed(a) || failed(b) || a->base != b->base) return false;
  int64_t depth = depthOf(mbuf);
  return (((a->offset - b->offset) % depth) + depth) % depth == 0;
}

bool isInLoop(Operation* op)
{
  for (Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp())
    if (isa<LoopLikeOpInterface>(parent)) return true;
  return false;
}

Block* commonBlock(Operation* a, Operation* b)
{
  DenseSet<Block*> blocksOfB;
  for (Operation* op = b; op; op = op->getParentOp())
    if (Block* block = op->getBlock()) blocksOfB.insert(block);

  for (Operation* op = a; op; op = op->getParentOp())
    if (Block* block = op->getBlock())
      if (blocksOfB.contains(block)) return block;
  return nullptr;
}

Operation* ancestorIn(Operation* op, Block* block)
{
  while (op && op->getBlock() != block) op = op->getParentOp();
  return op;
}

bool definitelyBefore(Operation* a, Operation* b)
{
  Block* block = commonBlock(a, b);
  if (!block) return false;

  Operation* ancA = ancestorIn(a, block);
  Operation* ancB = ancestorIn(b, block);
  if (!ancA || !ancB) return false;
  if (ancA == ancB) return a == b && !isInLoop(a);
  if (isInLoop(ancA)) return false;
  return ancA->isBeforeInBlock(ancB);
}

bool drainsAfter(Operation* fence, Operation* access)
{
  for (Operation* parent = fence->getParentOp(); parent; parent = parent->getParentOp())
    if (isa<LoopLikeOpInterface>(parent) && !parent->isProperAncestor(access)) return false;

  Block* block = commonBlock(fence, access);
  if (!block) return false;

  Operation* ancFence  = ancestorIn(fence, block);
  Operation* ancAccess = ancestorIn(access, block);
  if (!ancFence || !ancAccess || ancFence == ancAccess) return false;
  return ancAccess->isBeforeInBlock(ancFence);
}

bool drainedBetween(Operation* fence, Operation* other, Operation* victim)
{
  for (Operation* parent = victim->getParentOp(); parent; parent = parent->getParentOp())
    if (isa<LoopLikeOpInterface>(parent) && !parent->isProperAncestor(fence)) return false;

  if (!drainsAfter(fence, other) || !drainsAfter(fence, victim)) return false;
  if (other == victim) return true;

  Block* block = commonBlock(other, victim);
  if (!block) return false;
  Operation* ancOther  = ancestorIn(other, block);
  Operation* ancVictim = ancestorIn(victim, block);
  return ancOther && ancVictim && ancVictim->isBeforeInBlock(ancOther);
}

struct Fence
{
  Operation* op;
  Value mbuf;
  Value index;
};

bool fencesSlot(const Fence& fence, Value mbuf, Value index)
{
  if (fence.mbuf != mbuf) return false;
  return !fence.index || sameSlot(mbuf, fence.index, index);
}

enum class Access { None, Read, Write, ReadWrite };

Access classifyAccess(Operation* op, unsigned operandIndex)
{
  if (op->hasTrait<OpTrait::IsTerminator>()) return Access::None;
  if (isa<ViewLikeOpInterface>(op)) return Access::None;
  if (isa<TransferOp, SlotTransferOp, memref::CopyOp>(op)) return operandIndex == 0 ? Access::Read : Access::Write;
  if (isa<linalg::FillOp>(op)) return Access::Write;
  if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op))
    return operandIndex < linalgOp.getNumDpsInputs() ? Access::Read : Access::ReadWrite;
  return Access::Read;
}

struct SlotAccess
{
  Operation* op;
  SlotOp slot;
  bool reads;
  bool writes;
  bool async;
};

} // namespace

LogicalResult mlir::pipeline::verifyFences(Operation* root)
{
  DominanceInfo dominance(root);

  SmallVector<Fence> fences;
  root->walk([&](WaitOp wait) { fences.push_back({wait, wait.getMbuf(), wait.getIndex()}); });
  root->walk([&](WaitAllOp wait) { fences.push_back({wait, wait.getMbuf(), Value()}); });

  SmallVector<SlotAccess> accesses;
  root->walk([&](Operation* op) {
    for (unsigned i = 0; i < op->getNumOperands(); ++i) {
      SlotOp slot = slotOf(op->getOperand(i));
      if (!slot) continue;
      Access access = classifyAccess(op, i);
      if (access == Access::None) continue;
      accesses.push_back(
        {op, slot, access != Access::Write, access != Access::Read, isa<TransferOp, SlotTransferOp>(op)}
      );
    }
  });

  for (SlotAccess& access : accesses) {
    if (!access.reads) continue;
    bool fenced = llvm::any_of(fences, [&](const Fence& fence) {
      return fencesSlot(fence, access.slot.getMbuf(), access.slot.getIndex()) &&
             dominance.dominates(fence.op, access.op);
    });
    if (fenced) continue;
    access.op->emitError("slot read is not dominated by a pipeline.wait on the same slot");
    return failure();
  }

  for (SlotAccess& victim : accesses) {
    if (!victim.writes) continue;

    bool inFlight = llvm::any_of(accesses, [&](SlotAccess& other) {
      if (!other.async || !other.writes) return false;
      if (other.slot.getMbuf() != victim.slot.getMbuf()) return false;
      if (!sameSlot(victim.slot.getMbuf(), other.slot.getIndex(), victim.slot.getIndex())) return false;
      if (definitelyBefore(victim.op, other.op)) return false;
      return !llvm::any_of(fences, [&](const Fence& fence) {
        return fencesSlot(fence, victim.slot.getMbuf(), victim.slot.getIndex()) &&
               drainedBetween(fence.op, other.op, victim.op);
      });
    });
    if (!inFlight) continue;

    bool fenced = llvm::any_of(fences, [&](const Fence& fence) {
      return fencesSlot(fence, victim.slot.getMbuf(), victim.slot.getIndex()) &&
             dominance.dominates(fence.op, victim.op);
    });
    if (fenced) continue;

    victim.op->emitError("slot overwritten before a pipeline.wait on the same slot");
    return failure();
  }

  for (SlotAccess& access : accesses) {
    if (!access.async) continue;
    bool drained = llvm::any_of(fences, [&](const Fence& fence) {
      return !fence.index && fence.mbuf == access.slot.getMbuf() && drainsAfter(fence.op, access.op);
    });
    if (drained) continue;
    access.op->emitError("transfer is never drained: no pipeline.wait_all on the buffer after it");
    return failure();
  }
  return success();
}

namespace {

class VerifyFencesPass : public ::impl::VerifyFencesBase<VerifyFencesPass>
{
public:
  void getDependentDialects(DialectRegistry& registry) const override { registry.insert<PipelineDialect>(); }

  void runOnOperation() override
  {
    if (failed(pipeline::verifyFences(getOperation()))) signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createVerifyFencesPass()
{
  return std::make_unique<VerifyFencesPass>();
}
