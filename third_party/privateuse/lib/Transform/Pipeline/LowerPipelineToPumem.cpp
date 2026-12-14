#include "privateuse/Transform/Pipeline/Passes.h"

#include "privateuse/Dialect/PUMem/IR/PUMemDialect.h"
#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"

#define GEN_PASS_DEF_LOWERPIPELINETOPUMEM
#include "privateuse/Transform/Pipeline/Passes.h.inc"

using namespace mlir;

namespace {

Value constantIndex(OpBuilder& builder, Location loc, int64_t value)
{
  return arith::ConstantIndexOp::create(builder, loc, value);
}

Value selectBySlot(OpBuilder& builder, Location loc, Value index, ValueRange candidates)
{
  Value slot     = arith::RemUIOp::create(builder, loc, index, constantIndex(builder, loc, candidates.size()));
  Value selected = candidates.front();
  for (size_t i = 1; i < candidates.size(); ++i) {
    Value isSlot = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::eq, slot, constantIndex(builder, loc, i));
    selected     = arith::SelectOp::create(builder, loc, isSlot, candidates[i], selected);
  }
  return selected;
}

LogicalResult lowerPipelineOps(ModuleOp module)
{
  WalkResult result = module.walk([&](Operation* op) -> WalkResult {
    for (Value operand : op->getOperands())
      if (isa<pipeline::MBufType>(operand.getType()) && !isa_and_nonnull<pipeline::SlotsOp>(operand.getDefiningOp())) {
        op->emitOpError("rotating buffer is not defined by pipeline.slots, run -privateuse-lower-slot-addressing first"
        );
        return WalkResult::interrupt();
      }
    return WalkResult::advance();
  });
  if (result.wasInterrupted()) return failure();

  SmallVector<pipeline::SlotsOp> buffers;
  module.walk([&](pipeline::SlotsOp buffer) { buffers.push_back(buffer); });

  for (pipeline::SlotsOp buffer : buffers) {
    Value mbuf    = buffer.getResult();
    int64_t depth = cast<pipeline::MBufType>(mbuf.getType()).getDepth();
    OpBuilder builder(buffer);

    SmallVector<Value> handles;
    for (int64_t slot = 0; slot < depth; ++slot)
      handles.push_back(
        pumem::PipeHandleOp::create(builder, buffer.getLoc(), pumem::PipeHandleType::get(module.getContext()))
      );

    SmallVector<pipeline::WaitOp> waits;
    SmallVector<pipeline::WaitAllOp> waitAlls;
    SmallVector<pipeline::SlotTransferOp> transfers;
    for (Operation* user : mbuf.getUsers()) {
      if (auto wait = dyn_cast<pipeline::WaitOp>(user))
        waits.push_back(wait);
      else if (auto waitAll = dyn_cast<pipeline::WaitAllOp>(user))
        waitAlls.push_back(waitAll);
      else if (auto transfer = dyn_cast<pipeline::SlotTransferOp>(user))
        transfers.push_back(transfer);
      else {
        user->emitOpError("unexpected user of a rotating buffer after the pipeline lowering");
        return failure();
      }
    }

    for (pipeline::WaitOp wait : waits) {
      OpBuilder b(wait);
      pumem::WaitOp::create(b, wait.getLoc(), selectBySlot(b, wait.getLoc(), wait.getIndex(), handles));
      wait.erase();
    }

    for (pipeline::WaitAllOp waitAll : waitAlls) {
      OpBuilder b(waitAll);
      for (Value handle : handles) pumem::WaitOp::create(b, waitAll.getLoc(), handle);
      waitAll.erase();
    }

    for (pipeline::SlotTransferOp transfer : transfers) {
      OpBuilder b(transfer);
      Value handle = selectBySlot(b, transfer.getLoc(), transfer.getIndex(), handles);

      Value meta;
      if (matchPattern(transfer.getIndex(), m_Constant())) {
        meta = pumem::PipeMetaOp::create(builder, transfer.getLoc(), pumem::PipeMetaType::get(module.getContext()));
      } else {
        SmallVector<Value> metas;
        for (int64_t slot = 0; slot < depth; ++slot)
          metas.push_back(
            pumem::PipeMetaOp::create(builder, transfer.getLoc(), pumem::PipeMetaType::get(module.getContext()))
          );
        meta = selectBySlot(b, transfer.getLoc(), transfer.getIndex(), metas);
      }

      pumem::TileCopyAsyncOp::create(b, transfer.getLoc(), transfer.getSrc(), transfer.getDst(), handle, meta);
      transfer.erase();
    }

    buffer.erase();
  }
  return success();
}

class LowerPipelineToPumemPass : public ::impl::LowerPipelineToPumemBase<LowerPipelineToPumemPass>
{
public:
  void runOnOperation() override
  {
    if (failed(lowerPipelineOps(getOperation()))) signalPassFailure();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createLowerPipelineToPumemPass()
{
  return std::make_unique<LowerPipelineToPumemPass>();
}
