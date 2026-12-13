#include "privateuse/Conversion/SlotAddressing/Passes.h"

#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"

#define GEN_PASS_DEF_LOWERSLOTADDRESSING
#include "privateuse/Conversion/SlotAddressing/Passes.h.inc"

using namespace mlir;
using namespace mlir::pipeline;

namespace {

Value selectSlot(OpBuilder& b, Location loc, Value index, ValueRange slots)
{
  Value slotIndex = arith::RemUIOp::create(b, loc, index, arith::ConstantIndexOp::create(b, loc, slots.size()));
  Value selected  = slots.front();
  for (size_t i = 1; i < slots.size(); ++i) {
    Value isSlot =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, slotIndex, arith::ConstantIndexOp::create(b, loc, i));
    selected = arith::SelectOp::create(b, loc, isSlot, slots[i], selected);
  }
  return selected;
}

class LowerSlotAddressingPass : public ::impl::LowerSlotAddressingBase<LowerSlotAddressingPass>
{
public:
  void runOnOperation() override
  {
    DenseMap<Value, SlotsOp> buffers;

    SmallVector<AllocOp> allocs;
    getOperation().walk([&](AllocOp alloc) { allocs.push_back(alloc); });
    for (AllocOp alloc : allocs) {
      auto mbuf     = cast<MBufType>(alloc.getType());
      auto slotType = cast<MemRefType>(mbuf.getMemref());
      OpBuilder b(alloc);
      if (!slotType.hasStaticShape()) {
        alloc.emitOpError("slot type must have a static shape, got ") << slotType;
        return signalPassFailure();
      }

      SmallVector<Value> slots;
      for (int64_t i = 0; i < mbuf.getDepth(); ++i)
        slots.push_back(memref::AllocOp::create(b, alloc.getLoc(), slotType, alloc.getAlignmentAttr()));

      SlotsOp grouped              = SlotsOp::create(b, alloc.getLoc(), mbuf, slots);
      buffers[grouped.getResult()] = grouped;
      alloc.replaceAllUsesWith(grouped.getResult());
      alloc.erase();
    }

    SmallVector<TransferOp> transfers;
    getOperation().walk([&](TransferOp transfer) { transfers.push_back(transfer); });
    for (TransferOp transfer : transfers) {
      SlotOp srcSlot = slotOf(transfer.getSrc());
      SlotOp dstSlot = slotOf(transfer.getDst());
      if (srcSlot && dstSlot) {
        transfer.emitOpError("has a pipeline.slot on both sides, which one fence cannot express");
        return signalPassFailure();
      }

      SlotOp slot = srcSlot ? srcSlot : dstSlot;
      if (!slot) {
        transfer.emitOpError("has no pipeline.slot operand");
        return signalPassFailure();
      }
      if (!buffers.contains(slot.getMbuf())) {
        slot.emitOpError("buffer is not defined by a pipeline.alloc");
        return signalPassFailure();
      }

      OpBuilder b(transfer);
      SlotTransferOp::create(
        b, transfer.getLoc(), transfer.getSrc(), transfer.getDst(), slot.getMbuf(), slot.getIndex()
      );
      transfer.erase();
    }

    SmallVector<SlotOp> slotOps;
    getOperation().walk([&](SlotOp slot) { slotOps.push_back(slot); });
    for (SlotOp slot : slotOps) {
      auto buffer = buffers.find(slot.getMbuf());
      if (buffer == buffers.end()) {
        slot.emitOpError("buffer is not defined by a pipeline.alloc");
        return signalPassFailure();
      }

      OpBuilder b(slot);
      slot.replaceAllUsesWith(selectSlot(b, slot.getLoc(), slot.getIndex(), buffer->second.getSlots()));
      slot.erase();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createLowerSlotAddressingPass()
{
  return std::make_unique<LowerSlotAddressingPass>();
}
