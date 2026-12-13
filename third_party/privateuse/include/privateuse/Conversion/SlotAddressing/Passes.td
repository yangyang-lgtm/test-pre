#ifndef PRIVATEUSE_CONVERSION_SLOTADDRESSING_PASSES_TD
#define PRIVATEUSE_CONVERSION_SLOTADDRESSING_PASSES_TD

include "mlir/Pass/PassBase.td"

def LowerSlotAddressing : Pass<"privateuse-lower-slot-addressing", "mlir::ModuleOp"> {
  let summary = "Turn rotating buffers into plain memrefs";
  let description = [{
    Lowers the slot addressing half of the dialect:

      pipeline.alloc    -> one memref.alloc per slot, grouped by pipeline.slots
      pipeline.slot     -> an N-way arith.select chain on (index mod depth)
      pipeline.transfer -> pipeline.slot_transfer, which spells out the buffer and the
                       tile index that the slot operand used to carry

    pipeline.wait, pipeline.wait_all and pipeline.slot_transfer stay: they are what the
    pumem lowering consumes. After this pass no operation produces a slot from
    an index anymore, so every buffer-level consumer sees ordinary memrefs.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect", "::mlir::memref::MemRefDialect", "::mlir::pipeline::PipelineDialect"
  ];
  let constructor = "mlir::triton::createLowerSlotAddressingPass()";
}

#endif
