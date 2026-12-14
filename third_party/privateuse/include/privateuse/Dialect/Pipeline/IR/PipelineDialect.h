#ifndef MLIR_DIALECT_PIPELINE_IR_PIPELINE_DIALECT_H_
#define MLIR_DIALECT_PIPELINE_IR_PIPELINE_DIALECT_H_

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Support/LLVM.h"

#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "privateuse/Dialect/Pipeline/IR/PipelineTypes.h.inc"

#define GET_OP_CLASSES
#include "privateuse/Dialect/Pipeline/IR/PipelineOps.h.inc"

namespace mlir::pipeline {

struct TileIndex
{
  Value base;
  int64_t offset;
};

FailureOr<TileIndex> decomposeTileIndex(Value index);
SlotOp slotOf(Value value);

} // namespace mlir::pipeline

#endif
