#ifndef PRIVATEUSE_TRANSFORM_LOWERLINALGREDUCE_PASSES_TD
#define PRIVATEUSE_TRANSFORM_LOWERLINALGREDUCE_PASSES_TD

include "mlir/Pass/PassBase.td"

def LowerLinalgReduce : Pass<"privateuse-lower-linalg-reduce", "mlir::ModuleOp"> {
  let summary = "Lower single-axis reduction linalg.generic ops to scf loops";
  let description = [{
    Rewrites every buffer-level linalg.generic with exactly one reduction
    iterator into a nest of scf.for loops over the parallel dimensions and an
    inner scf.for over the reduction dimension. The accumulators start from the
    elements at reduction index 0, matching Triton reducers whose combine
    function is associative and never depends on the (uninitialized) init
    buffer. When the generic carries a pumem.fusion_recipe, the elements a fused
    producer replaced are computed by evaluating the producer prefix at that
    index.

    Unfused ops that do not match (dynamic shapes, several reduction iterators,
    ...) are left in place for the generic linalg-to-loops lowering; a fused op
    that cannot be lowered is an error.
  }];
  let constructor = "mlir::triton::createLowerLinalgReducePass()";
}

#endif
