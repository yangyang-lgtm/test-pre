#ifndef PRIVATEUSE_TRANSFORM_LINALGFUSION_PASSES_TD
#define PRIVATEUSE_TRANSFORM_LINALGFUSION_PASSES_TD

include "mlir/Pass/PassBase.td"

def LinalgFusion : Pass<"privateuse-linalg-fusion", "mlir::ModuleOp"> {
  let summary = "Fuse linalg ops on tensors, along the dataflow chain and across independent ops";
  let description = [{
    Fuses the linalg ops a kernel is made of before they are bufferized, so that
    a chain of pointwise ops becomes one loop nest instead of one per op.

    Vertically, a pointwise producer whose result is only read by one consumer is
    inlined into that consumer, so the tensor in between is never materialized.
    A reduction may end the chain but never start one.

    Horizontally, two pointwise ops that share their iteration domain and do not
    depend on each other become one generic with two results.
  }];
  let options = [
    Option<"fuseVertical", "fuse-vertical", "bool", "true",
           "Inline a pointwise producer into the consumer of its result">,
    Option<"fuseHorizontal", "fuse-horizontal", "bool", "true",
           "Merge independent ops that share an iteration domain">
  ];
  let constructor = "mlir::triton::createLinalgFusionPass()";
}

#endif
