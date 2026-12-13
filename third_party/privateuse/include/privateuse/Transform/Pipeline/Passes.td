#ifndef PRIVATEUSE_TRANSFORM_PIPELINE_PASSES_TD
#define PRIVATEUSE_TRANSFORM_PIPELINE_PASSES_TD

include "mlir/Pass/PassBase.td"

def VerifyFences : Pass<"privateuse-verify-fences", "mlir::ModuleOp"> {
  let summary = "Check that every rotating-buffer slot access is fenced";
  let constructor = "mlir::triton::createVerifyFencesPass()";
}

def ExpandPipeline : Pass<"privateuse-expand-pipeline", "mlir::ModuleOp"> {
  let summary = "Expand pipeline.software_pipeline into the leaf form of pipeline.wait and pipeline.transfer";
  let constructor = "mlir::triton::createExpandPipelinePass()";
}

def MarkPipeline : Pass<"privateuse-mark-pipeline", "mlir::ModuleOp"> {
  let summary = "Rewrite eligible scf.for loops into pipeline.software_pipeline";
  let description = [{
    Turns a loop that allocates a local tile, copies it in from global memory,
    computes on it and copies it back into a pipeline.software_pipeline, so that the loads
    of later tiles overlap the compute of the current one.

    Only loops that the pipeline form can express are rewritten: a static local
    tile per load, nothing but views and fills touching a tile before its last
    load, and a fetch that needs nothing the loop carries. Every other loop is
    left exactly as it was.
  }];
  let options = [
    Option<"depth", "depth", "int64_t", /*default=*/"2",
           "Number of slots per rotating buffer">,
    Option<"distance", "distance", "int64_t", /*default=*/"0",
           "How many iterations ahead of its consumer a load is issued; 0 picks "
           "depth - 1, or depth - 2 on a buffer of at least three slots when the "
           "loop stores out of a tile">
  ];
  let constructor = "mlir::triton::createMarkPipelinePass()";
}

def LowerPipelineToPumem : Pass<"privateuse-lower-pipeline-to-pumem", "mlir::ModuleOp"> {
  let summary = "Replace the pipeline fences and transfers with pumem pipe handles";
  let description = [{
    Retires the pipeline ops that -privateuse-lower-slot-addressing leaves behind.
    Every rotating buffer becomes one pumem.pipe_handle per slot, every fence a
    pumem.wait on the handle of its slot, and every transfer a
    pumem.tile_copy_async on the handle and the meta of its slot.

    This is a plain walk rather than a set of conversion patterns: the driver
    erases operations in forward order, so a pattern on pipeline.slots would
    destroy the buffer while the fences and the transfers still name it.
  }];
  let dependentDialects = [
    "::mlir::arith::ArithDialect", "::mlir::pipeline::PipelineDialect", "::mlir::pumem::PUMemDialect"
  ];
  let constructor = "mlir::triton::createLowerPipelineToPumemPass()";
}

#endif
