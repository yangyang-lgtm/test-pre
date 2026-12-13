#ifndef PRIVATEUSE_TRANSFORM_PIPELINE_PASSES_H
#define PRIVATEUSE_TRANSFORM_PIPELINE_PASSES_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"

#include <cstdint>
#include <memory>

namespace mlir {

namespace pipeline {
/// Check the leaf-form fence rules R5-R7 over `root`. On failure the offending
/// operation has already emitted its diagnostic.
LogicalResult verifyFences(Operation* root);
} // namespace pipeline

namespace triton {

std::unique_ptr<OperationPass<ModuleOp>> createVerifyFencesPass();
std::unique_ptr<OperationPass<ModuleOp>> createExpandPipelinePass();
std::unique_ptr<OperationPass<ModuleOp>> createMarkPipelinePass(int64_t depth = 2, int64_t distance = 0);
std::unique_ptr<OperationPass<ModuleOp>> createLowerPipelineToPumemPass();

#define GEN_PASS_REGISTRATION
#include "privateuse/Transform/Pipeline/Passes.h.inc"

} // namespace triton
} // namespace mlir

#endif
