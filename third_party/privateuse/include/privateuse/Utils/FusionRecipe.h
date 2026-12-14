#ifndef PRIVATEUSE_UTILS_FUSION_RECIPE_H
#define PRIVATEUSE_UTILS_FUSION_RECIPE_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Support/LogicalResult.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>

namespace mlir {
namespace triton {

inline constexpr llvm::StringLiteral kFusionRecipeAttr = "pumem.fusion_recipe";
inline constexpr int64_t kProducerSource               = -1;

struct FusionSplit
{
  int64_t producerOps = 0;
  int64_t combinerOps = 0;
  SmallVector<int64_t> inputSources;
};

bool hasFusionRecipe(Operation* op);
DictionaryAttr fusionRecipeEntry(linalg::LinalgOp op, int64_t bodyOps);
DictionaryAttr consumerRecipeEntry(linalg::LinalgOp op, int64_t bodyOps, ArrayRef<int64_t> inputSources);
FailureOr<FusionSplit> fusionSplit(linalg::GenericOp fused);

} // namespace triton
} // namespace mlir

#endif
