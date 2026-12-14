#include "privateuse/Utils/FusionRecipe.h"

#include "llvm/ADT/STLExtras.h"

using namespace mlir;

bool triton::hasFusionRecipe(Operation* op)
{
  return op && op->hasAttr(triton::kFusionRecipeAttr);
}

DictionaryAttr triton::fusionRecipeEntry(linalg::LinalgOp op, int64_t bodyOps)
{
  Builder builder(op->getContext());
  return builder.getDictionaryAttr({
    builder.getNamedAttr("op_name", builder.getStringAttr(op->getName().getStringRef())),
    builder.getNamedAttr("body_ops", builder.getI64IntegerAttr(bodyOps)),
  });
}

DictionaryAttr triton::consumerRecipeEntry(linalg::LinalgOp op, int64_t bodyOps, ArrayRef<int64_t> inputSources)
{
  Builder builder(op->getContext());
  return builder.getDictionaryAttr({
    builder.getNamedAttr("op_name", builder.getStringAttr(op->getName().getStringRef())),
    builder.getNamedAttr("body_ops", builder.getI64IntegerAttr(bodyOps)),
    builder.getNamedAttr("input_sources", builder.getDenseI64ArrayAttr(inputSources)),
  });
}

FailureOr<triton::FusionSplit> triton::fusionSplit(linalg::GenericOp fused)
{
  auto recipe = fused->getAttrOfType<ArrayAttr>(triton::kFusionRecipeAttr);
  if (!recipe || recipe.empty()) return failure();

  triton::FusionSplit split;
  for (auto [index, entryAttr] : llvm::enumerate(recipe)) {
    auto entry   = cast<DictionaryAttr>(entryAttr);
    auto bodyOps = entry.getAs<IntegerAttr>("body_ops");
    if (!bodyOps) return failure();

    if (index + 1 != recipe.size()) {
      if (entry.get("input_sources")) return failure();
      split.producerOps += bodyOps.getInt();
      continue;
    }

    auto sources = entry.getAs<DenseI64ArrayAttr>("input_sources");
    if (!sources) return failure();
    split.combinerOps = bodyOps.getInt();
    split.inputSources.assign(sources.asArrayRef().begin(), sources.asArrayRef().end());
  }

  int64_t bodyOps = fused.getBlock()->getOperations().size() - 1;
  if (split.producerOps + split.combinerOps != bodyOps) return failure();

  for (int64_t source : split.inputSources) {
    if (source == triton::kProducerSource) continue;
    if (source < 0 || source >= fused.getNumDpsInputs()) return failure();
  }
  return split;
}
