#include "privateuse/Transform/LinalgFusion/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "privateuse/Utils/FusionRecipe.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#define GEN_PASS_DECL_LINALGFUSION
#include "privateuse/Transform/LinalgFusion/Passes.h.inc"

#define GEN_PASS_DEF_LINALGFUSION
#include "privateuse/Transform/LinalgFusion/Passes.h.inc"

using namespace mlir;
using namespace mlir::triton;

namespace {

bool isMovable(Value value)
{
  auto toTensor = value.getDefiningOp<bufferization::ToTensorOp>();
  return !toTensor || toTensor.getRestrict();
}

bool isPointwise(linalg::GenericOp op)
{
  return op.getNumParallelLoops() == op.getNumLoops();
}

SmallVector<OpOperand*> initOperands(linalg::GenericOp op)
{
  SmallVector<OpOperand*> inits;
  for (unsigned i = 0; i < op.getNumDpsInits(); ++i) inits.push_back(op.getDpsInitOperand(i));
  return inits;
}

void clonePayload(OpBuilder& b, Block& block, IRMapping& mapping, bool skipIndices = false)
{
  for (Operation& inner : block.without_terminator())
    if (!(skipIndices && isa<linalg::IndexOp>(inner))) b.clone(inner, mapping);
}

SmallVector<Value> mappedYield(Block& block, IRMapping& mapping)
{
  auto yield = cast<linalg::YieldOp>(block.getTerminator());
  return llvm::map_to_vector(yield.getOperands(), [&](Value value) { return mapping.lookupOrDefault(value); });
}

struct InlinableProducer
{
  Operation* op;
  linalg::GenericOp generic;
  linalg::FillOp fill;
  AffineMap consumerToLoops;

  static FailureOr<InlinableProducer> match(Operation* op, AffineMap consumerMap)
  {
    InlinableProducer producer;
    producer.op      = op;
    producer.generic = dyn_cast<linalg::GenericOp>(op);
    producer.fill    = dyn_cast<linalg::FillOp>(op);
    if ((!producer.generic && !producer.fill) || !cast<linalg::LinalgOp>(op).hasPureTensorSemantics())
      return failure();
    if (!producer.generic) return producer;

    if (!isPointwise(producer.generic)) return failure();
    if (producer.generic.payloadUsesValueFromOperand(producer.generic.getDpsInitOperand(0))) return failure();
    AffineMap resultMap = producer.generic.getIndexingMapMatchingResult(cast<OpResult>(op->getResult(0)));
    if (!resultMap.isPermutation()) return failure();
    if (consumerMap.getNumResults() != producer.generic.getNumLoops()) return failure();
    for (OpOperand* operand : producer.generic.getDpsInputOperands())
      if (!isMovable(operand->get())) return failure();

    producer.consumerToLoops = inversePermutation(resultMap).compose(consumerMap);
    return producer;
  }

  unsigned getNumInputs() { return generic ? generic.getNumDpsInputs() : 0; }

  void appendInputs(SmallVectorImpl<Value>& inputs, SmallVectorImpl<AffineMap>& maps)
  {
    if (!generic) return;
    for (OpOperand* operand : generic.getDpsInputOperands()) {
      inputs.push_back(operand->get());
      maps.push_back(generic.getMatchingIndexingMap(operand).compose(consumerToLoops));
    }
  }

  Value inlineInto(OpBuilder& b, Location loc, ValueRange args, unsigned numLoops)
  {
    if (!generic) {
      auto type = cast<RankedTensorType>(op->getResult(0).getType());
      return convertScalarToDtype(b, loc, fill.value(), type.getElementType(), /*isUnsignedCast=*/false);
    }

    Block& block = generic.getRegion().front();
    IRMapping mapping;
    for (unsigned i = 0; i < generic.getNumDpsInputs(); ++i) mapping.map(block.getArgument(i), args[i]);

    SmallVector<Value> loopIndices(numLoops);
    auto loopIndex = [&](unsigned dim) {
      if (!loopIndices[dim]) loopIndices[dim] = linalg::IndexOp::create(b, loc, dim);
      return loopIndices[dim];
    };
    for (linalg::IndexOp indexOp : llvm::make_early_inc_range(block.getOps<linalg::IndexOp>())) {
      AffineMap subMap = consumerToLoops.getSubMap(indexOp.getDim());
      Value mapped;
      if (auto dimExpr = dyn_cast<AffineDimExpr>(subMap.getResult(0))) {
        mapped = loopIndex(dimExpr.getPosition());
      } else {
        SmallVector<Value> indices;
        for (unsigned dim = 0; dim < numLoops; ++dim) indices.push_back(loopIndex(dim));
        mapped = affine::AffineApplyOp::create(b, loc, subMap, indices);
      }
      mapping.map(indexOp.getResult(), mapped);
    }
    clonePayload(b, block, mapping, /*skipIndices=*/true);
    return mappedYield(block, mapping).front();
  }
};

bool canReplaceAliasedInit(linalg::GenericOp consumer, Value produced, RankedTensorType producedType)
{
  SmallVector<OpOperand*> inits = initOperands(consumer);
  auto aliased                  = [&](OpOperand* init) { return init->get() == produced; };
  if (llvm::none_of(inits, aliased)) return true;
  if (!producedType.hasStaticShape()) return false;
  return llvm::none_of(inits, [&](OpOperand* init) {
    return aliased(init) && consumer.payloadUsesValueFromOperand(init);
  });
}

struct FusedOperands
{
  SmallVector<Value> inputs;
  SmallVector<AffineMap> maps;
  SmallVector<Value> outputs;
  SmallVector<int64_t> inputSources;
  unsigned producerInputBase = 0;

  static FusedOperands build(
      OpBuilder& b, linalg::GenericOp consumer, Value produced, RankedTensorType producedType,
      InlinableProducer& producer
  )
  {
    FusedOperands operands;
    for (OpOperand* operand : consumer.getDpsInputOperands()) {
      if (operand->get() == produced) {
        operands.inputSources.push_back(kProducerSource);
        continue;
      }
      operands.inputSources.push_back(operands.inputs.size());
      operands.inputs.push_back(operand->get());
      operands.maps.push_back(consumer.getMatchingIndexingMap(operand));
    }
    operands.producerInputBase = operands.inputs.size();
    producer.appendInputs(operands.inputs, operands.maps);

    for (OpOperand* init : initOperands(consumer)) {
      Value output = init->get();
      if (output == produced)
        output = tensor::EmptyOp::create(b, consumer.getLoc(), producedType.getShape(), producedType.getElementType());
      operands.maps.push_back(consumer.getMatchingIndexingMap(init));
      operands.outputs.push_back(output);
    }
    return operands;
  }
};

struct FusedBody
{
  Value producedValue;
  int64_t producerOps   = 0;
  int64_t consumerOps   = 0;
  bool producedIsLastOp = false;
};

FusedBody emitFusedBody(
    OpBuilder& b, Location loc, linalg::GenericOp consumer, InlinableProducer& producer, const FusedOperands& operands,
    Value produced, ValueRange args
)
{
  Block* body        = b.getInsertionBlock();
  unsigned start     = body->getOperations().size();
  Block& block       = consumer.getRegion().front();
  unsigned numInputs = consumer.getNumDpsInputs();
  auto isFused       = [&](unsigned i) { return consumer.getDpsInputOperand(i)->get() == produced; };

  IRMapping mapping;
  unsigned position = 0;
  for (unsigned i = 0; i < numInputs; ++i)
    if (!isFused(i)) mapping.map(block.getArgument(i), args[position++]);
  for (unsigned i = 0; i < operands.outputs.size(); ++i)
    mapping.map(block.getArgument(numInputs + i), args[operands.inputs.size() + i]);

  FusedBody fused;
  fused.producedValue =
      producer.inlineInto(b, loc, args.slice(operands.producerInputBase, producer.getNumInputs()), consumer.getNumLoops());
  fused.producerOps      = body->getOperations().size() - start;
  fused.producedIsLastOp = fused.producerOps > 0 && fused.producedValue.getDefiningOp() == &body->back();

  for (unsigned i = 0; i < numInputs; ++i)
    if (isFused(i)) mapping.map(block.getArgument(i), fused.producedValue);
  clonePayload(b, block, mapping);
  fused.consumerOps = body->getOperations().size() - start - fused.producerOps;
  linalg::YieldOp::create(b, loc, mappedYield(block, mapping));
  return fused;
}

void recordFusionRecipe(
    linalg::GenericOp fused, linalg::GenericOp consumer, Operation* producerOp, const FusedBody& body,
    ArrayRef<int64_t> inputSources
)
{
  Builder builder(consumer.getContext());
  fused->setAttr(kFusionRecipeAttr, builder.getArrayAttr({
                                      fusionRecipeEntry(cast<linalg::LinalgOp>(producerOp), body.producerOps),
                                      consumerRecipeEntry(consumer, body.consumerOps, inputSources),
                                  }));
}

LogicalResult fuseProducer(IRRewriter& rewriter, linalg::GenericOp consumer, OpOperand* fusedOperand)
{
  if (!consumer.hasPureTensorSemantics() || !consumer.isDpsInput(fusedOperand)) return failure();
  if (consumer->hasAttr("broadcastDims")) return failure();

  bool reduces = consumer.getNumParallelLoops() != consumer.getNumLoops();
  if (reduces && hasFusionRecipe(consumer)) return failure();

  Value produced        = fusedOperand->get();
  Operation* producerOp = produced.getDefiningOp();
  if (!producerOp || producerOp->getBlock() != consumer->getBlock() || !producerOp->isBeforeInBlock(consumer))
    return failure();
  if (!llvm::all_of(produced.getUsers(), [&](Operation* user) { return user == consumer.getOperation(); }))
    return failure();

  auto producedType = dyn_cast<RankedTensorType>(produced.getType());
  if (!producedType || producerOp->getNumResults() != 1) return failure();

  FailureOr<InlinableProducer> producer =
      InlinableProducer::match(producerOp, consumer.getMatchingIndexingMap(fusedOperand));
  if (failed(producer) || !canReplaceAliasedInit(consumer, produced, producedType)) return failure();

  rewriter.setInsertionPoint(consumer);
  FusedOperands operands = FusedOperands::build(rewriter, consumer, produced, producedType, *producer);

  FusedBody body;
  auto fused = linalg::GenericOp::create(
      rewriter, consumer.getLoc(), consumer->getResultTypes(), operands.inputs, operands.outputs, operands.maps,
      consumer.getIteratorTypesArray(), [&](OpBuilder& b, Location loc, ValueRange args) {
        body = emitFusedBody(b, loc, consumer, *producer, operands, produced, args);
      }
  );
  if (!fused.getShapesToLoopsMap()) {
    rewriter.eraseOp(fused);
    return failure();
  }
  if (reduces && (!body.producedIsLastOp || consumer.getNumDpsInputs() != consumer.getNumDpsInits())) {
    rewriter.eraseOp(fused);
    return failure();
  }

  recordFusionRecipe(fused, consumer, producerOp, body, operands.inputSources);
  rewriter.replaceOp(consumer, fused->getResults());
  if (produced.use_empty()) rewriter.eraseOp(producerOp);
  return success();
}

void fuseVertically(ModuleOp module)
{
  IRRewriter rewriter(module.getContext());
  bool changed = true;
  while (changed) {
    changed = false;
    module.walk([&](linalg::GenericOp consumer) {
      for (OpOperand& operand : consumer->getOpOperands()) {
        if (failed(fuseProducer(rewriter, consumer, &operand))) continue;
        changed = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
  }
}

FailureOr<SmallVector<int64_t>> staticLoopSizes(linalg::GenericOp op)
{
  SmallVector<int64_t> sizes(op.getNumLoops(), ShapedType::kDynamic);
  for (OpOperand& operand : op->getOpOperands()) {
    auto type = dyn_cast<RankedTensorType>(operand.get().getType());
    if (!type || !type.hasStaticShape()) continue;
    for (auto [index, expr] : llvm::enumerate(op.getMatchingIndexingMap(&operand).getResults()))
      if (auto dim = dyn_cast<AffineDimExpr>(expr)) sizes[dim.getPosition()] = type.getShape()[index];
  }
  if (llvm::is_contained(sizes, ShapedType::kDynamic)) return failure();
  return sizes;
}

bool isHorizontalCandidate(linalg::GenericOp op)
{
  if (!op.hasPureTensorSemantics() || !isPointwise(op) || op.getNumLoops() == 0) return false;
  if (!op->getRawDictionaryAttrs().empty()) return false;
  for (Value operand : op->getOperands()) {
    auto type = dyn_cast<RankedTensorType>(operand.getType());
    if (!type || !type.hasStaticShape() || !isMovable(operand)) return false;
  }
  return true;
}

bool canMerge(linalg::GenericOp lhs, linalg::GenericOp rhs)
{
  if (lhs->getBlock() != rhs->getBlock() || !lhs->isBeforeInBlock(rhs)) return false;
  if (lhs.getIteratorTypesArray() != rhs.getIteratorTypesArray()) return false;

  FailureOr<SmallVector<int64_t>> lhsSizes = staticLoopSizes(lhs);
  FailureOr<SmallVector<int64_t>> rhsSizes = staticLoopSizes(rhs);
  if (failed(lhsSizes) || failed(rhsSizes) || *lhsSizes != *rhsSizes) return false;

  for (Value result : lhs->getResults())
    if (llvm::is_contained(rhs->getOperands(), result)) return false;
  for (Value result : rhs->getResults())
    if (llvm::is_contained(lhs->getOperands(), result)) return false;

  for (Value operand : rhs->getOperands()) {
    Operation* def = operand.getDefiningOp();
    if (def && def->getBlock() == lhs->getBlock() && !def->isBeforeInBlock(lhs)) return false;
  }

  for (Value init : lhs.getDpsInits())
    if (llvm::is_contained(rhs.getDpsInits(), init)) return false;
  return true;
}

void cloneBody(
    OpBuilder& b, linalg::GenericOp op, ValueRange args, unsigned inputBase, unsigned outputBase,
    SmallVector<Value>& yields
)
{
  Block& block = op.getRegion().front();
  IRMapping mapping;
  for (unsigned i = 0; i < op.getNumDpsInputs(); ++i) mapping.map(block.getArgument(i), args[inputBase + i]);
  for (unsigned i = 0; i < op.getNumDpsInits(); ++i)
    mapping.map(block.getArgument(op.getNumDpsInputs() + i), args[outputBase + i]);
  clonePayload(b, block, mapping);
  llvm::append_range(yields, mappedYield(block, mapping));
}

FailureOr<linalg::GenericOp> merge(IRRewriter& rewriter, linalg::GenericOp lhs, linalg::GenericOp rhs)
{
  SmallVector<Value> inputs;
  SmallVector<Value> outputs;
  SmallVector<AffineMap> maps;
  for (linalg::GenericOp op : {lhs, rhs}) {
    for (OpOperand* operand : op.getDpsInputOperands()) {
      inputs.push_back(operand->get());
      maps.push_back(op.getMatchingIndexingMap(operand));
    }
  }
  for (linalg::GenericOp op : {lhs, rhs}) {
    for (OpOperand* init : initOperands(op)) {
      outputs.push_back(init->get());
      maps.push_back(op.getMatchingIndexingMap(init));
    }
  }
  SmallVector<Type> resultTypes(lhs->getResultTypes());
  resultTypes.append(rhs->getResultTypes().begin(), rhs->getResultTypes().end());

  unsigned numLhsInputs = lhs.getNumDpsInputs();
  unsigned numRhsInputs = rhs.getNumDpsInputs();
  rewriter.setInsertionPoint(lhs);
  auto fused = linalg::GenericOp::create(
      rewriter, lhs.getLoc(), resultTypes, inputs, outputs, maps, lhs.getIteratorTypesArray(),
      [&](OpBuilder& b, Location bodyLoc, ValueRange args) {
        SmallVector<Value> yields;
        cloneBody(b, lhs, args, 0, numLhsInputs + numRhsInputs, yields);
        cloneBody(b, rhs, args, numLhsInputs, numLhsInputs + numRhsInputs + lhs.getNumDpsInits(), yields);
        linalg::YieldOp::create(b, bodyLoc, yields);
      }
  );
  if (!fused.getShapesToLoopsMap()) {
    rewriter.eraseOp(fused);
    return failure();
  }

  SmallVector<Value> fusedResults(fused->getResults());
  rewriter.replaceOp(lhs, ArrayRef<Value>(fusedResults).take_front(lhs->getNumResults()));
  rewriter.replaceOp(rhs, ArrayRef<Value>(fusedResults).drop_front(lhs->getNumResults()));
  return fused;
}

void fuseHorizontally(ModuleOp module)
{
  SmallVector<linalg::GenericOp> candidates;
  module.walk([&](linalg::GenericOp op) {
    if (isHorizontalCandidate(op)) candidates.push_back(op);
  });

  IRRewriter rewriter(module.getContext());
  for (unsigned i = 0; i < candidates.size(); ++i) {
    linalg::GenericOp first = candidates[i];
    for (unsigned j = i + 1; j < candidates.size();) {
      if (!canMerge(first, candidates[j])) {
        ++j;
        continue;
      }
      FailureOr<linalg::GenericOp> fused = merge(rewriter, first, candidates[j]);
      if (failed(fused)) {
        ++j;
        continue;
      }
      first        = *fused;
      candidates[i] = first;
      candidates.erase(candidates.begin() + j);
    }
  }
}

struct LinalgFusionPass : public ::impl::LinalgFusionBase<LinalgFusionPass>
{
  LinalgFusionPass(bool fuseVertical, bool fuseHorizontal)
  {
    this->fuseVertical   = fuseVertical;
    this->fuseHorizontal = fuseHorizontal;
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    // clang-format off
    registry.insert<
      affine::AffineDialect,
      arith::ArithDialect,
      linalg::LinalgDialect,
      tensor::TensorDialect
    >();
    // clang-format on
  }

  void runOnOperation() override
  {
    ModuleOp module = getOperation();
    if (fuseHorizontal) fuseHorizontally(module);
    if (fuseVertical) fuseVertically(module);
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createLinalgFusionPass(bool fuseVertical, bool fuseHorizontal)
{
  return std::make_unique<LinalgFusionPass>(fuseVertical, fuseHorizontal);
}
