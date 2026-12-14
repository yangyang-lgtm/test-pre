#include "privateuse/Transform/LowerLinalgReduce/Passes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "privateuse/Utils/FusionRecipe.h"

#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"

#include <optional>

#define GEN_PASS_DECL_LOWERLINALGREDUCE
#include "privateuse/Transform/LowerLinalgReduce/Passes.h.inc"

#define GEN_PASS_DEF_LOWERLINALGREDUCE
#include "privateuse/Transform/LowerLinalgReduce/Passes.h.inc"

using namespace mlir;
using namespace mlir::triton;

namespace {

struct SingleAxisReduce
{
  linalg::GenericOp op;
  Block* body;
  unsigned axis;
  unsigned numLoops;
  int64_t redExtent;
  SmallVector<int64_t> parallelExtents;
  SmallVector<unsigned> parallelPos;
  SmallVector<Value> inputs;
  SmallVector<Value> inits;
  SmallVector<AffineMap> inputMaps;
  SmallVector<AffineMap> initMaps;
  llvm::BitVector usedInputs;
  std::optional<FusionSplit> split;
};

std::optional<unsigned> singleReductionAxis(linalg::GenericOp op)
{
  std::optional<unsigned> axis;
  for (auto [index, type] : llvm::enumerate(op.getIteratorTypesArray())) {
    if (type != utils::IteratorType::reduction) continue;
    if (axis) return std::nullopt;
    axis = index;
  }
  return axis;
}

// Resolves the extent of every loop dimension the operand indexes, and checks the operand
// shape against the extents already known for those dimensions.
LogicalResult resolveExtents(Value operand, AffineMap map, SmallVectorImpl<int64_t>& extents)
{
  auto type = dyn_cast<MemRefType>(operand.getType());
  if (!type || !type.hasStaticShape()) return failure();
  if (map.getNumSymbols() != 0 || map.getNumResults() != static_cast<unsigned>(type.getRank())) return failure();

  for (auto [index, expr] : llvm::enumerate(map.getResults())) {
    auto dim = dyn_cast<AffineDimExpr>(expr);
    if (!dim) continue;
    int64_t size     = type.getShape()[index];
    int64_t& extent  = extents[dim.getPosition()];
    if (extent != ShapedType::kDynamic && extent != size) return failure();
    extent = size;
  }
  return success();
}

// The recipe is only trusted when the ops it calls the producer prefix still are one: none
// of them may read an accumulator.
LogicalResult checkPrefix(const SingleAxisReduce& reduce)
{
  if (!reduce.split) return success();

  DenseSet<Value> accumulatorValues;
  for (BlockArgument argument : reduce.body->getArguments().take_back(reduce.inits.size()))
    accumulatorValues.insert(argument);

  int64_t index   = 0;
  Operation* last = nullptr;
  for (Operation& inner : reduce.body->without_terminator()) {
    bool usesAccumulator =
        llvm::any_of(inner.getOperands(), [&](Value operand) { return accumulatorValues.contains(operand); });
    if (usesAccumulator) {
      if (index < reduce.split->producerOps) return failure();
      for (Value result : inner.getResults()) accumulatorValues.insert(result);
    }
    if (index++ < reduce.split->producerOps) last = &inner;
  }

  if (reduce.split->producerOps == 0)
    return llvm::is_contained(reduce.split->inputSources, kProducerSource) ? failure() : success();
  if (!last || last->getNumResults() != 1) return failure();
  return success();
}

FailureOr<SingleAxisReduce> matchReduce(linalg::GenericOp op, IRRewriter& rewriter)
{
  if (op.getNumDpsInits() == 0 || op.getNumDpsInputs() == 0)
    return rewriter.notifyMatchFailure(op, "expected at least one input and one init");

  std::optional<unsigned> axis = singleReductionAxis(op);
  if (!axis) return rewriter.notifyMatchFailure(op, "expected exactly one reduction iterator");

  unsigned numLoops = op.getNumLoops();
  SmallVector<Value> inputs(op.getDpsInputs());
  SmallVector<Value> inits(op.getDpsInits());
  SmallVector<AffineMap> inputMaps;
  SmallVector<AffineMap> initMaps;
  for (OpOperand* operand : op.getDpsInputOperands()) inputMaps.push_back(op.getMatchingIndexingMap(operand));
  for (unsigned i = 0; i < inits.size(); ++i) initMaps.push_back(op.getMatchingIndexingMap(op.getDpsInitOperand(i)));

  SmallVector<int64_t> extents(numLoops, ShapedType::kDynamic);
  for (auto [input, map] : llvm::zip_equal(inputs, inputMaps))
    if (failed(resolveExtents(input, map, extents)))
      return rewriter.notifyMatchFailure(op, "expected statically shaped memref inputs with consistent loop extents");
  for (auto [init, map] : llvm::zip_equal(inits, initMaps))
    if (failed(resolveExtents(init, map, extents)))
      return rewriter.notifyMatchFailure(op, "expected statically shaped memref inits with consistent loop extents");

  if (llvm::is_contained(extents, ShapedType::kDynamic))
    return rewriter.notifyMatchFailure(op, "could not resolve the extent of every loop");
  if (extents[*axis] == 0) return rewriter.notifyMatchFailure(op, "expected a non-empty reduction extent");

  for (AffineMap map : initMaps) {
    if (map.isFunctionOfDim(*axis))
      return rewriter.notifyMatchFailure(op, "expected the inits to index the non-reduced dimensions only");
    for (AffineExpr expr : map.getResults())
      if (!isa<AffineDimExpr, AffineConstantExpr>(expr))
        return rewriter.notifyMatchFailure(op, "expected the init maps to index whole dimensions");
  }

  Block* body = op.getBlock();
  if (body->getNumArguments() != inputs.size() + inits.size())
    return rewriter.notifyMatchFailure(op, "unexpected linalg block signature");

  llvm::BitVector usedInputs(inputs.size());
  for (unsigned i = 0; i < inputs.size(); ++i) usedInputs[i] = !body->getArgument(i).use_empty();
  if (usedInputs.none()) return rewriter.notifyMatchFailure(op, "reduce body does not use any input");

  SingleAxisReduce reduce;
  reduce.op        = op;
  reduce.body      = body;
  reduce.axis      = *axis;
  reduce.numLoops  = numLoops;
  reduce.redExtent = extents[*axis];
  reduce.inputs    = std::move(inputs);
  reduce.inits     = std::move(inits);
  reduce.inputMaps = std::move(inputMaps);
  reduce.initMaps  = std::move(initMaps);
  reduce.usedInputs = std::move(usedInputs);

  reduce.parallelPos.assign(numLoops, 0);
  for (unsigned dim = 0; dim < numLoops; ++dim) {
    if (dim == *axis) continue;
    reduce.parallelPos[dim] = reduce.parallelExtents.size();
    reduce.parallelExtents.push_back(extents[dim]);
  }

  if (hasFusionRecipe(op)) {
    FailureOr<FusionSplit> split = fusionSplit(op);
    if (failed(split)) return rewriter.notifyMatchFailure(op, "fusion recipe does not describe this reduce body");
    if (split->inputSources.size() != reduce.inits.size())
      return rewriter.notifyMatchFailure(op, "fusion recipe has no element source for every accumulator");
    reduce.split = *split;
    if (failed(checkPrefix(reduce)))
      return rewriter.notifyMatchFailure(op, "fusion recipe does not describe this reduce body");
  } else if (reduce.inputs.size() != reduce.inits.size()) {
    return rewriter.notifyMatchFailure(op, "expected one input per init");
  }
  return reduce;
}

Value indexConstant(OpBuilder& b, Location loc, int64_t value)
{
  return arith::ConstantIndexOp::create(b, loc, value);
}

SmallVector<Value> buildLoopValues(const SingleAxisReduce& reduce, Value redIdx, ValueRange ivs)
{
  SmallVector<Value> loopValues(reduce.numLoops);
  for (unsigned dim = 0; dim < reduce.numLoops; ++dim)
    loopValues[dim] = dim == reduce.axis ? redIdx : ivs[reduce.parallelPos[dim]];
  return loopValues;
}

SmallVector<Value> buildIndices(OpBuilder& b, Location loc, AffineMap map, ValueRange loopValues)
{
  SmallVector<Value> indices;
  for (AffineExpr expr : map.getResults()) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
      indices.push_back(loopValues[dim.getPosition()]);
      continue;
    }
    if (auto constant = dyn_cast<AffineConstantExpr>(expr)) {
      indices.push_back(indexConstant(b, loc, constant.getValue()));
      continue;
    }
    AffineMap single = AffineMap::get(map.getNumDims(), 0, expr, map.getContext());
    indices.push_back(affine::AffineApplyOp::create(b, loc, single, loopValues));
  }
  return indices;
}

SmallVector<Value> loadInputs(const SingleAxisReduce& reduce, OpBuilder& b, Value redIdx, ValueRange ivs)
{
  Location loc            = reduce.op->getLoc();
  SmallVector<Value> loop = buildLoopValues(reduce, redIdx, ivs);
  SmallVector<Value> elems(reduce.inputs.size());
  Value placeholder;
  for (auto [i, input] : llvm::enumerate(reduce.inputs)) {
    if (!reduce.usedInputs[i]) continue;
    elems[i] = memref::LoadOp::create(b, loc, input, buildIndices(b, loc, reduce.inputMaps[i], loop));
    if (!placeholder) placeholder = elems[i];
  }

  for (Value& elem : elems)
    if (!elem) elem = placeholder;
  return elems;
}

void mapBlockArguments(const SingleAxisReduce& reduce, IRMapping& mapping, ValueRange elems, ValueRange accs)
{
  Block* body = reduce.body;
  for (unsigned i = 0; i < elems.size(); ++i) mapping.map(body->getArgument(i), elems[i]);
  for (unsigned j = 0; j < accs.size(); ++j) mapping.map(body->getArgument(elems.size() + j), accs[j]);
}

// linalg.index has no meaning outside the generic it belongs to, so the body ops that read a
// loop index take it from the lowered loop nest instead of being cloned.
void mapLoopIndices(const SingleAxisReduce& reduce, IRMapping& mapping, ValueRange loopValues)
{
  for (linalg::IndexOp indexOp : reduce.body->getOps<linalg::IndexOp>())
    mapping.map(indexOp.getResult(), loopValues[indexOp.getDim()]);
}

// Clones the producer prefix and returns what it computes for the given elements.
SmallVector<Value> cloneProducer(
    const SingleAxisReduce& reduce, OpBuilder& b, ValueRange elems, ValueRange accs, ValueRange loopValues
)
{
  IRMapping mapping;
  mapBlockArguments(reduce, mapping, elems, accs);
  mapLoopIndices(reduce, mapping, loopValues);

  Operation* last = nullptr;
  int64_t index   = 0;
  for (Operation& inner : reduce.body->without_terminator()) {
    if (index++ >= reduce.split->producerOps) break;
    if (!isa<linalg::IndexOp>(inner)) b.clone(inner, mapping);
    last = &inner;
  }
  if (!last) return {};
  return llvm::map_to_vector(last->getResults(), [&](Value value) { return mapping.lookupOrDefault(value); });
}

SmallVector<Value> combine(
    const SingleAxisReduce& reduce, OpBuilder& b, ValueRange elems, ValueRange accs, ValueRange loopValues
)
{
  IRMapping mapping;
  mapBlockArguments(reduce, mapping, elems, accs);
  mapLoopIndices(reduce, mapping, loopValues);

  for (Operation& inner : reduce.body->without_terminator())
    if (!isa<linalg::IndexOp>(inner)) b.clone(inner, mapping);
  return llvm::map_to_vector(reduce.body->getTerminator()->getOperands(), [&](Value value) {
    return mapping.lookup(value);
  });
}

// Triton's reducers start from the first element along the reduction axis and never read the
// init buffer, so the accumulators are seeded with the elements at that index.
SmallVector<Value> buildSeeds(const SingleAxisReduce& reduce, OpBuilder& b, ValueRange ivs)
{
  Location loc            = reduce.op->getLoc();
  Value first             = indexConstant(b, loc, 0);
  SmallVector<Value> elems = loadInputs(reduce, b, first, ivs);

  SmallVector<Value> produced;
  if (reduce.split && reduce.split->producerOps > 0) {
    SmallVector<Value> dummy(reduce.inits.size(), elems.front());
    produced = cloneProducer(reduce, b, elems, dummy, buildLoopValues(reduce, first, ivs));
  }

  SmallVector<Value> seeds;
  for (unsigned j = 0; j < reduce.inits.size(); ++j) {
    Value element;
    if (reduce.split) {
      int64_t source = reduce.split->inputSources[j];
      element        = source == kProducerSource ? produced.front() : elems[source];
    } else {
      element = elems[j];
    }
    Type initType = cast<MemRefType>(reduce.inits[j].getType()).getElementType();
    seeds.push_back(convertScalarToDtype(b, loc, element, initType, /*isUnsignedCast=*/false));
  }
  return seeds;
}

void emitReduction(const SingleAxisReduce& reduce, OpBuilder& b, ValueRange ivs)
{
  Location loc = reduce.op->getLoc();

  SmallVector<Value> accs = buildSeeds(reduce, b, ivs);
  auto loop               = scf::ForOp::create(
    b, loc, indexConstant(b, loc, 1), indexConstant(b, loc, reduce.redExtent), indexConstant(b, loc, 1), accs,
    [&](OpBuilder& ib, Location, Value redIdx, ValueRange iterArgs) {
      SmallVector<Value> elems = loadInputs(reduce, ib, redIdx, ivs);
      scf::YieldOp::create(ib, loc, combine(reduce, ib, elems, iterArgs, buildLoopValues(reduce, redIdx, ivs)));
    }
  );

  SmallVector<Value> loopValues = buildLoopValues(reduce, Value(), ivs);
  for (unsigned j = 0; j < reduce.inits.size(); ++j)
    memref::StoreOp::create(b, loc, loop.getResult(j), reduce.inits[j],
                            buildIndices(b, loc, reduce.initMaps[j], loopValues));
}

void emitLoops(const SingleAxisReduce& reduce, OpBuilder& b, ValueRange ivs)
{
  if (ivs.size() == reduce.parallelExtents.size()) {
    emitReduction(reduce, b, ivs);
    return;
  }

  Location loc     = reduce.op->getLoc();
  unsigned parallel = ivs.size();
  scf::ForOp::create(
    b, loc, indexConstant(b, loc, 0), indexConstant(b, loc, reduce.parallelExtents[parallel]),
    indexConstant(b, loc, 1), ValueRange{},
    [&](OpBuilder& ib, Location, Value iv, ValueRange) {
      SmallVector<Value> nested(ivs.begin(), ivs.end());
      nested.push_back(iv);
      emitLoops(reduce, ib, nested);
      scf::YieldOp::create(ib, loc, ValueRange{});
    }
  );
}

LogicalResult lowerReduce(linalg::GenericOp op, IRRewriter& rewriter)
{
  FailureOr<SingleAxisReduce> reduce = matchReduce(op, rewriter);
  if (failed(reduce)) return failure();

  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(op);
  emitLoops(*reduce, rewriter, {});
  rewriter.eraseOp(op);
  return success();
}

struct LowerLinalgReducePass : public ::impl::LowerLinalgReduceBase<LowerLinalgReducePass>
{
  using LowerLinalgReduceBase::LowerLinalgReduceBase;

  void getDependentDialects(DialectRegistry& registry) const override
  {
    // clang-format off
    registry.insert<
        affine::AffineDialect,
        arith::ArithDialect,
        func::FuncDialect,
        linalg::LinalgDialect,
        memref::MemRefDialect,
        scf::SCFDialect
    >();
    // clang-format on
  }

  void runOnOperation() override
  {
    SmallVector<linalg::GenericOp> candidates;
    getOperation().walk([&](linalg::GenericOp generic) {
      if (generic.hasPureBufferSemantics() && singleReductionAxis(generic)) candidates.push_back(generic);
    });

    IRRewriter rewriter(&getContext());
    for (linalg::GenericOp generic : candidates) {
      if (succeeded(lowerReduce(generic, rewriter))) continue;
      // An unfused reduce is still lowered by the generic linalg-to-loops path; a fused one
      // would silently reduce the wrong elements there.
      if (!hasFusionRecipe(generic)) continue;
      generic.emitError("cannot lower fused reduction linalg.generic to loops");
      signalPassFailure();
      return;
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createLowerLinalgReducePass()
{
  return std::make_unique<LowerLinalgReducePass>();
}
