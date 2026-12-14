#include "privateuse/Analysis/AccessAnalysis.h"

#include "privateuse/Utils/Constants.h"
#include "privateuse/Utils/Utils.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <utility>

namespace mlir {
namespace triton {

namespace {

LogicalResult emitFailure(Location loc, const Twine& message)
{
  emitError(loc) << message;
  return failure();
}

bool getConstInt(Value value, int64_t& out)
{
  if (auto cst = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(cst.getValue())) {
      out = attr.getInt();
      return true;
    }
  }
  return false;
}

bool getConstBool(Value value, bool& out)
{
  int64_t integer = 0;
  if (!getConstInt(value, integer)) return false;
  out = integer != 0;
  return true;
}

std::optional<int64_t> constValue(const ExprPtr& expr)
{
  if (!expr) return int64_t{0};
  if (!expr->isConst()) return std::nullopt;
  return expr->value;
}

SmallVector<int64_t> shapeOf(Type type)
{
  SmallVector<int64_t> shape;
  if (auto tensor = dyn_cast<RankedTensorType>(type)) shape.assign(tensor.getShape().begin(), tensor.getShape().end());
  return shape;
}

SmallVector<AccessDim> scalarDims(ArrayRef<int64_t> shape)
{
  SmallVector<AccessDim> dims;
  dims.reserve(shape.size());
  for (int64_t size : shape) dims.push_back(AccessDim{ScalarExpr::cst(0), size, ScalarExpr::cst(0)});
  return dims;
}

bool dependsOnLoopIv(const ExprPtr& expr, unsigned id)
{
  if (!expr) return false;
  if (expr->kind == ScalarExpr::Kind::Sym) return expr->symKind == SymKind::LoopIv && expr->symId == id;
  return dependsOnLoopIv(expr->lhs, id) || dependsOnLoopIv(expr->rhs, id);
}

std::optional<ExprPtr> scalarFactorOf(const AccessView& view)
{
  if (view.base) return std::nullopt;
  for (const AccessDim& dim : view.dims) {
    std::optional<int64_t> stride = constValue(dim.stride);
    if (!stride || *stride != 0) return std::nullopt;
    if (!dim.start || !dim.start->isConst() || dim.start->value != 0) return std::nullopt;
  }
  return view.offset ? view.offset : ScalarExpr::cst(0);
}

bool isPointerLike(Type type)
{
  if (isa<triton::PointerType>(type)) return true;
  if (auto tensor = dyn_cast<RankedTensorType>(type)) return isa<triton::PointerType>(tensor.getElementType());
  return false;
}

Value integerCastSource(Value value)
{
  Operation* def = value.getDefiningOp();
  if (!def) return {};
  if (isa<arith::IndexCastOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(def)) return def->getOperand(0);
  return {};
}

int64_t elementByteWidth(Type pointee)
{
  if (auto integer = dyn_cast<IntegerType>(pointee)) return std::max<int64_t>(1, integer.getWidth() / 8);
  if (auto floating = dyn_cast<FloatType>(pointee)) return std::max<int64_t>(1, floating.getWidth() / 8);
  if (isa<triton::PointerType>(pointee)) return 8;
  return 0;
}

Interval addIntervals(Interval lhs, Interval rhs)
{
  Interval result;
  int64_t value = 0;
  if (lhs.hasLo && rhs.hasLo && !llvm::AddOverflow(lhs.lo, rhs.lo, value)) {
    result.hasLo = true;
    result.lo    = value;
  }
  if (lhs.hasHi && rhs.hasHi && !llvm::AddOverflow(lhs.hi, rhs.hi, value)) {
    result.hasHi = true;
    result.hi    = value;
  }
  return result;
}

Interval rangeOfExpr(const ExprPtr& expr, const SymbolBounds& bounds)
{
  return expr ? evaluateInterval(*expr, bounds) : Interval::point(0);
}

Interval rangeOfValue(const ExprPtr& offset, const SmallVector<AccessDim>& dims, const SymbolBounds& bounds)
{
  Interval total = rangeOfExpr(offset, bounds);
  for (const AccessDim& dim : dims) {
    total = addIntervals(total, rangeOfExpr(dim.start, bounds));
    Interval span;
    span.hasLo                    = true;
    span.hasHi                    = true;
    std::optional<int64_t> stride = constValue(dim.stride);
    if (!stride) return Interval::unknown();
    if (*stride > 0) {
      if (llvm::MulOverflow(*stride, dim.size - 1, span.hi)) return Interval::unknown();
    } else if (*stride < 0) {
      if (llvm::MulOverflow(*stride, dim.size - 1, span.lo)) return Interval::unknown();
    }
    total = addIntervals(total, span);
  }
  return total;
}

struct PredicateInfo
{
  bool swap;
  bool strict;
  bool isUnsigned;
};

std::optional<PredicateInfo> classifyPredicate(arith::CmpIPredicate pred)
{
  switch (pred) {
    case arith::CmpIPredicate::slt: return PredicateInfo{false, true, false};
    case arith::CmpIPredicate::sle: return PredicateInfo{false, false, false};
    case arith::CmpIPredicate::sgt: return PredicateInfo{true, true, false};
    case arith::CmpIPredicate::sge: return PredicateInfo{true, false, false};
    case arith::CmpIPredicate::ult: return PredicateInfo{false, true, true};
    case arith::CmpIPredicate::ule: return PredicateInfo{false, false, true};
    case arith::CmpIPredicate::ugt: return PredicateInfo{true, true, true};
    case arith::CmpIPredicate::uge: return PredicateInfo{true, false, true};
    default: return std::nullopt;
  }
}

std::optional<bool> foldConstantComparison(const AccessView& diff, bool strict, const SymbolBounds& bounds)
{
  ExprPtr total = diff.offset;
  for (const AccessDim& dim : diff.dims) total = ScalarExpr::add(total, dim.start);
  Interval interval = rangeOfExpr(total, bounds);
  if (strict ? (interval.hasHi && interval.hi < 0) : (interval.hasHi && interval.hi <= 0)) return true;
  if (strict ? (interval.hasLo && interval.lo >= 0) : (interval.hasLo && interval.lo > 0)) return false;
  return std::nullopt;
}

void evaluateBound(const LinearBound& bound, int64_t size, const SymbolBounds& bounds, bool& holds, bool& fails)
{
  std::optional<int64_t> stride = constValue(bound.stride);
  if (!stride) {
    holds = false;
    fails = false;
    return;
  }

  int64_t span   = 0;
  bool spanKnown = !llvm::MulOverflow(*stride, size - 1, span);

  Interval atStart = rangeOfExpr(bound.offset, bounds);
  Interval atEnd   = Interval::unknown();
  if (spanKnown) atEnd = addIntervals(atStart, Interval::point(span));

  Interval atMin = *stride < 0 ? atEnd : atStart;
  Interval atMax = *stride < 0 ? atStart : atEnd;

  if (!bound.lower) {
    holds = bound.strict ? (atMax.hasHi && atMax.hi < 0) : (atMax.hasHi && atMax.hi <= 0);
    fails = bound.strict ? (atMin.hasLo && atMin.lo >= 0) : (atMin.hasLo && atMin.lo > 0);
  } else {
    holds = bound.strict ? (atMin.hasLo && atMin.lo > 0) : (atMin.hasLo && atMin.lo >= 0);
    fails = bound.strict ? (atMax.hasHi && atMax.hi <= 0) : (atMax.hasHi && atMax.hi < 0);
  }
}

FailureOr<AccessMask> makeScalarMask(Value value)
{
  bool truth = false;
  if (!getConstBool(value, truth)) return AccessMask::dynamicScalar();
  return AccessMask::uniform(truth);
}

std::optional<AccessInfo> deferredAccess(Operation* op)
{
  if (isa<AtomicRMWOp, AtomicCASOp, AtomicPollOp>(op)) return AccessInfo::makeDeferred(DeferredReason::Atomic);

  if (isa<DescriptorLoadOp, DescriptorStoreOp, DescriptorReduceOp, DescriptorGatherOp, DescriptorScatterOp>(op))
    return AccessInfo::makeDeferred(
      DeferredReason::UnsupportedDescriptor, isa<DescriptorLoadOp, DescriptorGatherOp>(op)
    );

  return std::nullopt;
}

} // namespace

llvm::StringRef toString(DeferredReason reason)
{
  switch (reason) {
    case DeferredReason::None: return "none";
    case DeferredReason::NegativeStride: return "negative_stride";
    case DeferredReason::DataDependentOffset: return "data_dependent_offset";
    case DeferredReason::UnsupportedDescriptor: return "unsupported_descriptor";
    case DeferredReason::Atomic: return "atomic";
  }
  return "unknown";
}

AccessMask AccessMask::uniform(bool truth)
{
  AccessMask mask;
  mask.kind = truth ? MaskKind::ProvenTrue : MaskKind::ProvenFalse;
  return mask;
}

AccessMask AccessMask::dynamicScalar()
{
  AccessMask mask;
  mask.kind = MaskKind::ScalarDynamic;
  return mask;
}

AccessInfo AccessInfo::makeDeferred(DeferredReason reason, bool isLoad)
{
  AccessInfo info;
  info.isLoad   = isLoad;
  info.deferred = reason;
  return info;
}

LogicalResult AccessView::normalize(Type resultType, Location loc)
{
  if (auto tensor = dyn_cast<RankedTensorType>(resultType)) {
    ArrayRef<int64_t> shape = tensor.getShape();
    if (dims.size() != shape.size()) return emitFailure(loc, "address rank does not match the result type");
    for (size_t d = 0; d < shape.size(); ++d) {
      int64_t size = shape[d];
      if (size < 0) return emitFailure(loc, "address has a dynamic dimension");
      if (dims[d].size == 0) {
        dims[d].size = size;
      } else if (dims[d].size != size) {
        return emitFailure(loc, "address shape does not match the result type");
      }
    }
    return success();
  }
  if (!dims.empty()) return emitFailure(loc, "scalar value carries tensor dims");
  return success();
}

Injectivity AccessView::injectivity() const
{
  SmallVector<std::pair<int64_t, const AccessDim*>> sorted;
  for (const AccessDim& dim : dims) {
    if (dim.size <= 1) continue;
    std::optional<int64_t> stride = constValue(dim.stride);
    if (!stride) return Injectivity::Unknown;
    sorted.emplace_back(*stride, &dim);
  }
  llvm::sort(sorted, [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

  int64_t span = 0;
  for (const auto& [stride, dim] : sorted) {
    if (stride <= span) return Injectivity::Disproven;
    int64_t extent = 0;
    if (llvm::MulOverflow(dim->size - 1, stride, extent) || llvm::AddOverflow(span, extent, span))
      span = std::numeric_limits<int64_t>::max();
  }
  return Injectivity::Proven;
}

AccessAnalyzer::AccessAnalyzer(ModuleOp module) {}

unsigned AccessAnalyzer::loopId(Operation* loop)
{
  auto it = loopIds_.find(loop);
  if (it != loopIds_.end()) return it->second;
  unsigned id    = nextLoopId_++;
  loopIds_[loop] = id;
  return id;
}

void AccessAnalyzer::recordLoopIv(scf::ForOp loop)
{
  unsigned id   = loopId(loop);
  ivValues_[id] = loop.getInductionVar();

  DeferredReason saved = deferred_;
  auto restore         = llvm::scope_exit([&] { deferred_ = saved; });
  ScopedDiagnosticHandler handler(loop->getContext(), [](Diagnostic&) {});

  FailureOr<ExprPtr> lowerExpr = buildScalar(loop.getLowerBound());
  FailureOr<ExprPtr> upperExpr = buildScalar(loop.getUpperBound());
  FailureOr<ExprPtr> stepExpr  = buildScalar(loop.getStep());
  if (failed(lowerExpr) || failed(upperExpr) || failed(stepExpr)) return;
  if (!*stepExpr || !(*stepExpr)->isConst() || (*stepExpr)->value <= 0) return;

  Interval lower = rangeOfExpr(*lowerExpr, bounds_);
  Interval upper = rangeOfExpr(*upperExpr, bounds_);
  if (!lower.hasLo || !upper.hasHi) return;

  int64_t last = 0;
  if (llvm::SubOverflow(upper.hi, int64_t(1), last)) return;

  Interval interval;
  interval.hasLo      = true;
  interval.hasHi      = true;
  interval.lo         = lower.lo;
  interval.hi         = std::max(lower.lo, last);
  bounds_.loopIvs[id] = interval;
}

FailureOr<ExprPtr> AccessAnalyzer::buildScalar(Value value)
{
  if (auto cst = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(cst.getValue())) return ScalarExpr::cst(attr.getInt());
    return emitFailure(value.getLoc(), "expected an integer constant");
  }

  if (auto pid = value.getDefiningOp<GetProgramIdOp>()) {
    int axis = pid.getAxisAsInt();
    if (axis < 0 || axis >= kNumAxes) return emitFailure(value.getLoc(), "unsupported program id axis " + Twine(axis));
    pidValues_[axis] = pid.getResult();
    return ScalarExpr::sym(static_cast<SymKind>(static_cast<int>(SymKind::PidX) + axis));
  }

  if (auto arg = dyn_cast<BlockArgument>(value)) {
    if (auto loop = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp()))
      if (arg == loop.getInductionVar()) {
        recordLoopIv(loop);
        return ScalarExpr::sym(SymKind::LoopIv, loopId(loop));
      }
    if (arg.getOwner()->isEntryBlock() && isa<FunctionOpInterface>(arg.getOwner()->getParentOp())) {
      if (isa<IntegerType, IndexType>(arg.getType())) {
        auto [it, inserted] = argIds_.try_emplace(arg, argValues_.size());
        if (inserted) argValues_.push_back(arg);
        return ScalarExpr::sym(SymKind::Arg, it->second);
      }
    }
    return emitFailure(value.getLoc(), "unsupported block argument in address expression");
  }

  if (Value src = integerCastSource(value)) return buildScalar(src);

  Operation* def = value.getDefiningOp();
  if (!def) return emitFailure(value.getLoc(), "value has no definition");

  if (auto kind = scalarExprKind(def)) {
    auto lhs = buildScalar(def->getOperand(0));
    if (failed(lhs)) return failure();
    auto rhs = buildScalar(def->getOperand(1));
    if (failed(rhs)) return failure();
    return ScalarExpr::bin(*kind, std::move(*lhs), std::move(*rhs));
  }

  if (isa<LoadOp, DescriptorLoadOp>(def)) {
    deferred_ = DeferredReason::DataDependentOffset;
    return failure();
  }

  return emitFailure(value.getLoc(), "unsupported scalar expression '" + Twine(def->getName().getStringRef()) + "'");
}

Value AccessAnalyzer::materializeSymbol(SymKind kind, unsigned id, OpBuilder& builder, Location loc)
{
  if (kind == SymKind::Arg) {
    Value value = id < argValues_.size() ? argValues_[id] : Value();
    if (!value) return {};
    if (isa<IndexType>(value.getType())) return value;
    return arith::IndexCastOp::create(builder, loc, builder.getIndexType(), value);
  }

  Value value = kind == SymKind::LoopIv ? ivValues_.lookup(id) : pidValues_[static_cast<unsigned>(kind)];
  if (!value) return {};
  if (isa<IndexType>(value.getType())) return value;
  return arith::IndexCastOp::create(builder, loc, builder.getIndexType(), value);
}

FailureOr<Value> AccessAnalyzer::materializeIndex(const ExprPtr& expr, OpBuilder& builder, Location loc)
{
  if (!expr) return arith::ConstantIndexOp::create(builder, loc, 0).getResult();

  if (expr->kind == ScalarExpr::Kind::Const) {
    return arith::ConstantIndexOp::create(builder, loc, expr->value).getResult();
  }

  if (expr->kind == ScalarExpr::Kind::Sym) {
    Value value = materializeSymbol(expr->symKind, expr->symId, builder, loc);
    if (!value) return emitFailure(loc, "no value recorded for a symbolic offset term");
    return value;
  }

  FailureOr<Value> lhs = materializeIndex(expr->lhs, builder, loc);
  if (failed(lhs)) return failure();
  FailureOr<Value> rhs = materializeIndex(expr->rhs, builder, loc);
  if (failed(rhs)) return failure();

  switch (expr->kind) {
    case ScalarExpr::Kind::Add: return arith::AddIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::Sub: return arith::SubIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::Mul: return arith::MulIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::DivS: return arith::DivSIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::DivU: return arith::DivUIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::RemS: return arith::RemSIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::RemU: return arith::RemUIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::Shl: return arith::ShLIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::ShrS: return arith::ShRSIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::ShrU: return arith::ShRUIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::MinS: return arith::MinSIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::MaxS: return arith::MaxSIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::MinU: return arith::MinUIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::MaxU: return arith::MaxUIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::And: return arith::AndIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::Or: return arith::OrIOp::create(builder, loc, *lhs, *rhs).getResult();
    case ScalarExpr::Kind::Xor: return arith::XOrIOp::create(builder, loc, *lhs, *rhs).getResult();
  }
  return emitFailure(loc, "unhandled scalar expression kind");
}

FailureOr<Value> AccessAnalyzer::materializeBoundCount(const LinearBound& bound, OpBuilder& builder, Location loc)
{
  FailureOr<Value> offset = materializeIndex(bound.offset, builder, loc);
  if (failed(offset)) return failure();

  Value zero              = arith::ConstantIndexOp::create(builder, loc, 0);
  Value limit             = arith::SubIOp::create(builder, loc, zero, *offset);
  FailureOr<Value> stepOr = materializeIndex(bound.stride, builder, loc);
  if (failed(stepOr)) return failure();
  Value step  = *stepOr;
  Value count = bound.strict ? Value(arith::CeilDivSIOp::create(builder, loc, limit, step))
                             : Value(arith::FloorDivSIOp::create(builder, loc, limit, step));
  if (!bound.strict) {
    Value one  = arith::ConstantIndexOp::create(builder, loc, 1);
    Value sum  = arith::AddIOp::create(builder, loc, count, one);
    Value wrap = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt, sum, count);
    Value sat  = arith::ConstantIndexOp::create(builder, loc, std::numeric_limits<int64_t>::max());
    count      = arith::SelectOp::create(builder, loc, wrap, sat, sum);
  }
  return Value(arith::MaxSIOp::create(builder, loc, zero, count));
}

FailureOr<Value> AccessAnalyzer::materializeBoundStart(const LinearBound& bound, OpBuilder& builder, Location loc)
{
  FailureOr<Value> offset = materializeIndex(bound.offset, builder, loc);
  if (failed(offset)) return failure();
  FailureOr<Value> stepOr = materializeIndex(bound.stride, builder, loc);
  if (failed(stepOr)) return failure();

  Value zero  = arith::ConstantIndexOp::create(builder, loc, 0);
  Value limit = arith::SubIOp::create(builder, loc, zero, *offset);
  Value start = bound.strict ? Value(arith::FloorDivSIOp::create(builder, loc, limit, *stepOr))
                             : Value(arith::CeilDivSIOp::create(builder, loc, limit, *stepOr));
  if (!bound.strict) return Value(arith::MaxSIOp::create(builder, loc, zero, start));
  return Value(arith::AddIOp::create(builder, loc, start, arith::ConstantIndexOp::create(builder, loc, 1)));
}

FailureOr<MaskWindow> AccessAnalyzer::materializeMaskWindow(const AccessInfo& info, OpBuilder& builder, Location loc)
{
  MaskWindow window;
  size_t rank = info.view.dims.size();
  window.offsets.resize(rank);
  window.sizes.resize(rank);

  Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
  for (auto [d, dim] : llvm::enumerate(info.view.dims)) {
    Value lower;
    Value upper;
    for (const LinearBound& bound : info.mask.dimBounds[d]) {
      if (bound.lower) {
        FailureOr<Value> start = materializeBoundStart(bound, builder, loc);
        if (failed(start)) return failure();
        lower = lower ? Value(arith::MaxSIOp::create(builder, loc, lower, *start)) : *start;
        continue;
      }
      FailureOr<Value> count = materializeBoundCount(bound, builder, loc);
      if (failed(count)) return failure();
      upper = upper ? Value(arith::MinSIOp::create(builder, loc, upper, *count)) : *count;
    }
    if (!lower && !upper) continue;

    Value full        = arith::ConstantIndexOp::create(builder, loc, dim.size);
    Value lo          = lower ? Value(arith::MaxSIOp::create(builder, loc, zero, lower)) : Value();
    Value hi          = upper ? Value(arith::MinSIOp::create(builder, loc, upper, full)) : full;
    Value size        = arith::SubIOp::create(builder, loc, hi, lo ? lo : zero);
    size              = arith::MaxSIOp::create(builder, loc, zero, size);
    window.offsets[d] = lo;
    window.sizes[d]   = size;
  }
  return window;
}

FailureOr<AccessView> AccessAnalyzer::scale(AccessView value, ExprPtr factor, Location loc)
{
  if (value.base) return emitFailure(loc, "cannot scale a pointer");
  if (!factor) factor = ScalarExpr::cst(0);
  AccessView view;
  view.offset = value.offset ? ScalarExpr::mul(value.offset, factor) : nullptr;
  view.dims   = std::move(value.dims);
  for (AccessDim& dim : view.dims) {
    dim.start  = ScalarExpr::mul(dim.start, factor);
    dim.stride = ScalarExpr::mul(dim.stride, factor);
  }
  return view;
}

FailureOr<AccessView>
AccessAnalyzer::combineViews(AccessView lhs, AccessView rhs, bool subtract, Type resultType, Location loc)
{
  if (lhs.base && rhs.base) return emitFailure(loc, "cannot combine two base pointers");
  if (!lhs.dims.empty() && !rhs.dims.empty() && lhs.dims.size() != rhs.dims.size())
    return emitFailure(loc, "rank mismatch in address arithmetic");

  AccessView view;
  view.base   = lhs.base ? lhs.base : rhs.base;
  view.offset = subtract ? ScalarExpr::sub(lhs.offset, rhs.offset) : ScalarExpr::add(lhs.offset, rhs.offset);

  size_t rank = std::max(lhs.dims.size(), rhs.dims.size());
  view.dims.resize(rank);
  for (size_t i = 0; i < rank; ++i) {
    AccessDim left  = i < lhs.dims.size() ? lhs.dims[i] : AccessDim{};
    AccessDim right = i < rhs.dims.size() ? rhs.dims[i] : AccessDim{};
    if (left.size && right.size && left.size != right.size)
      return emitFailure(loc, "shape mismatch in address arithmetic");
    view.dims[i].start = subtract ? ScalarExpr::sub(left.start, right.start) : ScalarExpr::add(left.start, right.start);
    view.dims[i].stride =
      subtract ? ScalarExpr::sub(left.stride, right.stride) : ScalarExpr::add(left.stride, right.stride);
    view.dims[i].size = left.size ? left.size : right.size;
  }
  if (failed(view.normalize(resultType, loc))) return failure();
  return view;
}

FailureOr<AccessView> AccessAnalyzer::combineValues(Value lhs, Value rhs, bool subtract, Value result)
{
  auto left = buildValue(lhs);
  if (failed(left)) return failure();
  auto right = buildValue(rhs);
  if (failed(right)) return failure();
  return combineViews(std::move(*left), std::move(*right), subtract, result.getType(), result.getLoc());
}

FailureOr<AccessView> AccessAnalyzer::resolveIterArg(BlockArgument arg)
{
  Location loc = arg.getLoc();
  auto loop    = dyn_cast<scf::ForOp>(arg.getOwner()->getParentOp());
  if (!loop) return emitFailure(loc, "tensor block argument is not a loop iter_arg");

  unsigned argNumber = arg.getArgNumber();
  if (argNumber == 0 || argNumber > loop.getInitArgs().size())
    return emitFailure(loc, "loop induction variable used as a pointer");

  unsigned index = argNumber - 1;
  Value init     = loop.getInitArgs()[index];
  Value yielded  = cast<scf::YieldOp>(loop.getBody()->getTerminator()).getOperand(index);

  if (yielded == arg) return buildValue(init);

  Value delta;
  if (auto add = yielded.getDefiningOp<AddPtrOp>()) {
    if (add.getPtr() == arg)
      delta = add.getOffset();
    else
      return buildValue(yielded);
  } else if (auto add = yielded.getDefiningOp<arith::AddIOp>()) {
    if (add.getLhs() == arg)
      delta = add.getRhs();
    else if (add.getRhs() == arg)
      delta = add.getLhs();
    else
      return buildValue(yielded);
  } else {
    return buildValue(yielded);
  }

  auto step = buildValue(delta);
  if (failed(step)) return failure();
  if (step->base) return emitFailure(loc, "loop step carries a base pointer");

  unsigned ivId = loopId(loop);
  recordLoopIv(loop);
  bool stepDependsOnIv = dependsOnLoopIv(step->offset, ivId);
  for (const AccessDim& dim : step->dims) stepDependsOnIv |= dependsOnLoopIv(dim.start, ivId);
  if (stepDependsOnIv || !scalarFactorOf(*step)) {
    deferred_ = DeferredReason::DataDependentOffset;
    return failure();
  }

  auto initExpr = buildValue(init);
  if (failed(initExpr)) return failure();

  FailureOr<ExprPtr> lowerExpr = buildScalar(loop.getLowerBound());
  FailureOr<ExprPtr> stepExpr  = buildScalar(loop.getStep());
  if (failed(lowerExpr) || failed(stepExpr) || !*lowerExpr || !(*lowerExpr)->isConst() || !*stepExpr ||
      !(*stepExpr)->isConst() || (*stepExpr)->value <= 0) {
    deferred_ = DeferredReason::DataDependentOffset;
    return failure();
  }
  ExprPtr iv   = ScalarExpr::sym(SymKind::LoopIv, ivId);
  ExprPtr trip = ScalarExpr::bin(ScalarExpr::Kind::DivS, ScalarExpr::sub(iv, *lowerExpr), *stepExpr);
  AccessView view;
  view.base   = initExpr->base;
  view.offset = ScalarExpr::add(initExpr->offset, ScalarExpr::mul(trip, step->offset));

  size_t rank = std::max(initExpr->dims.size(), step->dims.size());
  view.dims.resize(rank);
  for (size_t i = 0; i < rank; ++i) {
    AccessDim base = i < initExpr->dims.size() ? initExpr->dims[i] : AccessDim{};
    AccessDim inc  = i < step->dims.size() ? step->dims[i] : AccessDim{};
    if (base.size && inc.size && base.size != inc.size)
      return emitFailure(loc, "shape mismatch across the loop-carried pointer");
    view.dims[i].start  = ScalarExpr::add(base.start, ScalarExpr::mul(trip, inc.start));
    view.dims[i].stride = ScalarExpr::add(base.stride, inc.stride);
    view.dims[i].size   = base.size ? base.size : inc.size;
  }

  if (failed(view.normalize(arg.getType(), loc))) return failure();
  if (!view.base) return emitFailure(loc, "loop-carried pointer has no base");
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildConstant(arith::ConstantOp op, ArrayRef<int64_t> shape)
{
  AccessView view;
  if (auto attr = dyn_cast<IntegerAttr>(op.getValue())) {
    view.offset = ScalarExpr::cst(attr.getInt());
  } else {
    auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
    if (!dense.isSplat()) return emitFailure(op.getLoc(), "non-splat constant tensor");
    if (!dense.getElementType().isIntOrIndex()) return emitFailure(op.getLoc(), "non-integer constant tensor");
    view.offset = ScalarExpr::cst(dense.getSplatValue<APInt>().getSExtValue());
  }
  view.dims = scalarDims(shape);
  if (failed(view.normalize(op.getType(), op.getLoc()))) return failure();
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildSplat(SplatOp op, ArrayRef<int64_t> shape)
{
  auto src = buildValue(op.getSrc());
  if (failed(src)) return failure();
  if (!src->dims.empty()) return emitFailure(op.getLoc(), "splat of a tensor");

  AccessView view;
  view.base   = src->base;
  view.offset = src->offset;
  view.dims   = scalarDims(shape);
  if (failed(view.normalize(op.getType(), op.getLoc()))) return failure();
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildMakeRange(MakeRangeOp op, ArrayRef<int64_t> shape)
{
  int64_t begin = op.getStartAttr().getInt();
  int64_t end   = op.getEndAttr().getInt();
  AccessView view;
  view.dims.push_back(AccessDim{ScalarExpr::cst(begin), shape.empty() ? end - begin : shape.front(), ScalarExpr::cst(1)}
  );
  if (failed(view.normalize(op.getType(), op.getLoc()))) return failure();
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildExpandDims(ExpandDimsOp op, ArrayRef<int64_t> shape)
{
  auto src = buildValue(op.getSrc());
  if (failed(src)) return failure();
  unsigned axis = op.getAxis();
  if (axis > src->dims.size()) return emitFailure(op.getLoc(), "expand_dims axis out of range");

  AccessView view = std::move(*src);
  view.dims.insert(
    view.dims.begin() + axis, AccessDim{ScalarExpr::cst(0), shape.empty() ? 1 : shape[axis], ScalarExpr::cst(0)}
  );
  if (failed(view.normalize(op.getType(), op.getLoc()))) return failure();
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildBroadcast(BroadcastOp op, ArrayRef<int64_t> shape)
{
  auto src = buildValue(op.getSrc());
  if (failed(src)) return failure();
  if (src->dims.size() != shape.size()) return emitFailure(op.getLoc(), "rank mismatch in broadcast");

  for (size_t d = 0; d < src->dims.size(); ++d) {
    if (src->dims[d].size == shape[d]) continue;
    if (src->dims[d].size != 1) return emitFailure(op.getLoc(), "broadcast changes a non-unit dimension");
    src->dims[d] = AccessDim{src->dims[d].start, shape[d], ScalarExpr::cst(0)};
  }
  return src;
}

FailureOr<AccessView> AccessAnalyzer::buildReshape(ReshapeOp op, ArrayRef<int64_t> shape)
{
  if (op.getAllowReorder()) return emitFailure(op.getLoc(), "reorder reshape in address expression");

  auto src = buildValue(op.getSrc());
  if (failed(src)) return failure();

  AccessView view;
  view.base   = src->base;
  view.offset = src->offset;

  size_t next      = 0;
  auto foldUnitDim = [&] {
    view.offset = ScalarExpr::add(view.offset, src->dims[next].start);
    ++next;
  };

  for (int64_t size : shape) {
    while (next < src->dims.size() && size != 1 && src->dims[next].size == 1) foldUnitDim();
    if (next < src->dims.size() && src->dims[next].size == size) {
      view.dims.push_back(src->dims[next++]);
    } else if (size == 1) {
      view.dims.push_back(AccessDim{ScalarExpr::cst(0), 1, ScalarExpr::cst(0)});
    } else {
      return emitFailure(op.getLoc(), "reshape changes the address layout");
    }
  }
  while (next < src->dims.size()) {
    if (src->dims[next].size != 1) return emitFailure(op.getLoc(), "reshape changes the address layout");
    foldUnitDim();
  }

  if (failed(view.normalize(op.getType(), op.getLoc()))) return failure();
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildMultiply(arith::MulIOp op)
{
  auto lhs = buildValue(op.getLhs());
  if (failed(lhs)) return failure();
  auto rhs = buildValue(op.getRhs());
  if (failed(rhs)) return failure();

  if (auto factor = scalarFactorOf(*lhs)) return scale(std::move(*rhs), *factor, op.getLoc());
  if (auto factor = scalarFactorOf(*rhs)) return scale(std::move(*lhs), *factor, op.getLoc());
  return emitFailure(op.getLoc(), "non-scalar multiplication");
}

FailureOr<AccessView> AccessAnalyzer::buildBlockArgument(BlockArgument arg)
{
  if (isa<triton::PointerType>(arg.getType())) {
    AccessView view;
    view.base = arg;
    return view;
  }
  if (isa<RankedTensorType>(arg.getType())) return resolveIterArg(arg);
  return buildScalarLeaf(arg);
}

FailureOr<AccessView> AccessAnalyzer::buildScalarLeaf(Value value)
{
  auto offset = buildScalar(value);
  if (failed(offset)) return failure();
  AccessView view;
  view.offset = std::move(*offset);
  return view;
}

FailureOr<AccessView> AccessAnalyzer::buildValue(Value value)
{
  if (!resolving_.insert(value).second) return emitFailure(value.getLoc(), "cyclic pointer expression");
  auto guard = llvm::scope_exit([&] { resolving_.erase(value); });

  Operation* def = value.getDefiningOp();
  if (!def) return buildBlockArgument(cast<BlockArgument>(value));

  SmallVector<int64_t> shape = shapeOf(value.getType());

  if (auto cst = dyn_cast<arith::ConstantOp>(def))
    if (isa<IntegerAttr, DenseElementsAttr>(cst.getValue())) return buildConstant(cst, shape);
  if (auto splat = dyn_cast<SplatOp>(def)) return buildSplat(splat, shape);
  if (auto range = dyn_cast<MakeRangeOp>(def)) return buildMakeRange(range, shape);
  if (auto expand = dyn_cast<ExpandDimsOp>(def)) return buildExpandDims(expand, shape);
  if (auto broadcast = dyn_cast<BroadcastOp>(def)) return buildBroadcast(broadcast, shape);
  if (auto reshape = dyn_cast<ReshapeOp>(def)) return buildReshape(reshape, shape);

  if (auto add = dyn_cast<AddPtrOp>(def))
    return combineValues(add.getPtr(), add.getOffset(), /*subtract=*/false, value);
  if (auto add = dyn_cast<arith::AddIOp>(def))
    return combineValues(add.getLhs(), add.getRhs(), /*subtract=*/false, value);
  if (auto sub = dyn_cast<arith::SubIOp>(def))
    return combineValues(sub.getLhs(), sub.getRhs(), /*subtract=*/true, value);
  if (auto mul = dyn_cast<arith::MulIOp>(def)) return buildMultiply(mul);

  if (auto bitcast = dyn_cast<BitcastOp>(def))
    if (isPointerLike(bitcast.getType()) && isPointerLike(bitcast.getSrc().getType()))
      return buildValue(bitcast.getSrc());

  if (Value src = integerCastSource(value)) return buildValue(src);

  if (isa<LoadOp, DescriptorLoadOp>(def)) {
    if (isPointerLike(value.getType())) return emitFailure(value.getLoc(), "pointer is loaded from memory");
    deferred_ = DeferredReason::DataDependentOffset;
    return failure();
  }

  if (shape.empty()) return buildScalarLeaf(value);

  return emitFailure(
    value.getLoc(), "unsupported value in address expression: '" + Twine(def->getName().getStringRef()) + "'"
  );
}

FailureOr<AccessMask> AccessAnalyzer::buildMaskImpl(Value value, size_t rank)
{
  if (rank == 0) return makeScalarMask(value);

  auto tensor = dyn_cast<RankedTensorType>(value.getType());
  if (!tensor || !tensor.getElementType().isInteger(1))
    return emitFailure(value.getLoc(), "mask is not a tensor of i1");

  Operation* def = value.getDefiningOp();
  if (!def) return emitFailure(value.getLoc(), "unsupported mask expression");
  if (auto cst = dyn_cast<arith::ConstantOp>(def)) return buildConstantMask(cst);
  if (auto splat = dyn_cast<SplatOp>(def)) return buildSplatMask(splat);
  if (auto andi = dyn_cast<arith::AndIOp>(def)) {
    auto lhs = buildMask(andi.getLhs(), rank);
    if (failed(lhs)) return failure();
    auto rhs = buildMask(andi.getRhs(), rank);
    if (failed(rhs)) return failure();

    AccessMask mask;
    mask.dimBounds.resize(rank);
    for (size_t d = 0; d < rank; ++d) {
      mask.dimBounds[d].append(lhs->dimBounds[d]);
      mask.dimBounds[d].append(rhs->dimBounds[d]);
    }
    if (lhs->kind == MaskKind::ProvenFalse || rhs->kind == MaskKind::ProvenFalse)
      mask.kind = MaskKind::ProvenFalse;
    else if (lhs->kind == MaskKind::ProvenTrue && rhs->kind == MaskKind::ProvenTrue)
      mask.kind = MaskKind::ProvenTrue;
    else
      mask.kind = MaskKind::Box;
    return mask;
  }
  if (auto cmp = dyn_cast<arith::CmpIOp>(def)) return buildCompareMask(cmp, rank);
  if (auto broadcast = dyn_cast<BroadcastOp>(def)) return buildBroadcastMask(broadcast, rank);
  if (auto expand = dyn_cast<ExpandDimsOp>(def)) return buildExpandDimsMask(expand, rank);

  return emitFailure(value.getLoc(), "unsupported mask expression '" + Twine(def->getName().getStringRef()) + "'");
}

FailureOr<AccessMask> AccessAnalyzer::buildMask(Value value, size_t rank)
{
  auto mask = buildMaskImpl(value, rank);
  if (failed(mask)) return failure();
  if (mask->dimBounds.size() < rank) mask->dimBounds.resize(rank);
  return mask;
}

FailureOr<AccessMask> AccessAnalyzer::buildConstantMask(arith::ConstantOp op)
{
  auto dense = dyn_cast<DenseElementsAttr>(op.getValue());
  if (!dense || !dense.isSplat()) return emitFailure(op.getLoc(), "mask is not a splat constant");
  return AccessMask::uniform(dense.getSplatValue<APInt>().isOne());
}

FailureOr<AccessMask> AccessAnalyzer::buildSplatMask(SplatOp op)
{
  bool truth = false;
  if (!getConstBool(op.getSrc(), truth)) return emitFailure(op.getLoc(), "dynamic scalar splat mask");
  return AccessMask::uniform(truth);
}

FailureOr<AccessMask> AccessAnalyzer::buildCompareMask(arith::CmpIOp op, size_t rank)
{
  Location loc   = op.getLoc();
  auto predicate = classifyPredicate(op.getPredicate());
  if (!predicate) return emitFailure(loc, "unsupported comparison predicate");

  auto lhs = buildValue(op.getLhs());
  if (failed(lhs)) return failure();
  auto rhs = buildValue(op.getRhs());
  if (failed(rhs)) return failure();
  if (lhs->base || rhs->base) return emitFailure(loc, "comparison on pointers");

  if (predicate->isUnsigned) {
    Interval lhsRange = rangeOfValue(lhs->offset, lhs->dims, bounds_);
    Interval rhsRange = rangeOfValue(rhs->offset, rhs->dims, bounds_);
    if (!lhsRange.hasLo || lhsRange.lo < 0 || !rhsRange.hasLo || rhsRange.lo < 0)
      return emitFailure(loc, "unsigned comparison with possibly negative operands");
  }

  auto diff = predicate->swap
                ? combineViews(std::move(*rhs), std::move(*lhs), /*subtract=*/true, op.getResult().getType(), loc)
                : combineViews(std::move(*lhs), std::move(*rhs), /*subtract=*/true, op.getResult().getType(), loc);
  if (failed(diff)) return failure();

  SmallVector<size_t> varying;
  for (size_t d = 0; d < diff->dims.size(); ++d) {
    std::optional<int64_t> stride = constValue(diff->dims[d].stride);
    if (!stride) return emitFailure(loc, "mask varies along a dimension with a run-time stride");
    if (*stride != 0) varying.push_back(d);
  }

  if (varying.empty()) {
    auto folded = foldConstantComparison(*diff, predicate->strict, bounds_);
    if (!folded) return emitFailure(loc, "comparison does not constrain an index");
    return AccessMask::uniform(*folded);
  }
  if (varying.size() > 1) return emitFailure(loc, "mask couples several dimensions");

  size_t dimIndex = varying.front();

  ExprPtr offset = diff->offset;
  for (size_t d = 0; d < diff->dims.size(); ++d) {
    if (d == dimIndex) continue;
    offset = ScalarExpr::add(offset, diff->dims[d].start);
  }
  offset = ScalarExpr::add(offset, diff->dims[dimIndex].start);

  int64_t stride = *constValue(diff->dims[dimIndex].stride);
  bool lower     = stride < 0;
  if (lower) {
    offset = ScalarExpr::neg(offset);
    stride = -stride;
  }

  AccessMask mask;
  mask.kind = MaskKind::Box;
  mask.dimBounds.resize(rank);
  mask.dimBounds[dimIndex].push_back(LinearBound{offset, ScalarExpr::cst(stride), predicate->strict, lower});
  return mask;
}

FailureOr<AccessMask> AccessAnalyzer::buildBroadcastMask(BroadcastOp op, size_t rank)
{
  auto src = buildMask(op.getSrc(), rank);
  if (failed(src)) return failure();

  auto srcType = dyn_cast<RankedTensorType>(op.getSrc().getType());
  if (!srcType || srcType.getShape().size() != rank) return emitFailure(op.getLoc(), "rank mismatch in mask broadcast");

  auto resultType = cast<RankedTensorType>(op.getType());
  for (size_t d = 0; d < rank; ++d)
    if (srcType.getShape()[d] != resultType.getShape()[d]) src->dimBounds[d].clear();
  return src;
}

FailureOr<AccessMask> AccessAnalyzer::buildExpandDimsMask(ExpandDimsOp op, size_t rank)
{
  auto src = buildMask(op.getSrc(), rank - 1);
  if (failed(src)) return failure();
  unsigned axis = op.getAxis();
  if (axis > src->dimBounds.size()) return emitFailure(op.getLoc(), "expand_dims axis out of range in mask");

  src->dimBounds.insert(src->dimBounds.begin() + axis, SmallVector<LinearBound>{});
  return src;
}

void AccessAnalyzer::classifyMask(AccessMask& mask, ArrayRef<int64_t> sizes)
{
  if (mask.kind != MaskKind::Box) return;

  bool allTrue  = true;
  bool anyFalse = false;
  for (size_t d = 0; d < mask.dimBounds.size(); ++d) {
    int64_t size = d < sizes.size() ? sizes[d] : 1;
    if (size <= 0) continue;
    for (const LinearBound& bound : mask.dimBounds[d]) {
      bool holds = false;
      bool fails = false;
      evaluateBound(bound, size, bounds_, holds, fails);
      if (!holds) allTrue = false;
      if (fails) anyFalse = true;
    }
  }
  mask.kind = anyFalse ? MaskKind::ProvenFalse : allTrue ? MaskKind::ProvenTrue : MaskKind::Box;
}

FailureOr<AccessInfo> AccessAnalyzer::analyzeAccess(Value ptr, Value mask, bool isLoad, Location loc)
{
  auto view = buildValue(ptr);
  if (failed(view)) {
    if (deferred_ != DeferredReason::None) return AccessInfo::makeDeferred(deferred_, isLoad);
    return failure();
  }
  if (!view->base || !isa<BlockArgument>(view->base)) return emitFailure(loc, "base pointer is not a kernel argument");

  auto baseType = dyn_cast<triton::PointerType>(view->base.getType());
  if (!baseType) return emitFailure(loc, "base is not a scalar pointer");

  AccessInfo info;
  info.isLoad    = isLoad;
  info.elemBytes = elementByteWidth(baseType.getPointeeType());
  info.view      = std::move(*view);
  if (failed(info.view.normalize(ptr.getType(), loc))) return failure();

  SmallVector<int64_t> sizes = shapeOf(ptr.getType());
  if (mask) {
    auto builtMask = buildMask(mask, sizes.size());
    if (failed(builtMask)) {
      if (deferred_ != DeferredReason::None) return AccessInfo::makeDeferred(deferred_, isLoad);
      return failure();
    }
    info.mask = std::move(*builtMask);
  }
  classifyMask(info.mask, sizes);

  for (const AccessDim& dim : info.view.dims) {
    std::optional<int64_t> stride = constValue(dim.stride);
    if (stride && *stride < 0) {
      info.deferred = DeferredReason::NegativeStride;
      break;
    }
  }
  return info;
}

FailureOr<AccessInfo> AccessAnalyzer::analyze(Operation* op)
{
  deferred_ = DeferredReason::None;
  if (auto info = deferredAccess(op)) return *info;

  if (auto load = dyn_cast<LoadOp>(op))
    return analyzeAccess(load.getPtr(), load.getMask(), /*isLoad=*/true, op->getLoc());
  if (auto store = dyn_cast<StoreOp>(op))
    return analyzeAccess(store.getPtr(), store.getMask(), /*isLoad=*/false, op->getLoc());
  return emitFailure(op->getLoc(), "not a memory operation");
}

} // namespace triton
} // namespace mlir
