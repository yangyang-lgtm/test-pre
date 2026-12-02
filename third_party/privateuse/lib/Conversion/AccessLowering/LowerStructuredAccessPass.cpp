#include "privateuse/Analysis/AccessAnalysis.h"
#include "privateuse/Conversion/AccessLowering/Passes.h"
#include "privateuse/Utils/Constants.h"
#include "privateuse/Utils/Utils.h"
#include "privateuse/Utils/Utils.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Visitors.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <algorithm>
#include <limits>

#define GEN_PASS_DECL_LOWERSTRUCTUREDACCESS
#define GEN_PASS_DEF_LOWERSTRUCTUREDACCESS
#include "privateuse/Conversion/AccessLowering/Passes.h.inc"

using namespace mlir;
using namespace mlir::triton;

namespace {

Type getAccessPointerType(Operation* op)
{
  Value ptr;
  if (auto load = dyn_cast<LoadOp>(op)) {
    if (load.getIsVolatile()) return {};
    ptr = load.getPtr();
  } else if (auto store = dyn_cast<StoreOp>(op)) {
    if (store.getIgnoreCta()) return {};
    ptr = store.getPtr();
  } else {
    return {};
  }
  if (auto tensor = dyn_cast<RankedTensorType>(ptr.getType())) {
    if (tensor.getRank() == 0) return {};
    if (!isa<triton::PointerType>(tensor.getElementType())) return {};
    return tensor;
  }
  if (isa<triton::PointerType>(ptr.getType())) return ptr.getType();
  return {};
}

int64_t floorDiv(int64_t lhs, int64_t rhs)
{
  int64_t quotient = lhs / rhs;
  if (lhs % rhs != 0 && (lhs < 0) != (rhs < 0)) --quotient;
  return quotient;
}

int64_t ceilDiv(int64_t lhs, int64_t rhs)
{
  int64_t quotient = lhs / rhs;
  if (lhs % rhs != 0 && (lhs < 0) == (rhs < 0)) ++quotient;
  return quotient;
}

Injectivity maskWindowInjectivity(const AccessInfo& info)
{
  if (info.mask.kind == MaskKind::None || info.mask.kind == MaskKind::ProvenTrue) return Injectivity::Unknown;

  AccessView window = info.view;
  for (auto [d, dim] : llvm::enumerate(window.dims)) {
    for (const LinearBound& bound : info.mask.dimBounds[d]) {
      if (bound.lower) continue;
      if (!bound.offset || !bound.offset->isConst() || bound.offset->value == std::numeric_limits<int64_t>::min())
        return Injectivity::Unknown;
      if (!bound.stride || !bound.stride->isConst() || bound.stride->value == 0) return Injectivity::Unknown;
      int64_t limit = -bound.offset->value;
      if (!bound.strict && limit == std::numeric_limits<int64_t>::max()) return Injectivity::Unknown;
      int64_t count =
        bound.strict ? ceilDiv(limit, bound.stride->value) : floorDiv(limit, bound.stride->value) + 1;
      dim.size = std::min(dim.size, std::max<int64_t>(count, 0));
    }
  }
  return window.injectivity();
}

bool isLowerable(const AccessInfo& info, Type pointerType, Operation* op, triton::FuncOp func)
{
  if (info.deferred != DeferredReason::None) return false;
  if (info.mask.kind == MaskKind::ScalarDynamic || info.mask.kind == MaskKind::ProvenFalse) return false;
  if (isa<StoreOp>(op)) {
    if (info.view.injectivity() == Injectivity::Disproven && maskWindowInjectivity(info) != Injectivity::Proven)
      return false;
  }
  auto base = dyn_cast<BlockArgument>(info.view.base);
  if (!base || base.getOwner() != &func.getBody().front()) return false;
  auto baseType = dyn_cast<triton::PointerType>(base.getType());
  if (!baseType) return false;
  auto accessType = cast<triton::PointerType>(
    isa<RankedTensorType>(pointerType) ? cast<RankedTensorType>(pointerType).getElementType() : pointerType
  );
  auto pointee = accessType.getPointeeType();
  if (storageElementType(pointee) != pointee) return false;
  return storageElementType(baseType.getPointeeType()) == storageElementType(pointee);
}

MemRefType sramBufferType(RankedTensorType tensorType, OpBuilder& builder)
{
  return MemRefType::get(
    tensorType.getShape(), tensorType.getElementType(), MemRefLayoutAttrInterface(),
    builder.getI64IntegerAttr(kSramSpace)
  );
}

class AccessLowering
{
public:
  AccessLowering(triton::FuncOp func, ModuleOp module) : func_(func), analyzer_(module) {}

  LogicalResult run()
  {
    if (!collectInfos()) return success();
    for (const auto& [op, info] : infos_)
      if (failed(lowerAccess(op, info))) return failure();
    return success();
  }

private:
  bool collectInfos()
  {
    ScopedDiagnosticHandler handler(func_->getContext(), [](Diagnostic&) {});

    size_t count = infos_.size();
    func_.walk([&](Operation* op) {
      auto pointerType = getAccessPointerType(op);
      if (!pointerType) return;

      FailureOr<AccessInfo> info = analyzer_.analyze(op);
      if (failed(info) || !isLowerable(*info, pointerType, op, func_)) return;
      infos_.try_emplace(op, std::move(*info));
    });
    return infos_.size() != count;
  }

  Value materializeBase(const AccessInfo& info, Type pointee, OpBuilder& builder, Location loc)
  {
    auto tokenType = MemRefType::get({ShapedType::kDynamic}, pointee);
    return UnrealizedConversionCastOp::create(builder, loc, tokenType, info.view.base).getResult(0);
  }

  FailureOr<Value> materializeView(
    OpBuilder& builder, Location loc, const AccessInfo& info, Type pointee, const MaskWindow* window = nullptr
  )
  {
    Value base = materializeBase(info, pointee, builder, loc);

    ExprPtr total = info.view.offset;
    SmallVector<int64_t> sizes;
    SmallVector<int64_t> strides;
    SmallVector<OpFoldResult> sizeAttrs;
    SmallVector<OpFoldResult> strideAttrs;
    SmallVector<Value> strideValues;
    for (auto [d, dim] : llvm::enumerate(info.view.dims)) {
      total      = ScalarExpr::add(std::move(total), dim.start);
      Value size = window ? window->sizes[d] : Value();
      sizes.push_back(size ? ShapedType::kDynamic : dim.size);
      sizeAttrs.push_back(size ? OpFoldResult(size) : OpFoldResult(builder.getIndexAttr(dim.size)));
      if (!dim.stride || dim.stride->isConst()) {
        int64_t stride = dim.stride ? dim.stride->value : 0;
        strides.push_back(stride);
        strideAttrs.push_back(builder.getIndexAttr(stride));
        strideValues.push_back({});
        continue;
      }
      FailureOr<Value> stride = analyzer_.materializeIndex(dim.stride, builder, loc);
      if (failed(stride)) return failure();
      strides.push_back(ShapedType::kDynamic);
      strideAttrs.push_back(*stride);
      strideValues.push_back(*stride);
    }

    FailureOr<Value> offset = analyzer_.materializeIndex(total, builder, loc);
    if (failed(offset)) return failure();

    Value origin = *offset;
    if (window) {
      for (auto [d, dim] : llvm::enumerate(info.view.dims)) {
        Value lower = window->offsets[d];
        if (!lower) continue;
        Value stride = strideValues[d];
        if (!stride) stride = arith::ConstantIndexOp::create(builder, loc, dim.stride ? dim.stride->value : 0);
        Value shift = arith::MulIOp::create(builder, loc, lower, stride);
        origin      = arith::AddIOp::create(builder, loc, origin, shift);
      }
    }

    auto layout   = StridedLayoutAttr::get(builder.getContext(), ShapedType::kDynamic, strides);
    auto viewType = MemRefType::get(sizes, pointee, layout);
    return memref::ReinterpretCastOp::create(builder, loc, viewType, base, origin, sizeAttrs, strideAttrs).getResult();
  }

  LogicalResult lowerScalarLoad(LoadOp load, const AccessInfo& info)
  {
    OpBuilder builder(load);
    Location loc            = load.getLoc();
    Value base              = materializeBase(info, load.getType(), builder, loc);
    FailureOr<Value> offset = analyzer_.materializeIndex(info.view.offset, builder, loc);
    if (failed(offset)) return failure();

    Value value = memref::LoadOp::create(builder, loc, base, *offset);
    load.replaceAllUsesWith(value);
    load->erase();
    return success();
  }

  LogicalResult lowerScalarStore(StoreOp store, const AccessInfo& info)
  {
    OpBuilder builder(store);
    Location loc            = store.getLoc();
    Value base              = materializeBase(info, store.getValue().getType(), builder, loc);
    FailureOr<Value> offset = analyzer_.materializeIndex(info.view.offset, builder, loc);
    if (failed(offset)) return failure();

    memref::StoreOp::create(builder, loc, store.getValue(), base, *offset);
    store->erase();
    return success();
  }

  LogicalResult lowerLoad(LoadOp load, const AccessInfo& info)
  {
    auto tensorType = dyn_cast<RankedTensorType>(load.getType());
    if (!tensorType) return lowerScalarLoad(load, info);

    OpBuilder builder(load);
    Location loc = load.getLoc();
    bool masked  = info.mask.kind != MaskKind::None && info.mask.kind != MaskKind::ProvenTrue;
    MaskWindow window;
    if (masked) {
      FailureOr<MaskWindow> materialized = analyzer_.materializeMaskWindow(info, builder, loc);
      if (failed(materialized)) return failure();
      window = std::move(*materialized);
    }

    Type elementType      = tensorType.getElementType();
    FailureOr<Value> view = materializeView(builder, loc, info, elementType, masked ? &window : nullptr);
    if (failed(view)) return failure();

    Value buf = memref::AllocOp::create(
      builder, loc, sramBufferType(tensorType, builder), builder.getI64IntegerAttr(kDefaultAlignment)
    );
    Value dst = buf;
    if (masked) {
      Value fillValue = triton::maskedFillValue(load, elementType, builder, loc);
      if (!fillValue) return failure();
      Value anyPartial = arith::ConstantOp::create(builder, loc, builder.getBoolAttr(false));
      for (auto [d, dimSize] : llvm::enumerate(tensorType.getShape())) {
        if (!window.sizes[d]) continue;
        Value full = arith::ConstantIndexOp::create(builder, loc, dimSize);
        Value cmp  = arith::CmpIOp::create(builder, loc, arith::CmpIPredicate::slt, window.sizes[d], full);
        anyPartial = arith::OrIOp::create(builder, loc, anyPartial, cmp);
      }
      scf::IfOp::create(builder, loc, anyPartial, [&](OpBuilder& b, Location l) {
        linalg::FillOp::create(b, l, ValueRange{fillValue}, ValueRange{buf});
        scf::YieldOp::create(b, l);
      });
      dst = createBufferWindow(builder, loc, buf, tensorType.getShape(), window.offsets, window.sizes);
    }
    memref::CopyOp::create(builder, loc, *view, dst);
    Value tensor =
      bufferization::ToTensorOp::create(builder, loc, tensorType, buf, /*restrict=*/true, /*writable=*/true);
    load.getResult().replaceAllUsesWith(tensor);
    load->erase();
    return success();
  }

  LogicalResult lowerStore(StoreOp store, const AccessInfo& info)
  {
    auto tensorType = dyn_cast<RankedTensorType>(store.getValue().getType());
    if (!tensorType) return lowerScalarStore(store, info);

    OpBuilder builder(store);
    Location loc = store.getLoc();
    bool masked  = info.mask.kind != MaskKind::None && info.mask.kind != MaskKind::ProvenTrue;
    MaskWindow window;
    if (masked) {
      FailureOr<MaskWindow> materialized = analyzer_.materializeMaskWindow(info, builder, loc);
      if (failed(materialized)) return failure();
      window = std::move(*materialized);
    }

    FailureOr<Value> view =
      materializeView(builder, loc, info, tensorType.getElementType(), masked ? &window : nullptr);
    if (failed(view)) return failure();

    Value buf = bufferization::ToBufferOp::create(
      builder, loc, sramBufferType(tensorType, builder), store.getValue(), /*read_only=*/true
    );
    Value src =
      masked ? createBufferWindow(builder, loc, buf, tensorType.getShape(), window.offsets, window.sizes) : buf;
    memref::CopyOp::create(builder, loc, src, *view);
    store->erase();
    return success();
  }

  LogicalResult lowerAccess(Operation* op, const AccessInfo& info)
  {
    if (auto load = dyn_cast<LoadOp>(op)) return lowerLoad(load, info);
    return lowerStore(cast<StoreOp>(op), info);
  }

  triton::FuncOp func_;
  AccessAnalyzer analyzer_;
  llvm::DenseMap<Operation*, AccessInfo> infos_;
};

struct LowerStructuredAccessPass : public ::impl::LowerStructuredAccessBase<LowerStructuredAccessPass>
{
  using LowerStructuredAccessBase::LowerStructuredAccessBase;

  void getDependentDialects(DialectRegistry& registry) const override
  {
    // clang-format off
    registry.insert<
      arith::ArithDialect,
      bufferization::BufferizationDialect,
      linalg::LinalgDialect,
      memref::MemRefDialect,
      scf::SCFDialect,
      tensor::TensorDialect
    >();
    // clang-format on
  }

  void runOnOperation() override
  {
    ModuleOp module = getOperation();
    if (module.walk([](triton::CallOp) { return WalkResult::interrupt(); }).wasInterrupted()) return;

    SmallVector<triton::FuncOp> functions;
    module.walk([&](triton::FuncOp func) { functions.push_back(func); });

    for (triton::FuncOp func : functions) {
      if (func.isExternal()) continue;
      if (failed(AccessLowering(func, module).run())) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createLowerStructuredAccessPass()
{
  return std::make_unique<LowerStructuredAccessPass>();
}
