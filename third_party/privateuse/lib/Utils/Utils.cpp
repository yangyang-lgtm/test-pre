#include "privateuse/Utils/Utils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

namespace mlir {
namespace triton {
bool isPtrTypeLike(Type t)
{
  if (auto tensorType = dyn_cast<RankedTensorType>(t)) {
    return isa<triton::PointerType>(tensorType.getElementType());
  }
  return isa<triton::PointerType>(t);
}

Type storageElementType(Type element)
{
  if (element.isInteger(1)) return IntegerType::get(element.getContext(), 8);
  return element;
}

Value maskedFillValue(LoadOp load, Type elementType, OpBuilder& builder, Location loc)
{
  Value other = load.getOther();
  if (!other) return arith::ConstantOp::create(builder, loc, elementType, builder.getZeroAttr(elementType));
  if (auto splat = other.getDefiningOp<SplatOp>()) return splat.getSrc();
  if (auto cst = other.getDefiningOp<arith::ConstantOp>())
    if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue()); dense && dense.isSplat())
      return arith::ConstantOp::create(builder, loc, elementType, dense.getSplatValue<TypedAttr>());
  load.emitError("masked load with non-splat 'other' is unsupported");
  return {};
}

Value createBufferWindow(
  OpBuilder& builder, Location loc, Value buf, ArrayRef<int64_t> shape, ArrayRef<Value> offsets, ArrayRef<Value> sizes
)
{
  SmallVector<OpFoldResult> offsetAttrs;
  SmallVector<OpFoldResult> sizeAttrs;
  SmallVector<OpFoldResult> strides;
  for (auto [d, dimSize] : llvm::enumerate(shape)) {
    Value offset = d < offsets.size() ? offsets[d] : Value();
    Value size   = d < sizes.size() ? sizes[d] : Value();
    offsetAttrs.push_back(offset ? OpFoldResult(offset) : OpFoldResult(builder.getIndexAttr(0)));
    sizeAttrs.push_back(size ? OpFoldResult(size) : OpFoldResult(builder.getIndexAttr(dimSize)));
    strides.push_back(builder.getIndexAttr(1));
  }
  return memref::SubViewOp::create(builder, loc, buf, offsetAttrs, sizeAttrs, strides);
}

void runWithRestore(Operation* op, llvm::function_ref<void()> body, bool logError)
{
  Operation* snapshot = op->clone();
  try {
    body();
  } catch (const RewriteError& error) {
    Block* block = op->getBlock();
    if (!block) {
      if (logError) llvm::errs() << "[privateuse-restore] " << error.what() << " (operation is not in a block)\n";
      snapshot->destroy();
      return;
    }
    block->getOperations().insert(op->getIterator(), snapshot);
    op->replaceAllUsesWith(snapshot);
    op->erase();
    if (logError) llvm::errs() << "[privateuse-restore] " << error.what() << '\n';
    return;
  }
  snapshot->destroy();
}
}

}
