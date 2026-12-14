#include "privateuse/Transform/OutlineLinalgOps/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "privateuse/Utils/Constants.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/Hashing.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#define GEN_PASS_DEF_DEDUPEOUTLINEDFUNCS
#include "privateuse/Transform/OutlineLinalgOps/Passes.h.inc"

using namespace mlir;
using namespace mlir::triton;

namespace {

llvm::hash_code hashOutlinedFunction(func::FuncOp func)
{
  auto hashValue       = [](Value value) { return hash_value(value.getType()); };
  llvm::hash_code hash = hash_value(func.getFunctionType());
  func.getBody().walk([&](Operation* op) {
    auto opHash = OperationEquivalence::computeHash(op, hashValue, hashValue, OperationEquivalence::IgnoreLocations);
    hash        = llvm::hash_combine(hash, opHash);
  });
  return hash;
}

bool sameOutlinedFunction(func::FuncOp lhs, func::FuncOp rhs)
{
  if (lhs.getFunctionType() != rhs.getFunctionType()) return false;
  if (lhs->getRawDictionaryAttrs() != rhs->getRawDictionaryAttrs()) return false;

  Block* lhsEntry = &lhs.getBody().front();
  Block* rhsEntry = &rhs.getBody().front();
  DenseMap<Value, Value> equivalent;
  for (auto [lhsArg, rhsArg] : llvm::zip(lhsEntry->getArguments(), rhsEntry->getArguments()))
    equivalent[rhsArg] = lhsArg;

  return llvm::all_of_zip(*lhsEntry, *rhsEntry, [&](Operation& lhsOp, Operation& rhsOp) {
    return OperationEquivalence::isEquivalentTo(
      &lhsOp, &rhsOp, [&](Value lhsValue, Value rhsValue) { return success(equivalent.lookup(rhsValue) == lhsValue); },
      [&](Value lhsValue, Value rhsValue) { equivalent[rhsValue] = lhsValue; }, OperationEquivalence::IgnoreLocations
    );
  });
}

struct DedupeOutlinedFuncsPass : public ::impl::DedupeOutlinedFuncsBase<DedupeOutlinedFuncsPass>
{
  void runOnOperation() override
  {
    ModuleOp module = getOperation();

    SmallVector<func::FuncOp> outlined;
    for (func::FuncOp func : module.getOps<func::FuncOp>())
      if (func->hasAttr(triton::kOutlinedAttr)) outlined.push_back(func);

    DenseMap<size_t, SmallVector<func::FuncOp>> kept;
    for (func::FuncOp func : outlined) {
      SmallVector<func::FuncOp>& bucket = kept[hashOutlinedFunction(func)];

      func::FuncOp canonical;
      for (func::FuncOp candidate : bucket) {
        if (sameOutlinedFunction(candidate, func)) {
          canonical = candidate;
          break;
        }
      }
      if (!canonical) {
        bucket.push_back(func);
        continue;
      }

      if (failed(SymbolTable::replaceAllSymbolUses(func.getSymNameAttr(), canonical.getSymNameAttr(), module))) {
        func.emitError("the uses of the outlined function could not be redirected");
        return signalPassFailure();
      }
      func.erase();
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createDedupeOutlinedFuncsPass()
{
  return std::make_unique<DedupeOutlinedFuncsPass>();
}
