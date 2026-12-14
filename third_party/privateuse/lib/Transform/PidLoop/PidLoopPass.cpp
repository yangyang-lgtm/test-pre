#include "privateuse/Transform/PidLoop/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "privateuse/Dialect/PUMem/IR/PUMemDialect.h"
#include "privateuse/Utils/Constants.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <array>

#define GEN_PASS_DECL_PIDLOOP
#include "privateuse/Transform/PidLoop/Passes.h.inc"

#define GEN_PASS_DEF_PIDLOOP
#include "privateuse/Transform/PidLoop/Passes.h.inc"

using namespace mlir;
using namespace mlir::triton;

namespace {

struct PidLoopPass : public ::impl::PidLoopBase<PidLoopPass>
{
  using PidLoopBase::PidLoopBase;

  PidLoopPass(int64_t numPids) { this->numPids = numPids; }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    // clang-format off
    registry.insert<
      arith::ArithDialect,
      scf::SCFDialect,
      pumem::PUMemDialect,
      triton::TritonDialect
    >();
    // clang-format on
  }

  void runOnOperation() override
  {
    ModuleOp module = getOperation();
    int64_t threads = numPids.getValue();
    if (threads <= 0) {
      module.emitError("pid-loop: num-pids must be positive, got ") << threads;
      return signalPassFailure();
    }

    for (Operation& op : module.getBody()->getOperations()) {
      auto func = dyn_cast<FunctionOpInterface>(&op);
      if (!func || func.isExternal()) continue;
      if (SymbolTable::getSymbolVisibility(func.getOperation()) != SymbolTable::Visibility::Public) continue;
      if (failed(rewriteKernel(func, threads))) return signalPassFailure();
    }
  }

private:
  LogicalResult rewriteKernel(FunctionOpInterface func, int64_t threads)
  {
    if (!func.getFunctionBody().hasOneBlock() || !func.getResultTypes().empty())
      return func.emitError("pid-loop: expected a single-block kernel without results");

    std::array<int64_t, kNumAxes> gridArgs = {-1, -1, -1};
    for (unsigned i = 0; i < func.getNumArguments(); ++i) {
      auto attr = func.getArgAttrOfType<StringAttr>(i, kNumGridAttr);
      if (!attr) continue;
      if (attr.getValue() == kNumGridX)
        gridArgs[0] = i;
      else if (attr.getValue() == kNumGridY)
        gridArgs[1] = i;
      else if (attr.getValue() == kNumGridZ)
        gridArgs[2] = i;
    }
    if (gridArgs[0] < 0) return success();

    std::array<SmallVector<GetProgramIdOp>, kNumAxes> pidOps;
    func.walk([&](GetProgramIdOp op) {
      int64_t axis = static_cast<int64_t>(op.getAxis());
      if (axis >= 0 && axis < kNumAxes) pidOps[axis].push_back(op);
    });

    Block& body = func.getFunctionBody().front();
    SmallVector<Operation*> bodyOps;
    for (Operation& op : body.without_terminator()) bodyOps.push_back(&op);

    Location loc = func.getLoc();
    OpBuilder builder(func.getContext());
    builder.setInsertionPointToStart(&body);

    auto indexOfArg = [&](int64_t index, Value fallback) -> Value {
      if (index < 0) return fallback;
      Value arg = body.getArgument(index);
      if (isa<IndexType>(arg.getType())) return arg;
      return arith::IndexCastOp::create(builder, loc, builder.getIndexType(), arg);
    };

    Value one   = arith::ConstantIndexOp::create(builder, loc, 1);
    Value nx    = indexOfArg(gridArgs[0], one);
    Value ny    = indexOfArg(gridArgs[1], one);
    Value nz    = indexOfArg(gridArgs[2], one);
    Value plane = arith::MulIOp::create(builder, loc, nx, ny);
    Value total = arith::MulIOp::create(builder, loc, plane, nz);
    Value step  = arith::ConstantIndexOp::create(builder, loc, threads);

    Value tid       = pumem::GetPhysicalIdOp::create(builder, loc, builder.getIndexType());
    auto loop       = scf::ForOp::create(builder, loc, tid, total, step);
    Block* loopBody = loop.getBody();
    OpBuilder bodyBuilder(loopBody, loopBody->begin());
    Value linear = loop.getInductionVar();

    Value x = arith::RemSIOp::create(bodyBuilder, loc, linear, nx);
    Value q = arith::DivSIOp::create(bodyBuilder, loc, linear, nx);
    Value y = arith::RemSIOp::create(bodyBuilder, loc, q, ny);
    Value z = arith::DivSIOp::create(bodyBuilder, loc, q, ny);

    Operation* yield = loopBody->getTerminator();
    for (Operation* op : bodyOps) op->moveBefore(yield);

    std::array<Value, kNumAxes> pidValues = {x, y, z};
    for (int axis = 0; axis < kNumAxes; ++axis) {
      for (GetProgramIdOp op : pidOps[axis]) {
        Value value = pidValues[axis];
        if (op.getType() != value.getType()) {
          OpBuilder castBuilder(op);
          value = arith::IndexCastOp::create(castBuilder, loc, op.getType(), value);
        }
        op.replaceAllUsesWith(value);
        op.erase();
      }
    }
    return success();
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createPidLoopPass(int64_t numPids)
{
  return std::make_unique<PidLoopPass>(numPids);
}
