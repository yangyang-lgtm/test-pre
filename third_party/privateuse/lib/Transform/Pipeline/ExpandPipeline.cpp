#include "privateuse/Transform/Pipeline/Passes.h"

#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"

#define GEN_PASS_DEF_EXPANDPIPELINE
#include "privateuse/Transform/Pipeline/Passes.h.inc"

using namespace mlir;
using namespace mlir::pipeline;

namespace {

void cloneBody(Block& source, OpBuilder& builder, IRMapping& map)
{
  for (Operation& op : source.without_terminator()) builder.clone(op, map);
}

void expandPipeline(SoftwarePipelineOp op)
{
  OpBuilder b(op);
  Location loc     = op.getLoc();
  int64_t depth    = cast<MBufType>(op.getBuffers().front().getType()).getDepth();
  int64_t distance = op.getDistanceAttr() ? op.getDistanceAttr().getInt() : depth - 1;
  Value lb         = op.getLowerBound();
  Value ub         = op.getUpperBound();
  Value step       = op.getStep();
  Value c0         = arith::ConstantIndexOp::create(b, loc, 0);
  Value c1         = arith::ConstantIndexOp::create(b, loc, 1);
  Value span       = arith::SubIOp::create(b, loc, ub, lb);
  Value trip       = arith::CeilDivSIOp::create(b, loc, span, step);

  auto ivAt = [&](OpBuilder& nb, Value t) {
    return arith::AddIOp::create(nb, loc, lb, arith::MulIOp::create(nb, loc, t, step));
  };

  for (int64_t t = 0; t < distance; ++t) {
    Value tVal = arith::ConstantIndexOp::create(b, loc, t);
    Value cond = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, tVal, trip);
    scf::IfOp::create(b, loc, cond, [&](OpBuilder& pb, Location) {
      IRMapping map;
      map.map(op.getFetchBlock()->getArgument(0), tVal);
      map.map(op.getFetchBlock()->getArgument(1), ivAt(pb, tVal));
      cloneBody(*op.getFetchBlock(), pb, map);
      scf::YieldOp::create(pb, loc);
    });
  }

  auto emitIteration = [&](OpBuilder& fb, Location, Value t, ValueRange iterArgs) {
    Value tNext = arith::AddIOp::create(fb, loc, t, arith::ConstantIndexOp::create(fb, loc, distance));
    for (Value buffer : op.getBuffers()) WaitOp::create(fb, loc, buffer, tNext);

    Value hasNext = arith::CmpIOp::create(fb, loc, arith::CmpIPredicate::slt, tNext, trip);
    scf::IfOp::create(fb, loc, hasNext, [&](OpBuilder& nb, Location) {
      IRMapping map;
      map.map(op.getFetchBlock()->getArgument(0), tNext);
      map.map(op.getFetchBlock()->getArgument(1), ivAt(nb, tNext));
      cloneBody(*op.getFetchBlock(), nb, map);
      scf::YieldOp::create(nb, loc);
    });

    for (Value buffer : op.getBuffers()) WaitOp::create(fb, loc, buffer, t);

    Block& consume = *op.getConsumeBlock();
    IRMapping map;
    map.map(consume.getArgument(0), t);
    map.map(consume.getArgument(1), ivAt(fb, t));
    for (auto [from, to] : llvm::zip(consume.getArguments().drop_front(2), iterArgs)) map.map(from, to);
    cloneBody(consume, fb, map);

    SmallVector<Value> yielded;
    for (Value operand : cast<YieldOp>(consume.getTerminator()).getOperands())
      yielded.push_back(map.lookupOrDefault(operand));
    scf::YieldOp::create(fb, loc, yielded);
  };
  auto forOp = scf::ForOp::create(b, loc, c0, trip, c1, op.getInitArgs(), emitIteration);
  for (Value buffer : op.getBuffers()) WaitAllOp::create(b, loc, buffer);

  op.replaceAllUsesWith(forOp.getResults());
  op.erase();
}

class ExpandPipelinePass : public ::impl::ExpandPipelineBase<ExpandPipelinePass>
{
public:
  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry.insert<PipelineDialect, arith::ArithDialect, scf::SCFDialect>();
  }

  void runOnOperation() override
  {
    SmallVector<SoftwarePipelineOp> pipelines;
    getOperation().walk([&](SoftwarePipelineOp pipeline) { pipelines.push_back(pipeline); });
    for (SoftwarePipelineOp pipeline : pipelines) expandPipeline(pipeline);
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createExpandPipelinePass()
{
  return std::make_unique<ExpandPipelinePass>();
}
