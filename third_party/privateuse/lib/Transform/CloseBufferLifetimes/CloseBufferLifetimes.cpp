#include "privateuse/Transform/CloseBufferLifetimes/Passes.h"

#include "privateuse/Analysis/BufferLifetime.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"

#define GEN_PASS_DEF_CLOSEBUFFERLIFETIMES
#include "privateuse/Transform/CloseBufferLifetimes/Passes.h.inc"

using namespace mlir;

namespace {

bool canClose(
  triton::BufferLifetimeAnalyzer& analyzer, scf::ForOp loop, unsigned index, memref::AllocOp alloc,
  const triton::BufferLifetime& lifetime
)
{
  if (!alloc.getDynamicSizes().empty()) return false;

  const triton::BufferTouch* first = lifetime.firstAccess();
  if (!first || !first->writes || !first->fills || first->reads) return false;

  triton::BufferLifetime seed = analyzer.analyze(loop.getInitArgs()[index], loop->getBlock(), loop);
  if (!seed.closed()) return false;
  Operation* last = seed.lastTouch();
  return !last || last == loop.getOperation() || last->isBeforeInBlock(loop);
}

void rotate(scf::ForOp loop, unsigned index, memref::AllocOp alloc)
{
  OpBuilder builder(loop);
  Value spare = builder.clone(*alloc.getOperation())->getResult(0);

  SmallVector<Value> initArgs(loop.getInitArgs());
  initArgs.push_back(spare);
  scf::ForOp rotated = scf::ForOp::create(
    builder, loop.getLoc(), loop.getLowerBound(), loop.getUpperBound(), loop.getStep(), initArgs
  );
  for (NamedAttribute attr : loop->getAttrs()) rotated->setAttr(attr.getName(), attr.getValue());

  Block* oldBody = loop.getBody();
  Block* newBody = rotated.getBody();
  unsigned numOldArgs = oldBody->getNumArguments();
  newBody->getOperations().splice(newBody->end(), oldBody->getOperations());
  for (unsigned i = 0; i < numOldArgs; ++i)
    oldBody->getArgument(i).replaceAllUsesWith(newBody->getArgument(i));

  auto yield = cast<scf::YieldOp>(newBody->getTerminator());
  alloc.getResult().replaceAllUsesWith(newBody->getArgument(numOldArgs));
  SmallVector<Value> yielded(yield.getOperands());
  yielded.push_back(newBody->getArgument(index + 1));
  yield->setOperands(yielded);
  alloc.erase();

  for (unsigned i = 0; i < loop.getNumResults(); ++i)
    loop.getResult(i).replaceAllUsesWith(rotated.getResult(i));
  loop.erase();
}

class CloseBufferLifetimesPass : public ::impl::CloseBufferLifetimesBase<CloseBufferLifetimesPass>
{
public:
  void runOnOperation() override
  {
    closeLifetimesOfLoops();
    insertDeallocs();
  }

private:
  void closeLifetimesOfLoops()
  {
    triton::BufferLifetimeAnalyzer analyzer(getOperation());
    SmallVector<memref::AllocOp> allocs;
    getOperation().walk([&](memref::AllocOp alloc) { allocs.push_back(alloc); });

    for (memref::AllocOp alloc : allocs) {
      scf::ForOp loop = alloc->getParentOfType<scf::ForOp>();
      if (!loop || alloc->getBlock() != loop.getBody()) continue;

      auto yield = dyn_cast<scf::YieldOp>(loop.getBody()->getTerminator());
      if (!yield) continue;

      triton::BufferLifetime lifetime = analyzer.analyze(alloc.getResult(), loop.getBody());
      if (lifetime.closed()) continue;

      bool skip = !llvm::all_of(lifetime.escapes, [&](const triton::BufferEscape& escape) {
        return escape.op == yield.getOperation();
      });
      if (skip) continue;

      for (unsigned index = 0, e = yield.getNumOperands(); index < e; ++index) {
        if (yield.getOperand(index) != alloc.getResult()) continue;
        if (canClose(analyzer, loop, index, alloc, lifetime)) rotate(loop, index, alloc);
        break;
      }
    }
  }

  void insertDeallocs()
  {
    triton::BufferLifetimeAnalyzer analyzer(getOperation());
    SmallVector<memref::AllocOp> allocs;
    getOperation().walk([&](memref::AllocOp alloc) { allocs.push_back(alloc); });

    SmallVector<std::pair<memref::AllocOp, Operation*>> insertions;
    for (memref::AllocOp alloc : allocs) {
      triton::BufferLifetime lifetime = analyzer.analyze(alloc.getResult(), alloc->getBlock());
      if (!lifetime.closed()) {
        continue;
      }
      Operation* lastTouch = lifetime.lastTouch();
      insertions.emplace_back(alloc, lastTouch ? lastTouch : alloc.getOperation());
    }

    for (auto [alloc, lastTouch] : insertions) {
      OpBuilder builder(lastTouch);
      builder.setInsertionPointAfter(lastTouch);
      memref::DeallocOp::create(builder, alloc.getLoc(), alloc.getResult());
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createCloseBufferLifetimesPass()
{
  return std::make_unique<CloseBufferLifetimesPass>();
}
