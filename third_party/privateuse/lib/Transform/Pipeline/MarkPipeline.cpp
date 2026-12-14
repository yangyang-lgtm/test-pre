#include "privateuse/Transform/Pipeline/Passes.h"

#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "privateuse/Utils/Constants.h"

#define GEN_PASS_DECL_MARKPIPELINE
#include "privateuse/Transform/Pipeline/Passes.h.inc"

#define GEN_PASS_DEF_MARKPIPELINE
#include "privateuse/Transform/Pipeline/Passes.h.inc"

using namespace mlir;
using namespace mlir::pipeline;

namespace {

memref::AllocOp tileOf(Value value)
{
  while (value) {
    if (auto alloc = value.getDefiningOp<memref::AllocOp>()) return alloc;
    auto view = value.getDefiningOp<ViewLikeOpInterface>();
    if (!view) return nullptr;
    value = view.getViewSource();
  }
  return nullptr;
}

bool isGlobal(MemRefType type)
{
  Attribute space = type.getMemorySpace();
  if (!space) return true;
  auto intSpace = dyn_cast<IntegerAttr>(space);
  return !intSpace || intSpace.getInt() == triton::kDramSpace;
}

bool inFetchRegion(Operation* op)
{
  Region* region = op->getParentRegion();
  for (Operation* parent = op->getParentOp(); parent; parent = parent->getParentOp())
    if (auto pipeline = dyn_cast<SoftwarePipelineOp>(parent))
      if (pipeline.getFetch().isAncestor(region)) return true;
  return false;
}

Operation* topLevelIn(Operation* op, Block* body)
{
  while (op && op->getBlock() != body) op = op->getParentOp();
  return op;
}

enum class Touch { None, View, Fill, Other };

Touch touchOf(Operation* op, memref::AllocOp tile)
{
  Touch result = Touch::None;
  op->walk([&](Operation* inner) -> WalkResult {
    if (isa<ViewLikeOpInterface>(inner)) return WalkResult::advance();
    for (Value operand : inner->getOperands()) {
      if (tileOf(operand) != tile) continue;
      if (!isa<linalg::FillOp>(inner)) {
        result = Touch::Other;
        return WalkResult::interrupt();
      }
      result = Touch::Fill;
    }
    return WalkResult::advance();
  });
  return result;
}

struct Plan
{
  SmallVector<Operation*> ops;
  SmallVector<memref::AllocOp> tiles;
  DenseSet<Operation*> transfers;
  DenseSet<Operation*> fetch;
  DenseSet<Operation*> drop;
  bool storesTile = false;
};

FailureOr<Plan> analyze(scf::ForOp forOp)
{
  Block* body = forOp.getBody();
  Plan plan;
  for (Operation& op : body->without_terminator()) plan.ops.push_back(&op);
  if (plan.ops.empty()) return failure();

  bool alreadyScheduled = false;
  body->walk([&](Operation* op) {
    alreadyScheduled |= isa<AllocOp, SlotOp, TransferOp, SlotTransferOp, WaitOp, WaitAllOp, SoftwarePipelineOp>(op);
  });
  if (alreadyScheduled) return failure();

  SmallVector<memref::AllocOp> allocs;
  DenseSet<Operation*> allocSet;
  for (Operation* op : plan.ops) {
    auto alloc = dyn_cast<memref::AllocOp>(op);
    if (!alloc) continue;
    auto type = cast<MemRefType>(alloc.getType());
    if (!type.hasStaticShape() || isGlobal(type)) continue;
    allocs.push_back(alloc);
    allocSet.insert(alloc);
  }

  DenseMap<Operation*, int64_t> lastLoad;
  DenseSet<Operation*> loads;
  for (auto [i, op] : llvm::enumerate(plan.ops)) {
    auto copy = dyn_cast<memref::CopyOp>(op);
    if (!copy) continue;
    if (!isGlobal(cast<MemRefType>(copy.getSource().getType()))) continue;
    if (isGlobal(cast<MemRefType>(copy.getTarget().getType()))) continue;
    memref::AllocOp tile = tileOf(copy.getTarget());
    if (!tile || !allocSet.contains(tile)) continue;
    lastLoad[tile] = i;
    loads.insert(op);
  }
  if (lastLoad.empty()) return failure();

  for (memref::AllocOp alloc : allocs)
    if (lastLoad.contains(alloc)) plan.tiles.push_back(alloc);

  DenseSet<Operation*> tileSet;
  for (memref::AllocOp tile : plan.tiles) tileSet.insert(tile);
  bool escapes = false;
  body->walk([&](Operation* op) {
    if (!isa<memref::DeallocOp>(op)) return;
    for (Value operand : op->getOperands()) escapes |= tileSet.contains(tileOf(operand));
  });
  if (escapes) return failure();

  for (Operation* op : plan.ops) {
    auto copy = dyn_cast<memref::CopyOp>(op);
    if (!copy) continue;
    bool srcGlobal          = isGlobal(cast<MemRefType>(copy.getSource().getType()));
    bool dstGlobal          = isGlobal(cast<MemRefType>(copy.getTarget().getType()));
    memref::AllocOp srcTile = tileOf(copy.getSource());
    if (loads.contains(op)) {
      plan.transfers.insert(op);
      continue;
    }
    if (srcTile && dstGlobal && !srcGlobal && lastLoad.contains(srcTile)) {
      plan.transfers.insert(op);
      plan.storesTile = true;
    }
  }

  for (auto [i, op] : llvm::enumerate(plan.ops)) {
    for (memref::AllocOp tile : plan.tiles) {
      if (touchOf(op, tile) != Touch::Other) continue;
      auto last = lastLoad.find(tile);
      if (last != lastLoad.end() && i < last->second) return failure();
    }
  }

  DenseSet<Operation*> roots;
  for (memref::AllocOp tile : plan.tiles) roots.insert(tile);
  for (Operation* op : loads) roots.insert(op);
  for (auto [i, op] : llvm::enumerate(plan.ops)) {
    bool fillsALoadedTile = false;
    op->walk([&](linalg::FillOp fill) {
      for (Value operand : fill->getOperands()) {
        auto last = lastLoad.find(tileOf(operand));
        if (last != lastLoad.end() && i < last->second) fillsALoadedTile = true;
      }
    });
    if (fillsALoadedTile) roots.insert(op);
  }

  plan.fetch = roots;
  SmallVector<Operation*> worklist(roots.begin(), roots.end());
  while (!worklist.empty()) {
    Operation* op = worklist.pop_back_val();
    op->walk([&](Operation* inner) {
      for (Value operand : inner->getOperands()) {
        Operation* def = operand.getDefiningOp();
        if (!def || !forOp->isProperAncestor(def)) continue;
        if (Operation* top = topLevelIn(def, body); top && plan.fetch.insert(top).second) worklist.push_back(top);
      }
    });
  }
  for (Operation* op : plan.fetch)
    if (!roots.contains(op) && !isMemoryEffectFree(op)) return failure();

  for (Operation* op : plan.fetch) {
    bool usesCarried = false;
    op->walk([&](Operation* inner) {
      for (Value operand : inner->getOperands()) {
        auto arg = dyn_cast<BlockArgument>(operand);
        if (arg && arg.getOwner() == body && arg.getArgNumber() != 0) usesCarried = true;
      }
    });
    if (usesCarried) return failure();
  }

  plan.drop    = roots;
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation* op : plan.fetch) {
      if (plan.drop.contains(op)) continue;
      bool onlyFetchedUsers = llvm::all_of(op->getUsers(), [&](Operation* user) {
        Operation* top = topLevelIn(user, body);
        return top && plan.drop.contains(top);
      });
      if (onlyFetchedUsers) {
        plan.drop.insert(op);
        changed = true;
      }
    }
  }
  return plan;
}

LogicalResult rewrite(scf::ForOp forOp, const Plan& plan, int64_t depth, int64_t distance)
{
  MLIRContext* ctx = forOp.getContext();
  Location loc     = forOp.getLoc();
  OpBuilder b(forOp);

  int64_t slots = depth;
  int64_t lead  = distance;
  if (lead == 0) {
    if (plan.storesTile) {
      slots = depth < 3 ? 3 : depth;
      lead  = slots - 2;
    } else {
      lead = slots - 1;
    }
  }

  SmallVector<Value> buffers;
  DenseMap<Operation*, Value> mbufs;
  for (memref::AllocOp tile : plan.tiles) {
    uint64_t alignment = triton::kDefaultAlignment;
    if (IntegerAttr attr = tile.getAlignmentAttr()) alignment = attr.getInt();
    Value mbuf = AllocOp::create(b, loc, MBufType::get(ctx, cast<MemRefType>(tile.getType()), slots), alignment);
    buffers.push_back(mbuf);
    mbufs[tile] = mbuf;
  }

  SmallVector<Operation*> casts;
  auto toIndex = [&](Value value) -> Value {
    if (value.getType().isIndex()) return value;
    Operation* cast = arith::IndexCastOp::create(b, loc, b.getIndexType(), value);
    casts.push_back(cast);
    return cast->getResult(0);
  };

  IntegerAttr distanceAttr;
  if (lead != slots - 1) distanceAttr = b.getI64IntegerAttr(lead);

  SoftwarePipelineOp pipeline = SoftwarePipelineOp::create(
    b, loc, forOp.getResultTypes(), toIndex(forOp.getLowerBound()), toIndex(forOp.getUpperBound()),
    toIndex(forOp.getStep()), buffers, forOp.getInitArgs(), distanceAttr
  );

  Type indexType = b.getIndexType();
  Block* fetchBlock =
    b.createBlock(&pipeline.getFetch(), pipeline.getFetch().end(), {indexType, indexType}, {loc, loc});

  SmallVector<Type> consumeTypes{indexType, indexType};
  SmallVector<Location> consumeLocs{loc, loc};
  for (BlockArgument arg : forOp.getBody()->getArguments().drop_front(1)) {
    consumeTypes.push_back(arg.getType());
    consumeLocs.push_back(loc);
  }
  Block* consumeBlock = b.createBlock(&pipeline.getConsume(), pipeline.getConsume().end(), consumeTypes, consumeLocs);

  auto cloneInto = [&](Block* block, bool isFetch) {
    OpBuilder rb = OpBuilder::atBlockEnd(block);
    Value iv     = block->getArgument(1);
    if (!forOp.getInductionVar().getType().isIndex())
      iv = arith::IndexCastOp::create(rb, loc, forOp.getInductionVar().getType(), iv);

    IRMapping map;
    map.map(forOp.getInductionVar(), iv);
    if (!isFetch) {
      for (auto [from, to] :
           llvm::zip(forOp.getBody()->getArguments().drop_front(1), block->getArguments().drop_front(2)))
        map.map(from, to);
    }

    Value t = block->getArgument(0);

    for (Operation* op : plan.ops) {
      if (auto tile = dyn_cast<memref::AllocOp>(op); tile && mbufs.contains(tile)) {
        map.map(tile.getResult(), SlotOp::create(rb, loc, tile.getType(), mbufs[tile], t));
        continue;
      }
      if (isFetch ? !plan.fetch.contains(op) : plan.drop.contains(op)) continue;

      if (plan.transfers.contains(op)) {
        auto copy = cast<memref::CopyOp>(op);
        TransferOp::create(rb, loc, map.lookupOrDefault(copy.getSource()), map.lookupOrDefault(copy.getTarget()));
        continue;
      }
      rb.clone(*op, map);
    }

    if (!isFetch && forOp.getNumResults() != 0) {
      SmallVector<Value> yielded;
      for (Value operand : forOp.getBody()->getTerminator()->getOperands())
        yielded.push_back(map.lookupOrDefault(operand));
      YieldOp::create(rb, loc, yielded);
      return;
    }
    SoftwarePipelineOp::ensureTerminator(*block->getParent(), rb, loc);
  };
  cloneInto(fetchBlock, /*isFetch=*/true);
  cloneInto(consumeBlock, /*isFetch=*/false);

  {
    ScopedDiagnosticHandler handler(ctx, [](Diagnostic&) { return success(); });
    if (failed(mlir::verify(pipeline.getOperation()))) {
      pipeline.erase();
      for (Operation* cast : casts) cast->erase();
      for (Value mbuf : buffers) mbuf.getDefiningOp()->erase();
      return failure();
    }
  }

  forOp.replaceAllUsesWith(pipeline.getResults());
  forOp.erase();
  return success();
}

class MarkPipelinePass : public ::impl::MarkPipelineBase<MarkPipelinePass>
{
public:
  using MarkPipelineBase::MarkPipelineBase;

  MarkPipelinePass(int64_t depth, int64_t distance)
  {
    this->depth    = depth;
    this->distance = distance;
  }

  void getDependentDialects(DialectRegistry& registry) const override
  {
    registry
      .insert<PipelineDialect, arith::ArithDialect, linalg::LinalgDialect, memref::MemRefDialect, scf::SCFDialect>();
  }

  void runOnOperation() override
  {
    ModuleOp module = getOperation();
    int64_t slots   = depth.getValue();
    int64_t lead    = distance.getValue();

    if (lead != 0 && (lead < 1 || lead >= slots)) {
      module.emitError("distance must be 0 for automatic or in [1, depth - 1], got ") << lead << " for depth " << slots;
      signalPassFailure();
      return;
    }

    while (true) {
      SmallVector<scf::ForOp> candidates;
      module.walk<WalkOrder::PreOrder>([&](scf::ForOp forOp) { candidates.push_back(forOp); });

      bool rewrote = false;
      for (scf::ForOp forOp : candidates) {
        if (inFetchRegion(forOp)) continue;
        FailureOr<Plan> plan = analyze(forOp);
        if (failed(plan)) continue;
        if (failed(rewrite(forOp, *plan, slots, lead))) continue;
        rewrote = true;
        break;
      }
      if (!rewrote) break;
    }
  }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> triton::createMarkPipelinePass(int64_t depth, int64_t distance)
{
  return std::make_unique<MarkPipelinePass>(depth, distance);
}
