#include "privateuse/Analysis/BufferLifetime.h"

#include "privateuse/Dialect/Pipeline/IR/PipelineDialect.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

using namespace mlir;

namespace mlir {
namespace triton {
namespace {

Operation* ancestorIn(Block* block, Operation* op)
{
  while (op->getBlock() != block) {
    op = op->getParentOp();
    if (!op) return nullptr;
  }
  return op;
}

} // namespace

llvm::StringRef toString(EscapeReason reason)
{
  switch (reason) {
    case EscapeReason::Terminator: return "terminator";
    case EscapeReason::OutsideBlock: return "outside_block";
    case EscapeReason::AlreadyFreed: return "already_freed";
    case EscapeReason::InBarrier: return "in_barrier";
  }
  return "unknown";
}

Operation* BufferLifetime::lastTouch() const
{
  return touches.empty() ? nullptr : touches.back().op;
}

const BufferTouch* BufferLifetime::firstAccess() const
{
  for (const BufferTouch& touch : touches)
    if (touch.reads || touch.writes) return &touch;
  return nullptr;
}

BufferLifetimeAnalyzer::BufferLifetimeAnalyzer(ModuleOp module) {}

bool BufferLifetimeAnalyzer::namesMemory(Type type) const
{
  return isa<BaseMemRefType, RankedTensorType, UnrankedTensorType, pipeline::MBufType>(type);
}

std::optional<EscapeReason> BufferLifetimeAnalyzer::escapeReason(Operation* user, Block* home, Operation* barrier) const
{
  if (isa<memref::DeallocOp>(user)) return EscapeReason::AlreadyFreed;
  if (user->hasTrait<OpTrait::IsTerminator>()) return EscapeReason::Terminator;

  Operation* top = ancestorIn(home, user);
  if (!top) return EscapeReason::OutsideBlock;
  if (top == barrier && user != barrier) return EscapeReason::InBarrier;
  return std::nullopt;
}

bool BufferLifetimeAnalyzer::writesWholeBuffer(Operation* op, Value base) const
{
  if (auto copy = dyn_cast<memref::CopyOp>(op)) return copy.getTarget() == base;

  auto type = dyn_cast<MemRefType>(base.getType());
  if (!type) return false;

  auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
  if (!linalgOp) return false;
  for (OpOperand& operand : linalgOp->getOpOperands()) {
    if (operand.get() != base) continue;
    if (!linalgOp.isDpsInit(&operand)) return false;
    AffineMap map = linalgOp.getMatchingIndexingMap(&operand);
    return map.isIdentity() && map.getNumResults() == type.getRank();
  }
  return false;
}

void BufferLifetimeAnalyzer::classify(
  Operation* user, Value base, const llvm::DenseSet<Value>& aliases, BufferTouch& touch
) const
{
  auto effects = dyn_cast<MemoryEffectOpInterface>(user);
  if (!effects) {
    touch.reads = touch.writes = true;
    return;
  }

  SmallVector<MemoryEffects::EffectInstance> instances;
  effects.getEffects(instances);
  for (const MemoryEffects::EffectInstance& instance : instances) {
    Value target = instance.getValue();
    if (!target) {
      touch.reads = touch.writes = true;
      continue;
    }
    if (!aliases.contains(target)) continue;
    if (isa<MemoryEffects::Read>(instance.getEffect()))
      touch.reads = true;
    else if (isa<MemoryEffects::Write>(instance.getEffect()))
      touch.writes = true;
    else
      touch.reads = touch.writes = true;
  }

  if (writesWholeBuffer(user, base)) touch.fills = true;
}

BufferLifetime BufferLifetimeAnalyzer::analyze(Value memory, Block* home, Operation* barrier)
{
  BufferLifetime lifetime;

  llvm::DenseSet<Value> aliases{memory};
  llvm::DenseMap<Operation*, unsigned> touchOf;
  SmallVector<Value> worklist{memory};

  while (!worklist.empty()) {
    Value value = worklist.pop_back_val();
    for (Operation* user : value.getUsers()) {
      if (std::optional<EscapeReason> reason = escapeReason(user, home, barrier)) {
        lifetime.escapes.push_back({user, *reason});
        continue;
      }

      Operation* top      = ancestorIn(home, user);
      auto [it, inserted] = touchOf.try_emplace(top, lifetime.touches.size());
      if (inserted) lifetime.touches.push_back(BufferTouch{top});

      if (top != barrier) {
        for (Value result : user->getResults()) {
          if (!namesMemory(result.getType()) || !aliases.insert(result).second) continue;
          worklist.push_back(result);
        }
      }

      classify(user, memory, aliases, lifetime.touches[it->second]);
    }
  }

  llvm::sort(lifetime.touches, [](const BufferTouch& lhs, const BufferTouch& rhs) {
    return lhs.op->isBeforeInBlock(rhs.op);
  });
  return lifetime;
}

} // namespace triton
} // namespace mlir
