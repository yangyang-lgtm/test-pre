#ifndef PRIVATEUSE_ANALYSIS_BUFFERLIFETIME_H
#define PRIVATEUSE_ANALYSIS_BUFFERLIFETIME_H

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinOps.h"

#include <cstdint>
#include <optional>

namespace mlir {
namespace triton {

enum class EscapeReason : uint8_t {
  Terminator,
  OutsideBlock,
  AlreadyFreed,
  InBarrier,
};

struct BufferTouch
{
  Operation* op = nullptr;
  bool reads    = false;
  bool writes   = false;
  bool fills    = false;
};

struct BufferEscape
{
  Operation* op       = nullptr;
  EscapeReason reason = EscapeReason::Terminator;
};

struct BufferLifetime
{
  SmallVector<BufferTouch> touches;
  SmallVector<BufferEscape> escapes;

  bool closed() const { return escapes.empty(); }

  Operation* lastTouch() const;
  const BufferTouch* firstAccess() const;
};

class BufferLifetimeAnalyzer
{
public:
  explicit BufferLifetimeAnalyzer(ModuleOp module);
  BufferLifetime analyze(Value memory, Block* home, Operation* barrier = nullptr);

private:
  bool namesMemory(Type type) const;
  std::optional<EscapeReason> escapeReason(Operation* user, Block* home, Operation* barrier) const;
  void classify(Operation* user, Value base, const llvm::DenseSet<Value>& aliases, BufferTouch& touch) const;
  bool writesWholeBuffer(Operation* op, Value base) const;
};

llvm::StringRef toString(EscapeReason reason);
} // namespace triton
} // namespace mlir

#endif
