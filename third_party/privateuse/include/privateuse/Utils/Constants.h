#ifndef PRIVATEUSE_UTILS_CONSTANTS_H
#define PRIVATEUSE_UTILS_CONSTANTS_H

#include "llvm/ADT/StringRef.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

#include <cstdint>

namespace mlir {
namespace triton {

inline constexpr int64_t kSramSpace        = 128;
inline constexpr int64_t kDramSpace        = 0;
inline constexpr int64_t kTrivialSpace     = -1;
inline constexpr int64_t kDefaultAlignment = 64;

inline constexpr int kNumAxes = static_cast<int>(getMaxEnumValForProgramIDDim()) + 1;

inline constexpr llvm::StringLiteral kOutlinedAttr = "pumem.outlined";

// Kernel arguments that carry the launch grid (appended by ArithToLinalg and
// read by PidLoop); the value names the axis.
inline constexpr llvm::StringLiteral kNumGridAttr = "pumem.num_grid";
inline constexpr llvm::StringLiteral kNumGridX    = "x";
inline constexpr llvm::StringLiteral kNumGridY    = "y";
inline constexpr llvm::StringLiteral kNumGridZ    = "z";
}
}

#endif
