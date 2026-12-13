#include "cpu_backend_runtime.h"

#include <cstdio>
#include <cstdlib>

namespace {
thread_local int64_t g_thread_id = 0;

constexpr size_t   kPoolBytes  = size_t(16) << 20;
constexpr size_t   kBlockAlign = 64;
constexpr uint64_t kBlockMagic = 0x5055434d454d3031ull;

struct Block
{
  uint64_t magic;
  Block*   nextInChunk;
  Block*   nextFree;
  size_t   bytes;
  size_t   align;
  bool     live;
};

alignas(4096) char g_pool[kPoolBytes];
size_t g_used      = 0;
Block* g_first     = nullptr;
Block* g_last      = nullptr;
Block* g_free      = nullptr;
size_t g_liveCount = 0;
size_t g_liveBytes = 0;

size_t alignUp(size_t value, size_t alignment)
{
  return (value + alignment - 1) & ~(alignment - 1);
}

size_t normalizeAlignment(size_t alignment)
{
  if (alignment == 0) return alignof(std::max_align_t);
  size_t power = 1;
  while (power < alignment) power <<= 1;
  return power;
}

Block* carve(size_t bytes, size_t alignment)
{
  size_t payload = alignUp(g_used + sizeof(Block), alignment);
  if (payload + bytes > kPoolBytes) {
    std::fprintf(
      stderr, "[puc] memory pool exhausted: %zu bytes requested, %zu of %zu in use\n", bytes, g_used, kPoolBytes
    );
    std::abort();
  }
  Block* block    = reinterpret_cast<Block*>(g_pool + payload - sizeof(Block));
  block->magic       = kBlockMagic;
  block->nextInChunk = nullptr;
  block->nextFree    = nullptr;
  block->bytes       = bytes;
  block->align       = alignment;
  block->live        = false;
  if (g_last) g_last->nextInChunk = block;
  else g_first = block;
  g_last = block;
  g_used = alignUp(payload + bytes, kBlockAlign);
  return block;
}

Block* takeFree(size_t bytes, size_t alignment)
{
  Block** link = &g_free;
  while (*link) {
    Block* candidate = *link;
    if (candidate->bytes >= bytes && candidate->bytes <= 2 * bytes && candidate->align % alignment == 0) {
      *link               = candidate->nextFree;
      candidate->nextFree = nullptr;
      return candidate;
    }
    link = &candidate->nextFree;
  }
  return nullptr;
}

struct LeakCheck
{
  ~LeakCheck()
  {
    if (g_liveCount == 0) return;
    std::fprintf(stderr, "[puc] memory leak: %zu block(s), %zu byte(s) never deallocated\n", g_liveCount, g_liveBytes);
    for (Block* block = g_first; block; block = block->nextInChunk) {
      if (!block->live) continue;
      std::fprintf(
        stderr, "[puc]   leaked block: %zu bytes, align %zu, pool offset %zu\n", block->bytes, block->align,
        size_t(reinterpret_cast<char*>(block) - g_pool)
      );
    }
    if (std::getenv("PUC_LEAK_ABORT") != nullptr) std::abort();
  }
};

const LeakCheck g_leakCheck;

} // namespace

void set_physical_threads_id(int64_t id)
{
  g_thread_id = id;
}

int64_t get_physical_id()
{
  return g_thread_id;
}

void* alloc(int64_t bytes, int64_t alignment)
{
  size_t size  = bytes > 0 ? size_t(bytes) : 1;
  size_t align = normalizeAlignment(alignment > 0 ? size_t(alignment) : 0);

  Block* block = takeFree(size, align);
  if (block == nullptr) block = carve(size, align);
  block->live = true;
  ++g_liveCount;
  g_liveBytes += block->bytes;
  return reinterpret_cast<char*>(block) + sizeof(Block);
}

void dealloc(void* ptr)
{
  if (ptr == nullptr) return;
  Block* block = reinterpret_cast<Block*>(static_cast<char*>(ptr) - sizeof(Block));
  if (block->magic != kBlockMagic || !block->live) {
    std::fprintf(stderr, "[puc] invalid or double dealloc\n");
    std::abort();
  }
  block->live     = false;
  block->nextFree = g_free;
  g_free          = block;
  --g_liveCount;
  g_liveBytes -= block->bytes;
}

void reset_alloc() {}

void detail::box_copy(
  void* dst, const void* src, size_t rank, const size_t* sizes, const size_t* dst_strides, const size_t* src_strides,
  size_t elem_size
)
{
  if (rank == 0) {
    std::memcpy(dst, src, elem_size);
    return;
  }

  char* d       = static_cast<char*>(dst);
  const char* s = static_cast<const char*>(src);
  size_t count  = sizes[0];
  if (rank == 1) {
    for (size_t i = 0; i < count; ++i)
      std::memcpy(d + i * dst_strides[0] * elem_size, s + i * src_strides[0] * elem_size, elem_size);
    return;
  }
  for (size_t i = 0; i < count; ++i)
    box_copy(
      d + i * dst_strides[0] * elem_size, s + i * src_strides[0] * elem_size, rank - 1, sizes + 1, dst_strides + 1,
      src_strides + 1, elem_size
    );
}
