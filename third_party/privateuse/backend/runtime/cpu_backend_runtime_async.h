#ifndef PUC_RUNTIME_ASYNC_H
#define PUC_RUNTIME_ASYNC_H

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <utility>

constexpr int64_t kPipeMaxRank = 4;

int64_t pipe_max_handles();
int64_t pipe_compute_queue_depth();
void pipe_handle_acquire();
void pipe_handle_release();
void pipe_compute_dispatch(std::function<void()> task);

struct pipe_handle_t
{
  int64_t pending = 0;
  int64_t issued  = 0;
  std::mutex mutex;
  std::condition_variable cv;

  pipe_handle_t() { pipe_handle_acquire(); }
  ~pipe_handle_t() { pipe_handle_release(); }
  pipe_handle_t(const pipe_handle_t&)            = delete;
  pipe_handle_t& operator=(const pipe_handle_t&) = delete;
};

struct pipe_meta_t
{
  pipe_handle_t* handle = nullptr;
  int64_t seq           = 0;
  int64_t dir           = 0;
  bool done             = false;
};

enum class pipe_copy_dir : int {
  dram_to_sram,
  sram_to_dram,
};

void pipe_copy_enqueue(
  pipe_copy_dir dir, void* dst, const void* src, const int64_t* indices, int64_t rank, int64_t elem_size,
  pipe_handle_t* handle, pipe_meta_t* meta
);

namespace detail {
template <int Rank, typename... Indices>
void copy_box_async(
  pipe_copy_dir dir, void* dst, void* src, pipe_handle_t* handle, pipe_meta_t* meta, int64_t elem_size,
  Indices... indices
)
{
  static_assert(Rank >= 1 && Rank <= kPipeMaxRank, "async copy: rank out of range");
  static_assert(sizeof...(Indices) == 3 * size_t(Rank), "async copy: expected sizes, dst_strides and src_strides");
  const int64_t values[] = {static_cast<int64_t>(indices)...};
  pipe_copy_enqueue(dir, dst, src, values, Rank, elem_size, handle, meta);
}
} // namespace detail

template <int Rank, typename... Indices>
void copy_dram_to_sram_async(
  void* dst, void* src, pipe_handle_t* handle, pipe_meta_t* meta, int64_t elem_size, Indices... indices
)
{
  detail::copy_box_async<Rank>(pipe_copy_dir::dram_to_sram, dst, src, handle, meta, elem_size, indices...);
}

template <int Rank, typename... Indices>
void copy_sram_to_dram_async(
  void* dst, void* src, pipe_handle_t* handle, pipe_meta_t* meta, int64_t elem_size, Indices... indices
)
{
  detail::copy_box_async<Rank>(pipe_copy_dir::sram_to_dram, dst, src, handle, meta, elem_size, indices...);
}

template <typename Fn, typename... Args> void pipe_compute_async(Fn&& fn, Args&&... args)
{
  pipe_compute_dispatch([fn = std::forward<Fn>(fn), args...]() mutable { fn(args...); });
}

void pipe_compute_wait();

void pipe_wait(pipe_handle_t* handle);

#endif
