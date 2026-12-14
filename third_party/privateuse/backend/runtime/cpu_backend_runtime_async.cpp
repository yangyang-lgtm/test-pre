#include "cpu_backend_runtime_async.h"

#include "cpu_backend_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <thread>
#include <vector>

namespace {

thread_local int64_t g_live_handles = 0;

int64_t env_positive_int(const char* name, int64_t fallback)
{
  const char* text = std::getenv(name);
  if (text == nullptr || *text == '\0') return fallback;
  char* end       = nullptr;
  long long value = std::strtoll(text, &end, 10);
  if (end == text || value <= 0) {
    std::fprintf(stderr, "[pipe] invalid %s='%s' (expected a positive integer)\n", name, text);
    std::abort();
  }
  return int64_t(value);
}

int64_t queue_depth_from_env(const char* name)
{
  return env_positive_int(name, 64);
}

class PipeChannel
{
public:
  explicit PipeChannel(const char* name) : name_(name), depth_(queue_depth_from_env(name))
  {
    worker_ = std::thread([this] { loop(); });
  }

  ~PipeChannel()
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  int64_t capacity() { return depth_; }

  void push(std::function<void()> task)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (pending_ >= depth_) {
        std::fprintf(
          stderr, "[pipe] %s queue overflow: %lld in flight, configured depth %lld\n", name_, (long long)pending_,
          (long long)depth_
        );
        std::abort();
      }
      ++pending_;
      tasks_.push_back(std::move(task));
    }
    cv_.notify_one();
  }

  void wait_idle()
  {
    std::unique_lock<std::mutex> lock(mutex_);
    idle_cv_.wait(lock, [this] { return pending_ == 0; });
  }

private:
  void loop()
  {
    for (;;) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this] { return stop_ || !tasks_.empty(); });
        if (tasks_.empty()) return;
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();
      {
        std::lock_guard<std::mutex> lock(mutex_);
        --pending_;
      }
      idle_cv_.notify_all();
    }
  }

  const char* name_;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::condition_variable idle_cv_;
  std::deque<std::function<void()>> tasks_;
  std::thread worker_;
  int64_t pending_ = 0;
  int64_t depth_   = 64;
  bool stop_       = false;
};

PipeChannel& pipe_ld_channel()
{
  static PipeChannel channel("PIPE_LD_QUEUE_DEPTH");
  return channel;
}

PipeChannel& pipe_st_channel()
{
  static PipeChannel channel("PIPE_ST_QUEUE_DEPTH");
  return channel;
}

PipeChannel& pipe_cp_channel()
{
  static PipeChannel channel("PIPE_CP_QUEUE_DEPTH");
  return channel;
}

PipeChannel& pipe_channel(pipe_copy_dir dir)
{
  return dir == pipe_copy_dir::dram_to_sram ? pipe_ld_channel() : pipe_st_channel();
}

} // namespace

int64_t pipe_max_handles()
{
  static const int64_t limit = [] {
    const char* text = std::getenv("PIPE_MAX_HANDLES");
    if (text == nullptr || *text == '\0') return int64_t(0);
    return env_positive_int("PIPE_MAX_HANDLES", 0);
  }();
  return limit;
}

void pipe_handle_acquire()
{
  if (++g_live_handles > pipe_max_handles() && pipe_max_handles() > 0) {
    std::fprintf(
      stderr, "[pipe] too many live handles: %lld, configured PIPE_MAX_HANDLES=%lld\n", (long long)g_live_handles,
      (long long)pipe_max_handles()
    );
    std::abort();
  }
}

void pipe_handle_release()
{
  --g_live_handles;
}

void pipe_copy_enqueue(
  pipe_copy_dir dir, void* dst, const void* src, const int64_t* indices, int64_t rank, int64_t elem_size,
  pipe_handle_t* handle, pipe_meta_t* meta
)
{
  {
    std::lock_guard<std::mutex> lock(handle->mutex);
    ++handle->pending;
    meta->handle = handle;
    meta->dir    = int64_t(dir);
    meta->seq    = ++handle->issued;
    meta->done   = false;
  }

  std::vector<int64_t> args(indices, indices + size_t(3 * rank));
  pipe_channel(dir).push([dst, src, args = std::move(args), rank, elem_size, handle, meta] {
    std::vector<size_t> all(args.size());
    for (size_t i = 0; i < args.size(); ++i) all[i] = size_t(args[i]);
    detail::box_copy(dst, src, size_t(rank), all.data(), all.data() + rank, all.data() + 2 * rank, size_t(elem_size));

    {
      std::lock_guard<std::mutex> lock(handle->mutex);
      --handle->pending;
      meta->done = true;
    }
    handle->cv.notify_all();
  });
}

int64_t pipe_copy_queue_depth(pipe_copy_dir dir)
{
  return pipe_channel(dir).capacity();
}

void pipe_compute_dispatch(std::function<void()> task)
{
  pipe_cp_channel().push(std::move(task));
}

int64_t pipe_compute_queue_depth()
{
  return pipe_cp_channel().capacity();
}

void pipe_compute_wait()
{
  pipe_cp_channel().wait_idle();
}

void pipe_wait(pipe_handle_t* handle)
{
  std::unique_lock<std::mutex> lock(handle->mutex);
  handle->cv.wait(lock, [handle] { return handle->pending == 0; });
}
