#include <caffe2/utils/threadpool/pthreadpool-cpp.h>
#include <caffe2/utils/threadpool/thread_pool_guard.h>
#include <caffe2/utils/threadpool/ThreadPool.h>
#include <c10/util/Exception.h>

#if !defined(WIN32)
#include <pthread.h>
#include <atomic>
#endif

#if !defined(WIN32)
namespace {
// After fork, the child process inherits the data-structures of the parent
// process' thread-pool, but since those threads don't exist, the thread-pool
// is corrupt. It's leaked in order to prevent segfaults.
// Ref: https://github.com/pytorch/pytorch/issues/54752#issuecomment-810315302
std::atomic<bool> leak_corrupted_threadpool{false};

std::mutex& fork_mutex() {
  static auto* const mutex = new std::mutex();
  return *mutex;
}

void prepare_atfork() {
  fork_mutex().lock();
}

void parent_atfork() {
  fork_mutex().unlock();
}

void child_atfork() {
  leak_corrupted_threadpool.store(true, std::memory_order_release);
  fork_mutex().unlock();
}

} // namespace
#endif

namespace caffe2 {

PThreadPool::PThreadPool(const size_t thread_count)
    : threadpool_(pthreadpool_create(thread_count), pthreadpool_destroy) {}

size_t PThreadPool::get_thread_count() const {
  std::lock_guard<std::mutex> lock{mutex_};

  TORCH_INTERNAL_ASSERT(threadpool_.get(), "Invalid threadpool!");
  return pthreadpool_get_threads_count(threadpool_.get());
}

void PThreadPool::set_thread_count(const size_t thread_count) {
  // No need to do anything if the count is same
  if (thread_count == get_thread_count()) {
    return;
  }

  std::lock_guard<std::mutex> lock{mutex_};

  // As it stands, pthreadpool is an entirely data parallel framework with no
  // support for task parallelism.  Hence, all functions are blocking, and no
  // user-provided tasks can be in flight when the control is returned to the
  // user of the API, which means re-initializing the library, without the
  // need to wait on any pending tasks, is all one needs to do to re-adjust
  // the thread count.
  threadpool_.reset(pthreadpool_create(thread_count));
}

void PThreadPool::run(
    const std::function<void(size_t)>& fn,
    const size_t range) {
  // Run on same thread if _NoPThreadPoolGuard guard is enabled
  if (caffe2::_NoPThreadPoolGuard::is_enabled()) {
    for (size_t i = 0; i < range; ++i) {
      fn(i);
    }
    return;
  }

  std::lock_guard<std::mutex> lock{mutex_};

  TORCH_INTERNAL_ASSERT(!caffe2::_NoPThreadPoolGuard::is_enabled(), "Inside a threadpool guard!");
  TORCH_INTERNAL_ASSERT(threadpool_.get(), "Invalid threadpool!");

  struct Context final {
    const std::function<void(size_t)>& fn;
  } context{
      fn,
  };

  pthreadpool_parallelize_1d(
      threadpool_.get(),
      // Note: pthreadpool_parallelize_1d() is a blocking function.  The
      // function pointer to this lambda passed on to
      // pthreadpool_parallelize_1d() cannot go out of scope until
      // pthreadpool_parallelize_1d() returns.
      [](void* const context, const size_t item) {
        reinterpret_cast<Context*>(context)->fn(item);
      },
      &context,
      range,
      0u);
}

PThreadPool* pthreadpool(size_t thread_count) {
#if defined(_WIN32)
  // Keep the Windows singleton alive to avoid worker joins during DLL shutdown.
  static auto* const threadpool = new PThreadPool(thread_count);
  return threadpool;
#else
  static auto threadpool = [&]() {
    auto pool = std::make_unique<PThreadPool>(thread_count);
    // Ensure fork_mutex() is initialized before registering atfork handlers.
    static_cast<void>(fork_mutex());
    pthread_atfork(prepare_atfork, parent_atfork, child_atfork);
    return pool;
  }();
  if (leak_corrupted_threadpool.load(std::memory_order_acquire)) [[unlikely]] {
    std::lock_guard<std::mutex> lock(fork_mutex());
    if (leak_corrupted_threadpool.load(std::memory_order_relaxed)) {
      if (PThreadPool* old_pool = threadpool.get()) {
        auto num_threads = old_pool->get_thread_count();
        auto new_pool = std::make_unique<PThreadPool>(num_threads);
        // Leak the corrupted post-fork threadpool; construct the replacement
        // first so threadpool is never null and stays valid on exception.
        [[maybe_unused]] auto* leaked = threadpool.release();
        threadpool = std::move(new_pool);
      }
      leak_corrupted_threadpool.store(false, std::memory_order_release);
    }
    return threadpool.get();
  }
  return threadpool.get();
#endif
}

PThreadPool* pthreadpool() {
  return pthreadpool(getDefaultNumThreads());
}

pthreadpool_t pthreadpool_() {
  if (caffe2::_NoPThreadPoolGuard::is_enabled()) {
    return nullptr;
  }
  PThreadPool* const threadpool = pthreadpool();
  TORCH_INTERNAL_ASSERT(
      threadpool, "Failed to acquire an instance of PThreadPool!");
  return threadpool->threadpool_.get();
}

} // namespace caffe2
