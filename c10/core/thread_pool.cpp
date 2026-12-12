#include <c10/core/thread_pool.h>
#include <c10/util/Logging.h>
#include <c10/util/thread_name.h>
#include <utility>
#if !defined(__powerpc__) && !defined(__s390x__)
#include <cpuinfo.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

#ifdef _WIN32
#include <c10/util/win32-headers.h>
#endif

namespace c10 {

namespace {
// Number of CPUs the current process is allowed to run on. On Linux this
// respects the process' CPU affinity mask (i.e. a cpuset/taskset
// restriction), which cpuinfo does not account for. Returns 0 if the limit
// is unknown, in which case callers should ignore it.
size_t get_cpuset_num_threads() {
#if defined(__linux__)
  cpu_set_t cpu_set;
  CPU_ZERO(&cpu_set);
  if (sched_getaffinity(0, sizeof(cpu_set), &cpu_set) == 0) {
    return CPU_COUNT(&cpu_set);
  }
#endif
  return 0;
}
} // namespace

size_t TaskThreadPoolBase::defaultNumThreads() {
  size_t num_threads = 0;
#if !defined(__powerpc__) && !defined(__s390x__)
  if (cpuinfo_initialize()) {
    // In cpuinfo parlance cores are physical ones and processors are virtual
    // ThreadPool should be defaulted to number of physical cores
    size_t num_cores = cpuinfo_get_cores_count();
    num_threads = cpuinfo_get_processors_count();
    if (num_cores > 0 && num_cores < num_threads) {
      num_threads = num_cores;
    }
    if (num_threads > 0) {
      // cpuinfo reports the host topology and ignores any cpuset/affinity
      // restriction on the current process, so clamp to the number of CPUs
      // this process is actually allowed to run on.
      size_t cpuset_threads = get_cpuset_num_threads();
      if (cpuset_threads > 0 && cpuset_threads < num_threads) {
        num_threads = cpuset_threads;
      }
      return num_threads;
    }
  }
#endif
  num_threads = std::thread::hardware_concurrency();
  size_t cpuset_threads = get_cpuset_num_threads();
  if (cpuset_threads > 0 &&
      (num_threads == 0 || cpuset_threads < num_threads)) {
    num_threads = cpuset_threads;
  }
  if (num_threads == 0) {
    num_threads = 1;
  }
  return num_threads;
}

ThreadPool::ThreadPool(
    int pool_size,
    int numa_node_id,
    const std::function<void()>& init_thread)
    : threads_(pool_size < 0 ? defaultNumThreads() : pool_size),
      running_(true),
      complete_(true),
      available_(threads_.size()),
      total_(threads_.size()),
      numa_node_id_(numa_node_id) {
  for (auto& thread : threads_) {
    thread = std::thread([this, init_thread]() {
      c10::setThreadName("pt_thread_pool");
      if (init_thread) {
        init_thread();
      }
      this->main_loop();
    });
  }
}

ThreadPool::~ThreadPool() {
  // Set running flag to false then notify all threads.
  {
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = false;
    condition_.notify_all();
  }

  for (auto& t : threads_) {
    try {
      t.join();
      // NOLINTNEXTLINE(bugprone-empty-catch)
    } catch (const std::exception&) {
    }
  }
}

size_t ThreadPool::size() const {
  return threads_.size();
}

size_t ThreadPool::numAvailable() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return available_;
}

bool ThreadPool::inThreadPool() const {
  for (auto& thread : threads_) {
    if (thread.get_id() == std::this_thread::get_id()) {
      return true;
    }
  }
  return false;
}

void ThreadPool::run(std::function<void()> func) {
  TORCH_CHECK(!threads_.empty(), "No threads to run a task");
  std::lock_guard<std::mutex> lock(mutex_);

  // Set task and signal condition variable so that a worker thread will
  // wake up and use the task.
  tasks_.emplace(std::move(func));
  complete_ = false;
  condition_.notify_one();
}

void ThreadPool::waitWorkComplete() {
#ifdef _WIN32
  // At process exit, Windows terminates every thread except the exiting one
  // before it runs the static destructors of DLLs. A destructor that waits for
  // work here (e.g. the CachingHostAllocator background thread) would then wait
  // forever, because no thread is left to complete it.
  if (!threads_.empty()) {
    bool all_terminated = true;
    for (auto& t : threads_) {
      if (WaitForSingleObject(static_cast<HANDLE>(t.native_handle()), 0) !=
          WAIT_OBJECT_0) {
        all_terminated = false;
        break;
      }
    }
    if (all_terminated) {
      return;
    }
  }
#endif
  std::unique_lock<std::mutex> lock(mutex_);
  completed_.wait(lock, [&]() { return complete_; });
}

void ThreadPool::main_loop() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (running_) {
    // Wait on condition variable while the task is empty and
    // the pool is still running.
    condition_.wait(lock, [&]() { return !tasks_.empty() || !running_; });
    // If pool is no longer running, break out of loop.
    if (!running_) {
      break;
    }

    // Copy task locally and remove from the queue.  This is
    // done within its own scope so that the task object is
    // destructed immediately after running the task.  This is
    // useful in the event that the function contains
    // shared_ptr arguments bound via bind.
    {
      std::function<void()> task = std::move(tasks_.front());
      tasks_.pop();
      // Decrement count, indicating thread is no longer available.
      --available_;

      lock.unlock();

      // Run the task.
      try {
        task();
      } catch (const std::exception& e) {
        LOG(ERROR) << "Exception in thread pool task: " << e.what();
      } catch (...) {
        LOG(ERROR) << "Exception in thread pool task: unknown";
      }

      // Destruct task before taking the lock. As a user-provided std::function,
      // it can run arbitrary code during destruction, including code
      // that can reentrantly call into ThreadPool (which would
      // cause a deadlock if we were holding the lock).
    }

    // Update status of empty, maybe
    // Need to recover the lock first
    lock.lock();

    // Increment count, indicating thread is available.
    ++available_;
    if (tasks_.empty() && available_ == total_) {
      complete_ = true;
      completed_.notify_one();
    }

    // Deliberately hold the lock on the backedge, so this thread has an
    // opportunity to acquire a new task before another thread acquires
    // the lock.
  } // while running_
}

C10_DEFINE_SHARED_REGISTRY(
    ThreadPoolRegistry,
    TaskThreadPoolBase,
    int,
    int,
    bool)
} // namespace c10
