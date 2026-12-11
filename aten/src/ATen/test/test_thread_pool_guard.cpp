#include <gtest/gtest.h>

#include <caffe2/utils/threadpool/thread_pool_guard.h>
#include <caffe2/utils/threadpool/pthreadpool-cpp.h>

#if !defined(WIN32)
#if defined(__SANITIZE_THREAD__)
#define PTHREADPOOL_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define PTHREADPOOL_TEST_TSAN 1
#endif
#endif
#endif

#if !defined(WIN32) && !defined(PTHREADPOOL_TEST_TSAN)
#include <sys/wait.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <thread>
#include <vector>
#endif

TEST(TestThreadPoolGuard, TestThreadPoolGuard) {
  auto threadpool_ptr = caffe2::pthreadpool_();

  ASSERT_NE(threadpool_ptr, nullptr);
  {
    caffe2::_NoPThreadPoolGuard g1;
    auto threadpool_ptr1 = caffe2::pthreadpool_();
    ASSERT_EQ(threadpool_ptr1, nullptr);

    {
      caffe2::_NoPThreadPoolGuard g2;
      auto threadpool_ptr2 = caffe2::pthreadpool_();
      ASSERT_EQ(threadpool_ptr2, nullptr);
    }

    // Guard should restore prev value (nullptr)
    auto threadpool_ptr3 = caffe2::pthreadpool_();
    ASSERT_EQ(threadpool_ptr3, nullptr);
  }

  // Guard should restore prev value (pthreadpool_)
  auto threadpool_ptr4 = caffe2::pthreadpool_();
  ASSERT_NE(threadpool_ptr4, nullptr);
  ASSERT_EQ(threadpool_ptr4, threadpool_ptr);
}

TEST(TestThreadPoolGuard, TestRunWithGuard) {
  const std::vector<int64_t> array = {1, 2, 3};

  auto pool = caffe2::pthreadpool();
  int64_t inner = 0;
  {
    // Run on same thread
    caffe2::_NoPThreadPoolGuard g1;
    auto fn = [&array, &inner](const size_t task_id) {
      inner += array[task_id];
    };
    pool->run(fn, 3);

    // confirm the guard is on
    auto threadpool_ptr = caffe2::pthreadpool_();
    ASSERT_EQ(threadpool_ptr, nullptr);
  }
  ASSERT_EQ(inner, 6);
}

// ThreadSanitizer aborts when spawning threads after a multi-threaded fork.
#if !defined(WIN32) && !defined(PTHREADPOOL_TEST_TSAN)
namespace {

int verify_concurrent_post_fork_pool(size_t expected_threads) {
  constexpr size_t kNumThreads = 8;
  std::atomic<size_t> ready{0};
  std::atomic<bool> start{false};
  std::vector<caffe2::PThreadPool*> pools(kNumThreads, nullptr);
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);

  for (size_t i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&, i]() {
      ready.fetch_add(1, std::memory_order_release);
      while (!start.load(std::memory_order_acquire)) {
      }
      pools[i] = caffe2::pthreadpool(expected_threads);
    });
  }

  while (ready.load(std::memory_order_acquire) < kNumThreads) {
    std::this_thread::yield();
  }
  start.store(true, std::memory_order_release);

  for (auto& t : threads) {
    t.join();
  }

  // Every thread must observe the same non-null recreated threadpool.
  caffe2::PThreadPool* first = pools[0];
  for (size_t i = 0; i < kNumThreads; ++i) {
    if (pools[i] == nullptr) {
      return 1;
    }
    if (pools[i] != first) {
      return 2;
    }
  }
  if (first->get_thread_count() != expected_threads) {
    return 3;
  }

  // Verify the recreated threadpool can execute parallel work.
  constexpr size_t kRange = 64;
  std::atomic<size_t> sum{0};
  first->run(
      [&sum](const size_t task_id) {
        sum.fetch_add(task_id + 1, std::memory_order_relaxed);
      },
      kRange);
  if (sum.load(std::memory_order_relaxed) != kRange * (kRange + 1) / 2) {
    return 4;
  }

  return 0;
}

int wait_for_child(pid_t pid, int* status) {
  pid_t waited = -1;
  do {
    waited = waitpid(pid, status, 0);
  } while (waited == -1 && errno == EINTR);
  return waited == pid ? 0 : -1;
}

} // namespace

TEST(TestThreadPoolGuard, TestConcurrentPostForkInit) {
  // Initialize the singleton threadpool in the parent so each forked child
  // inherits a corrupted threadpool and must recreate it on first access.
  auto* parent_pool = caffe2::pthreadpool();
  ASSERT_NE(parent_pool, nullptr);
  const size_t expected_threads = parent_pool->get_thread_count();

  constexpr int kIterations = 20;
  for (int iter = 0; iter < kIterations; ++iter) {
    pid_t pid = fork();
    ASSERT_NE(pid, -1) << "fork() failed";

    if (pid == 0) {
      _exit(verify_concurrent_post_fork_pool(expected_threads));
    }

    int status = 0;
    ASSERT_EQ(wait_for_child(pid, &status), 0);
    ASSERT_TRUE(WIFEXITED(status))
        << "child terminated abnormally (signal " << WTERMSIG(status)
        << ") on iteration " << iter;
    ASSERT_EQ(WEXITSTATUS(status), 0)
        << "child failed post-fork check with code " << WEXITSTATUS(status)
        << " on iteration " << iter;
  }
}

TEST(TestThreadPoolGuard, TestNestedPostForkInit) {
  auto* parent_pool = caffe2::pthreadpool();
  ASSERT_NE(parent_pool, nullptr);
  const size_t expected_threads = parent_pool->get_thread_count();

  pid_t child_pid = fork();
  ASSERT_NE(child_pid, -1) << "fork() failed";

  if (child_pid == 0) {
    int rc = verify_concurrent_post_fork_pool(expected_threads);
    if (rc != 0) {
      _exit(rc);
    }

    // Fork a grandchild from the child after the child recreated its pool to
    // verify the atfork mutex state remains valid across nested forks.
    pid_t grandchild_pid = fork();
    if (grandchild_pid == -1) {
      _exit(10);
    }
    if (grandchild_pid == 0) {
      _exit(verify_concurrent_post_fork_pool(expected_threads));
    }

    int grandchild_status = 0;
    if (wait_for_child(grandchild_pid, &grandchild_status) != 0) {
      _exit(11);
    }
    if (!WIFEXITED(grandchild_status)) {
      _exit(12);
    }
    _exit(WEXITSTATUS(grandchild_status));
  }

  int status = 0;
  ASSERT_EQ(wait_for_child(child_pid, &status), 0);
  ASSERT_TRUE(WIFEXITED(status))
      << "child terminated abnormally (signal " << WTERMSIG(status) << ")";
  ASSERT_EQ(WEXITSTATUS(status), 0)
      << "nested post-fork check failed with code " << WEXITSTATUS(status);
}
#endif
