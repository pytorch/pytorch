#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <mutex>

#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/distributed/c10d/cuda/WindowAllocator.hpp>
#include <torch/csrc/distributed/c10d/nccl2/ProcessGroupNCCL.hpp>

namespace {
using namespace std::chrono_literals;
using c10d::nccl2::DefaultNcclApi;
using c10d::nccl2::ProcessGroupNCCL;

class PendingWindowApi : public DefaultNcclApi {
 public:
  ncclResult_t registrationResult = ncclSuccess;
  bool failAbort = false;
  bool completeRegistration = false;
  std::atomic<int> deregistrations{0};
  std::atomic<int> queriesAfterAbort{0};

  ncclResult_t commWindowRegister(
      ncclComm_t comm,
      void*,
      size_t,
      ncclWindow_t* window,
      int) override {
    std::lock_guard lock(mutex_);
    comm_ = comm;
    window_ = window;
    return registrationResult;
  }

  ncclResult_t commGetAsyncError(ncclComm_t comm, ncclResult_t* status)
      override {
    std::lock_guard lock(mutex_);
    if (aborted_) {
      ++queriesAfterAbort;
      return ncclInvalidArgument;
    }
    if (window_ != nullptr) {
      polled_ = true;
      cv_.notify_all();
      *status = rescue_ || completeRegistration ? ncclSuccess : ncclInProgress;
      if (rescue_ || completeRegistration) {
        *window_ = reinterpret_cast<ncclWindow_t>(1);
        window_ = nullptr;
      }
      return ncclSuccess;
    }
    return DefaultNcclApi::commGetAsyncError(comm, status);
  }

  ncclResult_t commAbort(ncclComm_t comm) override {
    {
      std::unique_lock lock(mutex_);
      abortEntered_ = true;
      cv_.notify_all();
      if (!cv_.wait_for(lock, 10s, [&] { return releaseAbort_; })) {
        return ncclSystemError;
      }
      if (failAbort) {
        return ncclSystemError;
      }
      // NCCL's async job may write the output until abort completes.
      if (window_ != nullptr) {
        *window_ = reinterpret_cast<ncclWindow_t>(1);
        window_ = nullptr;
      }
      aborted_ = true;
    }
    return DefaultNcclApi::commAbort(comm);
  }

  ncclResult_t commWindowDeregister(ncclComm_t, ncclWindow_t) override {
    ++deregistrations;
    return ncclSuccess;
  }

  std::string getLastError(ncclComm_t) override {
    return "injected window registration failure";
  }

  bool waitFor(bool abort) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(
        lock, 5s, [&] { return abort ? abortEntered_ : polled_; });
  }

  void release(bool rescue = false) {
    std::lock_guard lock(mutex_);
    releaseAbort_ = true;
    rescue_ = rescue;
    cv_.notify_all();
  }

  void preparePending() {
    std::lock_guard lock(mutex_);
    completeRegistration = false;
    polled_ = false;
  }

  void finishFailedAbort() {
    // This write happens after registration has unwound; its output must
    // survive.
    *window_ = nullptr;
    EXPECT_EQ(DefaultNcclApi::commAbort(comm_), ncclSuccess);
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  ncclComm_t comm_ = nullptr;
  ncclWindow_t* window_ = nullptr;
  bool polled_ = false;
  bool abortEntered_ = false;
  bool releaseAbort_ = false;
  bool rescue_ = false;
  bool aborted_ = false;
};

class NCCLWindowRegistrationTest
    : public ::testing::TestWithParam<ncclResult_t> {};

void checkPendingRegistration(
    ncclResult_t result,
    bool timeout,
    bool failAbort,
    bool reconfigure = false,
    bool complete = false) {
  if (c10::cuda::device_count() == 0) {
    GTEST_SKIP() << "requires a GPU";
  }
  c10::cuda::CUDAGuard guard(0);
  auto opts = ProcessGroupNCCL::Options::create();
  opts->config.blocking = 0;
  opts->enable_reconfigure = reconfigure;
  opts->timeout = 10s;
  auto pg = c10::make_intrusive<ProcessGroupNCCL>(
      c10::make_intrusive<c10d::HashStore>(), 0, 1, opts);
  auto api = std::make_shared<PendingWindowApi>();
  api->registrationResult = result;
  api->failAbort = failAbort;
  api->completeRegistration = complete;
  pg->setNcclApi(api);
  pg->eagerConnectSingleDevice(c10::Device(c10::DeviceType::CUDA, 0));
  if (reconfigure) {
    c10d::ReconfigureOptions config;
    config.handles =
        std::vector<c10d::ReconfigureHandle>{pg->get_reconfigure_handle()};
    pg->reconfigure(config)->wait();
  }
  if (timeout) {
    opts->timeout = 100ms;
  }
  void* previous = nullptr;
  C10_CUDA_CHECK(cudaMalloc(&previous, 32));
  auto freePrevious =
      c10::make_scope_exit([&] { C10_CUDA_CHECK(cudaFree(previous)); });
  api->completeRegistration = true;
  pg->registerSegment(previous, 32, true);
  EXPECT_TRUE(pg->lookupSegmentWindow(previous).first);
  api->preparePending();
  api->completeRegistration = complete;

  struct Backing {
    std::atomic<int> frees{0};
    void* segment = nullptr;
  };
  auto state = std::make_shared<Backing>();
  auto inner = std::make_shared<
      torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator>(
      [state](size_t size, int, cudaStream_t) {
        C10_CUDA_CHECK(cudaMalloc(&state->segment, size));
        return state->segment;
      },
      [state](void* ptr, size_t, int, cudaStream_t) {
        ++state->frees;
        C10_CUDA_CHECK(cudaFree(ptr));
      });
  auto allocator = c10d::WindowAllocator::create({pg}, 0, inner, true);
  std::weak_ptr<c10d::WindowAllocator::CUDAAllocator> backing = inner;
  auto registration = std::async(std::launch::async, [&] {
    try {
      auto ptr = allocator->raw_alloc(2 * 1024 * 1024);
      allocator->raw_delete(ptr);
      return std::string("registration succeeded");
    } catch (const c10::Error& e) {
      return std::string(e.what_without_backtrace());
    }
  });
  auto rescue = c10::make_scope_exit([&] { api->release(true); });
  if (complete) {
    const auto completed = registration.wait_for(5s);
    EXPECT_EQ(completed, std::future_status::ready);
    api->release(true);
    EXPECT_EQ(registration.get(), "registration succeeded");
    EXPECT_EQ(state->frees, 1);
    EXPECT_EQ(api->deregistrations, 1);
    EXPECT_FALSE(c10d::WindowAllocator::ownsSegment(state->segment, 0));
    EXPECT_NO_THROW(pg->abort());
    return;
  }
  EXPECT_TRUE(api->waitFor(false));
  if (reconfigure) {
    EXPECT_THROW(pg->reconfigure(c10d::ReconfigureOptions()), c10::Error);
  }
  std::future<void> abort;
  if (!timeout) {
    abort = std::async(std::launch::async, [&] { pg->abort(); });
  }
  EXPECT_TRUE(api->waitFor(true));
  EXPECT_EQ(registration.wait_for(0s), std::future_status::timeout);
  EXPECT_EQ(state->frees, 0);
  api->release();
  const auto completed = registration.wait_for(5s);
  EXPECT_EQ(completed, std::future_status::ready);
  if (completed != std::future_status::ready) {
    api->release(true);
  }
  const auto message = registration.get();
  EXPECT_NE(
      message.find(timeout ? "timed out" : "cancelled"), std::string::npos);
  if (abort.valid()) {
    EXPECT_EQ(abort.wait_for(5s), std::future_status::ready);
    EXPECT_NO_THROW(abort.get());
  }
  EXPECT_EQ(pg->getCommPtr(), 0);
  EXPECT_FALSE(pg->lookupSegmentWindow(state->segment).first);
  EXPECT_FALSE(pg->lookupSegmentWindow(previous).first);
  EXPECT_EQ(api->deregistrations, 0);
  EXPECT_EQ(api->queriesAfterAbort, 0);
  EXPECT_EQ(state->frees, failAbort ? 0 : 1);
  EXPECT_EQ(c10d::WindowAllocator::ownsSegment(state->segment, 0), failAbort);
  if (failAbort) {
    allocator.reset();
    inner.reset();
    EXPECT_FALSE(backing.expired());
    api->finishFailedAbort();
  }
}

TEST_P(NCCLWindowRegistrationTest, AbortPendingRegistration) {
  checkPendingRegistration(GetParam(), false, false);
}

TEST_P(NCCLWindowRegistrationTest, CompletedRegistration) {
  checkPendingRegistration(GetParam(), false, false, false, true);
}

TEST_P(NCCLWindowRegistrationTest, RegistrationTimeout) {
  checkPendingRegistration(GetParam(), true, false);
}

TEST_P(NCCLWindowRegistrationTest, FailedAbortRetainsStorage) {
  checkPendingRegistration(GetParam(), false, true);
}

#ifdef NCCL_HAS_COMM_REVOKE
TEST_P(NCCLWindowRegistrationTest, AbortPendingReconfigurableRegistration) {
  checkPendingRegistration(GetParam(), false, false, true);
}
#endif

INSTANTIATE_TEST_SUITE_P(
    ReturnStatus,
    NCCLWindowRegistrationTest,
    ::testing::Values(ncclSuccess, ncclInProgress));
} // namespace
