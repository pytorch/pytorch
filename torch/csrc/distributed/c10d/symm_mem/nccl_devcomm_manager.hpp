#pragma once

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#ifdef USE_ROCM
#include <c10/cuda/CUDAGraphsC10Utils.h>
#endif
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <c10/util/env.h>
#include <torch/csrc/distributed/c10d/symm_mem/nccl_dev_cap.hpp>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef NCCL_HAS_SYMMEM_SUPPORT

namespace c10d::symmetric_memory {

// Manages NCCL device communicators for symmetric memory operations.
// This is a singleton class that maintains a registry of device communicators
// organized by process group name and an optional key (typically the caller
// function name). This allows different functions within the same process group
// to use different device communicators, which is useful for concurrent
// collective operations.
//
// The registry uses a two-level map structure:
// - First level: keyed by process group name
// - Second level: keyed by an optional key (defaults to caller function name)
//
// Device communicators are stored by value in the registry, but methods return
// references wrapped in std::optional for safe access.
class TORCH_API NCCLDevCommManager {
 public:
  // Constructor
  // @param device The CUDA device this manager is associated with
  explicit NCCLDevCommManager(const c10::Device device) : device_(device) {}

  // Per-device singleton: Defined out-of-line in nccl_devcomm_manager.cpp
  // (libtorch_cuda) so the function-local registry is process-wide. An inline
  // definition is hidden by
  // `-fvisibility-inlines-hidden`, so a separately linked DSO (e.g.
  // torch._nccl_ep) gets its own empty map and cannot see ProcessGroup / hook
  // registration.
  static NCCLDevCommManager& get(const c10::Device device);

#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
  // Get an NCCL device communicator for a group, for the caller function.  By
  // default, we search for the device communicator using the caller function
  // name as the key.  If you previously registered a device communicator with a
  // different key, you should provide that key instead.
  // Returns std::nullopt if the device communicator is not found.
  // Example:
  // void foo(const std::string& group_name) {
  //   // Try to get first.
  //   auto devcomm_opt = get_devcomm(group_name);
  //   if (!devcomm_opt) {
  //     // Not found, create then register.
  //     ncclDevComm devcomm = ncclDevCommCreate(...);
  //     devcomm_opt = register_devcomm(group_name, devcomm);
  //   }
  //   ncclDevComm& devcomm_ref = *devcomm_opt;
  //   // Use devcomm_ref
  // }
  // The reference points into the registry and dangles once the group's comm
  // is replaced or unregistered; copy the devcomm if that can happen first.
  std::optional<std::reference_wrapper<ncclDevComm>> get_devcomm(
      const std::string& group_name,
      const std::string& key = __builtin_FUNCTION()) {
    std::lock_guard<std::mutex> lock(mutex_);
    // First, look up the group in the registry
    auto group_it = devcomm_registry_.find(group_name);
    if (group_it == devcomm_registry_.end()) {
      return std::nullopt;
    }
    // Then, look up the key within that group's map
    auto key_it = group_it->second.find(key);
    if (key_it == group_it->second.end()) {
      return std::nullopt;
    }
    // Return a reference wrapper to the device communicator
    // Using reference_wrapper because std::optional cannot hold references
    // directly
    return std::make_optional(std::ref(key_it->second));
  }
#endif // NCCL_HAS_SYMMEM_DEVICE_SUPPORT

  // Per-communicator lease coordinating lock-free consumer borrows with
  // producer teardown. Bit 63 marks retirement; bits 0..62 hold active borrows.
  struct CommLease {
    static constexpr uint64_t kRetiringMask = uint64_t{1} << 63;

    CommLease(ncclComm_t c, uint64_t g, bool nb) noexcept
        : comm(c), generation(g), nonblocking(nb) {}

    ncclComm_t comm;
    uint64_t generation;
    std::atomic<bool> nonblocking;
    std::atomic<uint64_t> state{0};
    std::mutex wait_mutex;
    std::condition_variable wait_cv;
    std::vector<std::function<void()>> retire_callbacks;

    bool try_acquire() noexcept {
      uint64_t cur = state.load(std::memory_order_acquire);
      while ((cur & kRetiringMask) == 0) {
        if (state.compare_exchange_weak(
                cur,
                cur + 1,
                std::memory_order_acq_rel,
                std::memory_order_acquire)) {
          return true;
        }
      }
      return false;
    }

    void release() noexcept {
      const uint64_t prev = state.fetch_sub(1, std::memory_order_acq_rel);
      if ((prev & kRetiringMask) != 0 && (prev & ~kRetiringMask) == 1) {
        std::lock_guard<std::mutex> lock(wait_mutex);
        wait_cv.notify_all();
      }
    }

    template <typename TimeoutFn>
    bool retire_and_drain_lazy(TimeoutFn&& get_timeout) {
      const uint64_t prev =
          state.fetch_or(kRetiringMask, std::memory_order_acq_rel);
      if ((prev & ~kRetiringMask) == 0) {
        return true;
      }
      const auto timeout = get_timeout();
      std::unique_lock<std::mutex> lock(wait_mutex);
      return wait_cv.wait_for(lock, timeout, [&] {
        return (state.load(std::memory_order_acquire) & ~kRetiringMask) == 0;
      });
    }

    bool retire_and_drain(std::chrono::milliseconds timeout) {
      return retire_and_drain_lazy([timeout] { return timeout; });
    }

    bool is_live() const noexcept {
      return (state.load(std::memory_order_acquire) & kRetiringMask) == 0;
    }

    // Register a one-shot callback invoked after this lease retires and all
    // active borrows drain (either during unregister_comm/register_comm or when
    // a previously timed-out lease is later pruned after draining). Returns
    // false if the lease is already retiring.
    bool add_retire_callback(std::function<void()> cb) {
      std::lock_guard<std::mutex> lock(wait_mutex);
      if (!is_live()) {
        return false;
      }
      retire_callbacks.push_back(std::move(cb));
      return true;
    }

    // Drain and invoke all registered retire callbacks at most once.
    void run_retire_callbacks() noexcept {
      std::vector<std::function<void()>> callbacks;
      {
        std::lock_guard<std::mutex> lock(wait_mutex);
        callbacks.swap(retire_callbacks);
      }
      for (auto& cb : callbacks) {
        if (cb) {
          try {
            cb();
          } catch (const std::exception& e) {
            TORCH_WARN("NCCL CommLease retire callback failed: ", e.what());
          } catch (...) {
            TORCH_WARN(
                "NCCL CommLease retire callback failed with unknown exception");
          }
        }
      }
    }
  };

  // RAII lease keeping a borrowed host communicator from being destroyed or
  // aborted by its producer until the consumer finishes using it (or the
  // producer's bounded drain timeout expires).
  class CommBorrowGuard {
   public:
    CommBorrowGuard() = default;
    explicit CommBorrowGuard(std::shared_ptr<CommLease> lease) noexcept
        : lease_(std::move(lease)) {}

    CommBorrowGuard(const CommBorrowGuard&) = delete;
    CommBorrowGuard& operator=(const CommBorrowGuard&) = delete;

    CommBorrowGuard(CommBorrowGuard&&) noexcept = default;

    CommBorrowGuard& operator=(CommBorrowGuard&& other) noexcept {
      if (this != &other) {
        release();
        lease_ = std::move(other.lease_);
      }
      return *this;
    }

    ~CommBorrowGuard() noexcept {
      release();
    }

    ncclComm_t comm() const noexcept {
      return lease_ ? lease_->comm : nullptr;
    }

    uint64_t generation() const noexcept {
      return lease_ ? lease_->generation : 0;
    }

    bool nonblocking() const noexcept {
      return lease_ ? lease_->nonblocking.load(std::memory_order_acquire)
                    : false;
    }

    const std::shared_ptr<CommLease>& lease() const noexcept {
      return lease_;
    }

    explicit operator bool() const noexcept {
      return lease_ != nullptr;
    }

    void release() noexcept {
      if (auto lease = std::exchange(lease_, nullptr)) {
        lease->release();
      }
    }

   private:
    std::shared_ptr<CommLease> lease_;
  };

  // Attempt to borrow the currently registered host communicator and its
  // monotonic generation for `group_name`. Returns std::nullopt if no comm is
  // registered or if the comm is retiring.
  std::optional<CommBorrowGuard> try_borrow_comm(
      const std::string& group_name) {
    std::shared_ptr<CommLease> lease;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = comm_registry_.find(group_name);
      if (it == comm_registry_.end() || it->second == nullptr ||
          it->second->comm == nullptr) {
        return std::nullopt;
      }
      lease = it->second;
    }
    if (!lease->try_acquire()) {
      return std::nullopt;
    }
    return CommBorrowGuard(std::move(lease));
  }

  // Attempt to borrow the registered host communicator for `group_name` only if
  // both its pointer and monotonic generation match `(expected_comm,
  // expected_generation)`. Eliminates pointer-ABA reuse across reconfigure().
  std::optional<CommBorrowGuard> try_borrow_comm(
      const std::string& group_name,
      ncclComm_t expected_comm,
      uint64_t expected_generation) {
    if (expected_comm == nullptr || expected_generation == 0) {
      return std::nullopt;
    }
    std::shared_ptr<CommLease> lease;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = comm_registry_.find(group_name);
      if (it == comm_registry_.end() || it->second == nullptr ||
          it->second->comm != expected_comm ||
          it->second->generation != expected_generation) {
        return std::nullopt;
      }
      lease = it->second;
    }
    if (!lease->try_acquire()) {
      return std::nullopt;
    }
    return CommBorrowGuard(std::move(lease));
  }

  // Check without bumping active borrow count that `(expected_comm,
  // expected_generation)` is still the live registered comm.
  bool has_live_comm(
      const std::string& group_name,
      ncclComm_t expected_comm,
      uint64_t expected_generation) {
    if (expected_comm == nullptr || expected_generation == 0) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = comm_registry_.find(group_name);
    if (it == comm_registry_.end() || it->second == nullptr) {
      return false;
    }
    return it->second->comm == expected_comm &&
        it->second->generation == expected_generation && it->second->is_live();
  }

  // Get a host-side NCCL communicator for a group.
  // This is the regular host-side communicator, not the device communicator.
  // @param group_name The process group name
  // @return The host-side NCCL communicator
  // @throws TORCH_CHECK if the communicator is not found
  ncclComm_t get_comm(const std::string& group_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = comm_registry_.find(group_name);
    if (it == comm_registry_.end() || it->second == nullptr) {
      TORCH_CHECK(
          false,
          "NCCL host communicator for group ",
          group_name,
          " not found. Have you rendezvoused any tensor with this group?");
    }
    return it->second->comm;
  }

#ifdef USE_ROCM
  uint64_t get_comm_generation(const std::string& group_name, ncclComm_t comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto comm_it = comm_registry_.find(group_name);
    TORCH_CHECK(
        comm_it != comm_registry_.end() && comm_it->second != nullptr &&
            comm_it->second->comm == comm,
        "ROCm NCCL communicator registration for group '",
        group_name,
        "' changed before its generation was read");
    return comm_it->second->generation;
  }

  bool comm_registration_is_live(
      const std::string& group_name,
      ncclComm_t comm,
      uint64_t generation) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto comm_it = comm_registry_.find(group_name);
    return comm_it != comm_registry_.end() && comm_it->second != nullptr &&
        comm_it->second->comm == comm &&
        comm_it->second->generation == generation;
  }

  bool comm_has_device_api_support(
      const std::string& group_name,
      ncclComm_t comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto comm_it = comm_registry_.find(group_name);
    auto support_it = group_to_device_api_support_.find(group_name);
    return comm_it != comm_registry_.end() && comm_it->second != nullptr &&
        comm_it->second->comm == comm &&
        support_it != group_to_device_api_support_.end() && support_it->second;
  }

  bool capture_allocation_supported() {
    if (c10::utils::check_env("TORCH_NCCL_SYMM_MEM_DISABLE_CAPTURE_ALLOC") ==
        true) {
      return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (capture_setup_stream_ == nullptr) {
      return false;
    }
    for (const auto& [_, supported] : group_to_capture_allocation_support_) {
      if (supported) {
        return true;
      }
    }
    return false;
  }

  std::mutex& capture_setup_mutex() {
    return capture_setup_mutex_;
  }

  cudaStream_t capture_setup_stream() {
    std::lock_guard<std::mutex> lock(mutex_);
    TORCH_CHECK(
        capture_setup_stream_ != nullptr,
        "ROCm NCCL symmetric-memory capture setup stream is unavailable");
    return capture_setup_stream_;
  }
#endif

#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
  // Register a device communicator for a group. If `key` is not
  // specified, we use the caller function name as the default `key`, to
  // distinguish between different collective functions within the same group.
  // You can provide your own `key` if your function uses two different
  // device communicators on the same group at the same time, for example,
  // when concurrent collective operations are used.
  // Returns a reference to the newly registered device communicator.
  // @throws TORCH_CHECK if the device communicator is already registered for
  //         the given group and key combination.
  // Example:
  // void foo(const std::string& group_name) {
  //   // Try to get first.
  //   auto devcomm_opt = get_devcomm(group_name);
  //   if (!devcomm_opt) {
  //     // Not found, create then register.
  //     ncclDevComm devcomm = ncclDevCommCreate(...);
  //     devcomm_opt = register_devcomm(group_name, devcomm);
  //   }
  //   ncclDevComm& devcomm_ref = *devcomm_opt;
  //   // Use devcomm_ref
  // }
  // void bar(const std::string& group_name) {
  //   ncclDevComm devcomm0 = ncclDevCommCreate(...);
  //   ncclDevComm devcomm1 = ncclDevCommCreate(...);
  //   // You can provide your own `key` if you want to, for example, to
  //   // distinguish between concurrent collective operations.
  //   register_devcomm(group_name, devcomm0, "bar0");
  //   register_devcomm(group_name, devcomm1, "bar1");
  // }
  std::optional<std::reference_wrapper<ncclDevComm>> register_devcomm(
      const std::string& group_name,
      ncclDevComm devcomm,
      const std::string& key = __builtin_FUNCTION()) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Ensure the group exists in the registry, creating an empty map if needed
    auto [group_it, inserted] = devcomm_registry_.try_emplace(
        group_name, std::unordered_map<std::string, ncclDevComm>());
    auto& group_map = group_it->second;
    // Try to insert the device communicator with the given key
    // Use std::move to avoid copying the device communicator
    auto [key_it, key_inserted] =
        group_map.try_emplace(key, std::move(devcomm));
    if (!key_inserted) {
      // Already registered - this is a programming error, so throw
      TORCH_CHECK(
          false,
          "NCCL device communicator for group ",
          group_name,
          " with key ",
          key,
          " already registered.");
    }
    // Return a reference to the newly registered device communicator
    return std::make_optional(std::ref(key_it->second));
  }
#endif // NCCL_HAS_SYMMEM_DEVICE_SUPPORT

  // Register the host-side NCCL communicator for `group_name` on this
  // manager's device. Last-write-wins so a successor PG can replace the
  // entry before the prior PG's destructor runs (e.g. restart-after-error).
  // Producers must retire their entry before invalidating the communicator;
  // destructor cleanup remains a fallback.
  void register_comm(
      const std::string& group_name,
      ncclComm_t comm,
      bool nonblocking = false) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto registered_comm = comm_registry_.find(group_name);
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
    // Device communicators are built from a specific host comm, so a
    // replacement invalidates every one of them. Drop them here or
    // `get_devcomm` would hand a kernel a devcomm tied to a comm this registry
    // no longer owns, and `~NCCLDevCommManager` would pass the successor's comm
    // to `ncclDevCommDestroy` alongside a predecessor-built devcomm. The erase
    // skips `ncclDevCommDestroy` for the reason given at `unregister_comm`.
    //
    // Identity is the pointer alone, so a successor at a recycled `ncclComm_t`
    // address looks like a re-registration and skips the eviction. Producers
    // that retire before invalidating their comm (nccl2, and ProcessGroupNCCL
    // on ROCm) rule that out; on CUDA, ProcessGroupNCCL keeps the entry of a
    // destroyed comm, so a successor after destroy_process_group can reach it.
    if (registered_comm != comm_registry_.end() &&
        registered_comm->second != nullptr &&
        registered_comm->second->comm != comm) {
      devcomm_registry_.erase(group_name);
    }
#endif
#ifdef USE_ROCM
    bool device_api_support = false;
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
    ncclCommProperties_t comm_props = NCCL_COMM_PROPERTIES_INITIALIZER;
    device_api_support =
        ncclCommQueryProperties(comm, &comm_props) == ncclSuccess &&
        comm_props.deviceApiSupport;
#endif
    group_to_device_api_support_[group_name] = device_api_support;

    bool capture_allocation_support = false;
#if NCCL_VERSION_CODE >= NCCL_VERSION(2, 30, 7)
    int runtime_version = 0;
    capture_allocation_support =
        ncclGetVersion(&runtime_version) == ncclSuccess &&
        runtime_version >= NCCL_VERSION(2, 30, 7) && device_api_support;
    if (capture_allocation_support && capture_setup_stream_ == nullptr) {
      c10::cuda::CUDAGuard device_guard(device_);
      const cudaError_t status = cudaStreamCreateWithFlags(
          &capture_setup_stream_, cudaStreamNonBlocking);
      if (status != cudaSuccess) {
        capture_setup_stream_ = nullptr;
        capture_allocation_support = false;
        TORCH_WARN(
            "Failed to create the ROCm NCCL symmetric-memory capture setup "
            "stream: ",
            cudaGetErrorString(status));
      }
    }
#endif
    group_to_capture_allocation_support_[group_name] =
        capture_allocation_support;
#endif
    if (registered_comm != comm_registry_.end() &&
        registered_comm->second != nullptr &&
        registered_comm->second->comm == comm &&
        registered_comm->second->is_live()) {
      registered_comm->second->nonblocking.store(
          nonblocking, std::memory_order_release);
      return;
    }
    std::vector<std::shared_ptr<CommLease>> drained_leases;
    if (!retiring_leases_.empty()) {
      std::erase_if(retiring_leases_, [&drained_leases](auto& entry) {
        if (entry.second == nullptr) {
          return true;
        }
        if ((entry.second->state.load(std::memory_order_acquire) &
             ~CommLease::kRetiringMask) == 0) {
          drained_leases.push_back(std::move(entry.second));
          return true;
        }
        return false;
      });
    }
    if (registered_comm != comm_registry_.end()) {
      if (!stash_if_borrows_active_locked(registered_comm->second)) {
        drained_leases.push_back(registered_comm->second);
      }
    }
    comm_registry_[group_name] =
        std::make_shared<CommLease>(comm, ++next_comm_generation_, nonblocking);
    if (!drained_leases.empty()) {
      lock.unlock();
      for (const auto& lease : drained_leases) {
        lease->run_retire_callbacks();
      }
    }
  }

  // Unregister `group_name` on this manager's device. Safe to call when
  // nothing is registered. Does not destroy the host comm; lifetime stays
  // with the producer.
  //
  // Neither overload calls `ncclDevCommDestroy` on the entries it drops: it is
  // collective (it deregisters the devcomm's resource window), so it cannot run
  // on the unilateral abort path. Comm teardown, on abort as on destroy,
  // reclaims those windows instead: RCCL's commFree always runs
  // ncclDevrFinalize, and NCCL's runs it for every comm with symmetric support,
  // which ncclDevCommCreate requires. GIN contexts are not reclaimed that way.
  // These devcomms request none, but a comm that enabled GIN elsewhere attaches
  // contexts to them anyway, so this holds for single-node symmetric memory.
  //
  // This key-only form is retained for CUDA callers. ROCm teardown uses the
  // identity-safe overload below.
  void unregister_comm(const std::string& group_name) {
    std::shared_ptr<CommLease> retired_lease;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = comm_registry_.find(group_name);
      if (it != comm_registry_.end()) {
        if (!stash_if_borrows_active_locked(it->second)) {
          retired_lease = it->second;
        }
        comm_registry_.erase(it);
      }
#ifdef USE_ROCM
      group_to_device_api_support_.erase(group_name);
      group_to_capture_allocation_support_.erase(group_name);
#endif
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
      devcomm_registry_.erase(group_name);
#endif
    }
    if (retired_lease != nullptr) {
      retired_lease->run_retire_callbacks();
    }
  }

  // Drop the entry only if the currently registered comm is still `comm`.
  // Used by producers that want to retire their comm before destroying or
  // aborting it without clobbering a successor that already replaced it.
  // Waits up to TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC (default 5000ms)
  // for active consumer borrows of that lease to finish. Returns true if
  // drained (or if `comm` is not currently registered for `group_name`), or
  // false on timeout (in which case the caller should skip destroying or
  // aborting `comm` to avoid use-after-free).
  bool unregister_comm(const std::string& group_name, ncclComm_t comm) {
    if (comm == nullptr) {
      return true;
    }
    std::shared_ptr<CommLease> lease;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = comm_registry_.find(group_name);
      if (it != comm_registry_.end() && it->second != nullptr &&
          it->second->comm == comm) {
        lease = std::move(it->second);
        const uint64_t prev = lease->state.fetch_or(
            CommLease::kRetiringMask, std::memory_order_acq_rel);
        comm_registry_.erase(it);
#ifdef USE_ROCM
        group_to_device_api_support_.erase(group_name);
        group_to_capture_allocation_support_.erase(group_name);
#endif
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
        devcomm_registry_.erase(group_name);
#endif
        if ((prev & ~CommLease::kRetiringMask) != 0) {
          retiring_leases_[comm] = lease;
        }
      } else {
        auto rit = retiring_leases_.find(comm);
        if (rit == retiring_leases_.end() || rit->second == nullptr) {
          return true;
        }
        lease = rit->second;
      }
    }
    const bool drained =
        lease->retire_and_drain_lazy(comm_borrow_drain_timeout);
    if (drained) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        auto rit = retiring_leases_.find(comm);
        if (rit != retiring_leases_.end() && rit->second == lease) {
          retiring_leases_.erase(rit);
        }
      }
      lease->run_retire_callbacks();
    }
    return drained;
  }

#ifdef USE_ROCM
  // Same as above, but identified by the generation the caller was handed when
  // it registered. A successor can be handed the predecessor's freed
  // `ncclComm_t` address, which the pointer-only overload cannot tell apart,
  // so a delayed predecessor teardown would erase the successor's entry.
  void unregister_comm(
      const std::string& group_name,
      ncclComm_t comm,
      uint64_t generation) {
    std::shared_ptr<CommLease> retired_lease;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = comm_registry_.find(group_name);
      if (it != comm_registry_.end() && it->second != nullptr &&
          it->second->comm == comm && it->second->generation == generation) {
        if (!stash_if_borrows_active_locked(it->second)) {
          retired_lease = it->second;
        }
        comm_registry_.erase(it);
        group_to_device_api_support_.erase(group_name);
        group_to_capture_allocation_support_.erase(group_name);
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
        devcomm_registry_.erase(group_name);
#endif
      }
    }
    if (retired_lease != nullptr) {
      retired_lease->run_retire_callbacks();
    }
  }
#endif // USE_ROCM

  // Destructor: Clean up all registered device communicators.
  // This is a best-effort cleanup. If the CUDA context has already been
  // destroyed, the cleanup will be skipped. All errors are caught and ignored
  // to prevent exceptions from propagating during destruction.
  ~NCCLDevCommManager() noexcept {
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
    // Best effort to destroy the device communicators. Skip if CUDA context has
    // exited.
    try {
      c10::cuda::CUDAGuard guard(device_);
      // Make sure all kernels have completed before destroying the device
      // communicator. This is important to ensure no kernels are still using
      // the device communicator when we destroy it.
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      // Fallback path; see `unregister_comm` for why an earlier erase does not
      // need `ncclDevCommDestroy`. Producers that retire before invalidating
      // their comm leave nothing here, but on CUDA stock ProcessGroupNCCL keeps
      // the entries of destroyed comms, so a comm reaching here may already be
      // destroyed.
      for (auto& [group_name, group_map] : devcomm_registry_) {
        // Find the host communicator for the group.
        // Device communicators need the host communicator for destruction.
        auto comm_it = comm_registry_.find(group_name);
        if (comm_it != comm_registry_.end() && comm_it->second != nullptr) {
          // Destroy each device communicator in this group
          for (auto& [_, devcomm] : group_map) {
            // Destroy the device communicator using the host communicator
#ifdef USE_ROCM
            // RCCL 2.30.7 ncclDevCommDestroy leaves the calling thread in
            // Relaxed capture mode whether or not a capture is active, and
            // invalidates an active one. The balanced guard restores the
            // caller's mode on exit.
            // TODO: drop this guard once RCCL restores the caller's capture
            // thread mode.
            c10::cuda::CUDAStreamCaptureModeGuard capture_mode_guard{
                cudaStreamCaptureModeRelaxed};
#endif
            ncclDevCommDestroy(comm_it->second->comm, &devcomm);
          }
        }
      }
    } catch (...) {
      // Ignore the error - we're in a destructor and can't throw
      // Log a warning for debugging purposes
      LOG(WARNING)
          << "Failed to destroy the NCCL device communicator, skipping";
    }
#endif // NCCL_HAS_SYMMEM_DEVICE_SUPPORT
#ifdef USE_ROCM
    if (capture_setup_stream_ != nullptr) {
      try {
        c10::cuda::CUDAGuard guard(device_);
        C10_CUDA_CHECK_WARN(cudaStreamDestroy(capture_setup_stream_));
      } catch (...) {
        LOG(WARNING) << "Failed to destroy the ROCm NCCL symmetric-memory "
                        "capture setup stream, skipping";
      }
    }
#endif
  }

 private:
  // Device where the NCCL device communicator manager is created.
  // The manager is device-specific and cannot be used across multiple devices.
  const c10::Device device_;

  // Mutex to protect the registry maps.
  std::mutex mutex_;

  // Map from process group name to the active host-side NCCL communicator
  // lease. Each lease owns its monotonic generation and lock-free borrow state,
  // preventing pointer-ABA collisions across reconfigure().
  bool stash_if_borrows_active_locked(const std::shared_ptr<CommLease>& lease) {
    if (lease == nullptr || lease->comm == nullptr) {
      return false;
    }
    const uint64_t prev = lease->state.fetch_or(
        CommLease::kRetiringMask, std::memory_order_acq_rel);
    if ((prev & ~CommLease::kRetiringMask) != 0) {
      retiring_leases_[lease->comm] = lease;
      return true;
    }
    return false;
  }

  std::unordered_map<std::string, std::shared_ptr<CommLease>> comm_registry_;
  // Leases still draining (or abandoned after drain timeout), keyed by raw
  // ncclComm_t so concurrent or repeat unregister_comm() calls observe the
  // same drain state instead of returning true prematurely.
  std::unordered_map<ncclComm_t, std::shared_ptr<CommLease>> retiring_leases_;
  uint64_t next_comm_generation_{0};

#ifdef USE_ROCM
  std::unordered_map<std::string, bool> group_to_device_api_support_;
  std::unordered_map<std::string, bool> group_to_capture_allocation_support_;
  cudaStream_t capture_setup_stream_{nullptr};
  std::mutex capture_setup_mutex_;
#endif

#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
  // A two-level map for device communicators:
  // - First level: keyed by process group name
  // - Second level: keyed by an optional key (defaults to caller function name
  //   via __builtin_FUNCTION())
  //
  // This structure allows multiple device communicators per process group,
  // which is useful when different functions need separate device communicators
  // for concurrent operations. The key defaults to the caller's function name,
  // but can be customized for cases where a single function needs multiple
  // device communicators.
  std::unordered_map<std::string, std::unordered_map<std::string, ncclDevComm>>
      devcomm_registry_;
#endif // NCCL_HAS_SYMMEM_DEVICE_SUPPORT

  static std::chrono::milliseconds comm_borrow_drain_timeout() {
    constexpr int64_t kDefaultTimeoutMs = 5000;
    constexpr int64_t kMaxTimeoutMs = 24LL * 60 * 60 * 1000;
    auto env =
        c10::utils::get_env("TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC");
    if (env.has_value() && !env->empty()) {
      try {
        size_t pos = 0;
        int64_t parsed = std::stoll(*env, &pos);
        if (pos == env->size() && parsed >= 0 && parsed <= kMaxTimeoutMs) {
          return std::chrono::milliseconds(parsed);
        }
      } catch (...) {
      }
      static std::atomic<bool> warned{false};
      if (!warned.exchange(true, std::memory_order_relaxed)) {
        LOG(WARNING) << "Invalid TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC='"
                     << *env << "' (expected 0.." << kMaxTimeoutMs
                     << "), falling back to " << kDefaultTimeoutMs << "ms";
      }
    }
    return std::chrono::milliseconds(kDefaultTimeoutMs);
  }
};

} // namespace c10d::symmetric_memory
#endif // NCCL_HAS_SYMMEM_SUPPORT
