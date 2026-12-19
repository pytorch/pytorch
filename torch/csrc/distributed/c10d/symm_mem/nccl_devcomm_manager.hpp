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
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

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

  // RAII lease keeping a borrowed host communicator from being destroyed or
  // aborted by its producer until the consumer finishes using it (or the
  // producer's bounded drain timeout expires).
  class CommBorrowGuard {
   public:
    CommBorrowGuard() = default;
    CommBorrowGuard(NCCLDevCommManager* manager, ncclComm_t comm) noexcept
        : manager_(manager), comm_(comm) {}

    CommBorrowGuard(const CommBorrowGuard&) = delete;
    CommBorrowGuard& operator=(const CommBorrowGuard&) = delete;

    CommBorrowGuard(CommBorrowGuard&& other) noexcept
        : manager_(std::exchange(other.manager_, nullptr)),
          comm_(std::exchange(other.comm_, nullptr)) {}

    CommBorrowGuard& operator=(CommBorrowGuard&& other) noexcept {
      if (this != &other) {
        release();
        manager_ = std::exchange(other.manager_, nullptr);
        comm_ = std::exchange(other.comm_, nullptr);
      }
      return *this;
    }

    ~CommBorrowGuard() noexcept {
      release();
    }

    ncclComm_t comm() const noexcept {
      return comm_;
    }

    explicit operator bool() const noexcept {
      return manager_ != nullptr && comm_ != nullptr;
    }

    void release() noexcept {
      if (manager_ != nullptr && comm_ != nullptr) {
        auto* manager = std::exchange(manager_, nullptr);
        auto comm = std::exchange(comm_, nullptr);
        manager->release_borrow(comm);
      }
    }

   private:
    NCCLDevCommManager* manager_{nullptr};
    ncclComm_t comm_{nullptr};
  };

  // Attempt to borrow the registered host communicator for `group_name`.
  // Returns std::nullopt if no comm is registered, if `expected_comm` is
  // non-null and does not match, or if the comm is retiring.
  std::optional<CommBorrowGuard> try_borrow_comm(
      const std::string& group_name,
      ncclComm_t expected_comm = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = group_to_comm_.find(group_name);
    if (it == group_to_comm_.end()) {
      return std::nullopt;
    }
    ncclComm_t comm = it->second;
    if (comm == nullptr) {
      return std::nullopt;
    }
    if (expected_comm != nullptr && comm != expected_comm) {
      return std::nullopt;
    }
    if (retiring_comms_.find(comm) != retiring_comms_.end()) {
      return std::nullopt;
    }
    ++active_borrows_[comm];
    return CommBorrowGuard(this, comm);
  }

  // Get a host-side NCCL communicator for a group.
  // This is the regular host-side communicator, not the device communicator.
  // @param group_name The process group name
  // @return The host-side NCCL communicator
  // @throws TORCH_CHECK if the communicator is not found
  ncclComm_t get_comm(const std::string& group_name) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = group_to_comm_.find(group_name);
    if (it == group_to_comm_.end()) {
      TORCH_CHECK(
          false,
          "NCCL host communicator for group ",
          group_name,
          " not found. Have you rendezvoused any tensor with this group?");
    }
    return it->second;
  }

#ifdef USE_ROCM
  uint64_t get_comm_generation(const std::string& group_name, ncclComm_t comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto comm_it = group_to_comm_.find(group_name);
    auto generation_it = group_to_comm_generation_.find(group_name);
    TORCH_CHECK(
        comm_it != group_to_comm_.end() && comm_it->second == comm &&
            generation_it != group_to_comm_generation_.end(),
        "ROCm NCCL communicator registration for group '",
        group_name,
        "' changed before its generation was read");
    return generation_it->second;
  }

  bool comm_registration_is_live(
      const std::string& group_name,
      ncclComm_t comm,
      uint64_t generation) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto comm_it = group_to_comm_.find(group_name);
    auto generation_it = group_to_comm_generation_.find(group_name);
    return comm_it != group_to_comm_.end() && comm_it->second == comm &&
        generation_it != group_to_comm_generation_.end() &&
        generation_it->second == generation;
  }

  bool comm_has_device_api_support(
      const std::string& group_name,
      ncclComm_t comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto comm_it = group_to_comm_.find(group_name);
    auto support_it = group_to_device_api_support_.find(group_name);
    return comm_it != group_to_comm_.end() && comm_it->second == comm &&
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
  void register_comm(const std::string& group_name, ncclComm_t comm) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto registered_comm = group_to_comm_.find(group_name);
    [[maybe_unused]] const bool is_new_registration =
        registered_comm == group_to_comm_.end() ||
        registered_comm->second != comm;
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
    if (registered_comm != group_to_comm_.end() &&
        registered_comm->second != comm) {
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
    group_to_comm_[group_name] = comm;
    auto borrow_it = active_borrows_.find(comm);
    if (borrow_it == active_borrows_.end() || borrow_it->second == 0) {
      retiring_comms_.erase(comm);
    }
#ifdef USE_ROCM
    if (is_new_registration ||
        group_to_comm_generation_.find(group_name) ==
            group_to_comm_generation_.end()) {
      group_to_comm_generation_[group_name] = next_comm_generation_++;
    }
#endif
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
    std::lock_guard<std::mutex> lock(mutex_);
    group_to_comm_.erase(group_name);
#ifdef USE_ROCM
    group_to_device_api_support_.erase(group_name);
    group_to_capture_allocation_support_.erase(group_name);
    group_to_comm_generation_.erase(group_name);
#endif
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
    devcomm_registry_.erase(group_name);
#endif
  }

  // Drop the entry only if the currently registered comm is still `comm`.
  // Delayed cleanup for an old process group is therefore a no-op after a
  // same-name successor has registered. Marks `comm` as retiring and waits up
  // to TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC (default 5000ms) for active
  // borrows to release. Returns true if drained, false if timed out.
  bool unregister_comm(const std::string& group_name, ncclComm_t comm) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = group_to_comm_.find(group_name);
    if (it != group_to_comm_.end() && it->second == comm) {
      group_to_comm_.erase(it);
#ifdef USE_ROCM
      group_to_device_api_support_.erase(group_name);
      group_to_capture_allocation_support_.erase(group_name);
      group_to_comm_generation_.erase(group_name);
#endif
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
      devcomm_registry_.erase(group_name);
#endif
    }
    if (comm == nullptr) {
      return true;
    }
    retiring_comms_.insert(comm);
    const auto timeout = comm_borrow_drain_timeout();
    const bool drained = borrow_cv_.wait_for(lock, timeout, [&] {
      auto borrow_it = active_borrows_.find(comm);
      return borrow_it == active_borrows_.end() || borrow_it->second == 0;
    });
    if (drained) {
      active_borrows_.erase(comm);
      retiring_comms_.erase(comm);
      return true;
    }
    return false;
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
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = group_to_comm_.find(group_name);
    auto generation_it = group_to_comm_generation_.find(group_name);
    if (it != group_to_comm_.end() && it->second == comm &&
        generation_it != group_to_comm_generation_.end() &&
        generation_it->second == generation) {
      group_to_comm_.erase(it);
      group_to_device_api_support_.erase(group_name);
      group_to_capture_allocation_support_.erase(group_name);
      group_to_comm_generation_.erase(generation_it);
#ifdef NCCL_HAS_SYMMEM_DEVICE_SUPPORT
      devcomm_registry_.erase(group_name);
#endif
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
        auto comm_it = group_to_comm_.find(group_name);
        if (comm_it != group_to_comm_.end()) {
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
            ncclDevCommDestroy(comm_it->second, &devcomm);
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

  // A map from process group name to the host-side NCCL communicator.
  // The host communicator is required for creating and destroying device
  // communicators. It should be registered before any device communicators
  // for the same group.
  std::unordered_map<std::string, ncclComm_t> group_to_comm_;

#ifdef USE_ROCM
  std::unordered_map<std::string, bool> group_to_device_api_support_;
  std::unordered_map<std::string, bool> group_to_capture_allocation_support_;
  std::unordered_map<std::string, uint64_t> group_to_comm_generation_;
  uint64_t next_comm_generation_{1};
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
      LOG(WARNING) << "Invalid TORCH_NCCL_COMM_BORROW_DRAIN_TIMEOUT_MILSEC='"
                   << *env << "' (expected 0.." << kMaxTimeoutMs
                   << "), falling back to " << kDefaultTimeoutMs << "ms";
    }
    return std::chrono::milliseconds(kDefaultTimeoutMs);
  }

  void release_borrow(ncclComm_t comm) noexcept {
    bool should_notify = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = active_borrows_.find(comm);
      if (it != active_borrows_.end()) {
        if (it->second <= 1) {
          active_borrows_.erase(it);
          should_notify = true;
        } else {
          --it->second;
        }
      }
    }
    if (should_notify) {
      borrow_cv_.notify_all();
    }
  }

  // Comm-borrow lease state (appended after existing members).
  std::condition_variable borrow_cv_;
  std::unordered_map<ncclComm_t, size_t> active_borrows_;
  std::unordered_set<ncclComm_t> retiring_comms_;
};

} // namespace c10d::symmetric_memory
#endif // NCCL_HAS_SYMMEM_SUPPORT
