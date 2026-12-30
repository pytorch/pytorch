#pragma once
#include <c10/core/Allocator.h>
#include <c10/core/Event.h>
#include <c10/macros/Export.h>
#include <c10/util/Logging.h>
#include <cstddef>

namespace at::detail {

TORCH_API bool IPCCollect();

struct IPCReceivedData final {
  IPCReceivedData() = default;
  explicit IPCReceivedData(std::shared_ptr<void> shared_ptr)
      : shared_ptr_(std::move(shared_ptr)) {}
  std::shared_ptr<void> shared_ptr_;
};

struct IPCSentData final {
  std::string handle_;
  uint64_t offset_;
  uint64_t* counter_ptr_; // Reference counter shared memory block
  at::DataPtr original_ptr_; // Original mem allocation
  std::optional<c10::Event> event_; // Optional event for synchronization
  bool event_sync_required_;
  at::Device device_;

  IPCSentData(
      std::string handle,
      uint64_t offset,
      uint64_t* counter_ptr,
      at::Device device);
  ~IPCSentData();

  uint64_t counter_value();
  std::string handle() {
    return handle_;
  }
  uint64_t offset() {
    return offset_;
  }
  void set_original_ptr(at::DataPtr data_ptr) {
    original_ptr_ = std::move(data_ptr);
  }
};

TORCH_API at::DataPtr GetNewRefCountedSentData(void* data, at::Device device);

inline constexpr int64_t IPC_REF_COUNTER_FILE_SIZE = 10000;

} // namespace at::detail
