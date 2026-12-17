#ifdef USE_C10D_XCCL

#include <torch/csrc/distributed/c10d/xccl2/ProcessGroupXCCL.hpp>

#include <oneapi/ccl.h>
#include <torch/csrc/distributed/c10d/xccl2/Logging.hpp>
#include <torch/csrc/distributed/c10d/xccl2/XCCLCachingAllocatorHook.hpp>
#include <stdexcept>
#include <string>
#include <variant>

namespace c10d::xccl2 {

namespace {

// Scaling factor for a PREMUL_SUM reduction: either a per-element device tensor
// or a host scalar.
using PreMulSumFactorT = std::variant<at::Tensor, double>;

// Extract the scaling factor from a c10d PREMUL_SUM ReduceOp supplement.
// torchcomms carried the factor on its own ReduceOp type (op.factor()); c10d
// instead hangs it off the ReduceOp supplement, so unpack it here.
PreMulSumFactorT getPreMulSumFactor(const ::c10d::ReduceOp& op) {
  TORCH_CHECK(
      op.supplement_ != nullptr,
      "PREMUL_SUM operation requires a supplement, but none was provided");
  const auto* preMulSupplement =
      dynamic_cast<const ::c10d::PreMulSumSupplement*>(op.supplement_.get());
  TORCH_CHECK(
      preMulSupplement != nullptr,
      "PREMUL_SUM operation supplement must be of type PreMulSumSupplement");
  if (preMulSupplement->tensor_factor.defined()) {
    return preMulSupplement->tensor_factor;
  }
  return preMulSupplement->double_factor;
}

onecclDataType_t getXcclDataTypeInternal(const at::Tensor& tensor) {
  switch (tensor.scalar_type()) {
    case at::ScalarType::Float:
      return onecclFloat32;
    case at::ScalarType::Double:
      return onecclFloat64;
    case at::ScalarType::Half:
      return onecclFloat16;
    case at::ScalarType::BFloat16:
      return onecclBfloat16;
    case at::ScalarType::Int:
      return onecclInt32;
    case at::ScalarType::Long:
      return onecclInt64;
    case at::ScalarType::Char:
      return onecclInt8;
    case at::ScalarType::Byte:
    case at::ScalarType::Bool:
    // Moved as raw bytes; getXcclReduceOp rejects reducing them.
    case at::ScalarType::Float8_e5m2:
    case at::ScalarType::Float8_e4m3fn:
    case at::ScalarType::Float8_e5m2fnuz:
    case at::ScalarType::Float8_e4m3fnuz:
    case at::ScalarType::Float8_e8m0fnu:
    case at::ScalarType::Float4_e2m1fn_x2:
      return onecclUint8;
    default:
      TORCH_CHECK(
          false,
          "Unsupported tensor data type for XCCL: ",
          tensor.scalar_type());
  }
}

template <typename T, onecclDataType_t dataType>
void createPreMulSum(
    onecclRedOp_t* op,
    const PreMulSumFactorT& factor,
    const onecclComm_t& comm,
    XcclApi* xccl_api) {
  const bool is_tensor = std::holds_alternative<at::Tensor>(factor);
  const auto residence =
      is_tensor ? onecclScalarDevice : onecclScalarHostImmediate;

  at::Tensor tensor = is_tensor ? std::get<at::Tensor>(factor) : at::Tensor();
  T scalar_factor = is_tensor ? T{} : static_cast<T>(std::get<double>(factor));
  void* scalar = is_tensor ? tensor.data_ptr() : &scalar_factor;

  TORCH_INTERNAL_ASSERT(
      !is_tensor || dataType == getXcclDataTypeInternal(tensor),
      "PreMulSum factor type must match input data type");
  XCCL_CHECK(
      xccl_api,
      comm,
      xccl_api->redOpCreatePreMulSum(op, scalar, dataType, residence, comm),
      "XCCL redOpCreatePreMulSum failed");
}

} // namespace

ProcessGroupXCCL::RedOpRAII::RedOpRAII(onecclRedOp_t op) : xcclRedOp_(op) {}

ProcessGroupXCCL::RedOpRAII::RedOpRAII(
    const ::c10d::ReduceOp& op,
    onecclComm_t comm,
    const onecclDataType_t dataType,
    std::shared_ptr<XcclApi> xccl_api)
    : comm_(comm), xccl_api_(std::move(xccl_api)) {
  TORCH_INTERNAL_ASSERT(
      op == ::c10d::ReduceOp::PREMUL_SUM,
      "Constructing premul_sum RedOpRAII with non-premul_sum RedOpType");

  const auto factor = getPreMulSumFactor(op);
  switch (dataType) {
    case onecclFloat16:
      createPreMulSum<at::Half, onecclFloat16>(
          &xcclRedOp_, factor, comm, xccl_api_.get());
      break;
    case onecclFloat32:
      createPreMulSum<float, onecclFloat32>(
          &xcclRedOp_, factor, comm, xccl_api_.get());
      break;
    case onecclBfloat16:
      createPreMulSum<at::BFloat16, onecclBfloat16>(
          &xcclRedOp_, factor, comm, xccl_api_.get());
      break;
    case onecclFloat64:
      createPreMulSum<double, onecclFloat64>(
          &xcclRedOp_, factor, comm, xccl_api_.get());
      break;
    default:
      TORCH_CHECK(
          false, "PreMulSum Data type must be half, float, bfloat16 or double");
  }
}

ProcessGroupXCCL::RedOpRAII::~RedOpRAII() {
  if (comm_) {
    XCCL_CHECK_IGNORE(
        xccl_api_,
        xccl_api_->redOpDestroy(xcclRedOp_, comm_),
        "XCCL redOpDestroy failed");
  }
}

size_t ProcessGroupXCCL::wordSize(onecclDataType_t type) const {
  switch (type) {
    case onecclInt8:
    case onecclUint8:
      return 1;
    case onecclFloat16:
    case onecclBfloat16:
      return 2;
    case onecclInt32:
    case onecclUint32:
    case onecclFloat32:
      return 4;
    case onecclInt64:
    case onecclUint64:
    case onecclFloat64:
      return 8;
    default:
      TORCH_CHECK(false, "Unsupported onecclDataType_t in wordSize: ", type);
  }
}

onecclDataType_t ProcessGroupXCCL::getXcclDataType(const at::Tensor& tensor) {
  return getXcclDataTypeInternal(tensor);
}

ProcessGroupXCCL::RedOpRAII ProcessGroupXCCL::getXcclReduceOp(
    const ::c10d::ReduceOp& op,
    onecclComm_t comm,
    const at::Tensor& tensor) {
  TORCH_CHECK(
      !isFloat8Type(tensor.scalar_type()),
      "Unsupported Float8 type for XCCL reduction");
  TORCH_CHECK(
      tensor.scalar_type() != at::ScalarType::Float4_e2m1fn_x2,
      "Unsupported Float4 type for XCCL reduction");
  // Bool is sent as uint8, so a plain SUM would add bytes; MAX is logical OR.
  if (tensor.scalar_type() == at::kBool) {
    if (op == ::c10d::ReduceOp::SUM) {
      return onecclMax;
    }
    TORCH_CHECK_TYPE(
        op != ::c10d::ReduceOp::AVG,
        "Cannot use ReduceOp.AVG with boolean inputs");
  }

  switch (op) {
    case ::c10d::ReduceOp::SUM:
      return onecclSum;
    case ::c10d::ReduceOp::PRODUCT:
      return onecclProd;
    case ::c10d::ReduceOp::MIN:
      return onecclMin;
    case ::c10d::ReduceOp::MAX:
      return onecclMax;
    case ::c10d::ReduceOp::PREMUL_SUM:
      return RedOpRAII(op, comm, getXcclDataType(tensor), xccl_api_);
    case ::c10d::ReduceOp::AVG:
      return onecclAvg;
    case ::c10d::ReduceOp::BAND:
      // XCCL doesn't support bitwise AND
      C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.BAND with XCCL");
    case ::c10d::ReduceOp::BOR:
      // XCCL doesn't support bitwise OR
      C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.BOR with XCCL");
    case ::c10d::ReduceOp::BXOR:
      // XCCL doesn't support bitwise XOR
      C10_THROW_ERROR(ValueError, "Cannot use ReduceOp.BXOR with XCCL");
    default:
      TORCH_CHECK(false, "Unsupported reduce operation");
  }
}

void ProcessGroupXCCL::checkWorkQueue() {
  WorkXCCL::WorkStatus status = workq_.garbageCollect();

  // As in nccl2, abort hooks run where a failure is detected, not only where
  // the process is torn down: with abort_process_on_timeout_or_error_ off the
  // process survives, and the hooks (e.g. a debug-info dump) are the only
  // record of the failure. Here they run on the transition out of NORMAL,
  // where nccl2 runs them on every detection, since a surviving process
  // re-detects the same failed work on every tick. abortProcess() runs them
  // again when it tears the process down, so, as in nccl2, a hook must
  // tolerate running more than once per failure.
  switch (status) {
    case WorkXCCL::WorkStatus::TIMEDOUT:
      if (comm_state_->exchange(CommState::TIMEOUT) == CommState::NORMAL) {
        runAbortHooks();
      }
      break;
    case WorkXCCL::WorkStatus::ERROR:
      if (comm_state_->exchange(CommState::ERROR) == CommState::NORMAL) {
        runAbortHooks();
      }
      break;
    default:
      // For COMPLETED, NOT_STARTED, and INPROGRESS, no state change needed
      break;
  }
}

// The timeout thread cannot make XCCL calls. The only XPU call it can make is
// an event query via the work status checks.
//
// NOTE: unlike nccl2's watchdog, this one does not poll the communicator for
// asynchronous errors. oneCCL declares onecclCommGetAsyncError with
// CCL_C_NOT_IMPLEMENTED, which expands to __attribute__((error(...))), so
// referencing it does not even compile (see XcclApi.cpp). Communicator faults
// are therefore only observed once they make a work item time out.
void ProcessGroupXCCL::timeoutWatchdog() noexcept {
  TC_LOG(INFO, this) << "Timeout thread starting for rank: " << rank_;

  // Honor the noexcept contract: the loop issues XCCL probes (XCCL_CHECK) and
  // abort paths that can throw; swallow here so nothing escapes this thread.
  try {
    while (!shutdown_) {
      {
        std::unique_lock<std::mutex> lock(timeout_mutex_);
        // Wait for a shorter interval to check work objects periodically
        // Wake up either after 1 second or immediately if shutdown is requested
        timeout_cv_.wait_for(lock, std::chrono::seconds(1), [this]() {
          return shutdown_.load();
        });

        // If we're shutting down, exit the loop
        if (shutdown_) {
          break;
        }
      }

      // Check work objects for completion or timeout
      checkWorkQueue();
      if (shutdown_) {
        break;
      }
      if (*comm_state_ != CommState::NORMAL &&
          abort_process_on_timeout_or_error_) {
        // Do not abort the XCCL communicator here: it is not safe to call
        // XCCL operations from multiple threads at the same time.
        abortProcess(
            *comm_state_ == CommState::TIMEOUT
                ? "timeout - timeout watchdog detected operation timeout"
                : "error - timeout watchdog detected operation error");
      }
    }
  } catch (const std::exception& e) {
    TC_LOG(ERROR, this) << "Timeout watchdog caught exception: " << e.what();
  } catch (...) {
    TC_LOG(ERROR, this) << "Timeout watchdog caught unknown exception.";
  }

  TC_LOG(INFO, this) << "Timeout thread exiting for rank: " << rank_;
}

void ProcessGroupXCCL::checkInitialized() const {
  TORCH_CHECK(
      init_state_ == InitializationState::INITIALIZED,
      "ProcessGroupXCCL not initialized");
}

void ProcessGroupXCCL::checkAndAbortIfTimedOutOrError() {
  // First, check work queue status
  checkWorkQueue();

  if (*comm_state_ == CommState::TIMEOUT) {
    // NOTE: nccl2 aborts the communicator here before reporting the timeout.
    // oneCCL has no abort (onecclCommAbort is CCL_C_NOT_IMPLEMENTED), so the
    // communicator is left as-is and the timeout is reported directly. When
    // abort_process_on_timeout_or_error_ is false the caller gets an exception
    // while peers may still be blocked in the collective.
    if (abort_process_on_timeout_or_error_) {
      abortProcess("timeout");
    } else {
      TORCH_CHECK(false, "XCCL operation timed out");
    }
  } else if (*comm_state_ == CommState::ERROR) {
    throwAsyncError(false);
  }
}

c10::intrusive_ptr<WorkXCCL> ProcessGroupXCCL::createWork(
    c10::xpu::XPUStream stream,
    std::chrono::milliseconds timeout,
    const std::vector<at::Tensor>& inputTensors) {
  auto work =
      c10::make_intrusive<WorkXCCL>(this, stream, timeout, inputTensors);
  work->setSequenceNumber(sequence_number_);
  return work;
}

c10::intrusive_ptr<WorkXCCL> ProcessGroupXCCL::createWork(
    c10::xpu::XPUStream stream,
    std::chrono::milliseconds timeout,
    const at::Tensor& inputTensor) {
  // Single-tensor overload to avoid vector allocation
  auto work = c10::make_intrusive<WorkXCCL>(this, stream, timeout, inputTensor);
  work->setSequenceNumber(sequence_number_);
  return work;
}

void ProcessGroupXCCL::enqueueWork(
    const c10::intrusive_ptr<WorkXCCL>& work,
    c10::xpu::XPUStream stream) {
  if (coalescing_batch_) {
    coalescing_works_.push_back(work);
  }
  // Add work to stream's queue after events have been recorded
  workq_.enqueueWork(work, stream);
}

c10::xpu::XPUStream ProcessGroupXCCL::getOperationStream(bool async_op) {
  if (async_op) {
    // Get current PyTorch XPU stream for this device
    auto current_stream = c10::xpu::getCurrentXPUStream(device_.index());
    TORCH_CHECK(
        dependency_event_.has_value() && internal_stream_.has_value(),
        "XCCL stream resources are not initialized");
    auto& dependency_event = dependency_event_.value();
    const auto& internal_stream = internal_stream_.value();

    // Record event on current stream and wait for it on internal stream, so
    // the internal stream is ordered after whatever the caller queued.
    dependency_event.record(current_stream);
    dependency_event.block(internal_stream);

    return internal_stream;
  }
  // Use the current PyTorch XPU stream for synchronous operations
  return c10::xpu::getCurrentXPUStream(device_.index());
}

void ProcessGroupXCCL::ensureTensorContiguous(const at::Tensor& tensor) {
  if (!tensor.is_contiguous(tensor.suggest_memory_format())) {
    C10_THROW_ERROR(
        ValueError, "Tensors must be contiguous for XCCL operations");
  }
}

void ProcessGroupXCCL::register_address(void* addr, size_t len) {
  if (xccl_comm_ == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(memory_registration_mutex_);
  TORCH_CHECK(
      !memoryRegistrationHandles_.count(addr),
      "Memory already registered with XCCL");
  void* handle = nullptr;
  XCCL_CHECK(
      xccl_api_,
      xccl_comm_,
      xccl_api_->commRegister(xccl_comm_, addr, len, &handle),
      "Failed to register memory with XCCL");
  memoryRegistrationHandles_.emplace(addr, RegistrationHandle{handle, len});
}

void ProcessGroupXCCL::deregister_address(void* addr) {
  if (xccl_comm_ == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(memory_registration_mutex_);
  auto it = memoryRegistrationHandles_.find(addr);
  if (it == memoryRegistrationHandles_.end()) {
    return;
  }
  XCCL_CHECK(
      xccl_api_,
      xccl_comm_,
      xccl_api_->commDeregister(xccl_comm_, it->second.handle),
      "Failed to deregister memory with XCCL");
  memoryRegistrationHandles_.erase(it);
}

void ProcessGroupXCCL::enableCollectivesTiming() {
  event_pool_->enableTiming();
}

void ProcessGroupXCCL::attachMemoryHook() {
  XCCLCachingAllocatorHook::getInstance().registerComm(this);
}

void ProcessGroupXCCL::detachMemoryHook() {
  XCCLCachingAllocatorHook::getInstance().deregisterComm(this);
}

} // namespace c10d::xccl2

#endif // USE_C10D_XCCL
