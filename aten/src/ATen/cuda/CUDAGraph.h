#pragma once

#include <ATen/Tensor.h>
#include <c10/core/Device.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <limits>
#include <mutex>
#include <optional>
#include <stack>
#include <vector>

#if defined(USE_ROCM) || !(defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
// this type is not defined until CUDA 12.4, but we use it as a
// parameter type and return type in some below functions, so we give
// it the same definition as in CUDA 12.4.
typedef unsigned long long cudaGraphConditionalHandle;
#endif // defined(USE_ROCM) || !(defined(CUDA_VERSION) && CUDA_VERSION >= 12040)

namespace at {

struct Generator;
struct CUDAGeneratorCaptureState;
struct CUDAGeneratorImpl;
struct CUDAGeneratorState;

namespace cuda {

// Standalone way to get a unique mempool id usable as a pool=... argument
// to CUDAGraph::capture_begin
TORCH_CUDA_CPP_API MempoolId_t graph_pool_handle();

#if !defined(USE_ROCM)
inline constexpr uint32_t kGraphFillBlockSize = 128;

// Graph fill kernel resolved via cudaGetFuncBySymbol in `device`'s primary
// context.
TORCH_CUDA_CPP_API cudaFunction_t get_graph_fill_kernel(c10::DeviceIndex device);

inline constexpr uint32_t kGraphMemcpyBlockSize = 256;
inline constexpr uint32_t kGraphMemcpyBulkShift = 15; // 32 KiB per bulk block

// Intra-device D2D graph memcpy kernels resolved via cudaGetFuncBySymbol in
// `device`'s primary context.
struct TORCH_CUDA_CPP_API CUDAGraphMemcpyKernels {
  cudaFunction_t small_1b = nullptr;
  cudaFunction_t small_4b = nullptr;
  cudaFunction_t small_16b = nullptr;
  cudaFunction_t aligned_128b = nullptr;
  cudaFunction_t misaligned_128b = nullptr;
};

TORCH_CUDA_CPP_API CUDAGraphMemcpyKernels
get_graph_memcpy_kernels(c10::DeviceIndex device);
#endif // !defined(USE_ROCM)

// Returns true if any CUDAGraph capture is currently active in this process.
// Used by ProcessGroupNCCL's ROCm watchdog workaround to avoid calling
// hipEventQuery during active capture on HIP runtimes without the
// event-query capture-mode fix (https://github.com/ROCm/rocm-systems/pull/3176).
// Not needed on CUDA/NVIDIA where cross-thread event query does not have this
// restriction.
#if defined(USE_ROCM)
TORCH_CUDA_CPP_API bool is_graph_capture_active();
#endif // defined(USE_ROCM)

struct CUDAGraph;

TORCH_CUDA_CPP_API CUDAGraph* get_graph_from_capture_id(CaptureId_t capture_id);

struct TORCH_CUDA_CPP_API CUDAGraph {
  CUDAGraph(bool keep_graph=false);
  CUDAGraph(bool keep_graph, int64_t num_rng_states);
  ~CUDAGraph();

  // Copy and move constructors and assignments are disabled. These
  // were disabled because pybind11 believed that CUDAGraph was copy
  // constructable because
  // pybind11::is_copy_constructible<CUDAGraph>::value originally
  // evaluated to true. However, it cannot generate a copy constructor
  // because CUDAGeneratorState, one of CUDAGraph's members, is an
  // incomplete type unless CUDAGeneratorImpl.h is included. However,
  // that would create a circular dependency between
  // CUDAGeneratorImpl.h and CUDAGraph.h. Disabling the copy and move
  // constructors is the most straightforward way to prevent pybind11
  // from trying to generate default implementations of them.
  //
  // We needed pybind11 to return a reference to a CUDAGraph as part
  // of wrapping CUDAGraph::get_currently_capturing_graph, which
  // unearthed the above problem.
  CUDAGraph(const CUDAGraph&) = delete;
  CUDAGraph& operator=(const CUDAGraph&) = delete;
  CUDAGraph(CUDAGraph&& other) = delete;
  CUDAGraph& operator=(CUDAGraph&& other) = delete;

  void register_generator_state(c10::intrusive_ptr<at::CUDAGeneratorState> state);
  void capture_begin(
      MempoolId_t pool = {0, 0},
      cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeGlobal);
  void capture_end();
  // Split capture_end: capture_end_pre ends capture leaving graph_ live (both
  // keep_graph modes); capture_end_post finalizes (instantiate + destroy for
  // keep_graph=false). capture_end() == pre() + post(). The split lets callers
  // operate on the captured cudaGraph_t before finalization.
  void capture_end_pre();
  void capture_end_post();
  void instantiate();
  // True once the cudaGraphExec_t has been instantiated (by capture_end when
  // keep_graph=false, or by an explicit instantiate()). The Python replay()
  // wrapper uses this to instantiate on demand for keep_graph=true.
  bool has_graph_exec() const {
    return has_graph_exec_;
  }
  void replay();
  std::vector<at::Tensor> get_rng_state_buffers() const;
  // Native callers must wait for pending replays before reset or destruction.
  void reset();
  MempoolId_t pool();
  std::vector<MempoolId_t> pools();
  void retain_pool(MempoolId_t pool);
  void enable_debug_mode();
  cudaGraph_t raw_cuda_graph();
  cudaGraphExec_t raw_cuda_graph_exec();
  // Adopt an exec instantiated from raw_cuda_graph(). The caller owns the
  // replaced exec; reset/destruction owns the installed exec. Null clears it.
  void set_raw_cuda_graph_exec(cudaGraphExec_t graph_exec);

  static CUDAGraph* get_currently_capturing_graph();
  void begin_capture_to_if_node(const Tensor& scalar_cuda_pred_tensor);
  void begin_capture_to_while_node(const Tensor& scalar_cuda_pred_tensor);
  void end_capture_to_conditional_node();
  void set_conditional_handle_for_current_node(
      const Tensor& scalar_cuda_pred_tensor);
  static void set_conditional_handle(
      cudaGraphConditionalHandle handle,
      const Tensor& scalar_cuda_pred_tensor);

 private:
  friend struct at::CUDAGeneratorState;

  at::CUDAGeneratorCaptureState* get_generator_capture_state(
      CaptureId_t capture_id,
      at::CUDAGeneratorState& state);

  template <typename StreamType>
  std::function<bool(StreamType)> create_allocate_filter() const;
  void record_retained_pool(MempoolId_t pool);
  bool has_retained_pool(MempoolId_t pool) const;
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  std::function<bool(cudaStream_t)> create_child_allocate_filter(
      CaptureId_t child_capture_id) const;
  void begin_capture_to_conditional_node(
      const Tensor& scalar_cuda_pred_tensor,
      cudaGraphConditionalNodeType conditional_type);
  void route_pool_to_capture(std::optional<CaptureId_t> child_capture_id);
  void route_pool_to_innermost_capture();
  void prepare_abandoned_child_stream_for_destroy(
      cudaStream_t& stream,
      bool skip_invalidated_destroy);
#endif // !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12040

 protected:
  cudaGraph_t graph_ = nullptr;
  cudaGraphExec_t graph_exec_ = nullptr;

  // internal states so reset() can do its best cleaning up

  // Set to true in capture_end if cudaStreamEndCapture succeeded
  // Set back to false after instantiate() unless keep_graph=True or
  // enable_debug_mode() was called on any CUDAGraph instance.
  bool has_graph_ = false;
  // Set to true in capture_end if cudaStreamEndCapture succeeded
  bool capture_ended_ = false;
  // Set to true in capture_end if cudaGraphInstantiate succeeded
  bool has_graph_exec_ = false;

  // Set to true in capture_begin once a private pool has been acquired
  // (beginAllocateToPool). Tells reset() it must release the pool, even if the
  // capture failed before capture_end() completed. Otherwise a failed capture
  // leaks the pool: its use_count never returns to zero, so empty_cache can
  // never reclaim its segments for the rest of the process.
  bool allocated_pool_ = false;
  // Set to true in capture_begin after beginAllocateToPool and cleared in
  // capture_end after endAllocateToPool. Tells reset() whether the allocator is
  // still routing allocations to the pool (capture abandoned before capture_end
  // ran) and must be ended before the pool can be released.
  bool capturing_to_pool_ = false;

  // the ID assigned by cuda during graph capture,
  // used to identify when a stream is participating in capture
  CaptureId_t capture_id_ = 0;

  // uuid used to request a particular private mempool from CUDACachingAllocator.
  // By default, this will be set to {id_, 0}.
  //
  // If capture_begin is called with "pool=other_graph.pool()", this graph's mempool_id_
  // will be set to the other graph's mempool_id_, and therefore share a mempool with the
  // other graph.
  //
  // If capture_begin is called with "pool=handle" where "handle" came from graph_pool_handle(),
  // it will share a mempool with any other captures that used "pool=handle".
  //
  // Sharing a mempool across graphs saves memory, and it's safe if you
  // know you'll replay those graphs in the same order you captured them.
  MempoolId_t mempool_id_;
  std::vector<MempoolId_t> retained_mempool_ids_;
  // Host pools retained by retain_pool(), released on reset.
  std::vector<MempoolId_t> retained_host_mempool_ids_;

  // Stream on which capture began
  at::cuda::CUDAStream capture_stream_;

  struct CapturedGeneratorState {
    c10::intrusive_ptr<at::CUDAGeneratorCaptureState> capture_state;
    c10::intrusive_ptr<at::CUDAGeneratorState> generator_state;
    CaptureId_t capture_id{0};
    uint64_t wholegraph_increment{0};
  };

  // Assigned entries form a prefix; capture_end discards the unused tail.
  std::vector<CapturedGeneratorState> captured_generator_states_;
  std::mutex captured_generator_states_mutex_;
  int64_t num_rng_states_;

  // Device where capture occurred. Right now, for simplicity, we require all ops
  // in a capture to run on the same device, but this is a limitation of CUDAGraph,
  // not CUDA itself.  We can straightforwardly modify CUDAGraph to support multi-device
  // captures if needed.
  // init capture_dev_ as UNDEFINED_DEVICE to check that it stores the real device id in the destructor
  static constexpr c10::DeviceIndex UNDEFINED_DEVICE = -1;
  c10::DeviceIndex capture_dev_{UNDEFINED_DEVICE};

  bool keep_graph_;
  cudaStreamCaptureMode capture_mode_{};

#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  struct OwnedCUDAStream {
    cudaStream_t stream = nullptr;
    OwnedCUDAStream() = default;
    explicit OwnedCUDAStream(cudaStream_t s) : stream(s) {}
    ~OwnedCUDAStream() {
      if (stream)
        C10_CUDA_CHECK_WARN(cudaStreamDestroy(stream));
    }
    OwnedCUDAStream(const OwnedCUDAStream&) = delete;
    OwnedCUDAStream& operator=(const OwnedCUDAStream&) = delete;
    OwnedCUDAStream(OwnedCUDAStream&& o) noexcept
        : stream(std::exchange(o.stream, nullptr)) {}
    OwnedCUDAStream& operator=(OwnedCUDAStream&& o) noexcept {
      if (stream)
        C10_CUDA_CHECK_WARN(cudaStreamDestroy(stream));
      stream = std::exchange(o.stream, nullptr);
      return *this;
    }
  };

  // raw_stream must precede stream_guard so frame destruction restores the
  // enclosing stream before destroying the child cudaStream_t.
  struct ConditionalCaptureFrame {
    OwnedCUDAStream raw_stream;
    at::cuda::CUDAStreamGuard stream_guard;
    CaptureId_t capture_id;
    cudaGraphConditionalHandle handle;

    ConditionalCaptureFrame(
        at::cuda::CUDAStream child_stream,
        CaptureId_t capture_id_,
        cudaGraphConditionalHandle handle_)
        : stream_guard(child_stream),
          capture_id(capture_id_),
          handle(handle_) {}
  };

  std::stack<ConditionalCaptureFrame> conditional_captures_;
  // Set when a parent capture is abandoned with an active child conditional
  // capture (via reset() or failed child teardown) so capture_end_pre() raises
  // instead of calling cudaStreamEndCapture on the parent stream; cleared on
  // capture_begin().
  bool abandoned_parent_capture_ = false;
  // Set when a child conditional capture fails with
  // cudaErrorStreamCaptureInvalidated so capture_end_pre() skips a second
  // cudaStreamEndCapture on the parent stream.
  bool conditional_capture_invalidated_ = false;
  // Set when an invalidated nested (depth >= 2) conditional capture is seen so
  // teardown skips a second invalidated end/destroy that crashes the driver.
  bool has_invalidated_nested_conditional_capture_ = false;
#endif // !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12040
};

template <>
std::function<bool(cudaStream_t)> CUDAGraph::create_allocate_filter<cudaStream_t>() const;
template <>
std::function<bool(c10::Stream)> CUDAGraph::create_allocate_filter<c10::Stream>() const;

} // namespace cuda
} // namespace at
