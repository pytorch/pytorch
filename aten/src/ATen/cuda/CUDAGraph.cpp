#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <ATen/cuda/Exceptions.h>
#include <ATen/cuda/MemPool.h>
#include <ATen/Functions.h>
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGraphMemory.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/flat_hash_map.h>

#include <cstddef>
#include <exception>
#include <optional>

namespace at::cuda {

// To support stream capture across multiple threads, we use a global
// hashmap mapping cuda stream capture IDs to CUDAGraph objects. This
// was originally a thread_local std::stack<CUDAGraph*>, but that was
// not acceptable since stream capture does span threads in certain
// circumstances (in particular, during autograd).
static std::mutex _currently_capturing_graphs_mutex;
static ska::flat_hash_map<CaptureId_t, CUDAGraph*> _currently_capturing_graphs;


#if defined(USE_ROCM)
// Returns true when at least one CUDAGraph capture is currently active in this
// process. Uses the same mutex-protected capture map as capture lifecycle
// bookkeeping.
bool is_graph_capture_active() {
  std::unique_lock<std::mutex> lock(_currently_capturing_graphs_mutex);
  return !_currently_capturing_graphs.empty();
}
#endif // defined(USE_ROCM)

CUDAGraph* get_graph_from_capture_id(CaptureId_t capture_id) {
  std::lock_guard<std::mutex> lock(_currently_capturing_graphs_mutex);
  auto it = _currently_capturing_graphs.find(capture_id);
  if (it != _currently_capturing_graphs.end()) {
    return it->second;
  }
  return nullptr;
}

MempoolId_t graph_pool_handle() {
  // Sets just the second value, to distinguish it from MempoolId_ts created from
  // cudaStreamGetCaptureInfo id_s in capture_begin.
  return at::cuda::MemPool::graph_pool_handle();
}

/**
 * Note [CUDA Graph Wrapper Class]
 * ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
 * Q: Why do we need graph capture and launch bindings in Pytorch?
 *    Why can't they live in a user extension, for example?
 *
 * A1: Convenience.
 * A2: To ensure valid numerics on replay, some native CUDA ops (like RNG ops with
 *     CPU statefulness) need cooperation from the capture and replay bindings
 *     (see Note [CUDA Graph-safe RNG states] in CUDAGeneratorImpl.h).
 *
 *     We can't expect users to know about this cooperation.  If users write capture
 *     bindings naively in an extension, they likely won't interact with the native
 *     ops properly.  Their graphs would yield invalid numerics on replay.
 */

/**
 * Note [Interaction with CUDA graph capture] in CUDACachingAllocator.cpp
 * describes memory management for captures.
 */

CUDAGraph::CUDAGraph(bool keep_graph)
  : CUDAGraph(keep_graph, 8) {
}

CUDAGraph::CUDAGraph(bool keep_graph, int64_t num_rng_states)
  // CUDAStreams may not be default-constructed.
  : capture_stream_(at::cuda::getCurrentCUDAStream()),
    num_rng_states_(num_rng_states),
    keep_graph_(keep_graph) {
  TORCH_CHECK(num_rng_states >= 0, "num_rng_states must be nonnegative.");
}

void CUDAGraph::register_generator_state(
    c10::intrusive_ptr<at::CUDAGeneratorState> /*state*/) { // NOLINT(performance-unnecessary-value-param)
}

at::CUDAGeneratorCaptureState* CUDAGraph::get_generator_capture_state(
    CaptureId_t capture_id,
    at::CUDAGeneratorState& state) {
  std::lock_guard<std::mutex> lock(captured_generator_states_mutex_);
  for (auto& captured_state : captured_generator_states_) {
    if (captured_state.capture_id == capture_id &&
        captured_state.generator_state.get() == &state) {
      return captured_state.capture_state.get();
    }
    if (!captured_state.generator_state) {
      captured_state.generator_state =
          c10::intrusive_ptr<at::CUDAGeneratorState>::reclaim_copy(&state);
      captured_state.capture_id = capture_id;
      return captured_state.capture_state.get();
    }
  }
  TORCH_CHECK(false,
      "CUDA graph RNG state limit exceeded. Increase num_rng_states when constructing CUDAGraph.");
}

bool CUDAGraph::has_retained_pool(MempoolId_t pool) const {
  for (const auto& retained_pool : retained_mempool_ids_) {
    if (retained_pool == pool) {
      return true;
    }
  }
  return false;
}

void CUDAGraph::record_retained_pool(MempoolId_t pool) {
  if (!has_retained_pool(pool)) {
    retained_mempool_ids_.push_back(pool);
  }
}

void CUDAGraph::retain_pool(MempoolId_t pool) {
  TORCH_CHECK(
      capture_id_ != 0 && !capture_ended_,
      "CUDAGraph::retain_pool may only be called during capture.");
  TORCH_CHECK(
      pool.first != 0 || pool.second != 0,
      "CUDAGraph::retain_pool expected a non-default memory pool.");
  if (has_retained_pool(pool)) {
    return;
  }
  c10::cuda::CUDACachingAllocator::createOrIncrefPool(capture_dev_, pool);
  record_retained_pool(pool);
  if (at::getHostAllocator(at::kCUDA)->retain_pool(pool)) {
    retained_host_mempool_ids_.push_back(pool);
  }
}

template <>
std::function<bool(cudaStream_t)> CUDAGraph::create_allocate_filter<cudaStream_t>() const {
  return [this](cudaStream_t stream) {
    auto capture_id_opt = c10::cuda::captureIdMayInitCtx(stream);
    return capture_id_opt.has_value() && capture_id_opt.value() == capture_id_;
  };
}

template <>
std::function<bool(c10::Stream)> CUDAGraph::create_allocate_filter<c10::Stream>() const {
  return [this](c10::Stream stream) {
    cudaStream_t cuda_stream = CUDAStream(CUDAStream::UNCHECKED, stream);
    auto capture_id_opt = c10::cuda::captureIdMayInitCtx(cuda_stream);
    return capture_id_opt.has_value() && capture_id_opt.value() == capture_id_;
  };
}

void CUDAGraph::capture_begin(MempoolId_t pool/*={0,0}*/, cudaStreamCaptureMode capture_mode) {
  TORCH_CHECK(!has_graph_exec_ && !has_graph_ && !allocated_pool_,
              "This CUDAGraph instance already owns a captured graph. "
              "To capture a new graph, call reset() or create a new instance.");
  // The host allocator rejects this too, but only after the device allocator
  // has been routed to the pool, so check before any state changes.
  TORCH_CHECK(
      !at::getHostAllocator(at::kCUDA)->is_host_mem_pool(pool),
      "Pool (", pool.first, ", ", pool.second,
      ") belongs to a HostMemPool and cannot be used as a graph capture pool");

  capture_mode_ = capture_mode;

  auto stream = at::cuda::getCurrentCUDAStream();

  TORCH_CHECK(stream != at::cuda::getDefaultCUDAStream(),
              "CUDA graphs must be captured on a non-default stream. "
              "(However, after capture, it's ok to replay them on the "
              "default stream.)");

  capture_stream_ = stream;
  capture_dev_ = c10::cuda::current_device();

  // Allocate on the capture stream, before execution-pool routing starts.
  // Recycled storage may still be used by earlier work on this stream.
  // Callers must order that work before replay on another stream.
  if (num_rng_states_ != 0) {
    // A failed allocation before capture starts may leave a partial reserve.
    captured_generator_states_.clear();
    captured_generator_states_.reserve(num_rng_states_);
    for (int64_t i = 0; i < num_rng_states_; ++i) {
      auto state = c10::make_intrusive<at::CUDAGeneratorCaptureState>();
      state->initialize(capture_dev_);
      captured_generator_states_.push_back({std::move(state), nullptr});
    }
  }

#if defined(USE_ROCM)
  // hipBLASLt handles are per-(device, stream) on ROCm and lazily created.
  // Ensure the handle for the intended capture stream exists before
  // capture begins, because hipblasLtCreate performs internal allocations
  // that are not allowed once stream capture is active. Some ops (e.g.
  // _scaled_mm, _int_mm) use hipBLASLt whatever the preferred backend is, so
  // this is keyed on hipBLASLt being usable on the device.
  auto& hooks = at::detail::getCUDAHooks();
  if (at::globalContext().hasCuBLASLt() &&
      hooks.isGPUArch(hooks.getHipblasltSupportedArchs(), capture_dev_)) {
    (void)at::cuda::getCurrentCUDABlasLtHandle();
    // The line above only covers this thread. Backward inside the capture
    // region runs its gemms from an autograd worker thread, whose first
    // hipblaslt use on the capture stream would create a handle mid-capture;
    // stock a spare in the shared pool for it to reserve instead.
    at::cuda::ensureCublasLtHandlesAvailable(1);
  }
  // With caching disabled, the public BLAS handle under capture is a capture
  // handle, and handles cannot be created once capture is active.
  at::cuda::prepareCaptureCublasHandles();
#endif

  if (pool.first != 0 || pool.second != 0) {
    // Either value being nonzero means the user supplied a pool to share.
    // But only one should be nonzero.
    // If pool was created by another graph's capture_begin, first should be nonzero.
    // If pool was created by graph_pool_handle, second should be nonzero.
    TORCH_INTERNAL_ASSERT(!(pool.first && pool.second));
  }
#if !defined(USE_ROCM)
  if (pool.second != 0 &&
      c10::cuda::CUDACachingAllocator::name() == "cudaMallocAsync") {
    TORCH_WARN_ONCE(
        "CUDA graph capture ignores a user-created memory pool with "
        "backend:cudaMallocAsync; CUDA manages captured graph memory through "
        "the default async pool.");
    pool = {0, 0};
  }
#endif
  if (pool.first != 0 || pool.second != 0) {
    mempool_id_ = pool;
  } else {
    // No supported pool was supplied. Create graph pool handle using
    // is_user_created=false. Sets just the first value, to distinguish it from
    // MempoolId_ts created by graph_pool_handle().
    mempool_id_ = at::cuda::MemPool::graph_pool_handle(false);
    TORCH_INTERNAL_ASSERT(mempool_id_.first > 0);
  }

  // Addendum: beginAllocateStreamToPool is now called before cudaStreamBeginCapture to prevent an
  // autograd thread's free() call triggering an invalid cudaEventRecord in the caching allocator
  // due to the capture status being updated _after_ a capture had already started.
  c10::cuda::CUDACachingAllocator::beginAllocateToPool(
      capture_dev_, mempool_id_, create_allocate_filter<cudaStream_t>());
  record_retained_pool(mempool_id_);

  at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(mempool_id_, create_allocate_filter<c10::Stream>());

  // The pool is now acquired and being recorded to. Track this so reset() can
  // release it even if the capture fails before capture_end() completes.
  allocated_pool_ = true;
  capturing_to_pool_ = true;
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  abandoned_parent_capture_ = false;
  conditional_capture_invalidated_ = false;
  has_invalidated_nested_conditional_capture_ = false;
#endif

  // cudaStreamCaptureModeGlobal is the most conservative option to
  // prevent potentially unsafe CUDA API calls during capture.  See
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g9d0535d93a214cbf126835257b16ba85
  AT_CUDA_CHECK(cudaStreamBeginCapture(capture_stream_, capture_mode));

  auto capture_id_opt = c10::cuda::captureIdMayInitCtx(stream);
  TORCH_INTERNAL_ASSERT(capture_id_opt.has_value(),
      "Stream should be actively capturing after cudaStreamBeginCapture");
  capture_id_ = capture_id_opt.value();
  c10::cuda::CUDAGraphMemory::markCaptureBegin(
      capture_dev_,
      c10::cuda::CUDAGraphMemory::CaptureRegistration{
          capture_id_, std::nullopt});

  {
    std::lock_guard<std::mutex> lock(_currently_capturing_graphs_mutex);
    _currently_capturing_graphs.emplace(capture_id_, this);
  }
}

// capture_end is split so callers can run work on the captured cudaGraph_t
// (e.g. read its id, dump it, transform it) in the window between the end of
// capture and finalization, when graph_ is live for both keep_graph modes.
// capture_end_post finalizes by destroying the template for keep_graph=false;
// instantiation is driven separately (by capture_end for C++ callers, or by the
// Python wrapper) so it has a single entry point. capture_end runs the whole
// sequence for callers that don't need the window.
void CUDAGraph::capture_end_pre() {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  // See Note [Balanced conditional capture teardown] in
  // c10/cuda/CUDAGraphMemory.cpp.
  TORCH_CHECK(
      conditional_captures_.empty(),
      "Call end_capture_to_conditional_node() for each open conditional body "
      "before calling capture_end() on the parent graph.");
  TORCH_CHECK(
      !abandoned_parent_capture_,
      "Cannot end parent CUDA graph capture after a conditional node capture "
      "was abandoned or failed to end.");
#endif
  auto stream = at::cuda::getCurrentCUDAStream();

  TORCH_CHECK(stream.stream() == capture_stream_.stream(),
              "Capture must end on the same stream it began on.");

  // Capture is over once cudaStreamEndCapture returns (success or failure).
  // Clear bookkeeping before propagating the return status so watchdog-side
  // checks cannot observe stale "capture active" state on error paths.
  c10::cuda::CUDAErrorLogCapture cuda_error_log;
  cudaError_t endCaptureErr = cudaSuccess;
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  bool skip_invalidated_root_end = false;
  if (conditional_capture_invalidated_) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t query_err =
        cudaStreamIsCapturing(capture_stream_, &status);
    if (query_err == cudaSuccess &&
        status == cudaStreamCaptureStatusInvalidated) {
      // Calling cudaStreamEndCapture on the parent after a child capture
      // failed with cudaErrorStreamCaptureInvalidated can crash or hang inside
      // cuStreamEndCapture.
      skip_invalidated_root_end = true;
      endCaptureErr = cudaErrorStreamCaptureInvalidated;
    } else if (query_err != cudaSuccess) {
      (void)cudaGetLastError();
    }
  }
  if (!skip_invalidated_root_end) {
    endCaptureErr = cudaStreamEndCapture(capture_stream_, &graph_);
  }
#else
  endCaptureErr = cudaStreamEndCapture(capture_stream_, &graph_);
#endif
  // Snapshot the CUDA error (and its thread_local driver log) before cleanup
  // below runs any nested C10_CUDA_CHECK that would reset the buffer.
  std::exception_ptr end_capture_exception;
  try {
    c10::cuda::c10_cuda_check_implementation(
        static_cast<int32_t>(endCaptureErr),
        __FILE__,
        __func__,
        static_cast<uint32_t>(__LINE__),
        true,
        &cuda_error_log);
  } catch (...) {
    end_capture_exception = std::current_exception();
  }
  if (endCaptureErr == cudaSuccess && graph_ != nullptr) {
    // Own the returned graph immediately so reset() destroys it if validation
    // below rejects the capture.
    has_graph_ = true;
  }
  const size_t invalid_capture_free_count =
      c10::cuda::CUDAGraphMemory::markCaptureEnd(capture_dev_, capture_id_);
  {
    std::unique_lock<std::mutex> lock(_currently_capturing_graphs_mutex);
    TORCH_CHECK(
        _currently_capturing_graphs.count(capture_id_),
        "capture_end() called before capture_begin().");
    _currently_capturing_graphs.erase(capture_id_);
  }

  // End pool allocation before checking the capture error. This ensures
  // captures_underway is cleaned up even if cudaStreamEndCapture failed
  // (e.g. due to an illegal operation during capture). These calls are
  // safe regardless of whether the capture succeeded — they simply
  // remove the pool routing entry added by beginAllocateToPool.
  c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
  at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(mempool_id_);
  // Allocation recording has stopped (even if endCaptureErr is a failure), so
  // reset() must not end the pool again.
  capturing_to_pool_ = false;
#if defined(USE_ROCM)
  at::cuda::releaseCaptureCublasWorkspaces(capture_id_);
#endif
  while (!captured_generator_states_.empty() &&
         !captured_generator_states_.back().generator_state) {
    captured_generator_states_.pop_back();
  }
  if (end_capture_exception) {
    std::rethrow_exception(end_capture_exception);
  }
  TORCH_CHECK(
      invalid_capture_free_count == 0,
      "A CUDA graph allocation was freed from an invalid conditional capture "
      "scope. A conditional body may free its own allocations, and an "
      "ancestor may free a child's allocation, but a child may not free an "
      "ancestor or sibling allocation.");

  TORCH_CHECK(graph_ != nullptr, "Invalid capture.");

  for (auto& captured_state : captured_generator_states_) {
    if (captured_state.capture_id == capture_id_) {
      captured_state.wholegraph_increment = captured_state.capture_state->finalize();
    }
  }

  size_t numCUDAGraphNodes = 0;
  AT_CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &numCUDAGraphNodes));
  if (numCUDAGraphNodes == 0) {
      TORCH_WARN("The CUDA Graph is empty. This usually means that the graph was ",
                 "attempted to be captured on wrong device or stream.");
  }

  capture_ended_ = true;
}

void CUDAGraph::capture_end_post() {
  // Destroy-only: when keep_graph=false the template is not retained. The graph
  // must already be instantiated (capture_end and the Python wrapper instantiate
  // before calling this).
  if (!keep_graph_ && has_graph_) {
    AT_CUDA_CHECK(cudaGraphDestroy(graph_));
    has_graph_ = false;
  }
}

void CUDAGraph::capture_end() {
  capture_end_pre();
  if (!keep_graph_) {
    instantiate();
  }
  capture_end_post();
}

void CUDAGraph::instantiate() {
  TORCH_CHECK(capture_ended_, "capture_end() must have been called before calling instantiate");

  if (has_graph_exec_) {
    TORCH_CHECK(keep_graph_, "instantiate() is intended to be called by the user only when keep_graph=true");
    AT_CUDA_CHECK(cudaGraphExecDestroy(graph_exec_));
  }
  // In typical graph usage some tensors (e.g. the tensors used for graph IO) are not freed
  // between replays.
  // If Pytorch compiles and runs with a CUDA 11.4+ toolkit, there's a chance the allocator backend
  // is cudaMallocAsync.
  // cudaMallocAsync is generally graph-safe, but if some tensors are not freed between replays,
  // the graph's internal bookkeeping requires that we instantiate with
  // cudaGraphInstantiateFlagAutoFreeOnLaunch. See
  // cudaGraphLaunch
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1g1accfe1da0c605a577c22d9751a09597
  // cudaGraphInstantiateWithFlags
  // https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html#group__CUDART__GRAPH_1ga2c652a24ba93e52b99a47bec0888233
  // HIP before ROCm 10.2 rejects combined instantiate flags with hipErrorInvalidValue.
#if !defined(USE_ROCM) || ROCM_VERSION >= 100200
    AT_CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec_,
                                                graph_,
                                                cudaGraphInstantiateFlagAutoFreeOnLaunch | cudaGraphInstantiateFlagUseNodePriority));
#else
    AT_CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec_,
                                                graph_,
                                                cudaGraphInstantiateFlagAutoFreeOnLaunch));
#endif
  has_graph_exec_ = true;
}

std::vector<at::Tensor> CUDAGraph::get_rng_state_buffers() const {
  TORCH_CHECK(capture_ended_, "RNG buffers are available after successful capture.");
  std::vector<at::Tensor> buffers;
  buffers.reserve(2 * captured_generator_states_.size());
  for (const auto& captured_state : captured_generator_states_) {
    buffers.emplace_back(captured_state.capture_state->rng_state_seed_extragraph_);
    buffers.emplace_back(captured_state.capture_state->rng_state_offset_extragraph_);
  }
  return buffers;
}

void CUDAGraph::replay() {
  TORCH_CHECK(capture_ended_,
              "Called CUDAGraph::replay without a preceding successful capture.");
  // Instantiating on demand is handled by the Python replay() wrapper (which
  // can do so for keep_graph=true). At this level the exec graph must exist.
  TORCH_CHECK(has_graph_exec_,
              "Called CUDAGraph::replay before the graph was instantiated; "
              "call instantiate() first.");

  c10::OptionalDeviceGuard device_guard{capture_stream_.device()};

  for (auto& captured_state : captured_generator_states_) {
    if (captured_state.capture_id == capture_id_) {
      captured_state.generator_state->replay_prologue(
          *captured_state.capture_state, captured_state.wholegraph_increment);
    }
  }
  // graph_exec_ may be replayed in any stream.
  AT_CUDA_CHECK(cudaGraphLaunch(graph_exec_, at::cuda::getCurrentCUDAStream()));
}

void CUDAGraph::enable_debug_mode() {
  // Debug mode just retains the template after capture so it can be inspected
  // (e.g. dumped); that is exactly what keep_graph does. Unify on keep_graph_
  // rather than a second flag. dot dumping itself lives in Python now
  // (torch.cuda.CUDAGraph.debug_dump via cuda.bindings).
  keep_graph_ = true;
}

cudaGraph_t CUDAGraph::raw_cuda_graph() {
  TORCH_CHECK(has_graph_,
      "No cudaGraph_t is available: either capture_end() has not been called, "
      "or the underlying cudaGraph_t was destroyed (keep_graph=false, and "
      "capture has been finalized).");
  return graph_;
}

cudaGraphExec_t CUDAGraph::raw_cuda_graph_exec() {
  TORCH_CHECK(
      has_graph_exec_,
      "You cannot access the raw cudaGraphExec_t instance until instantiate() has been called");
  return graph_exec_;
}

void CUDAGraph::set_raw_cuda_graph_exec(cudaGraphExec_t graph_exec) {
  TORCH_CHECK(capture_ended_, "capture_end() must have been called before setting a graph executable");
  TORCH_CHECK(keep_graph_, "set_raw_cuda_graph_exec() requires keep_graph=True");
  TORCH_CHECK(has_graph_, "set_raw_cuda_graph_exec() requires a retained cudaGraph_t");
  graph_exec_ = graph_exec;
  has_graph_exec_ = graph_exec != nullptr;
}

void CUDAGraph::reset() {
  // These checks warn instead of throwing: reset() is called from the
  // destructor, and at least one CI build refuses to compile with a throwing
  // destructor. Resource cleanup lives here in C++ so it runs on garbage
  // collection regardless of Python state; the Python __del__ on
  // torch.cuda.CUDAGraph only tears down bookkeeping and intentionally does not
  // call reset().
  //
  // If capture_begin, the capture, or capture_end failed at some point, this CUDAGraph, the generator,
  // and the allocator could end up in all kinds of weird states depending where failure occurred.
  // If the user catches the failure exception in a script, or is running in REPL or (god forbid)
  // a Jupyter notebook, I don't see an easy way for reset() to gracefully fix all such possible error states.

  // Python retains these buffers with synchronization before release.
  captured_generator_states_.clear();

#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  if (!conditional_captures_.empty()) {
    abandoned_parent_capture_ = true;
    // Unwind remaining child captures LIFO before root cleanup while keeping
    // the caller's device and stream. Use CUDAGuardImpl's noexcept helpers to
    // preserve deferredDeviceIndex and avoid initializing an unused primary
    // context, and fall back to the default stream if the caller is still on a
    // child stream being destroyed.
    c10::cuda::impl::CUDAGuardImpl device_guard_impl;
    const auto saved_device = device_guard_impl.uncheckedGetDevice();
    std::optional<CUDAStream> caller_stream;
    if (capture_dev_ != UNDEFINED_DEVICE &&
        capture_dev_ < c10::cuda::device_count()) {
      caller_stream = c10::cuda::getCurrentCUDAStream(capture_dev_);
    }
    bool caller_on_child_stream = false;
    const bool skip_invalidated_destroy = conditional_captures_.size() > 1 ||
        has_invalidated_nested_conditional_capture_;
    while (!conditional_captures_.empty()) {
      auto& frame = conditional_captures_.top();
      prepare_abandoned_child_stream_for_destroy(
          frame.raw_stream.stream, skip_invalidated_destroy);
      bool erased = false;
      {
        std::lock_guard<std::mutex> lock(_currently_capturing_graphs_mutex);
        erased = _currently_capturing_graphs.erase(frame.capture_id) > 0;
      }
      if (erased) {
        try {
          c10::cuda::CUDAGraphMemory::markCaptureEnd(
              capture_dev_, frame.capture_id);
        } catch (const std::exception& e) {
          TORCH_WARN(
              "Exception during conditional capture memory cleanup in "
              "CUDAGraph::reset(): ",
              e.what());
        } catch (...) {
          TORCH_WARN(
              "Unknown exception during conditional capture memory cleanup in "
              "CUDAGraph::reset()");
        }
      }
      if (caller_stream.has_value() &&
          *caller_stream == frame.stream_guard.current_stream()) {
        caller_on_child_stream = true;
      }
      conditional_captures_.pop();
    }
    if (caller_stream.has_value()) {
      c10::cuda::setCurrentCUDAStream(
          caller_on_child_stream ? c10::cuda::getDefaultCUDAStream(capture_dev_)
                                 : *caller_stream);
    }
    if (saved_device.has_value()) {
      device_guard_impl.uncheckedSetDevice(*saved_device);
    }
  }
  conditional_capture_invalidated_ = false;
  has_invalidated_nested_conditional_capture_ = false;
#endif

  if (capture_id_ != 0) {
#if defined(USE_ROCM)
    // Only has work to do if the capture was abandoned before capture_end().
    at::cuda::releaseCaptureCublasWorkspaces(capture_id_);
#endif
    bool erased = false;
    {
      std::lock_guard<std::mutex> lock(_currently_capturing_graphs_mutex);
      erased = _currently_capturing_graphs.erase(capture_id_) > 0;
    }
    if (erased) {
      try {
        c10::cuda::CUDAGraphMemory::markCaptureEnd(capture_dev_, capture_id_);
      } catch (const std::exception& e) {
        TORCH_WARN(
            "Exception during root capture memory cleanup in "
            "CUDAGraph::reset(): ",
            e.what());
      } catch (...) {
        TORCH_WARN(
            "Unknown exception during root capture memory cleanup in "
            "CUDAGraph::reset()");
      }
    }
    capture_id_ = 0;
  }

  if (allocated_pool_) {
    if (capturing_to_pool_) {
      // Capture was abandoned before capture_end() ran, so the allocator is
      // still routing allocations to this pool. Stop that before releasing so
      // the pool is left in a consistent, freeable state.
      c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
      at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(mempool_id_);
      capturing_to_pool_ = false;
    }

    // Clean up cached cuBLAS workspaces allocated on the capture stream;
    // otherwise live allocations prevent private pool cleanup. CUDA's default
    // eager workspace mode does not populate this cache.
    clearCublasWorkspacesForStream(capture_stream_.stream());

    // notifyCaptureDestroy may throw. How should we handle this?
    for (const auto& pool : retained_mempool_ids_) {
      c10::cuda::CUDACachingAllocator::releasePool(capture_dev_, pool);
    }
    retained_mempool_ids_.clear();
    // The graph's own pool first, as above: blocks that its capture kept in a
    // retained pool are then reclaimed while that pool is still referenced,
    // and releasing the pool can free them.
    at::getHostAllocator(at::kCUDA)->release_pool(mempool_id_);
    for (const auto& pool : retained_host_mempool_ids_) {
      at::getHostAllocator(at::kCUDA)->release_pool(pool);
    }
    retained_host_mempool_ids_.clear();
    capture_ended_ = false;
    allocated_pool_ = false;
  }
  if (has_graph_) {
    C10_CUDA_CHECK_WARN(cudaGraphDestroy(graph_));
    has_graph_ = false;
  }
  if (has_graph_exec_) {
    C10_CUDA_CHECK_WARN(cudaGraphExecDestroy(graph_exec_));
    has_graph_exec_ = false;
  }
}

// Returns an id another graph's capture_begin can use to share the same memory pool as this graph.
MempoolId_t CUDAGraph::pool() {
  TORCH_CHECK(capture_ended_,
              "Called CUDAGraph::pool() without a preceding successful capture.");
  return mempool_id_;
}

std::vector<MempoolId_t> CUDAGraph::pools() {
  TORCH_CHECK(capture_ended_,
              "Called CUDAGraph::pools() without a preceding successful capture.");
  return retained_mempool_ids_;
}

CUDAGraph::~CUDAGraph() {
  reset();

// There are recent HIP changes where hipGraphExecDestroy doesn't immediately free memory.
// They wait for next sync point in order to free the memory, this is to ensure that all
// hipGraphLaunch are finished before we release any memory. This feature was enabled in rocm6.2.
// We need to ensure all async operations finish before deleting the object.
#if defined(USE_ROCM)
  if (capture_dev_ != UNDEFINED_DEVICE) // check if capture_dev_ contains the real device id
  {
    // Guarded, and warning instead of throwing, for the reason reset() gives above:
    // this runs from the destructor, on whatever thread drops the last reference, so
    // it must restore that thread's current device and must not throw.
    c10::cuda::CUDAGuard device_guard(capture_dev_);
    C10_CUDA_CHECK_WARN(cudaDeviceSynchronize());
  }
#endif
}

CUDAGraph* CUDAGraph::get_currently_capturing_graph() {
  std::unique_lock<std::mutex> lock(_currently_capturing_graphs_mutex);
  auto capture_id_opt = c10::cuda::currentStreamCaptureIdMayInitCtx();
  TORCH_CHECK(
      capture_id_opt.has_value(),
      "The current stream is not currently capturing.");
  TORCH_CHECK(
      _currently_capturing_graphs.count(capture_id_opt.value()),
      "get_currently_capturing_graph() can be used only between capture_begin() and capture_end(). Did you use a stream without making it depend upon the original stream used for capture?");
  return _currently_capturing_graphs.at(capture_id_opt.value());
}

void CUDAGraph::begin_capture_to_if_node(
    const at::Tensor& scalar_cuda_pred_tensor) {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  begin_capture_to_conditional_node(
      scalar_cuda_pred_tensor, cudaGraphCondTypeIf);
#else // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  AT_ERROR(
      __func__,
      " CUDA Graphs conditional nodes are not supported for cuda version < 12.4");
  return;
#endif
}

void CUDAGraph::begin_capture_to_while_node(
    const at::Tensor& scalar_cuda_pred_tensor) {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  begin_capture_to_conditional_node(
      scalar_cuda_pred_tensor, cudaGraphCondTypeWhile);
#else // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  AT_ERROR(
      __func__,
      " CUDA Graphs conditional nodes are not supported for cuda version < 12.4");
  return;
#endif
}

#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
void CUDAGraph::prepare_abandoned_child_stream_for_destroy(
    cudaStream_t& stream,
    bool skip_invalidated_destroy) {
  if (!stream) {
    return;
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaError_t query_err = cudaStreamIsCapturing(stream, &status);
  if (query_err != cudaSuccess) {
    C10_CUDA_CHECK_WARN(query_err);
    abandoned_parent_capture_ = true;
    return;
  }
  if (status == cudaStreamCaptureStatusActive) {
    // End active child capture before destroying its stream; destroying >= 2
    // still-capturing nested child streams segfaults in cuStreamDestroy_v2.
    const cudaError_t end_err = cudaStreamEndCapture(stream, nullptr);
    if (end_err == cudaErrorStreamCaptureInvalidated) {
      (void)cudaGetLastError();
      conditional_capture_invalidated_ = true;
      if (skip_invalidated_destroy) {
        has_invalidated_nested_conditional_capture_ = true;
        TORCH_WARN_ONCE(
            "Skipping cudaStreamDestroy (leaking the stream handle) on an "
            "invalidated nested conditional CUDA graph capture stream during "
            "teardown to avoid a CUDA driver crash.");
        stream = nullptr;
      }
    } else if (end_err != cudaSuccess) {
      C10_CUDA_CHECK_WARN(end_err);
      abandoned_parent_capture_ = true;
    }
  } else if (status == cudaStreamCaptureStatusInvalidated) {
    conditional_capture_invalidated_ = true;
    // Ending or destroying >= 2 invalidated nested child streams segfaults in
    // libcuda; only skip stream destruction when nested captures are involved
    // so depth == 1 stays leak-free.
    if (skip_invalidated_destroy) {
      has_invalidated_nested_conditional_capture_ = true;
      TORCH_WARN_ONCE(
          "Skipping cudaStreamDestroy (leaking the stream handle) on an "
          "invalidated nested conditional CUDA graph capture stream during "
          "teardown to avoid a CUDA driver crash.");
      stream = nullptr;
    }
  }
}

void CUDAGraph::route_pool_to_capture(
    std::optional<CaptureId_t> child_capture_id) {
  if (!child_capture_id.has_value()) {
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        capture_dev_, mempool_id_, create_allocate_filter<cudaStream_t>());
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(
        mempool_id_, create_allocate_filter<c10::Stream>());
  } else {
    auto filter = create_child_allocate_filter(*child_capture_id);
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        capture_dev_, mempool_id_, filter);
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(
        mempool_id_, [filter](c10::Stream stream) {
          return filter(CUDAStream(CUDAStream::UNCHECKED, stream));
        });
  }
  // beginAllocateToPool takes a reference on the pool, but the graph already
  // holds one for the whole capture (taken in capture_begin, released in
  // reset()). Drop the new one, or each conditional node would keep the pool
  // from becoming freeable after reset().
  c10::cuda::CUDACachingAllocator::releasePool(capture_dev_, mempool_id_);
  at::getHostAllocator(at::kCUDA)->release_pool(mempool_id_);
}

// Routes allocations of the innermost active capture (the root capture, or the
// conditional body on top of conditional_captures_) to the graph's pool. The
// caller has already ended the previous routing.
void CUDAGraph::route_pool_to_innermost_capture() {
  if (conditional_captures_.empty()) {
    route_pool_to_capture(std::nullopt);
  } else {
    route_pool_to_capture(conditional_captures_.top().capture_id);
  }
}

void CUDAGraph::begin_capture_to_conditional_node(
    const at::Tensor& scalar_cuda_pred_tensor,
    cudaGraphConditionalNodeType conditional_type) {
  TORCH_CHECK(
      !has_graph_exec_,
      "This CUDAGraph instance already owns a captured graph.");

  TORCH_CHECK(!c10::cuda::CUDACachingAllocator::CUDAAllocatorConfig::graph_capture_record_stream_reuse(), "'graph_capture_record_stream_reuse:True' allocator config does not work with conditional control flow in a cuda graph today. See issue #175001 for updates");

  cudaStreamCaptureStatus status{};
  cudaGraph_t currently_capturing_graph{};
  AT_CUDA_CHECK(cudaStreamGetCaptureInfo(
      getCurrentCUDAStream(), &status, nullptr, &currently_capturing_graph));
  TORCH_CHECK(
      status == cudaStreamCaptureStatusActive,
      "capture_begin() must be called before begin_capture_to_conditional_node()");
  cudaGraphConditionalHandle handle{};
  AT_CUDA_CHECK(cudaGraphConditionalHandleCreate(
      &handle, currently_capturing_graph, 0, 0));

  set_conditional_handle(handle, scalar_cuda_pred_tensor);

  const cudaGraphNode_t* dependencies{};
  const cudaGraphEdgeData* dependency_edges{};
  size_t num_dependencies = 0;
#if CUDA_VERSION >= 13000
  AT_CUDA_CHECK(cudaStreamGetCaptureInfo(
      getCurrentCUDAStream(),
      &status,
      nullptr,
      &currently_capturing_graph,
      &dependencies,
      &dependency_edges,
      &num_dependencies));
#else
  AT_CUDA_CHECK(cudaStreamGetCaptureInfo_v3(
      getCurrentCUDAStream(),
      &status,
      nullptr,
      &currently_capturing_graph,
      &dependencies,
      &dependency_edges,
      &num_dependencies
  ));
#endif
  TORCH_CHECK(status == cudaStreamCaptureStatusActive);

  CUDAStream parent_dependency_stream = getCurrentCUDAStream();
  CaptureId_t parent_capture_id = conditional_captures_.empty()
      ? capture_id_
      : conditional_captures_.top().capture_id;

  cudaGraphNodeParams params{};
  params.type = cudaGraphNodeTypeConditional;
  params.conditional.handle = handle;
  params.conditional.type = conditional_type;
  params.conditional.size = 1;

  cudaGraphNode_t cond_node{};
#if CUDA_VERSION >= 13000
  AT_CUDA_CHECK(cudaGraphAddNode(
      &cond_node,
      currently_capturing_graph,
      dependencies,
      dependency_edges,
      num_dependencies,
      &params));
#else
  AT_CUDA_CHECK(cudaGraphAddNode_v2(
      &cond_node,
      currently_capturing_graph,
      dependencies,
      dependency_edges,
      num_dependencies,
      &params));
#endif
  cudaGraph_t conditional_node_child_graph = params.conditional.phGraph_out[0];

#if CUDA_VERSION >= 13000
  AT_CUDA_CHECK(cudaStreamUpdateCaptureDependencies(
getCurrentCUDAStream(), &cond_node, nullptr, 1, cudaStreamSetCaptureDependencies));
#else
  AT_CUDA_CHECK(cudaStreamUpdateCaptureDependencies_v2(
getCurrentCUDAStream(), &cond_node, nullptr, 1, cudaStreamSetCaptureDependencies));
#endif

  cudaStream_t raw_child_stream{};
  AT_CUDA_CHECK(cudaStreamCreateWithFlags(
      &raw_child_stream, cudaStreamNonBlocking));
  OwnedCUDAStream owned_stream(raw_child_stream);
  CUDAStream child_stream =
      getStreamFromExternal(raw_child_stream, capture_dev_);

  // Declared after owned_stream so rollback ends the child capture and
  // restores bookkeeping before ~OwnedCUDAStream() destroys the stream.
  struct BeginCaptureRollback {
    CUDAGraph& self;
    OwnedCUDAStream& owned_stream;
    CaptureId_t child_capture_id = 0;
    bool child_capture_started = false;
    bool capture_marked = false;
    bool graph_registered = false;
    bool pool_ended = false;
    bool pool_rerouted = false;
    bool committed = false;

    ~BeginCaptureRollback() {
      if (committed) {
        return;
      }
      if (graph_registered) {
        try {
          std::lock_guard<std::mutex> lock(_currently_capturing_graphs_mutex);
          _currently_capturing_graphs.erase(child_capture_id);
        } catch (const std::exception& e) {
          TORCH_WARN("Rollback error erasing capture graph entry: ", e.what());
        } catch (...) {
          TORCH_WARN("Unknown rollback error erasing capture graph entry");
        }
      }
      if (capture_marked) {
        try {
          c10::cuda::CUDAGraphMemory::markCaptureEnd(
              self.capture_dev_, child_capture_id);
        } catch (const std::exception& e) {
          TORCH_WARN("Rollback error ending capture tracker: ", e.what());
        } catch (...) {
          TORCH_WARN("Unknown rollback error ending capture tracker");
        }
      }
      if (pool_rerouted || pool_ended) {
        try {
          if (pool_rerouted) {
            c10::cuda::CUDACachingAllocator::endAllocateToPool(
                self.capture_dev_, self.mempool_id_);
            at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(
                self.mempool_id_);
          }
          self.route_pool_to_innermost_capture();
        } catch (const std::exception& e) {
          TORCH_WARN("Rollback error restoring pool routing: ", e.what());
        } catch (...) {
          TORCH_WARN("Unknown rollback error restoring pool routing");
        }
      }
      if (child_capture_started) {
        try {
          const bool skip_invalidated_destroy =
              !self.conditional_captures_.empty() ||
              self.has_invalidated_nested_conditional_capture_;
          self.prepare_abandoned_child_stream_for_destroy(
              owned_stream.stream, skip_invalidated_destroy);
        } catch (const std::exception& e) {
          TORCH_WARN("Rollback error ending child capture: ", e.what());
        } catch (...) {
          TORCH_WARN("Unknown rollback error ending child capture");
        }
      }
    }
  } rollback{*this, owned_stream};

  AT_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      child_stream,
      conditional_node_child_graph,
      nullptr,
      nullptr,
      0,
      capture_mode_));
  rollback.child_capture_started = true;

  auto child_capture_id_opt = c10::cuda::captureIdMayInitCtx(child_stream);
  TORCH_INTERNAL_ASSERT(
      child_capture_id_opt.has_value(),
      "Child stream should be actively capturing after cudaStreamBeginCaptureToGraph");
  const CaptureId_t child_capture_id = child_capture_id_opt.value();
  rollback.child_capture_id = child_capture_id;

  c10::cuda::CUDAGraphMemory::markCaptureBegin(
      capture_dev_,
      c10::cuda::CUDAGraphMemory::CaptureRegistration{
          child_capture_id,
          parent_capture_id,
          child_stream.stream(),
          parent_dependency_stream.stream()});
  rollback.capture_marked = true;

  {
    std::unique_lock<std::mutex> lock(_currently_capturing_graphs_mutex);
    _currently_capturing_graphs.emplace(child_capture_id, this);
  }
  rollback.graph_registered = true;

  c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
  at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(mempool_id_);
  rollback.pool_ended = true;
  route_pool_to_capture(child_capture_id);
  rollback.pool_rerouted = true;

  // Emplace with an empty OwnedCUDAStream first so a throwing emplace leaves
  // owned_stream with rollback; transferring ownership afterwards is noexcept.
  conditional_captures_.emplace(child_stream, child_capture_id, handle);
  conditional_captures_.top().raw_stream = std::move(owned_stream);
  rollback.committed = true;
}
#endif // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)

void CUDAGraph::end_capture_to_conditional_node() {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  TORCH_CHECK(
      !conditional_captures_.empty(),
      "end_capture_to_conditional_node() called without a matching "
      "begin_capture_to_*_node().");

  CaptureId_t child_capture_id = conditional_captures_.top().capture_id;
  bool rng_or_generators_changed = false;
  for (const auto& captured_state : captured_generator_states_) {
    if (captured_state.capture_id == child_capture_id) {
      rng_or_generators_changed = true;
      break;
    }
  }

  {
    std::unique_lock<std::mutex> lock(_currently_capturing_graphs_mutex);
    TORCH_CHECK(
        _currently_capturing_graphs.count(child_capture_id),
        "capture_end() called before capture_begin().");
    _currently_capturing_graphs.erase(child_capture_id);
  }

  CUDAStream stream = conditional_captures_.top().stream_guard.current_stream();
  c10::cuda::CUDAErrorLogCapture cuda_error_log;
  cudaError_t endCaptureErr = cudaSuccess;
  bool skip_second_invalidated_end = false;
  if (has_invalidated_nested_conditional_capture_) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t query_err =
        cudaStreamIsCapturing(stream.stream(), &status);
    if (query_err == cudaSuccess &&
        status == cudaStreamCaptureStatusInvalidated) {
      skip_second_invalidated_end = true;
      endCaptureErr = cudaErrorStreamCaptureInvalidated;
    } else if (query_err != cudaSuccess) {
      (void)cudaGetLastError();
    }
  }
  if (!skip_second_invalidated_end) {
    endCaptureErr = cudaStreamEndCapture(stream.stream(), nullptr);
  }
  // Snapshot the CUDA error (and driver log suffix) before popping the frame
  // destroys CUDAStreamGuard and resets the thread_local error log buffer.
  std::exception_ptr end_capture_exception;
  try {
    c10::cuda::c10_cuda_check_implementation(
        static_cast<int32_t>(endCaptureErr),
        __FILE__,
        __func__,
        static_cast<uint32_t>(__LINE__),
        true,
        &cuda_error_log);
  } catch (...) {
    end_capture_exception = std::current_exception();
  }
  if (endCaptureErr == cudaErrorStreamCaptureInvalidated) {
    conditional_capture_invalidated_ = true;
  }
  const bool nested_invalidated =
      endCaptureErr == cudaErrorStreamCaptureInvalidated &&
      (conditional_captures_.size() > 1 ||
       has_invalidated_nested_conditional_capture_);
  if (nested_invalidated) {
    has_invalidated_nested_conditional_capture_ = true;
    TORCH_WARN_ONCE(
        "Skipping cudaStreamDestroy (leaking the stream handle) on an "
        "invalidated nested conditional CUDA graph capture stream to avoid a "
        "CUDA driver crash.");
    conditional_captures_.top().raw_stream.stream = nullptr;
  }

  const size_t invalid_capture_free_count =
      c10::cuda::CUDAGraphMemory::markCaptureEnd(
          capture_dev_, child_capture_id);

  c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
  at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(mempool_id_);

  // Popping destroys CUDAStreamGuard before OwnedCUDAStream, restoring the
  // enclosing stream before destroying the child stream. The pool's blocks and
  // expandable segments do not refer to it (CaptureTracker::reuseStream files
  // child allocations under the parent stream).
  conditional_captures_.pop();

  route_pool_to_innermost_capture();
  if (end_capture_exception) {
    std::rethrow_exception(end_capture_exception);
  }
  TORCH_CHECK(
      invalid_capture_free_count == 0,
      "A CUDA graph allocation was freed from an invalid conditional capture "
      "scope. A conditional body may free its own allocations, and an "
      "ancestor may free a child's allocation, but a child may not free an "
      "ancestor or sibling allocation.");
  constexpr const char* rng_with_conditional_nodes_error =
      "RNG within data-dependent conditional nodes is not supported yet.";
  TORCH_CHECK(!rng_or_generators_changed, rng_with_conditional_nodes_error);

#else // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  AT_ERROR(
      __func__,
      " CUDA Graphs conditional nodes are not supported for cuda version < 12.4");
#endif
}

void CUDAGraph::set_conditional_handle_for_current_node(
    const at::Tensor& scalar_cuda_pred_tensor) {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  TORCH_CHECK(
      !conditional_captures_.empty(), "No active CUDA graph conditional node.");
  set_conditional_handle(
      conditional_captures_.top().handle, scalar_cuda_pred_tensor);
#else // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  AT_ERROR(
      __func__,
      " CUDA Graphs conditional nodes are not supported for cuda version < 12.4");
#endif
}

#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
std::function<bool(cudaStream_t)> CUDAGraph::create_child_allocate_filter(
    CaptureId_t child_capture_id) const {
  return [child_capture_id](cudaStream_t stream) {
    auto capture_id_opt = c10::cuda::captureIdMayInitCtx(stream);
    return capture_id_opt.has_value() &&
        capture_id_opt.value() == child_capture_id;
  };
}
#endif // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)

} // namespace at::cuda
