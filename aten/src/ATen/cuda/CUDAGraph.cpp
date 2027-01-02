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
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  abandoned_parent_capture_ = false;
#endif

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
  auto stream = at::cuda::getCurrentCUDAStream();

  TORCH_CHECK(stream.stream() == capture_stream_.stream(),
              "Capture must end on the same stream it began on.");

#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  // Do not call cudaStreamEndCapture on the parent stream if a conditional
  // node capture is still active or failed to end; calling EndCapture after a
  // failed conditional EndCapture can segfault or hang in the CUDA driver.
  TORCH_CHECK(
      !abandoned_parent_capture_ && conditional_graph_capture_ids_.empty(),
      "Cannot end parent CUDA graph capture while a conditional node capture "
      "is still active or failed to end.");
#endif

  // Capture is over once cudaStreamEndCapture returns (success or failure).
  // Clear bookkeeping before propagating the return status so watchdog-side
  // checks cannot observe stale "capture active" state on error paths.
  cudaError_t endCaptureErr = cudaStreamEndCapture(capture_stream_, &graph_);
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
  AT_CUDA_CHECK(endCaptureErr);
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
  reset_impl(false);
}

void CUDAGraph::reset_after_replay_completion() {
  try {
    std::optional<c10::cuda::CUDAGuard> owner;
    if (capture_dev_ != UNDEFINED_DEVICE) {
      owner.emplace(capture_dev_);
      cudaStreamCaptureStatus status{};
      const auto error = cudaStreamIsCapturing(capture_stream_.stream(), &status);
      if (error != cudaSuccess || status != cudaStreamCaptureStatusNone) {
        C10_CUDA_CHECK_WARN(error);
        TORCH_WARN("refusing completed-graph teardown on an unproved capture-owner stream");
        std::terminate();
      }
    }
    reset_impl(true);
    // Completion was supplied by the owner, including on HIP. Do not run the
    // legacy destructor's device-wide synchronization after this teardown.
    capture_dev_ = UNDEFINED_DEVICE;
  } catch (...) {
    // Do not unwind into an unguarded legacy reset with a failed live handle.
    std::terminate();
  }
}

void CUDAGraph::reset_impl(bool replays_complete) {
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

  if (capture_id_ != 0) {
#if defined(USE_ROCM)
    // Only has work to do if the capture was abandoned before capture_end().
    at::cuda::releaseCaptureCublasWorkspaces(capture_id_);
#endif
    std::lock_guard<std::mutex> lock(_currently_capturing_graphs_mutex);
    _currently_capturing_graphs.erase(capture_id_);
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
    if (replays_complete) {
      try {
        c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
        const auto error = cudaGraphDestroy(graph_);
        if (error != cudaSuccess) { C10_CUDA_CHECK_WARN(error); std::terminate(); }
      } catch (...) { std::terminate(); }
    } else {
      C10_CUDA_CHECK_WARN(cudaGraphDestroy(graph_));
    }
    has_graph_ = false;
  }
  if (has_graph_exec_) {
    if (replays_complete) {
      try {
        c10::cuda::CUDAStreamCaptureModeGuard guard(cudaStreamCaptureModeRelaxed);
        const auto error = cudaGraphExecDestroy(graph_exec_);
        if (error != cudaSuccess) { C10_CUDA_CHECK_WARN(error); std::terminate(); }
      } catch (...) { std::terminate(); }
    } else {
      C10_CUDA_CHECK_WARN(cudaGraphExecDestroy(graph_exec_));
    }
    has_graph_exec_ = false;
  }
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  if (!conditional_graph_capture_ids_.empty()) {
    abandoned_parent_capture_ = true;
  }
  if (!conditional_node_streams_.empty()) {
    // Popping CUDAStreamGuard restores the parent capture stream; preserve the
    // caller's current device and capture_dev_'s stream so eager work does not
    // get routed into an abandoned capture. Use CUDAGuardImpl's noexcept
    // unchecked helpers (rather than raw cudaGetDevice/cudaSetDevice) to
    // preserve deferredDeviceIndex tracking and avoid initializing an unused
    // primary context, and fall back to the default stream instead of restoring
    // a child stream that conditional_node_raw_streams_.pop() is about to
    // destroy.
    c10::cuda::impl::CUDAGuardImpl device_guard_impl;
    const auto saved_device = device_guard_impl.uncheckedGetDevice();
    std::optional<at::cuda::CUDAStream> saved_capture_dev_stream;
    if (capture_dev_ != UNDEFINED_DEVICE &&
        capture_dev_ < c10::cuda::device_count()) {
      saved_capture_dev_stream = at::cuda::getCurrentCUDAStream(capture_dev_);
    }
    bool saved_is_child_stream = false;
    while (!conditional_node_streams_.empty()) {
      if (saved_capture_dev_stream.has_value() &&
          conditional_node_streams_.top().current_stream() ==
              *saved_capture_dev_stream) {
        saved_is_child_stream = true;
      }
      conditional_node_streams_.pop();
    }
    if (saved_capture_dev_stream.has_value()) {
      at::cuda::setCurrentCUDAStream(
          saved_is_child_stream ? at::cuda::getDefaultCUDAStream(capture_dev_)
                                : *saved_capture_dev_stream);
    }
    if (saved_device.has_value()) {
      device_guard_impl.uncheckedSetDevice(*saved_device);
    }
  }
  while (!conditional_graph_capture_ids_.empty()) {
    conditional_graph_capture_ids_.pop();
  }
  while (!conditional_node_handles_.empty()) {
    conditional_node_handles_.pop();
  }
  while (!conditional_node_raw_streams_.empty()) {
    conditional_node_raw_streams_.pop();
  }
#endif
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
// Routes allocations of the innermost active capture (the root capture, or the
// conditional body on top of conditional_graph_capture_ids_) to the graph's
// pool. The caller has already ended the previous routing.
void CUDAGraph::route_pool_to_innermost_capture() {
  if (conditional_graph_capture_ids_.empty()) {
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        capture_dev_, mempool_id_, create_allocate_filter<cudaStream_t>());
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(mempool_id_, create_allocate_filter<c10::Stream>());
  } else {
    c10::cuda::CUDACachingAllocator::beginAllocateToPool(
        capture_dev_, mempool_id_, create_child_allocate_filter());
    auto filter = create_child_allocate_filter();
    at::getHostAllocator(at::kCUDA)->begin_allocate_to_pool(mempool_id_, [filter](c10::Stream stream) {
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
  CaptureId_t parent_capture_id = conditional_graph_capture_ids_.empty()
      ? capture_id_
      : conditional_graph_capture_ids_.top();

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
  CUDAStream child_stream =
      getStreamFromExternal(raw_child_stream, capture_dev_);
  conditional_node_raw_streams_.emplace(raw_child_stream);
  conditional_graph_capture_ids_.push(0);
  conditional_node_handles_.push(handle);
  struct RollbackGuard {
    CUDAGraph* self;
    bool rerouted = false;
    bool child_capture_started = false;
    bool committed = false;
    ~RollbackGuard() {
      if (!committed) {
        try {
          if (rerouted) {
            c10::cuda::CUDACachingAllocator::endAllocateToPool(
                self->capture_dev_, self->mempool_id_);
            at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(
                self->mempool_id_);
          }
          self->conditional_node_handles_.pop();
          self->conditional_graph_capture_ids_.pop();
          self->conditional_node_raw_streams_.pop();
          if (rerouted) {
            self->route_pool_to_innermost_capture();
          }
          if (child_capture_started) {
            self->abandoned_parent_capture_ = true;
          }
        } catch (const std::exception& e) {
          TORCH_WARN("RollbackGuard ignoring cleanup error: ", e.what());
        } catch (...) {
          TORCH_WARN("RollbackGuard ignoring unknown cleanup error");
        }
      }
    }
  } rollback{this};

  c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
  at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(mempool_id_);
  rollback.rerouted = true;
  route_pool_to_innermost_capture();

  AT_CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      child_stream,
      conditional_node_child_graph,
      nullptr,
      nullptr,
      0,
      capture_mode_));
  rollback.child_capture_started = true;

  auto child_capture_id_opt = c10::cuda::captureIdMayInitCtx(child_stream);
  TORCH_INTERNAL_ASSERT(child_capture_id_opt.has_value(),
      "Child stream should be actively capturing after cudaStreamBeginCaptureToGraph");
  conditional_graph_capture_ids_.top() = child_capture_id_opt.value();
  c10::cuda::CUDAGraphMemory::markCaptureBegin(
      capture_dev_,
      c10::cuda::CUDAGraphMemory::CaptureRegistration{
          conditional_graph_capture_ids_.top(),
          parent_capture_id,
          child_stream.stream(),
          parent_dependency_stream.stream()});

  conditional_node_streams_.emplace(child_stream);
  rollback.committed = true;

  {
    std::unique_lock<std::mutex> lock(_currently_capturing_graphs_mutex);
    _currently_capturing_graphs.emplace(
        conditional_graph_capture_ids_.top(), this);
  }
}
#endif // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)

void CUDAGraph::end_capture_to_conditional_node() {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  TORCH_INTERNAL_ASSERT(
      !conditional_graph_capture_ids_.empty(),
      "Missing capture ID for conditional node.");

  CaptureId_t child_capture_id = conditional_graph_capture_ids_.top();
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

  CUDAStream stream = conditional_node_streams_.top().current_stream();
  AT_CUDA_CHECK(cudaStreamEndCapture(stream.stream(), nullptr));
  const size_t invalid_capture_free_count =
      c10::cuda::CUDAGraphMemory::markCaptureEnd(
          capture_dev_, child_capture_id);

  c10::cuda::CUDACachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
  at::getHostAllocator(at::kCUDA)->end_allocate_to_pool(mempool_id_);

  conditional_node_streams_.pop();
  conditional_graph_capture_ids_.pop();
  conditional_node_handles_.pop();

  // Destroys the body's stream. The pool's blocks and expandable segments do
  // not refer to it: the allocator files allocations made on a conditional
  // body's stream under its parent's stream (CaptureTracker::reuseStream).
  TORCH_INTERNAL_ASSERT(!conditional_node_raw_streams_.empty());
  conditional_node_raw_streams_.pop();

  route_pool_to_innermost_capture();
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
  TORCH_INTERNAL_ASSERT(
      !conditional_node_handles_.empty(),
      "No active CUDA graph conditional node.");
  set_conditional_handle(
      conditional_node_handles_.top(), scalar_cuda_pred_tensor);
#else // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  AT_ERROR(
      __func__,
      " CUDA Graphs conditional nodes are not supported for cuda version < 12.4");
#endif
}

std::function<bool(cudaStream_t)> CUDAGraph::create_child_allocate_filter() {
#if !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  return [&current_capture_id = conditional_graph_capture_ids_.top()](cudaStream_t stream) {
      auto capture_id_opt = c10::cuda::captureIdMayInitCtx(stream);
      return capture_id_opt.has_value() && capture_id_opt.value() == current_capture_id;
  };
#else // !defined(USE_ROCM) && (defined(CUDA_VERSION) && CUDA_VERSION >= 12040)
  AT_ERROR(
      __func__,
      " CUDA Graphs conditional nodes are not supported for cuda version < 12.4");
  return std::function<bool(cudaStream_t)>();
#endif
}


} // namespace at::cuda
