#pragma once

// WARNING: Be careful when adding new includes here. This header will be used
// in model.so, and should not refer to any aten/c10 headers except the stable
// C ABI defined in torch/csrc/inductor/aoti_torch/c/shim.h. The same rule
// applies to other files under torch/csrc/inductor/aoti_runtime/.
#include <torch/csrc/inductor/aoti_runtime/utils.h>

#ifdef _WIN32
/*
On Windows, we need to explicit declaration for export APIs. And because the
package loader call these API via GetProcAddress(ldsym on Linux), we can ignore
the import case.
*/
#define AOTI_API __declspec(dllexport)
#else
#define AOTI_API __attribute__((__visibility__("default")))
#endif

inline constexpr int64_t AOTI_STREAM_AFFINITY_DISABLED = -2;
inline constexpr int64_t AOTI_STREAM_AFFINITY_UNBOUND = -1;

extern "C" {
struct AOTInductorModelOpaque;
using AOTInductorModelHandle = AOTInductorModelOpaque*;

struct AOTInductorModelContainerOpaque;
using AOTInductorModelContainerHandle = AOTInductorModelContainerOpaque*;

struct AOTInductorStreamOpaque;
using AOTInductorStreamHandle = AOTInductorStreamOpaque*;

struct AOTInductorConstantMap;
using AOTInductorConstantMapHandle = AOTInductorConstantMap*;

struct AOTInductorConstantMapEntry {
  const char* name;
  AtenTensorHandle handle;
};

// ---------------------------------------------------------------------------
// C-compatible tensor descriptor for crossing the DSO boundary.
//
// This struct carries the same information as ArrayRefTensor<T> but uses only
// C-compatible types so the host process and DSO can be built with different
// C++ standard libraries (e.g. libc++ vs libstdc++).  All pointer fields
// reference memory owned by the caller; no copies are made.
//
// Maximum supported number of dimensions.  8 covers all practical AOTI
// models; tensors with more dims should fall back to the AtenTensorHandle
// interface.
// ---------------------------------------------------------------------------
#define AOTI_ARRAYREF_TENSOR_MAX_DIMS 8

struct AOTInductorArrayRefTensor {
  // Pointer to the raw data buffer.  Not owned.
  void* data;

  // Number of elements in the data buffer (product of sizes for contiguous
  // tensors).
  int64_t numel;

  // Static-size arrays for shape metadata.  Only the first `ndim` entries
  // are meaningful.
  int64_t sizes[AOTI_ARRAYREF_TENSOR_MAX_DIMS];
  int64_t strides[AOTI_ARRAYREF_TENSOR_MAX_DIMS];

  // Number of dimensions (0 <= ndim <= AOTI_ARRAYREF_TENSOR_MAX_DIMS).
  int32_t ndim;

  // Torch dtype encoded as int32_t (same encoding as aoti_torch_dtype_*()).
  int32_t dtype;

  // Device information.
  int32_t device_type;
  int32_t device_idx;

  // Reserved for future extension.  Zero-initialize and do not read — a
  // newer reader must tolerate zeros, and an older reader must ignore them.
  int64_t reserved[4];
};

static_assert(
    sizeof(AOTInductorArrayRefTensor) == 192,
    "changing the size of AOTInductorArrayRefTensor breaks ABI compatibility!");

// TODO: Deprecate this API. This was kept for BC compatibility.
// Please use AOTInductorModelContainerCreateWithDevice instead.
AOTI_API AOTIRuntimeError AOTInductorModelContainerCreate(
    AOTInductorModelContainerHandle* container_handle,
    size_t num_models,
    bool is_cpu,
    const char* cubin_dir);

// Creates an AOTInductor model container. The parameter num_models
// specifies the number of model instances that may be run concurrently for
// the same input model.
// `device_str` MUST NOT be nullptr. It must be a valid device string, e.g.
// "cpu", "cuda", "cuda:0", etc. If the device index is not specified for CUDA
// device, runtime will use the device index returned by
// "cudaGetDevice(&device_idx)"
AOTI_API AOTIRuntimeError AOTInductorModelContainerCreateWithDevice(
    AOTInductorModelContainerHandle* container_handle,
    size_t num_models,
    const char* device_str,
    const char* cubin_dir);

// Creates an AOTInductor model container with externally-provided weights.
// No weights are loaded from the .so: the provided constants are used directly
// (zero-copy of tensor storage, user retains ownership). Constant folding runs
// at creation time so the container is ready for inference immediately.
// Constants are passed as a flat array of ABI-stable
// AOTInductorConstantMapEntry (name -> AtenTensorHandle) rather than
// AOTInductorConstantMapHandle, which is not ABI stable across the DSO
// boundary.
AOTI_API AOTIRuntimeError AOTInductorModelContainerCreateWithExternalConstants(
    AOTInductorModelContainerHandle* container_handle,
    size_t num_models,
    const char* device_str,
    const char* cubin_dir,
    const AOTInductorConstantMapEntry* constant_entries,
    size_t num_constant_entries);

// Enables or disables stable device-stream-to-model assignment. This may only
// be reconfigured while all model instances are idle. A null stream handle
// continues to use the default model-pool scheduling policy.
AOTI_API AOTIRuntimeError AOTInductorModelContainerSetUseStreamAffinity(
    AOTInductorModelContainerHandle container_handle,
    bool use_stream_affinity);

// Returns the model index currently bound to a stream,
// AOTI_STREAM_AFFINITY_UNBOUND when no binding exists, or
// AOTI_STREAM_AFFINITY_DISABLED when affinity is disabled. This is intended for
// diagnostics and testing of affinity policies.
AOTI_API AOTIRuntimeError
AOTInductorModelContainerGetStreamAffinityModelIndexForTesting(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorStreamHandle stream_handle,
    int64_t* model_index);

// Deletes the AOTInductor model container.
AOTI_API AOTIRuntimeError AOTInductorModelContainerDelete(
    AOTInductorModelContainerHandle container_handle);

// Runs the inference.
AOTI_API AOTIRuntimeError AOTInductorModelContainerRun(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AtenTensorHandle*
        output_handles, // array for writing output AtenTensorHandle; handles
                        // will be stolen by the caller; the array itself is
                        // borrowed
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle);

// Single-threaded variant of previous.
AOTI_API AOTIRuntimeError AOTInductorModelContainerRunSingleThreaded(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AtenTensorHandle*
        output_handles, // array for writing output AtenTensorHandle; handles
                        // will be stolen by the caller; the array itself is
                        // borrowed
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle);

// Like AOTInductorModelContainerRun, but runs the model as CUDA graphs that
// it captures lazily, while serving calls. On each model instance, a new
// input layout (shapes and strides) runs eagerly first, is captured on its
// next call from a thread that has finished an eager call of that layout on
// that instance, and is replayed after that, up to
// AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS graphs (default 8); past that, new
// layouts run eagerly. A failed capture fails the call. Replayed outputs are
// copies; eager calls return the model's own outputs. Once a graph is
// captured, the container's active constants can't be updated, refolded or
// reloaded, but AOTInductorModelContainerSwapConstantBuffer moves the graphs
// to the inactive ones. That check doesn't cover an active update racing the
// first capture, so don't update the active constants while calls run. The
// stream must not be capturing.
// Requires a CUDA model compiled with aot_inductor.cudagraphs=True, which
// ROCm doesn't support yet, see
// https://github.com/ROCm/rocm-systems/issues/12677, and PyTorch's native
// CUDA caching allocator: under backend:cudaMallocAsync every capture fails.
AOTI_API AOTIRuntimeError AOTInductorModelContainerRunWithLazyCudaGraphs(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AtenTensorHandle*
        output_handles, // array for writing output AtenTensorHandle; handles
                        // will be stolen by the caller; the array itself is
                        // borrowed
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle);

// How CUDA graph replays get their inputs and outputs:
// - AOTI_CUDA_GRAPH_IO_COPY, the default: each replay of
//   AOTInductorModelContainerRunWithLazyCudaGraphs copies the inputs into the
//   graph's own buffers and returns copies of its outputs.
// - AOTI_CUDA_GRAPH_IO_STATIC_INPUTS: for callers whose inputs are static,
//   e.g. buffers they pad batches into, kept per model instance. The caller
//   captures each input layout's graph on an instance, on its own input
//   tensors, with AOTInductorModelContainerCaptureCudaGraphsOnInstance, then
//   replays it with AOTInductorModelContainerRunWithCudaGraphsOnInstance,
//   which reads and writes those tensors in place and returns the graph's own
//   outputs, with no copies. Graphs are only captured explicitly: capture
//   every layout you serve at load, and run other layouts eagerly with
//   AOTInductorModelContainerRun. The contract, checked on every call:
//   - For each captured graph, every input's address, dtype, sizes and
//     strides must match capture. A call whose inputs match no graph of the
//     instance, or whose inputs moved, fails with an error naming the input;
//     it never runs eagerly or replays on stale inputs. The inputs must stay
//     allocated while the instance's graphs exist.
//   - Outputs belong to the graph and stay valid only until the instance's
//     next call: an instance's graphs share their outputs' memory, so a call
//     of any layout may overwrite them. Capture the largest layout first, so
//     the others reuse its memory. Work still reading the outputs must be
//     ordered before the next call, e.g. by running on the same stream.
//   - Each instance takes one caller at a time; others wait for it.
//   AOTInductorModelContainerRunWithLazyCudaGraphs fails in this mode.
// - AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES: like AOTI_CUDA_GRAPH_IO_STATIC_INPUTS,
//   but only the inputs' layouts are static, not their addresses. For models
//   compiled with aot_inductor.cudagraphs_update_addresses=True. The contract:
//   - For each captured graph, every input's dtype, sizes and strides must
//     match capture, and so must whether its address is 16-byte aligned. A
//     call whose inputs match no graph of the instance fails with an error
//     naming the input; it never runs eagerly.
//   - Input addresses may change between calls: before a replay, AOTI points
//     the captured kernels that read or write an input that moved at its new
//     address, with no copies. The inputs need only stay allocated until the
//     call's work is done, as for an eager call.
//   - Models in which a library call (e.g. a cuBLAS GEMM, attention, or a
//     fallback op) reads or writes an input can't use this mode: AOTI can't
//     repoint those calls, so selecting the mode fails, naming the input and
//     the op.
//   - As with static inputs, outputs belong to the graph and stay valid only
//     until the instance's next call, and each instance takes one caller at a
//     time.
// Requirements otherwise as for AOTInductorModelContainerRunWithLazyCudaGraphs.
#define AOTI_CUDA_GRAPH_IO_COPY 1
#define AOTI_CUDA_GRAPH_IO_STATIC_INPUTS 2
#define AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES 3

// Selects the container's CUDA graph I/O mode. Fails once a graph is
// captured, and for models compiled without aot_inductor.cudagraphs=True.
// AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES also fails for models compiled without
// aot_inductor.cudagraphs_update_addresses=True, or that can't use it.
AOTI_API AOTIRuntimeError AOTInductorModelContainerSetCudaGraphIOMode(
    AOTInductorModelContainerHandle container_handle,
    int32_t io_mode);

// Static-inputs or update-addresses mode: runs model instance `instance`
// (below the number of instances) eagerly once on the inputs, then captures
// its CUDA graph on them, without replaying it. Fails if the instance already
// has a graph for these inputs' layouts. AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS
// doesn't apply: the caller decides what to capture.
AOTI_API AOTIRuntimeError AOTInductorModelContainerCaptureCudaGraphsOnInstance(
    AOTInductorModelContainerHandle container_handle,
    size_t instance,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle);

// Static-inputs or update-addresses mode: replays model instance `instance`'s
// CUDA graph for these inputs; see AOTI_CUDA_GRAPH_IO_STATIC_INPUTS and
// AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES.
AOTI_API AOTIRuntimeError AOTInductorModelContainerRunWithCudaGraphsOnInstance(
    AOTInductorModelContainerHandle container_handle,
    size_t instance,
    AtenTensorHandle* input_handles, // array of input AtenTensorHandle; handles
                                     // are stolen; the array itself is borrowed
    size_t num_inputs,
    AtenTensorHandle*
        output_handles, // array for writing output AtenTensorHandle; handles
                        // will be stolen by the caller; the array itself is
                        // borrowed
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle);

// Retrieves the number of constants for the model.
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetNumConstants(
    AOTInductorModelContainerHandle container_handle,
    size_t* num_constants);

// Retrieves a constant's name.
// idx is the index of the internal's constants.
// Need idx < num_constants from AOTInductorModelContainerGetNumConstants
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantName(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    const char** name);

// Retrieves a constant's original FQN.
// idx is the index of the internal's constants.
// Need idx < num_constants from AOTInductorModelContainerGetNumConstants
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantOriginalFQN(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    const char** original_fqn);

// Retrieves whether a constant is from folded.
// idx is the index of the internal's constants.
// Need idx < num_constants from AOTInductorModelContainerGetNumConstants
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantFromFolded(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    bool* from_folded);

// Retrieves the inductor constant type.
// idx is the index of the internal's constants.
// Need idx < num_constants from AOTInductorModelContainerGetNumConstants
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantType(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    int32_t* type);

// Retrieves a constant's dtype.
// idx is the index of the internal's constants.
// Need idx < num_constants from AOTInductorModelContainerGetNumConstants
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantDtype(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    int32_t* dtype);

// Retrieves a constant's data size.
// idx is the index of the internal's constants.
// Need idx < num_constants from AOTInductorModelContainerGetNumConstants
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantDataSize(
    AOTInductorModelContainerHandle container_handle,
    size_t idx,
    size_t* data_size);

// Extract the constants that is being used in the container.
//
// DEPRECATED: V1 API; see AOTInductorModelContainerExtractConstantsMapEntries.
AOTI_API AOTIRuntimeError AOTInductorModelContainerExtractConstantsMap(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive);

// C-ABI-safe variant of AOTInductorModelContainerExtractConstantsMap.
// On success, `entries` points to `num_entries` container-owned entries.
// The returned array and each `entries[i].name` are valid until the next
// AOTInductorModelContainerExtractConstantsMapEntries call on the same
// container, until the container's constants are mutated, or until the
// container is deleted. Callers that need to retain names should copy them.
AOTI_API AOTIRuntimeError AOTInductorModelContainerExtractConstantsMapEntries(
    AOTInductorModelContainerHandle container_handle,
    const AOTInductorConstantMapEntry** entries,
    size_t* num_entries,
    bool use_inactive);

// Setup the constant buffer in model container with a user-managed ConstantMap.
// The caller retains ownership of the provided handles. The container retains
// shallow handles to the same tensor storage without copying its data until an
// entry is replaced or the container is deleted.
// Fails on the active buffer once CUDA graphs were captured.
AOTI_API AOTIRuntimeError
AOTInductorModelContainerUpdateUserManagedConstantBuffer(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive,
    bool validate_full_update);

// Same as AOTInductorModelContainerUpdateUserManagedConstantBuffer,
// but no std::unordered_map crosses DLL boundaries for cross-compilation.
// Fails on the active buffer once CUDA graphs were captured.
AOTI_API AOTIRuntimeError
AOTInductorModelContainerUpdateUserManagedConstantBufferPairs(
    AOTInductorModelContainerHandle container_handle,
    const AOTInductorConstantMapEntry* pairs,
    size_t num_pairs,
    bool use_inactive,
    bool validate_full_update);

// Setup the constant buffer in model container with provided ConstantMap
// use_inactive should be set as true if the inactive buffer is to be updated.
// validate_full_update checks if all constants are included in the ConstantMap
// Fails on the active buffer once CUDA graphs were captured.
//
// DEPRECATED: V1 API; see AOTInductorModelContainerUpdateConstantBufferPairs.
AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateConstantBuffer(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive,
    bool validate_full_update);

// C-ABI-safe variant of AOTInductorModelContainerUpdateConstantBuffer.
// Fails on the active buffer once CUDA graphs were captured.
AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateConstantBufferPairs(
    AOTInductorModelContainerHandle container_handle,
    const AOTInductorConstantMapEntry* pairs,
    size_t num_pairs,
    bool use_inactive,
    bool validate_full_update);

// Same as AOTInductorModelContainerUpdateConstantBuffer, but the caller is
// allowed to pass CPU tensors even when the model lives on a non-CPU device.
// CPU tensors are silently copied to the model's device.
// Fails on the active buffer once CUDA graphs were captured.
//
// DEPRECATED: V1 API; see
// AOTInductorModelContainerUpdateConstantBufferFromCpuPairs.
AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateConstantBufferFromCpu(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle,
    bool use_inactive,
    bool validate_full_update);

// C-ABI-safe variant of AOTInductorModelContainerUpdateConstantBufferFromCpu.
// Fails on the active buffer once CUDA graphs were captured.
AOTI_API AOTIRuntimeError
AOTInductorModelContainerUpdateConstantBufferFromCpuPairs(
    AOTInductorModelContainerHandle container_handle,
    const AOTInductorConstantMapEntry* pairs,
    size_t num_pairs,
    bool use_inactive,
    bool validate_full_update);

// Setup the inactive constant buffer in model container with provided
// ConstantMap
//
// DEPRECATED: V1 API; see
// AOTInductorModelContainerUpdateInactiveConstantBufferPairs.
AOTI_API AOTIRuntimeError AOTInductorModelContainerUpdateInactiveConstantBuffer(
    AOTInductorModelContainerHandle container_handle,
    AOTInductorConstantMapHandle constant_map_handle);

// C-ABI-safe variant of AOTInductorModelContainerUpdateInactiveConstantBuffer.
AOTI_API AOTIRuntimeError
AOTInductorModelContainerUpdateInactiveConstantBufferPairs(
    AOTInductorModelContainerHandle container_handle,
    const AOTInductorConstantMapEntry* pairs,
    size_t num_pairs);

// Free the inactive constant buffer in model container.
AOTI_API AOTIRuntimeError AOTInductorModelContainerFreeInactiveConstantBuffer(
    AOTInductorModelContainerHandle container_handle);

// Run constant folding on constant buffer.
// Fails on the active buffer once CUDA graphs were captured.
AOTI_API AOTIRuntimeError AOTInductorModelContainerRunConstantFolding(
    AOTInductorModelContainerHandle container_handle,
    bool use_inactive,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle);

// Swap the constant buffer being used to the inactive one.
// CUDA graphs that model instances captured, in any CUDA graph I/O mode, move
// to the swapped-in constants without a capture from scratch on the serving
// path or more GPU memory: each instance in turn waits for its last call and
// leaves serving while its graphs are captured again with the inactive
// constants, which are folded first if they need it; then, under the lock that
// the swap takes anyway, each graph's executable is updated in place, or
// replaced by its new capture if CUDA refuses the update. Replays already
// enqueued keep the old constants. If a capture fails, the swap fails, and the
// old constants and graphs stay in use. The captures run on the calling thread
// with no eager warm-up, so the libraries that the model calls must be set up
// on it, except cuBLAS, which the swap sets up.
AOTI_API AOTIRuntimeError AOTInductorModelContainerSwapConstantBuffer(
    AOTInductorModelContainerHandle container_handle);

// Retrieves the number of inputs for the model.
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetNumInputs(
    AOTInductorModelContainerHandle container_handle,
    size_t* ret_num_inputs);

// Retrieves the input name at the given index.
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetInputName(
    AOTInductorModelContainerHandle container_handle,
    size_t input_idx,
    const char** ret_input_names);

// Retrieves the number of outputs for the model.
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetNumOutputs(
    AOTInductorModelContainerHandle container_handle,
    size_t* ret_num_outputs);

// Retrieves the output name at the given index.
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetOutputName(
    AOTInductorModelContainerHandle container_handle,
    size_t output_idx,
    const char** ret_output_names);

// Creates an AOTInductorModel instance.  This is a thin and light wrapper
// around the compiled model; it doesn't handle concurrency, queueing, device
// management, etc.  Use this if bare-metal performance is needed and you are
// willing to handle other "management" aspects yourself.
//
// constant_map_handle is an opaque type to satisfy the C ABI.  It should be a
// std::unordered_map<std::string, at::Tensor*>*.
//
// DEPRECATED: V1 API; see AOTInductorModelCreateV2.
AOTI_API AOTIRuntimeError AOTInductorModelCreate(
    AOTInductorModelHandle* model_handle,
    AOTInductorConstantMapHandle constant_map_handle);

// C-ABI-safe variant of AOTInductorModelCreate.
// Pass `pairs == nullptr` (or `num_pairs == 0`) to load constants from the
// embedded blob instead of an externally provided map.
AOTI_API AOTIRuntimeError AOTInductorModelCreateV2(
    AOTInductorModelHandle* model_handle,
    const AOTInductorConstantMapEntry* pairs,
    size_t num_pairs);

// Run an AOTInductorModel (see AOTInductorModelCreate for when one should use
// this function versus AOTInductorModelContainerRun).
AOTI_API AOTIRuntimeError AOTInductorModelRun(
    AOTInductorModelHandle model_handle,
    AtenTensorHandle* input_handles,
    AtenTensorHandle* output_handles);

// Replace AOTInductorModel's constant map. Note it doesn't handle concurrency
// so be sure to handle ordering if AOTInductorModelRun is run concurrently.
AOTI_API AOTIRuntimeError AOTInductorModelUpdateConstantsMap(
    AOTInductorModelHandle model_handle,
    AOTInductorConstantMapHandle constant_map_handle);

// C-ABI-safe variant of AOTInductorModelUpdateConstantsMap.
// Uses an array of (name, handle) pairs instead of an opaque pointer to
// std::unordered_map, so the host and DSO can use different C++ standard
// libraries without ABI conflicts.
AOTI_API AOTIRuntimeError AOTInductorModelUpdateConstantsMapV2(
    AOTInductorModelHandle model_handle,
    const AOTInductorConstantMapEntry* pairs,
    int32_t num_pairs);

// Get the size of the constant blob
AOTI_API AOTIRuntimeError AOTInductorModelContainerGetConstantsBlobSize(
    AOTInductorModelContainerHandle container_handle,
    uint64_t* ret_size);

// Returns whether the container's model invoked load_constants().
AOTI_API AOTIRuntimeError AOTInductorModelContainerDidCallLoadConstants(
    AOTInductorModelContainerHandle container_handle,
    bool* did_call_load_constants);

// Load weights from a single blob in weight_blob_ptr
// Fails once CUDA graphs were captured.
AOTI_API AOTIRuntimeError AOTInductorModelUpdateConstantsFromBlob(
    AOTInductorModelContainerHandle container_handle,
    const uint8_t* weight_blob_ptr);

// Delete an AOTInductorModel created by AOTInductorModelCreate.
AOTI_API AOTIRuntimeError
AOTInductorModelDelete(AOTInductorModelHandle model_handle);

AOTI_API AOTIRuntimeError AOTInductorModelGetNumOutputs(
    AOTInductorModelHandle model_handle,
    size_t* ret_num_outputs);

AOTI_API AOTIRuntimeError AOTInductorModelContainerGetCallSpec(
    AOTInductorModelContainerHandle container_handle,
    const char** in_spec,
    const char** out_spec);

// Enables or disables pinned async H2D copies for constant loading and updates.
// Eligible initial loads are coalesced into staging windows even when the CPU
// copy thread count is one. Coalescing zero-fills the inter-constant alignment
// padding in the device blob, which the per-range path left uninitialized. Call
// before creating a model/container to affect embedded constant loading.
// Without this call, AOTI_COPY_USE_PINNED_ASYNC decides, and when it is unset
// the copies are on for ROCm and off for CUDA.
AOTI_API AOTIRuntimeError
AOTInductorSetUsePinnedAsyncConstantsCopy(bool enabled);

// Sets bytes per pinned async staging buffer. Pass 0 to use
// AOTI_COPY_STAGE_BUFFER_BYTES or the runtime default.
AOTI_API AOTIRuntimeError
AOTInductorSetPinnedAsyncConstantsCopyStageBufferBytes(size_t bytes);

// Sets the total number of CPU threads used to fill pinned staging buffers,
// including the caller. Pass 0 to use AOTI_COPY_STAGE_CPU_THREADS or the
// runtime default. Clamped to 16 and to the machine's core count. Setting this
// to 1 disables worker threads but eligible initial loads remain coalesced.
AOTI_API AOTIRuntimeError
AOTInductorSetPinnedAsyncConstantsCopyCpuThreads(size_t threads);

// Retrieves the error message from the last failed AOTI runtime call on the
// current thread. The returned pointer is valid until the next AOTI runtime
// call on the same thread. Returns an empty string if the last call succeeded.
AOTI_API AOTIRuntimeError AOTInductorGetLastError(const char** error_msg);

// ---------------------------------------------------------------------------
// C-ABI-safe variant of AOTInductorModelRunMinimalArrayrefInterface.
//
// Instead of passing std::tuple<ArrayRefTensor<T>...>& (which encodes C++
// standard library types into the ABI), this function accepts flat C arrays
// of AOTInductorArrayRefTensor descriptors.  The descriptors reference the
// same underlying data buffers -- no copies are made.
//
// The host process marshals its ArrayRefTensor<T> objects into
// AOTInductorArrayRefTensor descriptors, calls into the DSO through this
// pure-C interface, and then unmarshals the output descriptors back.
// Because only C types cross the DSO boundary, the host and DSO can be
// built with different C++ standard libraries (e.g. libc++ vs libstdc++).
// ---------------------------------------------------------------------------
AOTI_API AOTIRuntimeError AOTInductorModelRunMinimalArrayrefInterfaceV2(
    AOTInductorModelHandle model_handle,
    int32_t num_inputs,
    const AOTInductorArrayRefTensor* inputs,
    int32_t num_outputs,
    AOTInductorArrayRefTensor* outputs);

} // extern "C"
