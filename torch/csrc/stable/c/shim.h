#ifndef STABLE_TORCH_SHIM
#define STABLE_TORCH_SHIM

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/inductor/aoti_torch/c/shim_mps.h>

#include <torch/csrc/stable/version.h>

// This header defines stable C API extensions for backward/forward
// compatibility when calling ATen operations through the dispatcher.
//
// This is separate from the main AOTI shim to provide versioning capabilities
// for schema changes in native ATen functions.

#ifdef __cplusplus
extern "C" {
#endif

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0

// Legacy build-only variant of torch_call_dispatcher_v2, which is the
// recommended API to use if targeting 2.16+. Both APIs track extension version
// metadata in order for libtorch to select backward-compatible schema adapters.
// See the docs on v2 for the boxed-stack and ownership contract. The difference
// between this API and v2 is that v2 also tracks the extension's target
// version, while this API only tracks the extension build version. Be sure to
// pass in TORCH_ABI_VERSION for extension_build_version if you have to use this
// API. Please please please use v2 if you can. Ideally you shouldn't even be
// reading this + you should be using torch::stable::call_dispatcher on the C++
// level.
//
// This API subsumed the even older aoti_torch_call_dispatcher.
// SymInt schema values, including list/optional elements and returns, use
// full-range int64_t integers. Symbolic native values are concretized by
// guard_int (or error if unresolved). No SymInt references cross this API.
AOTI_TORCH_EXPORT AOTITorchError torch_call_dispatcher(
    const char* opName,
    const char* overloadName,
    StableIValue* stack,
    uint64_t extension_build_version);

// Legacy build-only variant of torch_library_impl_v2. Pass TORCH_ABI_VERSION
// for extension_build_version for backward compatibility; prefer v2 when
// available to also record the extension's target version.
AOTI_TORCH_EXPORT AOTITorchError torch_library_impl(
    TorchLibraryHandle self,
    const char* name,
    void (*fn)(StableIValue*, uint64_t, uint64_t),
    uint64_t extension_build_version);

struct StableListOpaque;
using StableListHandle = StableListOpaque*;

// returns an owning reference of a StableList. callee is responsible for
// freeing memory.
AOTI_TORCH_EXPORT AOTITorchError
torch_new_list_reserve_size(size_t size, StableListHandle* ret);

AOTI_TORCH_EXPORT AOTITorchError
torch_list_size(StableListHandle list_handle, size_t* size);

AOTI_TORCH_EXPORT AOTITorchError torch_list_get_item(
    StableListHandle list_handle,
    size_t index,
    StableIValue* element);

AOTI_TORCH_EXPORT AOTITorchError torch_list_set_item(
    StableListHandle list_handle,
    size_t index,
    StableIValue element);

AOTI_TORCH_EXPORT AOTITorchError
torch_list_push_back(StableListHandle list_handle, StableIValue element);

// deletes the underlying list referenced by list_handle
AOTI_TORCH_EXPORT AOTITorchError
torch_delete_list(StableListHandle list_handle);

// Helper function to parse device string using c10::Device
// Returns device type and index via output parameters
AOTI_TORCH_EXPORT AOTITorchError torch_parse_device_string(
    const char* device_string,
    uint32_t* out_device_type,
    int32_t* out_device_index);

// Parallel utility APIs for stable ABI
// Function pointer type for parallel_for callback
// The callback receives begin and end indices for a range to process
typedef void (*ParallelFunc)(int64_t begin, int64_t end, void* ctx);

AOTI_TORCH_EXPORT AOTITorchError torch_parallel_for(
    int64_t begin,
    int64_t end,
    int64_t grain_size,
    ParallelFunc func,
    void* ctx);

// Get the current thread index in a parallel region
// Returns 0 if not in a parallel region
AOTI_TORCH_EXPORT AOTITorchError torch_get_thread_idx(uint32_t* out_thread_idx);

// Get the number of threads for the parallel backend
AOTI_TORCH_EXPORT AOTITorchError
torch_get_num_threads(uint32_t* out_num_threads);

// Get a pointer to the underlying storage data
AOTI_TORCH_EXPORT AOTITorchError torch_get_mutable_data_ptr(
    AtenTensorHandle tensor,
    void** ret_data_ptr // returns borrowed reference
);

AOTI_TORCH_EXPORT AOTITorchError torch_get_const_data_ptr(
    AtenTensorHandle tensor,
    const void** ret_data_ptr // returns borrowed reference
);

struct StringOpaque;
using StringHandle = StringOpaque*;

AOTI_TORCH_EXPORT AOTITorchError
torch_new_string_handle(const char* data, size_t length, StringHandle* handle);

AOTI_TORCH_EXPORT AOTITorchError torch_delete_string(StringHandle handle);

AOTI_TORCH_EXPORT AOTITorchError
torch_string_length(StringHandle handle, size_t* length);

AOTI_TORCH_EXPORT AOTITorchError
torch_string_c_str(StringHandle handle, const char** data);

#ifdef USE_CUDA

// The returned handle uses cuBLAS's default workspace unless ATen workspace
// caching is explicitly enabled. Internal ATen operations restore the default
// workspace before releasing their eager workspace allocations.
// The handle is borrowed from PyTorch and must not be destroyed by the caller.
// Use torch_get_current_cuda_blas_handle_v2 to control setup explicitly.
AOTI_TORCH_EXPORT AOTITorchError
torch_get_current_cuda_blas_handle(void** ret_handle);

AOTI_TORCH_EXPORT AOTITorchError
torch_set_current_cuda_stream(void* stream, int32_t device_index);

AOTI_TORCH_EXPORT AOTITorchError torch_get_cuda_stream_from_pool(
    bool isHighPriority,
    int32_t device_index,
    void** ret_stream);

AOTI_TORCH_EXPORT AOTITorchError
torch_cuda_stream_synchronize(void* stream, int32_t device_index);

// Wrapper around c10_cuda_check_implementation that captures the error message
// without propagating the exception. The caller must free error_msg using
// torch_c10_cuda_free_error_msg if it is non-null.
AOTI_TORCH_EXPORT AOTITorchError torch_c10_cuda_check_msg(
    int32_t err,
    const char* filename,
    const char* function_name,
    uint32_t line_number,
    bool include_device_assertions,
    char** error_msg);

// Free error message allocated by torch_c10_cuda_check_msg
AOTI_TORCH_EXPORT void torch_c10_cuda_free_error_msg(char* error_msg);

#endif // USE_CUDA

// Set requires_grad on a tensor
AOTI_TORCH_EXPORT AOTITorchError
torch_set_requires_grad(AtenTensorHandle tensor, bool requires_grad);

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_10_0

/**
 * The beginning of all shims added in 2.11.0 onwards.
 */
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_11_0

// Shims for a few dtypes not already in
// torch/csrc/inductor/aoti_torch/c/shim.h
AOTI_TORCH_EXPORT int32_t torch_dtype_float8_e8m0fnu();
AOTI_TORCH_EXPORT int32_t torch_dtype_float4_e2m1fn_x2();

// Creates a tensor from an existing data blob with an optional deleter.
// The deleter receives both the data pointer and a caller-supplied context
// pointer, which allows passing capturing lambdas across the C ABI boundary
// by heap-allocating the callable and passing it as deleter_ctx.
AOTI_TORCH_EXPORT AOTITorchError torch_from_blob(
    void* data,
    int64_t ndim,
    const int64_t* sizes_ptr,
    const int64_t* strides_ptr,
    int64_t storage_offset,
    int32_t dtype,
    int32_t device_type,
    int32_t device_index,
    AtenTensorHandle* ret, // returns new reference
    int32_t layout,
    const uint8_t* opaque_metadata,
    int64_t opaque_metadata_size,
    void (*deleter)(void* data, void* ctx),
    void* deleter_ctx);

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_11_0

/**
 * The beginning of all shims added in 2.12.0 onwards.
 */
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_12_0

// Tag getter functions for ABI-stable tag passing.  By hiding these behind
// functions, the precise enum ordinal is NOT part of the ABI contract.
AOTI_TORCH_EXPORT int32_t torch_tag_core();
AOTI_TORCH_EXPORT int32_t torch_tag_cudagraph_unsafe();
AOTI_TORCH_EXPORT int32_t torch_tag_data_dependent_output();
AOTI_TORCH_EXPORT int32_t torch_tag_dynamic_output_shape();
AOTI_TORCH_EXPORT int32_t torch_tag_flexible_layout();
AOTI_TORCH_EXPORT int32_t torch_tag_generated();
AOTI_TORCH_EXPORT int32_t torch_tag_inplace_view();
AOTI_TORCH_EXPORT int32_t torch_tag_maybe_aliasing_or_mutating();
AOTI_TORCH_EXPORT int32_t torch_tag_needs_contiguous_strides();
AOTI_TORCH_EXPORT int32_t torch_tag_needs_exact_strides();
AOTI_TORCH_EXPORT int32_t torch_tag_needs_fixed_stride_order();
AOTI_TORCH_EXPORT int32_t torch_tag_nondeterministic_bitwise();
AOTI_TORCH_EXPORT int32_t torch_tag_nondeterministic_seeded();
AOTI_TORCH_EXPORT int32_t torch_tag_out_variant();
AOTI_TORCH_EXPORT int32_t torch_tag_pointwise();
AOTI_TORCH_EXPORT int32_t torch_tag_pt2_compliant_tag();
AOTI_TORCH_EXPORT int32_t torch_tag_reduction();
AOTI_TORCH_EXPORT int32_t torch_tag_view_copy();

// Stable corollary to torch::Library method m.def() with tags.
// Tags are passed as int32_t values obtained from torch_tag_*() getters,
// not raw enum ordinals, so the ABI is stable across versions.
AOTI_TORCH_EXPORT AOTITorchError torch_library_def_with_tags(
    TorchLibraryHandle self,
    const char* schema,
    const int32_t* tags,
    int32_t num_tags);
#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_12_0

/**
 * The beginning of all shims added in 2.13.0 onwards.
 */
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0

// Stable corollary to torch::Library method m.set_python_module(...).
AOTI_TORCH_EXPORT AOTITorchError torch_library_set_python_module(
    TorchLibraryHandle self,
    const char* pymodule,
    const char* context);

/// Retrieve a pointer to the string that holds the most recent exception's
/// message and backtrace that occurred in the calling thread. This pointer is a
/// borrowed pointer and is invalidated when the next exception occurs or the
/// calling thread is shutdown. This may be the same as the less detailed
/// torch_exception_get_what_without_backtrace() in case more information is not
/// available.
AOTI_TORCH_EXPORT const char* torch_exception_get_what();

/// Retrieve a pointer to the string that holds the most recent exception's
/// message that occurred in the calling thread. This pointer is a borrowed
/// pointer and is invalidated when the next exception occurs or the calling
/// thread is shutdown.
AOTI_TORCH_EXPORT const char* torch_exception_get_what_without_backtrace();

// Allocates a StableIValue on the heap, returns an owning pointer.
// This allocation must be deleted with torch_delete_stable_ivalue or
// by passing it to a dispatch call which frees it internally.
AOTI_TORCH_EXPORT AOTITorchError
torch_new_stable_ivalue(StableIValue** ret_value);

// Frees a StableIValue that was created by torch_new_stable_ivalue.
// Deleting a nullptr is invalid and returns failure, allocations must
// only be deleted once.
AOTI_TORCH_EXPORT AOTITorchError
torch_delete_stable_ivalue(StableIValue* value);

/// Retrieves the underlying Stream's backend-specific non-owning stream handle
/// (e.g. `cudaStream_t` for CUDA). Returns a void* that can be `static_cast`ed
/// accordingly.
AOTI_TORCH_EXPORT AOTITorchError
torch_stream_native_handle(StreamHandle stream, void** ret_native_handle);

// Returns a new owning AtenGeneratorHandle that shares the underlying RNG state
// with `self` (the copy bumps the GeneratorImpl refcount). The callee owns the
// result and must free it with torch_delete_generator.
AOTI_TORCH_EXPORT AOTITorchError torch_new_generator_handle(
    AtenGeneratorHandle self,
    AtenGeneratorHandle* ret_new_generator);

// Frees an owning AtenGeneratorHandle previously returned by
// torch_new_generator_handle (or otherwise handed off with ownership).
AOTI_TORCH_EXPORT AOTITorchError
torch_delete_generator(AtenGeneratorHandle generator);

// Returns the generator's device as (device_type, device_index). device_type
// uses the same encoding as the aoti_torch_device_type_*() getters.
AOTI_TORCH_EXPORT AOTITorchError torch_generator_get_device(
    AtenGeneratorHandle generator,
    int32_t* ret_device_type,
    int32_t* ret_device_index);

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_13_0

/**
 * The beginning of all shims added in 2.14.0 onwards.
 */
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_14_0

// Returns whether the tensor has an associated storage. Returns false for
// undefined tensors and for tensors without storage (e.g. sparse tensors).
AOTI_TORCH_EXPORT AOTITorchError
torch_has_storage(AtenTensorHandle tensor, bool* ret_has_storage);

#ifdef USE_MPS

// Binds size bytes at ptr so float, bool and small array args can be used
// (for tensor and int64_t types see aoti_torch/c/shim_mps.h).
// setBytes supports transient data up to 4 KB. Pass larger data as a tensor:
// https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443159-setbytes
AOTI_TORCH_EXPORT AOTITorchError torch_mps_set_arg_bytes(
    AOTIMetalKernelFunctionHandle func,
    unsigned idx,
    const void* ptr,
    uint64_t size);

#endif // USE_MPS

// --- Python interop shims -------------------------------------------------
// Unlike the rest of the stable ABI, these convert between Python objects
// (PyObject*, passed as an opaque void* so this header stays free of Python.h)
// and their libtorch equivalents. The conversion is implemented in
// libtorch_python via a vtable it registers with libtorch, so an extension
// still links only libtorch; if libtorch_python is not loaded at runtime the
// call errors. The GIL must be held.

// Wrap a Python torch.Tensor as a new AtenTensorHandle that shares the
// underlying TensorImpl with the input.
AOTI_TORCH_EXPORT AOTITorchError torch_tensor_from_pyobject(
    void* py_obj,
    AtenTensorHandle* ret); // returns new reference

// Wrap an AtenTensorHandle as a Python torch.Tensor. If py_type is non-null, it
// is used as the result's exact PyTypeObject* (e.g. torch.nn.Parameter); null
// means the default torch.Tensor type.
AOTI_TORCH_EXPORT AOTITorchError torch_tensor_to_pyobject(
    AtenTensorHandle ath,
    void* py_type,
    void** ret); // returns new reference

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_14_0

/**
 * The beginning of all shims added in 2.15.0 onwards.
 */
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_15_0

// More Python interop shims; see the Python interop section above for the
// libtorch_python / GIL contract.

// Whether py_obj is a Python torch.Tensor (or a subclass). A probe for callers
// that want to type-check before torch_tensor_from_pyobject (which errors on
// non-tensors).
AOTI_TORCH_EXPORT AOTITorchError
torch_is_tensor_pyobject(void* py_obj, bool* ret);

// Read the dtype out of a Python torch.dtype object. The returned code uses
// the same encoding as aoti_torch_dtype_*().
AOTI_TORCH_EXPORT AOTITorchError
torch_dtype_from_pyobject(void* py_obj, int32_t* ret_dtype);

// Wrap a dtype code (aoti_torch_dtype_*() encoding) as a Python torch.dtype.
AOTI_TORCH_EXPORT AOTITorchError torch_dtype_to_pyobject(
    int32_t dtype,
    void** ret); // returns new reference

// Read the device type and index out of a Python torch.device object.
// device_type uses the same encoding as aoti_torch_device_type_*(); the index
// is -1 when the device has none.
AOTI_TORCH_EXPORT AOTITorchError torch_device_from_pyobject(
    void* py_obj,
    int32_t* ret_device_type,
    int32_t* ret_device_index);

// Wrap a device type (aoti_torch_device_type_*() encoding) and index as a
// Python torch.device. Pass -1 as device_index for a device without an index.
AOTI_TORCH_EXPORT AOTITorchError torch_device_to_pyobject(
    int32_t device_type,
    int32_t device_index,
    void** ret); // returns new reference

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_15_0

/**
 * The beginning of all shims added in 2.16.0 onwards.
 */
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

// Python interop below follows the libtorch_python / GIL contract above.

// Read the layout out of a Python torch.layout object. The returned code uses
// the same encoding as aoti_torch_layout_*().
AOTI_TORCH_EXPORT AOTITorchError
torch_layout_from_pyobject(void* py_obj, int32_t* ret_layout);

// Wrap a layout code (aoti_torch_layout_*() encoding) as a Python torch.layout.
AOTI_TORCH_EXPORT AOTITorchError torch_layout_to_pyobject(
    int32_t layout,
    void** ret); // returns new reference

// Read the memory format out of a Python torch.memory_format object. The
// returned code uses the same encoding as aoti_torch_memory_format_*().
AOTI_TORCH_EXPORT AOTITorchError
torch_memory_format_from_pyobject(void* py_obj, int32_t* ret_memory_format);

// Wrap a memory format code (aoti_torch_memory_format_*() encoding) as a Python
// torch.memory_format.
AOTI_TORCH_EXPORT AOTITorchError torch_memory_format_to_pyobject(
    int32_t memory_format,
    void** ret); // returns new reference

// Read a Python bool. Only True and False are accepted.
AOTI_TORCH_EXPORT AOTITorchError
torch_bool_from_pyobject(void* py_obj, bool* ret);

// Wrap a bool as a Python bool.
AOTI_TORCH_EXPORT AOTITorchError torch_bool_to_pyobject(
    bool value,
    void** ret); // returns new reference

// Read a Python int (not bool) as an int64_t; errors if it is out of range.
AOTI_TORCH_EXPORT AOTITorchError
torch_int64_from_pyobject(void* py_obj, int64_t* ret);

// Wrap an int64_t as a Python int.
AOTI_TORCH_EXPORT AOTITorchError torch_int64_to_pyobject(
    int64_t value,
    void** ret); // returns new reference

// Read a Python float or int as a double.
AOTI_TORCH_EXPORT AOTITorchError
torch_double_from_pyobject(void* py_obj, double* ret);

// Wrap a double as a Python float.
AOTI_TORCH_EXPORT AOTITorchError torch_double_to_pyobject(
    double value,
    void** ret); // returns new reference

// Copy a Python str (encoded as UTF-8) or bytes (as is) into a new
// StringHandle, which the caller frees with torch_delete_string. Embedded NUL
// bytes are preserved.
AOTI_TORCH_EXPORT AOTITorchError torch_string_from_pyobject(
    void* py_obj,
    StringHandle* ret); // returns new reference

// Decode data[0, length) as strict UTF-8 into an owned Python str, preserving
// embedded NUL bytes. data is borrowed only for the call; it may be nullptr
// when length is 0, but must be non-null otherwise. The output is a new Python
// reference which the caller releases or transfers; invalid UTF-8 errors.
AOTI_TORCH_EXPORT AOTITorchError torch_string_to_pyobject(
    const char* data,
    size_t length,
    void** ret); // returns new reference

// Whether borrowed py_obj is Python None. The caller keeps it alive for the
// call. A null py_obj is an error, not None.
AOTI_TORCH_EXPORT AOTITorchError
torch_is_none_pyobject(void* py_obj, bool* ret);

// Return a new owning reference to Python None. The caller releases or
// transfers the reference.
AOTI_TORCH_EXPORT AOTITorchError
torch_new_none_pyobject(void** ret); // returns new reference

// Release one reference to non-null py_obj, such as a new reference returned
// by another *_pyobject shim.
AOTI_TORCH_EXPORT AOTITorchError torch_decref_pyobject(void* py_obj);

// Read the length of a borrowed Python list or tuple (py_obj; subclasses
// included). Other objects error.
AOTI_TORCH_EXPORT AOTITorchError
torch_sequence_size_pyobject(void* py_obj, size_t* ret_size);

// Return the item at index of a borrowed Python list or tuple (py_obj). Errors
// if index is out of range, which can happen if a list shrank after its length
// was read.
AOTI_TORCH_EXPORT AOTITorchError torch_sequence_get_item_pyobject(
    void* py_obj,
    size_t index,
    void** ret); // returns new reference

// Build a Python list of items[0, length). The items are borrowed: the list
// takes its own references, so the caller still owns and releases them.
// items may be null only when length is 0; every element must be non-null.
AOTI_TORCH_EXPORT AOTITorchError torch_new_list_pyobject(
    void* const* items,
    size_t length,
    void** ret); // returns new reference

// Wrap a Python torch.Generator (or a subclass) as a new AtenGeneratorHandle
// that shares its RNG state, which the caller frees with
// torch_delete_generator.
AOTI_TORCH_EXPORT AOTITorchError torch_generator_from_pyobject(
    void* py_obj,
    AtenGeneratorHandle* ret); // returns new reference

// Wrap an AtenGeneratorHandle as a Python torch.Generator that shares its RNG
// state. If the generator already has an associated Python object, that object
// is returned. generator is borrowed and must be a non-null handle to a defined
// generator.
AOTI_TORCH_EXPORT AOTITorchError torch_generator_to_pyobject(
    AtenGeneratorHandle generator,
    void** ret); // returns new reference

// Reads an integer from at::cpu::get_cpu_capabilities().
// Key is borrowed and NUL-terminated. Outputs are caller-owned.
// A miss sets *ret_key_exists to false and leaves *ret_value unchanged.
AOTI_TORCH_EXPORT AOTITorchError torch_get_cpu_capability_int(
    const char* key,
    int64_t* ret_value,
    bool* ret_key_exists);

// Reads a string from at::cpu::get_cpu_capabilities().
// Borrowed NUL-terminated key and caller-owned outputs.
// A miss sets *ret_key_exists to false and leaves *ret_value unchanged.
// libtorch owns the returned string. Do not free it or use it after unload.
AOTI_TORCH_EXPORT AOTITorchError torch_get_cpu_capability_string(
    const char* key,
    const char** ret_value,
    bool* ret_key_exists);

// Reads a boolean from at::cpu::get_cpu_capabilities().
// Key is borrowed and NUL-terminated. Outputs are caller-owned.
// A miss sets *ret_key_exists to false and leaves *ret_value unchanged.
AOTI_TORCH_EXPORT AOTITorchError torch_get_cpu_capability_bool(
    const char* key,
    bool* ret_value,
    bool* ret_key_exists);

#ifdef USE_CUDA
// Returns a borrowed, PyTorch-owned BLAS handle in caller-owned output storage.
// The caller must not destroy the handle. setup=true is equivalent to
// torch_get_current_cuda_blas_handle.
// setup is forwarded to at::cuda::getCurrentCUDABlasHandle. See its
// implementation in ATen/cuda/CublasHandlePool.cpp for setup behavior.
AOTI_TORCH_EXPORT AOTITorchError
torch_get_current_cuda_blas_handle_v2(bool setup, void** ret_handle);
#endif // USE_CUDA

// Returns whether torch.set_warn_always(True) is in effect.
AOTI_TORCH_EXPORT bool torch_is_warn_always_enabled();

// Returns whether the tensor's conjugate bit is set.
AOTI_TORCH_EXPORT AOTITorchError
torch_is_conj(AtenTensorHandle tensor, bool* ret_is_conj);

// Returns whether the tensor's negative bit is set.
AOTI_TORCH_EXPORT AOTITorchError
torch_is_neg(AtenTensorHandle tensor, bool* ret_is_neg);

// Returns whether the tensor is an inference tensor.
AOTI_TORCH_EXPORT AOTITorchError
torch_is_inference(AtenTensorHandle tensor, bool* ret_is_inference);

// Return the runtime's at::native::TransposeType encodings.
AOTI_TORCH_EXPORT int32_t torch_transpose_type_no_transpose();
AOTI_TORCH_EXPORT int32_t torch_transpose_type_transpose();
AOTI_TORCH_EXPORT int32_t torch_transpose_type_conj_transpose();

// Calls the matching at::native::cpublas::brgemm overload. dtype_a, dtype_b,
// and dtype_c use the runtime's c10::ScalarType values.
AOTI_TORCH_EXPORT AOTITorchError torch_cpublas_brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    int32_t dtype_a,
    int32_t dtype_b,
    int32_t dtype_c,
    bool add_C,
    const void* A,
    const void* B,
    void* C,
    bool is_vnni);

// Calls at::native::cpublas::brgemm_release, which releases the BRGEMM hardware
// context when is_vnni is true.
AOTI_TORCH_EXPORT AOTITorchError torch_cpublas_brgemm_release(bool is_vnni);

// Calls at::native::cpublas::gemm_no_downcast_stub. device_type, dtype, and
// transa/transb use the runtime's DeviceType, ScalarType, and TransposeType
// encodings. Only CPU has a registered kernel.
// alpha and beta are doubles; for Half/BFloat16/Float8 inputs, c points to a
// float output buffer.
AOTI_TORCH_EXPORT AOTITorchError torch_cpublas_gemm_no_downcast_float64(
    int32_t device_type,
    int32_t dtype,
    int32_t transa,
    int32_t transb,
    int64_t m,
    int64_t n,
    int64_t k,
    double alpha,
    const void* a,
    int64_t lda,
    const void* b,
    int64_t ldb,
    double beta,
    void* c,
    int64_t ldc);

// Calls at::native::cpublas::could_pack to report whether packing the given
// ScalarType is supported and enabled on this CPU; writes the result to ret.
AOTI_TORCH_EXPORT AOTITorchError
torch_cpublas_could_pack(int32_t dtype, bool* ret);

struct InferenceModeGuardOpaque;
using InferenceModeGuardHandle = InferenceModeGuardOpaque*;

// Constructs a c10::InferenceMode guard to set inference mode on the current
// thread. On success, *ret_guard is an owning handle. Release it exactly once
// with torch_delete_inference_mode_guard on the creating thread, in reverse
// creation order.
AOTI_TORCH_EXPORT AOTITorchError torch_create_inference_mode_guard(
    bool enabled,
    InferenceModeGuardHandle* ret_guard);

// Deletes the owned guard, invoking c10::InferenceMode::~InferenceMode() to
// restore the previous thread-local state. Passing nullptr succeeds without
// changing the thread-local state.
AOTI_TORCH_EXPORT AOTITorchError
torch_delete_inference_mode_guard(InferenceModeGuardHandle guard);

// Calls c10::InferenceMode::is_enabled() to query the current thread's state.
AOTI_TORCH_EXPORT bool torch_is_inference_mode_enabled();

// This shim should be a mere implementation detail and you should only be
// reading this if you're developing on PyTorch's stable ABI or if you are
// simply curious. You have little reason to not use the simpler, recommended
// torch::stable::call_dispatcher in C++, which wraps this shim and handles
// other details so you don't have to worry about it!
//
// torch_call_dispatcher_v2 calls the operator overload identified by opName
// and overloadName using boxed StableIValue arguments in schema order.
//
// This API expects the caller to provide a StableIValue stack with enough
// capacity for max(number of arguments, number of returns). When called, this
// API consumes ownership of owning argument values in stack and replaces them
// with owning return values: ret0 at index 0, ret1 at index 1, and so on.
// The stack allocation remains the caller's.
// Do not unbox, reuse, or free input values. On failure, partially consumed
// inputs may leak.
//
// Pass TORCH_ABI_VERSION for extension_build_version, and TORCH_TARGET_VERSION
// for extension_target_version when defined (otherwise default to
// TORCH_ABI_VERSION). The target version must be nonzero and <= build version.
// Both version metadata help libtorch select necessary adapting
// implementations at runtime.
// For SymInt schema values (including list/optional elements and returns),
// targets < 2.16 use full-range int64_t integers; targets >= 2.16 use owning
// words boxed with from(stable::SymInt). Other schema encodings are unchanged.
//
// Returns AOTITorchError
AOTI_TORCH_EXPORT AOTITorchError torch_call_dispatcher_v2(
    const char* opName,
    const char* overloadName,
    StableIValue* stack,
    uint64_t extension_build_version,
    uint64_t extension_target_version);

// Registers fn for name, recording build and target for StableIValue
// conversions. Target must be nonzero and <= build. The self handle is
// borrowed; the callback function must remain callable for the registration
// lifetime. The callback receives stack, input count, and output count (not
// versions). It consumes owning input values and writes owning returns in the
// same stack buffer; that buffer belongs to libtorch, not the callback.
// SymInt schemas require stable::SymInt argument/return boxing for targets
// >= 2.16, including list/optional elements. Lower targets use int64_t values;
// raw torch_library_impl and aoti_torch_library_impl retain the integer
// protocol.
AOTI_TORCH_EXPORT AOTITorchError torch_library_impl_v2(
    TorchLibraryHandle self,
    const char* name,
    void (*fn)(StableIValue*, uint64_t, uint64_t),
    uint64_t extension_build_version,
    uint64_t extension_target_version);

// A SymInt word is the integer itself in [-2^62, 2^63-1]. Other words are
// opaque references; only libtorch may interpret them.
// Constructs an owning word, including for integers outside the inline range.
AOTI_TORCH_EXPORT AOTITorchError
torch_symint_from_int(int64_t value, int64_t* ret_word);

// Borrows a valid SymInt word from this runtime; the owner must keep it alive
// for the call. Does not consume it, even on error. Writes the concrete value
// to ret_value on success, guarding a symbolic value or failing if it cannot
// be resolved. file and line identify the call site for guard diagnostics.
AOTI_TORCH_EXPORT AOTITorchError torch_symint_guard_int(
    int64_t word,
    const char* file,
    int64_t line,
    int64_t* ret_value);

// Borrows a valid SymInt word without consuming it, even on error. On success,
// sets ret_has_value and writes ret_value only if the integer is known without
// adding a guard. The owner must keep word alive for the call.
AOTI_TORCH_EXPORT AOTITorchError torch_symint_maybe_as_int(
    int64_t word,
    int64_t* ret_value,
    bool* ret_has_value);

// Acquires one reference for an opaque word; no-op for inline integers.
AOTI_TORCH_EXPORT AOTITorchError torch_incref_symint(int64_t word);

// Releases one owned reference; no-op for inline integers.
AOTI_TORCH_EXPORT AOTITorchError torch_decref_symint(int64_t word);

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

struct TorchProcessGroupOpaque;
using TorchProcessGroupHandle = TorchProcessGroupOpaque*;
struct TorchWorkOpaque;
using TorchWorkHandle = TorchWorkOpaque*;

// Stable reduction codes, independent of c10d's internal enum.
// 0=SUM, 1=AVG, 2=PRODUCT, 3=MIN, 4=MAX, 5=BAND, 6=BOR, 7=BXOR.
// Backend-specific unsupported reductions report an error.

// Requires the GIL. Returns an owning reference to an existing Python group.
AOTI_TORCH_EXPORT AOTITorchError
torch_process_group_from_pyobject(void* obj, TorchProcessGroupHandle* ret);
AOTI_TORCH_EXPORT AOTITorchError
torch_delete_process_group(TorchProcessGroupHandle group);
AOTI_TORCH_EXPORT AOTITorchError
torch_process_group_rank(TorchProcessGroupHandle group, int64_t* ret);
AOTI_TORCH_EXPORT AOTITorchError
torch_process_group_size(TorchProcessGroupHandle group, int64_t* ret);
// Returns an owning StringHandle.
AOTI_TORCH_EXPORT AOTITorchError
torch_process_group_backend(TorchProcessGroupHandle group, StringHandle* ret);

// Tensor handles are borrowed; the returned Work owns the group and tensors.
// Keep Work until completion and call wait to order consumers on the calling
// stream. All ranks must call collectives in the same order.
AOTI_TORCH_EXPORT AOTITorchError torch_process_group_allreduce(
    TorchProcessGroupHandle group,
    const AtenTensorHandle* tensors,
    size_t count,
    int32_t reduce_op,
    TorchWorkHandle* ret);
AOTI_TORCH_EXPORT AOTITorchError torch_process_group_allreduce_coalesced(
    TorchProcessGroupHandle group,
    const AtenTensorHandle* tensors,
    size_t count,
    int32_t reduce_op,
    TorchWorkHandle* ret);
AOTI_TORCH_EXPORT AOTITorchError torch_process_group_broadcast(
    TorchProcessGroupHandle group,
    const AtenTensorHandle* tensors,
    size_t count,
    int64_t root_rank,
    int64_t root_tensor,
    TorchWorkHandle* ret);
// One input tensor and one output tensor per rank.
AOTI_TORCH_EXPORT AOTITorchError torch_process_group_allgather(
    TorchProcessGroupHandle group,
    AtenTensorHandle input,
    const AtenTensorHandle* outputs,
    size_t count,
    TorchWorkHandle* ret);
AOTI_TORCH_EXPORT AOTITorchError torch_process_group_barrier(
    TorchProcessGroupHandle group,
    const int64_t* device_ids,
    size_t count,
    TorchWorkHandle* ret);

// timeout_ms=0 uses the backend default. A successful CUDA wait orders the
// calling stream; it need not block the CPU until GPU completion.
AOTI_TORCH_EXPORT AOTITorchError
torch_work_wait(TorchWorkHandle work, int64_t timeout_ms, bool* ret);
// Completion polling does not order another CUDA stream; call wait as well.
AOTI_TORCH_EXPORT AOTITorchError
torch_work_is_completed(TorchWorkHandle work, bool* ret);
// Releases ownership; does not implicitly wait or cancel the operation.
AOTI_TORCH_EXPORT AOTITorchError torch_delete_work(TorchWorkHandle work);

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_17_0

#ifdef __cplusplus
} // extern "C"
#endif

#endif // STABLE_TORCH_SHIM
