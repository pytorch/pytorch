#include <torch/_rust/csrc/tensor_ffi.h>

#include <ATen/Context.h>
#include <ATen/DTensorState.h>
#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/NodeCreationHooks.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/SavedTensorHooks.h>
#include <ATen/ThreadLocalState.h>
#include <ATen/autocast_mode.h>
#include <ATen/record_function.h>
#include <ATen/core/grad_mode.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/core/AutogradState.h>
#include <c10/core/DefaultDtype.h>
#include <c10/core/GraphExecGroupState.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/impl/COW.h>
#include <c10/core/impl/FakeTensorModeTLS.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/core/impl/PythonDispatcherTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <c10/util/ThreadLocalDebugInfo.h>
#include <torch/_rust/csrc/op_hook.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/autograd/anomaly_mode.h>
#include <torch/csrc/autograd/forward_grad.h>
#include <torch/csrc/autograd/python_variable.h>
#include "torch_rust/src/bindings/ffi.rs.h"

#include <cstring>

// Force the linker to keep `PyInit__rust` reachable when this shim is
// statically linked alongside the Rust crate into a larger Python extension
// (`_C.so`). `-u PyInit__rust` is fragile across linker configurations
// (lld vs ld.bfd, archive scan order under ovrsource); a strong reference
// from a translation unit that's already being included is more robust.
// extern "C" external linkage forces the compiler to emit the initializer,
// which creates a relocation for `PyInit__rust` — portable across clang,
// gcc, and MSVC (no compiler-specific attributes required).
extern "C" PyObject* PyInit__rust();
extern "C" PyObject* (*torch_rust_force_pyinit_rust)() = &PyInit__rust;

namespace torch::rust {

namespace {

// The edge of the bridge (see src/bindings/ffi.rs): whatever `f` throws ends
// here, and the caller gets `refusal`, the answer it takes for a miss. For a
// body that runs no Python code and calls nothing of CPython that raises:
// the thread's Python error, if one is pending, is not touched. (Should
// such a body throw a python_error all the same, the error it is made of
// is dropped rather than left set behind an answer.)
template <typename T, typename F>
T edge(T refusal, F&& f) noexcept {
  try {
    return f();
  } catch (python_error&) {
    PyErr_Clear();
    return refusal;
  } catch (...) {
    return refusal;
  }
}

// As edge, for a body that may run Python code or raise a Python error (a
// tensor that answers in Python, isinstance, a read of an attribute): an
// error that was pending before the call is set aside first and put back
// after, so that what is dropped is the body's own error and nothing else.
template <typename T, typename F>
T edge_py(T refusal, F&& f) noexcept {
  struct Pending {
    PyObject* error = PyErr_GetRaisedException();
    ~Pending() {
      PyErr_Clear();
      if (error) {
        PyErr_SetRaisedException(error);
      }
    }
  } pending;
  return edge(refusal, std::forward<F>(f));
}

} // namespace

const Tensor* TORCH_RUST_NULLABLE tensor_from_pyobject(
    std::uintptr_t py_obj) noexcept {
  // cxx cannot name PyObject directly in this bridge, so Rust passes the
  // borrowed Python object pointer through uintptr_t.
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  PyObject* obj = reinterpret_cast<PyObject*>(py_obj);
  if (!obj) {
    return nullptr;
  }
  // isinstance can run Python code, and raise.
  return edge_py(static_cast<const Tensor*>(nullptr), [&]() -> const Tensor* {
    return THPVariable_Check(obj) ? &THPVariable_Unpack(obj) : nullptr;
  });
}

const Tensor* TORCH_RUST_NULLABLE tensor_by_type(std::uintptr_t py_obj) noexcept {
  return edge(static_cast<const Tensor*>(nullptr), [&]() -> const Tensor* {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    PyObject* obj = reinterpret_cast<PyObject*>(py_obj);
    if (!obj || !THPVariableClass ||
        !PyType_IsSubtype(Py_TYPE(obj), (PyTypeObject*)THPVariableClass)) {
      return nullptr;
    }
    return &THPVariable_Unpack(obj);
  });
}

// No slice says "it has none": these two are fallible (Result in the
// bridge), and the caller's failure branch refuses.
::rust::Slice<const int64_t> tensor_sizes(const Tensor& t) {
  auto s = t.sizes();
  return ::rust::Slice<const int64_t>(s.data(), s.size());
}

::rust::Slice<const int64_t> tensor_strides(const Tensor& t) {
  auto s = t.strides();
  return ::rust::Slice<const int64_t>(s.data(), s.size());
}

// What a tensor answers by a policy of its own (a Python-dispatch tensor: in
// Python; a tensor without a device: by raising) ends at the edge: false.
bool tensor_is_contiguous(const Tensor& t) noexcept {
  return edge_py(false, [&] { return t.is_contiguous(); });
}

bool tensor_is_cpu(const Tensor& t) noexcept {
  return edge_py(false, [&] { return t.is_cpu(); });
}

bool tensor_requires_grad(const Tensor& t) noexcept {
  return t.requires_grad();
}

// An undefined tensor raises: taken for a leaf, which is what its caller
// refuses on.
bool tensor_is_leaf(const Tensor& t) noexcept {
  return edge(true, [&] { return t.is_leaf(); });
}

void tensor_meta(const Tensor& t, TensorMeta& out) noexcept {
  out.defined = false;
  out.has_device = false;
  out.has_shape = false;
  out.sizes.clear();
  // Undefined is what a caller reads as "nothing known of it".
  out.defined = edge(false, [&] {
    if (!t.defined()) {
      return false;
    }
    out.dtype = static_cast<int8_t>(t.scalar_type());
    out.requires_grad = t.requires_grad();
    return true;
  });
  if (!out.defined) {
    return;
  }
  const c10::TensorImpl* impl = t.unsafeGetTensorImpl();
  if (impl->is_python_dispatch()) {
    return;
  }
  // E.g. nested tensors, whose sizes() throws: no shape.
  out.has_shape = edge(false, [&] {
    c10::Device d = t.device();
    out.device_type = static_cast<int8_t>(d.type());
    out.device_index = d.index();
    out.has_device = true;
    if (impl->has_symbolic_sizes_strides()) {
      return false;
    }
    for (int64_t s : t.sizes()) {
      out.sizes.push_back(s);
    }
    return true;
  });
  if (!out.has_shape) {
    out.sizes.clear();
  }
}

const char* dtype_short_name(at::ScalarType t) {
  switch (t) {
    case at::kFloat:
      return "f32";
    case at::kDouble:
      return "f64";
    case at::kHalf:
      return "f16";
    case at::kBFloat16:
      return "bf16";
    case at::kLong:
      return "i64";
    case at::kInt:
      return "i32";
    case at::kShort:
      return "i16";
    case at::kChar:
      return "i8";
    case at::kByte:
      return "u8";
    case at::kBool:
      return "b8";
    default:
      return c10::toString(t);
  }
}

bool torch_function_mode_active() noexcept {
  return edge(true, [] {
    return at::impl::PythonTorchFunctionTLS::stack_len() > 0;
  });
}

bool grad_mode_enabled() noexcept {
  return at::GradMode::is_enabled();
}

// csrc/exec_ops.c: whether the engine looks a name up in dict d (every key
// of d is a str itself); counts a refusal where it does not.
extern "C" int tr_names_asks(PyObject* d);

namespace {

// The global `name` of the Python module `module`, borrowed, or nullptr:
// a module that was never imported has none. `asked` goes false where a
// dict on the way (the table of loaded modules, the module's namespace)
// holds a key that is no str itself: the engine does not look a name up
// there (exec_ops.c tr_names_asks). No Python code runs.
PyObject* module_global(const char* module, const char* name, bool& asked) {
  PyObject* modules = PyImport_GetModuleDict();
  if (!modules || !tr_names_asks(modules)) {
    asked = false;
    return nullptr;
  }
  PyObject* m = PyDict_GetItemString(modules, module);
  PyObject* dict = m && PyModule_Check(m) ? PyModule_GetDict(m) : nullptr;
  if (dict && !tr_names_asks(dict)) {
    asked = false;
    return nullptr;
  }
  return dict ? PyDict_GetItemString(dict, name) : nullptr;
}

// Packs pieces of state into a word. `fits` goes false where a piece has a
// value its bits have no room for (an enumerator added behind those the
// word was sized for): there is no word then.
struct Packer {
  std::uint64_t word = 0;
  bool fits = true;
  void put(std::uint64_t value, unsigned bits) {
    fits = fits && (value >> bits) == 0;
    word = (word << bits) | value;
  }
};

// The CUDA device new tensors of `device="cuda"` go to. A thread starts on
// device 0, and asking the runtime before torch.cuda is initialized would
// initialize it. Where torch.cuda cannot be asked (module_global): a value
// the word has no room for, so there is no word.
static_assert(sizeof(c10::DeviceIndex) == 1, "the word has 8 bits for it");
std::uint64_t current_cuda_device() {
  bool asked = true;
  PyObject* initialized = module_global("torch.cuda", "_initialized", asked);
  if (!asked) {
    return 1 << 8;
  }
  if (initialized != Py_True) {
    return 0;
  }
  return static_cast<std::uint8_t>(at::detail::getCUDAHooks().current_device());
}

// Whether torch.fx is tracing on this thread (a thread-local of its module,
// read as fx reads it: no `flag` yet is False): kFxOff, kFxOn, or kFxUnknown
// where that cannot be said without running code of somebody's (the module
// is loaded and the thread-local is not there or not a plain
// threading.local, the read fails otherwise, the flag is no bool).
constexpr std::uint8_t kFxOff = 0, kFxOn = 1, kFxUnknown = 2;
std::uint8_t fx_tracing() {
  PyObject* modules = PyImport_GetModuleDict();
  if (modules && !tr_names_asks(modules)) {
    return kFxUnknown;
  }
  if (modules && !PyDict_GetItemString(modules, "torch.fx._symbolic_trace")) {
    // Never imported: nothing of fx can be tracing.
    return kFxOff;
  }
  bool asked = true;
  PyObject* tls = module_global("torch.fx._symbolic_trace", "_is_fx_tracing_tls", asked);
  PyObject* local = module_global("_thread", "_local", asked);
  if (!tls || !local || reinterpret_cast<PyObject*>(Py_TYPE(tls)) != local) {
    return kFxUnknown;
  }
  PyObject* flag = PyObject_GetAttrString(tls, "flag");
  if (!flag) {
    const bool absent = PyErr_ExceptionMatches(PyExc_AttributeError);
    PyErr_Clear();
    return absent ? kFxOff : kFxUnknown;
  }
  Py_DECREF(flag);
  return flag == Py_True ? kFxOn : flag == Py_False ? kFxOff : kFxUnknown;
}

} // namespace

bool region_word(Word& out) noexcept {
  return edge(false, [&] {
    Packer a;
    // Six bits for a dtype.
    static_assert(static_cast<int>(at::ScalarType::NumOptions) <= 64);
    for (auto d : {at::kCPU, at::kCUDA, at::kXPU, at::kMPS}) {
      a.put(at::autocast::is_autocast_enabled(d), 1);
      a.put(static_cast<std::uint64_t>(at::autocast::get_autocast_dtype(d)), 6);
    }
    a.put(static_cast<std::uint64_t>(c10::get_default_dtype_as_scalartype()), 6);
    const auto& ctx = at::globalContext();
    a.put(ctx.deterministicAlgorithms(), 1);
    a.put(ctx.deterministicAlgorithmsWarnOnly(), 1);
    a.put(ctx.deterministicFillUninitializedMemory(), 1);
    // What a program reads through torch.backends and a kernel is picked by:
    // a region is for the flags of its trace.
    a.put(ctx.userEnabledCuDNN(), 1);
    a.put(ctx.benchmarkCuDNN(), 1);
    a.put(ctx.deterministicCuDNN(), 1);
    a.put(ctx.userEnabledMkldnn(), 1);
    // What decides whether a result is recorded for autograd and which kind
    // of tensor it is: every flag of the thread's autograd state (six
    // today, one byte of bits).
    static_assert(sizeof(c10::AutogradState) == 1);
    const auto& autograd = c10::AutogradState::get_tls_state();
    a.put(grad_mode_enabled(), 1);
    a.put(autograd.get_inference_mode(), 1);
    a.put(autograd.get_fw_grad_mode(), 1);
    a.put(autograd.get_multithreading_enabled(), 1);
    a.put(autograd.get_view_replay_enabled(), 1);
    a.put(autograd.get_grad_layout_enforcement_enabled(), 1);
    // Where a tensor of `device="cuda"` is made.
    a.put(current_cuda_device(), 8);
    // The float32 precision of every (backend, operator) pair as a kernel
    // and torch.backends read it, inherited values resolved: three bits each
    // (six precisions today). The legacy getters (the matmul precision,
    // allow_tf32 of cuBLAS and of cuDNN) are not asked: they raise once the
    // two APIs were mixed, and no kernel asks them. Their setters write
    // these pairs.
    using B = at::Float32Backend;
    using O = at::Float32Op;
    static_assert(static_cast<int>(at::Float32Precision::BF16X9) < 8);
    Packer b;
    b.put(ctx.allowTF32OneDNN(), 1);
    for (auto [backend, op] : {std::pair{B::GENERIC, O::ALL},
                               {B::MKLDNN, O::ALL},
                               {B::MKLDNN, O::CONV},
                               {B::MKLDNN, O::RNN},
                               {B::MKLDNN, O::MATMUL},
                               {B::CUDA, O::ALL},
                               {B::CUDA, O::CONV},
                               {B::CUDA, O::RNN},
                               {B::CUDA, O::MATMUL}}) {
      b.put(static_cast<std::uint64_t>(ctx.float32Precision(backend, op)), 3);
    }
    out.a = a.word;
    out.b = b.word;
    return a.fits && b.fits;
  });
}

namespace {

// The autocast key of each device type the word names (region_word).
constexpr std::pair<at::DeviceType, c10::DispatchKey> kWordAutocast[] = {
    {at::kCPU, c10::DispatchKey::AutocastCPU},
    {at::kCUDA, c10::DispatchKey::AutocastCUDA},
    {at::kXPU, c10::DispatchKey::AutocastXPU},
    {at::kMPS, c10::DispatchKey::AutocastMPS},
};

// torch's own record of what the state of a thread is has grown a member
// (at::ThreadLocalState: what the autograd engine carries to its worker
// threads): region_not_neutral has to say what that member is on a neutral
// thread, or that the word holds it. Checked where the layout is known.
#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBCXX__) && \
    !defined(_GLIBCXX_DEBUG)
static_assert(
    sizeof(at::ThreadLocalState) == 520,
    "at::ThreadLocalState changed: see region_not_neutral");
#endif

} // namespace

std::uint8_t region_not_neutral() noexcept {
  // What cannot be asked is not neutral. (The read of fx's flag raises and
  // drops an AttributeError where the thread has none.)
  return edge_py(std::uint8_t(255), [&]() -> std::uint8_t {
    // at::ThreadLocalState, member by member: each is what a thread starts
    // with, or what the word says it is. Then what torch keeps elsewhere.
    //
    // dispatch_key_. The keys the dispatcher adds to and takes from every
    // call on this thread are the default ones, moved only by what the word
    // holds: autocast on for a device type it names takes that type's key
    // out of the excluded set; inference mode takes ADInplaceOrView out of
    // the included set and puts the autograd keys into the excluded one.
    // The executor's own hook keeps PreDispatch included while it looks on.
    // Any other key on either side, one that does not exist yet too, is not
    // neutral; the common ones are named first, for the reason they give.
    const auto keys = c10::impl::tls_local_dispatch_key_set();
    if (c10::impl::TorchDispatchModeTLS::stack_len() != 0) {
      return 1;
    }
    if (keys.included_.has(c10::DispatchKey::FuncTorchDynamicLayerFrontMode) ||
        keys.included_.has(c10::DispatchKey::FuncTorchDynamicLayerBackMode)) {
      return 3;
    }
    const bool inference = c10::InferenceMode::is_enabled();
    auto included = c10::default_included_set;
    auto excluded = c10::default_excluded_set;
    for (auto [device, key] : kWordAutocast) {
      if (at::autocast::is_autocast_enabled(device)) {
        excluded = excluded.remove(key);
      }
    }
    if (inference) {
      included = included.remove(c10::DispatchKey::ADInplaceOrView);
      excluded = excluded | c10::autograd_dispatch_keyset;
    }
    if (op_hook_seeing()) {
      included = included.add(c10::DispatchKey::PreDispatch);
    }
    if (keys.excluded_ != excluded) {
      return ((keys.excluded_ ^ excluded) - c10::autocast_dispatch_keyset).empty()
          ? 9
          : 11;
    }
    if (keys.included_ != included) {
      return 11;
    }
    // fake_tensor_mode_state_, in_kernel_invocation_state_.
    if (c10::impl::FakeTensorModeTLS::get_state() ||
        c10::impl::FakeTensorModeTLS::in_kernel_invocation()) {
      return 13;
    }
    // debug_info_ and rf_tls_: a profiler (the autograd profiler, kineto,
    // emit_nvtx, emit_itt) keeps its state in the first and its callbacks,
    // which see every operator and every record_function, in the second or
    // among the process's.
    if (c10::ThreadLocalDebugInfo::current() || at::hasCallbacks() ||
        !at::isRecordFunctionEnabled()) {
      return 10;
    }
    // functorch_tls_: its header needs more than this file can include; a
    // transform keeps the two keys asked above included while a level is
    // open. autograd_tls_: in the word, every flag of it.
    //
    // graph_exec_group_state_, node_creation_hooks_state_.
    if (c10::GraphExecGroupState::get_tls_state().has_value() ||
        !at::impl::NodeCreationHooks::empty() ||
        at::impl::NodeCreationHooks::get_tls_state().is_firing) {
      return 15;
    }
    // torch_dispatch_mode_state_: asked first. python_dispatcher_state_.
    if (c10::impl::PythonDispatcherTLS::get_state()) {
      return 14;
    }
    // python_torch_function_state_.
    if (torch_function_mode_active()) {
      return 2;
    }
    if (at::impl::PythonTorchFunctionTLS::get_disabled_state() !=
        at::impl::TorchFunctionDisabledState::ENABLED) {
      return 12;
    }
    // saved_tensors_default_hooks_state_.
    if (saved_tensor_hooks_active()) {
      return 5;
    }
    // functionalization_reapply_views_state_,
    // dtensor_allow_implicit_replication_.
    if (at::functionalization::impl::getFunctionalizationReapplyViewsTLS() ||
        at::get_dtensor_allow_implicit_replication()) {
      return 16;
    }
    // saved_objects_ (Python objects kept under names of their owners'
    // choosing) cannot be asked for "none": not looked at. autocast_dtypes_:
    // in the word for the device types it names; for the others autocast is
    // off (their keys are excluded, above).
    //
    // What is not thread-local state of that record: forward-AD levels (the
    // process's), the JIT's tracer, torch.fx's flag, anomaly mode.
    if (forward_ad_active()) {
      return 4;
    }
    if (torch::jit::tracer::isTracing()) {
      return 6;
    }
    if (fx_tracing() != kFxOff) {
      return 7;
    }
    if (torch::autograd::AnomalyMode::is_enabled()) {
      return 8;
    }
    return 0;
  });
}

bool set_grad_mode(bool on) noexcept {
  bool prev = at::GradMode::is_enabled();
  at::GradMode::set_enabled(on);
  return prev;
}

int64_t tensor_version(const Tensor& t) noexcept {
  // An inference tensor has no counter, and asking raises.
  return edge(int64_t(-1), [&]() -> int64_t {
    return t.defined() ? static_cast<int64_t>(t._version()) : -1;
  });
}

namespace {

bool span_of(const Tensor& t, TensorSpan& out) {
  if (!t.defined()) {
    return false;
  }
  const c10::TensorImpl* impl = t.unsafeGetTensorImpl();
  if (impl->is_python_dispatch() || !impl->has_storage() ||
      impl->has_symbolic_sizes_strides() || t.layout() != c10::kStrided) {
    return false;
  }
  // The device types whose storages hold addresses of one address space.
  const auto type = impl->device_type();
  if (type != c10::DeviceType::CPU && type != c10::DeviceType::CUDA) {
    return false;
  }
  const c10::StorageImpl* storage =
      impl->unsafe_storage().unsafeGetStorageImpl();
  if (storage->device_type() != type) {
    return false;
  }
  const size_t item = impl->itemsize();
  // Where the last element starts, in elements from the first.
  size_t last = 0;
  const auto sizes = impl->sizes();
  const auto strides = impl->strides();
  for (size_t d = 0; d < sizes.size(); d++) {
    if (strides[d] < 0) {
      return false;
    }
    if (sizes[d] > 0) {
      last += static_cast<size_t>(sizes[d] - 1) *
          static_cast<size_t>(strides[d]);
    }
  }
  const size_t bytes = impl->numel() == 0 ? 0 : (last + 1) * item;
  const auto data = reinterpret_cast<std::uintptr_t>(storage->data());
  if (bytes != 0 && data == 0) {
    return false;
  }
  out.storage = reinterpret_cast<std::uintptr_t>(storage);
  out.at = static_cast<size_t>(impl->storage_offset()) * item;
  out.space = static_cast<uint8_t>(type);
  out.low = data + out.at;
  out.high = out.low + bytes;
  return true;
}

} // namespace

bool tensor_span(const Tensor& t, TensorSpan& out) noexcept {
  return edge(false, [&] { return span_of(t, out); });
}

namespace {

// tensor_home's answer; may throw.
bool home_of(const Tensor& t, std::uintptr_t& home, std::uintptr_t& storage) {
  const c10::TensorImpl* impl = t.unsafeGetTensorImpl();
  if (!t.defined() || impl->is_python_dispatch() || !impl->has_storage() ||
      t.layout() != c10::kStrided) {
    return false;
  }
  const c10::StorageImpl* s = impl->unsafe_storage().unsafeGetStorageImpl();
  storage = reinterpret_cast<std::uintptr_t>(s);
  home = reinterpret_cast<std::uintptr_t>(s->data()) +
      static_cast<size_t>(impl->storage_offset()) * impl->itemsize();
  return true;
}

} // namespace

std::uintptr_t tensor_home(
    const Tensor& t,
    std::uintptr_t& storage) noexcept {
  std::uintptr_t home = 0;
  const bool ok = edge(false, [&] { return home_of(t, home, storage); });
  if (!ok) {
    storage = 0;
    home = 0;
  }
  return home;
}

bool tensor_is_cow(const Tensor& t) noexcept {
  return edge(false, [&] {
    const c10::TensorImpl* impl = t.unsafeGetTensorImpl();
    if (!t.defined() || impl->is_python_dispatch() || !impl->has_storage()) {
      return false;
    }
    return c10::impl::cow::is_cow_data_ptr(
        impl->unsafe_storage().unsafeGetStorageImpl()->_mutable_data_ptr_no_checks());
  });
}

bool forward_ad_active() noexcept {
  return edge(true, [] {
    return torch::autograd::ForwardADLevel::has_any_level();
  });
}

bool saved_tensor_hooks_active() noexcept {
  return edge(true, [] {
    const auto& hooks = at::SavedTensorDefaultHooks::get_tls_state();
    return !hooks.stack.empty() || hooks.disabled_error_message.has_value() ||
        hooks.is_tracing;
  });
}

namespace {

// The accelerator memory can be pinned for: what Context::isPinnedPtr asks
// by itself for every pointer, asked once by who compares many tensors.
using Accelerator = std::optional<c10::DeviceType>;

bool key_of(const Tensor& t, TensorFacts& out, const Accelerator& accelerator) {
  if (!t.defined()) {
    return false;
  }
  const c10::TensorImpl* impl = t.unsafeGetTensorImpl();
  // Everything a plain dense tensor carries in its key set next to its
  // backend. A key that is none of these makes a tensor of another kind
  // (sparse, quantized, nested, a zero tensor, a wrapper of functorch or of
  // functionalization, a Python-dispatch tensor): it has no key.
  static const c10::DispatchKeySet plain =
      c10::DispatchKeySet({c10::DispatchKey::Dense,
                           c10::DispatchKey::ADInplaceOrView,
                           c10::DispatchKey::AutogradFunctionality,
                           c10::DispatchKey::Conjugate,
                           c10::DispatchKey::Negative}) |
      c10::autocast_dispatch_keyset;
  const auto other = (impl->key_set() - plain).raw_repr() & ~c10::full_backend_mask;
  if (other != 0 || impl->has_symbolic_sizes_strides() ||
      t.layout() != c10::kStrided) {
    return false;
  }
  c10::Device d = t.device();
  out.dtype = static_cast<int8_t>(t.scalar_type());
  out.device_type = static_cast<int8_t>(d.type());
  out.device_index = d.index();
  // What Tensor.is_pinned() answers, asked without the dispatcher (no mode
  // of the thread is called): only memory of the CPU is pinned, and none
  // is for an accelerator that is not initialized.
  const bool pinned = d.type() == c10::DeviceType::CPU &&
      accelerator.has_value() &&
      at::globalContext().isPinnedPtr(t.storage().data(), accelerator);
  out.bits = (t.requires_grad() ? 1 : 0) | (t.is_conj() ? 2 : 0) |
      (t.is_neg() ? 4 : 0) | (t.is_inference() ? 8 : 0) | (pinned ? 16 : 0);
  return true;
}

} // namespace

bool tensor_key(const Tensor& t, TensorFacts& out) noexcept {
  return edge(false, [&] { return key_of(t, out, at::getAccelerator()); });
}

namespace {

// Whether t has a key, and it is this one; may throw.
bool key_is(
    const Tensor& t,
    const TensorFacts& want,
    const int64_t* sizes,
    const int64_t* strides,
    size_t rank,
    const Accelerator& accelerator) {
  TensorFacts got;
  if (!key_of(t, got, accelerator) || got.dtype != want.dtype ||
      got.device_type != want.device_type ||
      got.device_index != want.device_index || got.bits != want.bits) {
    return false;
  }
  auto sz = t.sizes();
  auto st = t.strides();
  return std::equal(sz.begin(), sz.end(), sizes, sizes + rank) &&
      std::equal(st.begin(), st.end(), strides, strides + rank);
}

// Whether the keys of d, an object's __dict__ (nullptr: it has none), are
// exactly the `n` names packed at `want` (distinct; each its length, then
// its UTF-8 bytes), each key an exact str: with no __dict__, whether there
// is no name. As many keys as names, the keys of a dict are distinct and
// so are the names: they are the same if every key is one of the names.
static bool names_are(PyObject* d, const uint8_t* want, size_t n) {
  if (d == nullptr) {
    return n == 0;
  }
  if (!PyDict_Check(d) || static_cast<size_t>(PyDict_GET_SIZE(d)) != n) {
    return false;
  }
  Py_ssize_t pos = 0;
  PyObject* key = nullptr;
  PyObject* value = nullptr;
  while (PyDict_Next(d, &pos, &key, &value)) {
    if (Py_TYPE(key) != &PyUnicode_Type) {
      return false;
    }
    Py_ssize_t size = 0;
    const char* text = PyUnicode_AsUTF8AndSize(key, &size);
    if (text == nullptr) {
      // (A name that is no UTF-8 text.)
      PyErr_Clear();
      return false;
    }
    const uint8_t* name = want;
    bool found = false;
    for (size_t j = 0; j < n && !found; ++j) {
      uint32_t length = 0;
      std::memcpy(&length, name, sizeof(length));
      name += sizeof(length);
      found = static_cast<Py_ssize_t>(length) == size &&
          std::memcmp(name, text, length) == 0;
      name += length;
    }
    if (!found) {
      return false;
    }
  }
  return true;
}

// names_are of obj's __dict__, for an object asked again and again (a
// region's constants at every entry): `seen` (two words, or nullptr) keeps the
// `__dict__` the object had when its names were last found to be these,
// and that dict's version tag. A dict that is the same object under the
// same tag has not been changed since (CPython 3.12 gives a dict a tag no
// dict of the interpreter had before at every change of its keys through
// its C functions, dictobject.c; an attribute of an object that has a dict
// is stored through them), so its keys are those names still, and they
// are not read again. Anything else is asked as before, and a dict that
// passes is the one remembered from then on.
//
// AN OBJECT WITHOUT A DICT OBJECT has no name of its own: there is nothing
// to read, and nothing to remember (a tensor is given a dict by nobody but
// the program: the usual state of a constant). Whether it still has none
// is the word beside the object, read at every entry: a dict it is given
// between two entries, by the first attribute stored on it, by the
// program asking for its `__dict__` or by a `__dict__` assigned to it, is
// found there and asked as any dict met for the first time (its names are
// read, an empty one has none); a dict taken away again (`del
// obj.__dict__`) leaves no name. A tensor at the address of one that died
// is no constant of the region (a region holds its constants), and has its
// own word.
static uint64_t names_remembered;

extern "C" uint64_t tr_names_remembered(void) {
  return names_remembered;
}

// The dict object obj has (borrowed), or nullptr. None is made for an
// object of a class that keeps the dict beside the object (a tensor's).
static PyObject* dict_if_any(PyObject* obj) {
#if PY_VERSION_HEX >= 0x030C0000 && PY_VERSION_HEX < 0x030D0000
  if (Py_TYPE(obj)->tp_flags & Py_TPFLAGS_MANAGED_DICT) {
    // (As csrc/exec_ops.c tr_names_asks_object reads it: the dict, or
    // with the low bit set the attributes kept in the object, which no
    // tensor has: object.__new__ alone makes those.)
    const auto word = reinterpret_cast<const std::uintptr_t*>(obj)[-3];
    if ((word & 1) == 0) {
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      return reinterpret_cast<PyObject*>(word);
    }
  }
#endif
  PyObject** at = _PyObject_GetDictPtr(obj);
  return at == nullptr ? nullptr : *at;
}

bool own_names_seen(PyObject* obj, const uint8_t* want, size_t n, size_t* seen) {
#if PY_VERSION_HEX >= 0x030D0000
  // (A later CPython stores an attribute beside a dict that the object
  // has, under the dict's old tag.)
  seen = nullptr;
#endif
  PyObject* d = dict_if_any(obj);
  if (d == nullptr) {
    if (n != 0) {
      return false;
    }
    // (Counted with the names taken as remembered: for tests.)
    if (seen != nullptr) {
      names_remembered++;
    }
    return true;
  }
  if (seen == nullptr || !PyDict_Check(d)) {
    return names_are(d, want, n);
  }
  const uint64_t tag = reinterpret_cast<PyDictObject*>(d)->ma_version_tag;
  if (tag != 0 && seen[0] == reinterpret_cast<size_t>(d) && seen[1] == tag) {
    names_remembered++;
    return true;
  }
  seen[0] = 0;
  seen[1] = 0;
  if (!names_are(d, want, n)) {
    return false;
  }
  // (names_are runs nothing and changes nothing: the names were read
  // under this tag.)
  if (reinterpret_cast<PyDictObject*>(d)->ma_version_tag == tag) {
    seen[0] = reinterpret_cast<size_t>(d);
    seen[1] = tag;
  }
  return true;
}

// Asks for the memory that the comparison of the tensor object at `address`
// will read, some objects ahead of it: at step 0 the object, at step 1 its
// tensor, at step 2 what the tensor points to (the entry of a region walks
// hundreds of weights that are in no cache). A hint: nothing is decided by
// it. The objects are tensors' for as long as they live: CPython lets
// `__class__` be assigned only among classes of one layout.
void fetch_ahead(size_t address, int step) {
  // NOLINTNEXTLINE(performance-no-int-to-ptr)
  PyObject* obj = reinterpret_cast<PyObject*>(address);
  if (step == 0) {
    // (An object's __dict__ is kept in front of it.)
    __builtin_prefetch(reinterpret_cast<const char*>(obj) - 32);
    __builtin_prefetch(obj);
    return;
  }
  const c10::TensorImpl* impl = THPVariable_Unpack(obj).unsafeGetTensorImpl();
  if (step == 1) {
    for (size_t line = 0; line < sizeof(c10::TensorImpl); line += 64) {
      __builtin_prefetch(reinterpret_cast<const char*>(impl) + line);
    }
    return;
  }
  __builtin_prefetch(impl->autograd_meta());
  __builtin_prefetch(impl->unsafe_storage().unsafeGetStorageImpl());
}

} // namespace

bool tensor_key_is(
    const Tensor& t,
    const TensorFacts& want,
    ::rust::Slice<const int64_t> sizes,
    ::rust::Slice<const int64_t> strides) noexcept {
  return edge(false, [&] {
    return sizes.size() == strides.size() &&
        key_is(
            t,
            want,
            sizes.data(),
            strides.data(),
            sizes.size(),
            at::getAccelerator());
  });
}

size_t tensor_keys_hold(
    ::rust::Slice<const size_t> objs,
    ::rust::Slice<const KeyRow> rows,
    ::rust::Slice<const int64_t> dims,
    ::rust::Slice<const uint8_t> names,
    ::rust::Slice<const size_t> classes,
    ::rust::Slice<size_t> homes,
    ::rust::Slice<size_t> seen) noexcept {
  // (What a slice answers is asked once: each answer is a call.)
  const size_t n = objs.size();
  const size_t* const obj_at = objs.data();
  const KeyRow* const row_at = rows.data();
  const int64_t* const dim_at = dims.data();
  const size_t dim_count = dims.size();
  const uint8_t* const name_at = names.data();
  const size_t name_bytes = names.size();
  size_t* const home_at = homes.empty() ? nullptr : homes.data();
  size_t* const seen_at = seen.empty() ? nullptr : seen.data();
  size_t held = 0;
  if (rows.size() != n || classes.size() != 2 ||
      (home_at != nullptr && homes.size() != 2 * n) ||
      (seen_at != nullptr && seen.size() != 2 * n)) {
    return held;
  }
  const size_t plain[2] = {classes[0], classes[1]};
  // (An object at which something throws is where the count stops.)
  edge(false, [&] {
    const Accelerator accelerator = at::getAccelerator();
    const size_t ahead = 4;
    for (; held < n; ++held) {
      for (int step = 0; step < 3; ++step) {
        const size_t next = held + (3 - step) * ahead;
        if (next < n) {
          fetch_ahead(obj_at[next], step);
        }
      }
      const KeyRow& row = row_at[held];
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      PyObject* obj = reinterpret_cast<PyObject*>(obj_at[held]);
      if (row.dims_at + 2 * row.rank > dim_count ||
          row.names_at > name_bytes ||
          reinterpret_cast<size_t>(Py_TYPE(obj)) !=
              plain[row.parameter ? 1 : 0] ||
          !own_names_seen(
              obj,
              name_at + row.names_at,
              row.names,
              seen_at == nullptr ? nullptr : seen_at + 2 * held) ||
          !THPVariableClass ||
          !PyType_IsSubtype(Py_TYPE(obj), (PyTypeObject*)THPVariableClass)) {
        return false;
      }
      const Tensor& t = THPVariable_Unpack(obj);
      const int64_t* sizes = dim_at + row.dims_at;
      if (!key_is(
              t, row.facts, sizes, sizes + row.rank, row.rank, accelerator)) {
        return false;
      }
      if (home_at != nullptr) {
        std::uintptr_t home = 0;
        std::uintptr_t storage = 0;
        if (!home_of(t, home, storage)) {
          home = 0;
          storage = 0;
        }
        home_at[2 * held] = home;
        home_at[2 * held + 1] = storage;
      }
    }
    return true;
  });
  return held;
}

bool tensor_homes_are(
    ::rust::Slice<const size_t> objs,
    ::rust::Slice<const size_t> homes) noexcept {
  const size_t n = objs.size();
  const size_t* const obj_at = objs.data();
  const size_t* const home_at = homes.data();
  if (homes.size() != 2 * n || !THPVariableClass) {
    return false;
  }
  return edge(false, [&] {
    const size_t ahead = 4;
    for (size_t i = 0; i < n; ++i) {
      for (int step = 0; step < 3; ++step) {
        const size_t next = i + (3 - step) * ahead;
        if (next < n) {
          fetch_ahead(obj_at[next], step);
        }
      }
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      PyObject* obj = reinterpret_cast<PyObject*>(obj_at[i]);
      std::uintptr_t home = 0;
      std::uintptr_t storage = 0;
      if (!PyType_IsSubtype(Py_TYPE(obj), (PyTypeObject*)THPVariableClass)) {
        return false;
      }
      // (As tensor_keys_hold says a tensor without a home: 0 and 0.)
      if (!home_of(THPVariable_Unpack(obj), home, storage)) {
        home = 0;
        storage = 0;
      }
      if (home != home_at[2 * i] || storage != home_at[2 * i + 1]) {
        return false;
      }
    }
    return true;
  });
}

// For printing: no name is the empty string.
::rust::String dtype_name(int8_t dtype) noexcept {
  return edge(::rust::String(), [&]() -> ::rust::String {
    return dtype_short_name(static_cast<at::ScalarType>(dtype));
  });
}

::rust::String device_name(int8_t type, int8_t index) noexcept {
  return edge(::rust::String(), [&]() -> ::rust::String {
    return c10::Device(static_cast<c10::DeviceType>(type), index).str();
  });
}

} // namespace torch::rust
