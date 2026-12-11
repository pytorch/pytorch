#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/SavedTensorHooks.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/functional.h>
#include <c10/core/SafePyObject.h>
#include <c10/core/impl/PyInterpreter.h>
#include <c10/util/Exception.h>
#include <c10/util/ScopeExit.h>
#define PY_SSIZE_T_CLEAN
#include <ATen/DeviceAccelerator.h>
#include <ATen/EmptyTensor.h>
#include <ATen/SparseCsrTensorUtils.h>
#include <c10/util/SmallVector.h>
#include <c10/util/Synchronized.h>
#include <c10/util/flat_hash_map.h>
#include <fmt/format.h>
#include <pybind11/critical_section.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/autograd/grad_mode.h>
#include <torch/csrc/autograd/utils/wrap_outputs.h>
#include <torch/csrc/dynamo/cpython_defs.h>
#include <torch/csrc/dynamo/guards.h>
#include <torch/csrc/inductor/inductor_ops.h>
#include <torch/csrc/utils/disable_torch_function.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/python_symnode.h>
#include <torch/csrc/utils/pythoncapi_compat.h>
#include <torch/csrc/utils/tensor_memoryformats.h>
#include <torch/extension.h>
#include <array>
#include <cstdint>
#include <cstring>

#include <nlohmann/json.hpp>

#ifdef USE_CUDA
#include <ATen/cuda/EmptyTensor.h>
#endif

#ifdef USE_XPU
#include <ATen/xpu/EmptyTensor.h>
#endif

#ifdef USE_MTIA
#include <ATen/native/mtia/EmptyTensor.h>
#endif

#ifdef USE_MPS
#include <ATen/mps/EmptyTensor.h>
#endif

#include <c10/util/irange.h>

#include <chrono>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <typeinfo>
#include <unordered_map>
#include <utility>

// Uncomment next line to count instructions for guard eval.
// #define GUARD_INSTRUCTION_COUNT
#ifdef GUARD_INSTRUCTION_COUNT
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cstdint>

int open_counter() {
  perf_event_attr attr{};
  attr.type = PERF_TYPE_HARDWARE;
  attr.size = sizeof(attr);
  attr.config = PERF_COUNT_HW_INSTRUCTIONS; // retired instructions
  attr.disabled = 1; // start stopped
  attr.exclude_kernel = 1; // user-space only
  attr.exclude_hv = 1;

  return syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
}

uint64_t count_instructions(const std::function<void()>& fn) {
  int fd = open_counter();
  TORCH_CHECK(fd != -1, "perf_event_open failed");

  ioctl(fd, PERF_EVENT_IOC_RESET, 0);
  ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
  fn(); // run the code you care about
  ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);

  uint64_t count;
  read(fd, &count, sizeof(count));
  close(fd);
  return count;
}
#endif

// Certain CPython data structures are defined in `.c` files in earlier Python
// versions, e.g., for TupleIteratorGetItemAccessor, we need a fast way to
// retrieve the underlying tuple and access the item. Before Python 3.12
// version, the data structure is in tupleobject.c file -
// https://github.com/python/cpython/blob/9afc6d102d16080535325f645849cd84eb04d57d/Objects/tupleobject.c#L1058-L1062
//
// To handle the older python versions, we manually copy the struct here and
// manually cast it to this new struct. For newer versions, the struct is
// included in the header file.
#if IS_PYTHON_3_12_PLUS

#define Py_BUILD_CORE
#include <internal/pycore_range.h> // _PyRangeIterObject
#include <internal/pycore_tuple.h> // _PyTupleIterObject
#undef Py_BUILD_CORE

#else

// Manually create _PyTupleIterObject struct
typedef struct {
  PyObject_HEAD
  Py_ssize_t it_index;
  PyTupleObject* it_seq; /* Set to NULL when iterator is exhausted */
} _PyTupleIterObject;

// Copied from CPython, and given a unified name for different Python versions.
// https://github.com/python/cpython/blob/7f71003b222ad398713514c2b55d34dc05dba6bc/Objects/rangeobject.c#L765-L771
typedef struct {
  PyObject_HEAD
  // NOTE for Python 3.12+, `index` is removed, and `start` is updated in place
  // instead, upon each `next(...)` call. See
  // https://github.com/python/cpython/pull/27986
  long index;
  long start;
  long step;
  long len;
} _PyRangeIterObject;

#endif // IS_PYTHON_3_12_PLUS

namespace torch::dynamo {

thread_local bool tls_is_in_mode_without_ignore_compile_internals = false;

void set_is_in_mode_without_ignore_compile_internals(bool value) {
  tls_is_in_mode_without_ignore_compile_internals = value;
}

bool get_is_in_mode_without_ignore_compile_internals() {
  return tls_is_in_mode_without_ignore_compile_internals;
}

// Macro to skip addition of duplicate guards like EQUALS_MATCH
#define SKIP_IF_GUARD_ALREADY_PRESENT(name) \
  if (self.is_leaf_guard_present(name)) {   \
    return;                                 \
  }                                         \
  self.insert_leaf_guard(name);

static std::string py_type_repr(PyTypeObject* pytype) {
  PyObject* type_str = PyObject_Str(reinterpret_cast<PyObject*>(pytype));
  if (!type_str) {
    PyErr_Clear();
    return "a different type";
  }

  const char* type_str_utf8 = PyUnicode_AsUTF8(type_str);
  if (!type_str_utf8) {
    PyErr_Clear();
    Py_DECREF(type_str);
    return "a different type";
  }

  std::string result(type_str_utf8);
  Py_DECREF(type_str);
  return result;
}

static std::string format_tensor_type_mismatch(
    const std::string& tensor_name,
    PyTypeObject* expected_type,
    PyTypeObject* actual_type) {
  std::stringstream fail_reason;
  fail_reason << "expected type of '" << tensor_name << "' to be "
              << py_type_repr(expected_type) << ", but found "
              << py_type_repr(actual_type);
  return fail_reason.str();
}

namespace {
thread_local std::optional<c10::DeviceIndex>* current_device_index_cache =
    nullptr;

at::DeviceIndex current_device_index() {
  if (current_device_index_cache == nullptr) {
    return at::accelerator::getDeviceIndex();
  }
  if (!current_device_index_cache->has_value()) {
    *current_device_index_cache = at::accelerator::getDeviceIndex();
  }
  return **current_device_index_cache;
}

class CurrentDeviceIndexCacheScope {
 public:
  CurrentDeviceIndexCacheScope() : previous_cache_(current_device_index_cache) {
    current_device_index_cache = &cache_;
  }

  ~CurrentDeviceIndexCacheScope() {
    current_device_index_cache = previous_cache_;
  }

 private:
  std::optional<c10::DeviceIndex> cache_;
  std::optional<c10::DeviceIndex>* previous_cache_;
};
} // namespace

TensorCheck::TensorCheck(
    const LocalState& state,
    PyTypeObject* pt,
    const at::Tensor& v,
    c10::DispatchKeySet dispatch_key_set,
    std::vector<std::optional<c10::SymInt>> dynamic_dims_sizes,
    std::vector<std::optional<c10::SymInt>> dynamic_dims_strides,
    bool device_index_is_current)
    : pytype(pt),
      dispatch_key_(state.apply_for_tensor(dispatch_key_set).raw_repr()),
      dtype_(v.dtype().toScalarType()),
      device_index_(
          device_index_is_current
              ? std::nullopt
              : std::optional<c10::DeviceIndex>(v.device().index())),
      requires_grad_(v.requires_grad()),
      sizes_(std::move(dynamic_dims_sizes)),
      strides_(std::move(dynamic_dims_strides)),
      dim_(static_cast<int64_t>(sizes_.size())) {
  // TODO(voz): In cases where sizes_ and strides_ are fully dynamic, should
  // we just treat this as optional?
}

TensorCheck::TensorCheck(
    const LocalState& state,
    PyTypeObject* pt,
    c10::DispatchKeySet dispatch_key_set,
    at::ScalarType dtype,
    at::DeviceIndex device_index,
    bool requires_grad,
    std::vector<std::optional<c10::SymInt>> dynamic_dims_sizes,
    std::vector<std::optional<c10::SymInt>> dynamic_dims_strides)
    : pytype(pt),
      dispatch_key_(state.apply_for_tensor(dispatch_key_set).raw_repr()),
      dtype_(dtype),
      device_index_(device_index),
      requires_grad_(requires_grad),
      sizes_(std::move(dynamic_dims_sizes)),
      strides_(std::move(dynamic_dims_strides)),
      dim_(static_cast<int64_t>(sizes_.size())) {}

bool TensorCheck::deviceIndexMatches(const c10::Device& device) const {
  // An unset index means the guard accepts the current accelerator rather than
  // a recorded one -- still a real check, just not a rank-specific one. Neither
  // form admits a tensor on some other device.
  //
  // Deliberately not value_or(current_device_index()): that evaluates its
  // argument eagerly, querying the current device on every recorded-index check
  // too. This runs per guarded tensor, so keep the common path call-free.
  if (device_index_.has_value()) {
    return *device_index_ == device.index();
  }
  return device.index() == current_device_index();
}

// See note in guards.py [Note - On Export Tensor Guards]
// Logic parallel to here must be maintained in python
bool TensorCheck::check(const LocalState& state, const at::Tensor& v) {
  // Compressed sparse layouts don't support strides; compare against -1s.
  std::vector<SymInt> no_strides;
  c10::SymIntArrayRef sym_strides;
  if (at::sparse_csr::is_sparse_compressed(v)) {
    no_strides.assign(v.ndimension(), -1);
    sym_strides = no_strides;
  } else {
    sym_strides = v.sym_strides();
  }

  return check(
      state,
      v.key_set(),
      v.dtype().toScalarType(),
      v.device(),
      v.sym_sizes(),
      sym_strides,
      v.requires_grad());
}

bool TensorCheck::check(
    const LocalState& state,
    const c10::DispatchKeySet& dispatch_key_set,
    const at::ScalarType& dtype,
    const c10::Device& device,
    const c10::SymIntArrayRef& sym_sizes,
    const c10::SymIntArrayRef& sym_strides,
    const bool& requires_grad) {
  if (dispatch_key_ != state.apply_for_tensor(dispatch_key_set).raw_repr() ||
      dtype_ != dtype || !deviceIndexMatches(device) ||
      requires_grad_ != requires_grad) {
    return false;
  }

  auto ndim = sym_sizes.size();
  if (ndim != static_cast<size_t>(dim_)) {
    return false;
  }

  const auto& sizes = sym_sizes;
  const auto& strides = sym_strides;
  for (auto i : c10::irange(ndim)) {
    const auto& known_size = sizes_[i];
    const auto& known_stride = strides_[i];
    if (known_size && *known_size != sizes[i]) {
      return false;
    }
    if (known_stride && *known_stride != strides[i]) {
      return false;
    }
  }
  return true;
}

std::string TensorCheck::check_verbose(
    const LocalState& state,
    const at::Tensor& v,
    const std::string& tensor_name) {
  std::stringstream fail_reason;
  fail_reason << "tensor '" << tensor_name << "' ";
  if (dispatch_key_ != state.apply_for_tensor(v.key_set()).raw_repr()) {
    // return fmt::format("tensor dispatch key mismatch. expected {}, actual
    // {}", dispatch_key_, state.apply_for_tensor(v.key_set()).raw_repr());
    fail_reason << "dispatch key set mismatch. expected "
                << c10::DispatchKeySet(c10::DispatchKeySet::RAW, dispatch_key_)
                << ", actual " << state.apply_for_tensor(v.key_set());
    return std::move(fail_reason).str();
  } else if (dtype_ != v.dtype().toScalarType()) {
    // return fmt::format("tensor dtype mismatch. expected {}, actual {}",
    // dtype_, v.dtype().toScalarType());
    fail_reason << "dtype mismatch. expected " << dtype_ << ", actual "
                << v.dtype().toScalarType();
    return std::move(fail_reason).str();
  } else if (!deviceIndexMatches(v.device())) {
    fail_reason << "Tensor device index mismatch. Expected device index to be ";
    if (device_index_.has_value()) {
      fail_reason << static_cast<int>(*device_index_);
    } else {
      fail_reason << "the current device ("
                  << static_cast<int>(current_device_index()) << ")";
    }
    fail_reason << ", actual " << static_cast<int>(v.device().index());
    return std::move(fail_reason).str();
  } else if (requires_grad_ != v.requires_grad()) {
    // return fmt::format("tensor requires_grad mismatch. expected {}",
    // requires_grad_);
    fail_reason << "requires_grad mismatch. expected requires_grad="
                << requires_grad_;
    return std::move(fail_reason).str();
  }
  auto ndim = v.ndimension();
  if (ndim != dim_) {
    // return fmt::format("tensor rank mismatch. expected {}, actual {}",
    // sizes_.size(), ndim);
    fail_reason << "rank mismatch. expected " << sizes_.size() << ", actual "
                << ndim;
    return std::move(fail_reason).str();
  }
  const auto& sizes = v.sym_sizes();
  for (auto i : c10::irange(ndim)) {
    auto known_size = sizes_[i];
    if (known_size.has_value() && (known_size.value() != sizes[i])) {
      fail_reason << "size mismatch at index " << i << ". expected "
                  << known_size.value() << ", actual " << sizes[i];
      return std::move(fail_reason).str();
    }
  }
  const bool supports_stride =
      !v.is_sparse() && !at::sparse_csr::is_sparse_compressed(v);
  if (supports_stride) {
    const auto& strides = v.sym_strides();
    for (auto i : c10::irange(ndim)) {
      auto known_stride = strides_[i];
      if (known_stride.has_value() && known_stride.value() != strides[i]) {
        fail_reason << "stride mismatch at index " << i << ". expected "
                    << known_stride.value() << ", actual " << strides[i];
        return std::move(fail_reason).str();
      }
    }
  }
  return "";
}

namespace {

typedef std::vector<TensorCheck> ChecksList;

typedef struct {
  PyObject_HEAD
  ChecksList* checks;
} TensorGuards;

static void TensorGuards_dealloc(TensorGuards* self) {
  if (self->checks != nullptr) {
    delete self->checks;
    self->checks = nullptr;
  }
  Py_TYPE(self)->tp_free((PyObject*)self);
}

static PyObject* TensorGuards_new(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwds) {
  TensorGuards* self = (TensorGuards*)type->tp_alloc(type, 0);
  if (self != nullptr) {
    self->checks = new ChecksList();
  }
  return (PyObject*)self;
}

static std::vector<std::optional<c10::SymInt>> wrapIntegersInOptional(
    const c10::SymIntArrayRef& intArray) {
  return {intArray.begin(), intArray.end()};
}

static std::vector<std::optional<c10::SymInt>> pyListToVecOptInt(
    PyObject* pyList) {
  std::vector<std::optional<c10::SymInt>> vec;
  Py_ssize_t size = PyList_Size(pyList);
  for (const auto i : c10::irange(size)) {
    PyObject* item = PyList_GetItem(pyList, i);
    auto handle = py::handle(item);
    if (Py_IsNone(item)) {
      vec.emplace_back(std::nullopt);
    } else if (torch::is_symint(handle)) {
      vec.emplace_back(py::cast<c10::SymInt>(handle));
    } else {
      int64_t value = PyLong_AsLongLong(item);
      if (value == -1 && PyErr_Occurred()) {
        PyErr_SetString(
            PyExc_TypeError,
            "Size or stride list item is not a valid integer.");
        TORCH_CHECK(false, "Size or stride list item is not a valid integer.");
      }
      vec.emplace_back(c10::SymInt(value));
    }
  }
  return vec;
}

static std::vector<std::vector<std::optional<c10::SymInt>>> get_dynamic_dims(
    PyObject* dynamic_dims_py) {
  std::vector<std::vector<std::optional<c10::SymInt>>> per_tensor_dynamic_dims;
  if (!Py_IsNone(dynamic_dims_py)) {
    Py_ssize_t size = PyList_Size(dynamic_dims_py);
    for (const auto i : c10::irange(size)) {
      PyObject* py_list = PyList_GetItem(dynamic_dims_py, i);
      std::vector<std::optional<c10::SymInt>> vec = pyListToVecOptInt(py_list);
      per_tensor_dynamic_dims.push_back(std::move(vec));
    }
  }
  return per_tensor_dynamic_dims;
}

static int TensorGuards_init(
    TensorGuards* self,
    PyObject* args,
    PyObject* kwds) {
  if (!PyTuple_CheckExact(args)) {
    PyErr_SetString(PyExc_TypeError, "expected tuple()");
    return -1;
  }
  // Top level structure is List[List[Union[int, None]]]
  PyObject* dynamic_dims_sizes_py =
      PyDict_GetItemString(kwds, "dynamic_dims_sizes");
  if (dynamic_dims_sizes_py == nullptr) {
    PyErr_SetString(PyExc_TypeError, "missing dynamic_dims_sizes=...");
    return -1;
  }
  PyObject* dynamic_dims_strides_py =
      PyDict_GetItemString(kwds, "dynamic_dims_strides");
  if (dynamic_dims_strides_py == nullptr) {
    PyErr_SetString(PyExc_TypeError, "missing dynamic_dims_strides=...");
    return -1;
  }

  // dynamic_dims_strides/sizes_py may be None - this is an optimization to
  // avoid invoking .size()/.stride() in python needlessly
  std::vector<std::vector<std::optional<c10::SymInt>>>
      per_tensor_dynamic_dims_sizes = get_dynamic_dims(dynamic_dims_sizes_py);
  std::vector<std::vector<std::optional<c10::SymInt>>>
      per_tensor_dynamic_dims_strides =
          get_dynamic_dims(dynamic_dims_strides_py);

  auto& checks = *self->checks;
  auto len = PyTuple_GET_SIZE(args);
  checks.reserve(len);
  LocalState state;

  for (auto i : c10::irange(len)) {
    PyObject* item = PyTuple_GET_ITEM(args, i);
    if (!THPVariable_CheckExact(item) && !THPVariable_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "expected Tensor()");
      return -1;
    }
    auto tensor = THPVariable_Unpack(item);
    std::vector<std::optional<c10::SymInt>> tensor_dims_size =
        per_tensor_dynamic_dims_sizes.empty()
        ? wrapIntegersInOptional(tensor.sym_sizes())
        : per_tensor_dynamic_dims_sizes[i];
    std::vector<std::optional<c10::SymInt>> tensor_dims_stride =
        per_tensor_dynamic_dims_strides.empty()
        ? wrapIntegersInOptional(tensor.sym_strides())
        : per_tensor_dynamic_dims_strides[i];

    checks.emplace_back(
        state,
        Py_TYPE(item),
        std::move(tensor),
        tensor.key_set(),
        std::move(tensor_dims_size),
        std::move(tensor_dims_stride));
  }
  return 0;
}

PyObject* TensorGuards_check(
    TensorGuards* self,
    PyObject* args,
    PyObject* kwargs) {
  if (!PyTuple_CheckExact(args)) {
    PyErr_SetString(PyExc_TypeError, "expected tuple()");
    return nullptr;
  }
  auto& checks = *self->checks;
  auto len = PyTuple_GET_SIZE(args);

  // kwargs is just ignored here

  if (static_cast<decltype(len)>(checks.size()) != len) {
    PyErr_SetString(PyExc_TypeError, "wrong length");
    return nullptr;
  }

  LocalState state;
  // Note - all the tensors that make it to guards must be unique. Dynamo
  // builder handles guarding for positive aliases (X is Y). However, we do not
  // create guards for negative alias (X is not Y) as that is an N^2
  // relationship. Instead, we rely on the uniqueness upstream to verify, at
  // check_fn time (this function).
  ska::flat_hash_map<PyObject*, std::nullptr_t> unique_tensors;
  for (auto i : c10::irange(len)) {
    PyObject* item = PyTuple_GET_ITEM(args, i);

    if (Py_TYPE(item) != checks[i].pytype) {
      Py_RETURN_FALSE;
    }
    auto insertion = unique_tensors.insert({item, nullptr});
    if (!insertion.second) {
      // Violates uniqueness
      Py_RETURN_FALSE;
    }
    if (!checks[i].check(state, THPVariable_Unpack(item))) {
      Py_RETURN_FALSE;
    }
  }

  Py_RETURN_TRUE;
}

PyObject* TensorGuards_check_verbose(
    TensorGuards* self,
    PyObject* args,
    PyObject* kwargs) {
  if (!PyTuple_CheckExact(args)) {
    PyErr_SetString(PyExc_TypeError, "expected tuple()");
    return nullptr;
  }
  auto& checks = *self->checks;
  auto len = PyTuple_GET_SIZE(args);

  if (static_cast<decltype(len)>(checks.size()) != len) {
    PyErr_SetString(PyExc_TypeError, "wrong length");
    return nullptr;
  }

  PyObject* tensor_check_names_py =
      PyDict_GetItemString(kwargs, "tensor_check_names");
  if (tensor_check_names_py == nullptr) {
    PyErr_SetString(PyExc_TypeError, "missing tensor_check_names kwarg");
    return nullptr;
  }

  if (!PyList_Check(tensor_check_names_py)) {
    PyErr_SetString(PyExc_TypeError, "tensor_check_names kwarg must be a list");
    return nullptr;
  }

  auto names_size = PyList_Size(tensor_check_names_py);
  if (names_size != static_cast<decltype(names_size)>(checks.size())) {
    PyErr_SetString(
        PyExc_TypeError,
        "tensor_check_names should be the same size as # tensors");
    return nullptr;
  }

  std::vector<std::string> tensor_check_names;
  tensor_check_names.reserve(names_size);
  for (auto i : c10::irange(names_size)) {
    PyObject* value = PyList_GetItem(tensor_check_names_py, i);
    if (!PyUnicode_Check(value)) {
      PyErr_SetString(
          PyExc_TypeError, "tensor_check_names must only contain strings");
      return nullptr;
    }
    tensor_check_names.emplace_back(PyUnicode_AsUTF8(value));
  }

  LocalState state;
  ska::flat_hash_map<PyObject*, std::nullptr_t> unique_tensors;
  for (auto i : c10::irange(len)) {
    PyObject* item = PyTuple_GET_ITEM(args, i);
    if (Py_TYPE(item) != checks[i].pytype) {
      std::string fail_reason = format_tensor_type_mismatch(
          tensor_check_names[i], checks[i].pytype, Py_TYPE(item));
      return Py_BuildValue("s", fail_reason.c_str());
    }

    auto insertion = unique_tensors.insert({item, nullptr});
    if (!insertion.second) {
      std::stringstream fail_reason;
      fail_reason << "Duplicate tensor found where not expected! ";
      fail_reason << tensor_check_names[i]
                  << "should not alias to anything, but is aliased";
      return Py_BuildValue("s", std::move(fail_reason).str().c_str());
    }
    std::string fail_reason = checks[i].check_verbose(
        state, THPVariable_Unpack(item), tensor_check_names[i]);
    if (!fail_reason.empty()) {
      return Py_BuildValue("s", fail_reason.c_str());
    }
  }

  Py_RETURN_TRUE;
}

// NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
static PyMethodDef TensorGuards_methods[] = {
    {"check",
     (PyCFunction)(void*)TensorGuards_check,
     METH_VARARGS | METH_KEYWORDS,
     ""},
    {"check_verbose",
     (PyCFunction)(void*)TensorGuards_check_verbose,
     METH_VARARGS | METH_KEYWORDS,
     "verbose fail reasons for failed checks"},
    {nullptr} /* Sentinel */
};

static PyTypeObject TensorGuardsType = {PyVarObject_HEAD_INIT(nullptr, 0)
};

struct AutocastState {
  static constexpr auto& DEVICES = at::autocast::_AUTOCAST_SUPPORTED_DEVICES;
  std::array<bool, DEVICES.size()> enabled{};
  std::array<at::ScalarType, DEVICES.size()> dtype{};
  bool cache_enabled;
  // Excluded autocast dispatch keys, equivalent to `enabled` but checkable in
  // one mask compare.
  c10::DispatchKeySet disabled_keys;

  AutocastState() {
    for (const auto i : c10::irange(DEVICES.size())) {
      enabled[i] = at::autocast::is_autocast_enabled(DEVICES[i]);
      dtype[i] = at::autocast::get_autocast_dtype(DEVICES[i]);
    }
    cache_enabled = at::autocast::is_autocast_cache_enabled();
    disabled_keys = c10::impl::tls_local_dispatch_key_set().excluded_ &
        c10::autocast_dispatch_keyset;
  }

  // Compares all enabled flags at once via the TLS excluded set, and only
  // fetches dtypes for enabled devices.
  bool matches_current() const {
    const auto& excluded{c10::impl::tls_local_dispatch_key_set().excluded_};
    if ((excluded & c10::autocast_dispatch_keyset) != disabled_keys) {
      return false;
    }

    for (const auto i : c10::irange(DEVICES.size())) {
      if (enabled[i] &&
          dtype[i] != at::autocast::get_autocast_dtype(DEVICES[i])) {
        return false;
      }
    }

    return cache_enabled == at::autocast::is_autocast_cache_enabled();
  }

  std::string reason(const AutocastState& o) const {
    std::ostringstream os;
    for (const auto i : c10::irange(DEVICES.size())) {
      if (enabled[i] == false && o.enabled[i] == false) {
        continue;
      }
      if (enabled[i] != o.enabled[i]) {
        os << "autocast(" << DEVICES[i] << ")_enabled ";
      }
      if (enabled[i] && o.enabled[i] && dtype[i] != o.dtype[i]) {
        os << "autocast(" << DEVICES[i] << ")_dtype ";
      }
    }
    if (cache_enabled != o.cache_enabled) {
      os << "autocast_cache_enabled ";
    }
    return std::move(os).str();
  }

  template <typename T>
  friend void to_json(T& json_j, const AutocastState& json_t) {
    json_j["enabled"] = json_t.enabled;
    json_j["dtype"] = json_t.dtype;
    json_j["cached_enabled"] = json_t.cache_enabled;
  }

  template <typename T>
  friend void from_json(const T& json_j, AutocastState& json_t) {
    json_t.enabled = json_j.at("enabled");
    json_t.dtype = json_j.at("dtype");
    json_t.cache_enabled = json_j.at("cached_enabled");

    // Rebuild disabled_keys from enabled
    json_t.disabled_keys = c10::DispatchKeySet();
    for (const auto i : c10::irange(DEVICES.size())) {
      if (!json_t.enabled[i]) {
        json_t.disabled_keys = json_t.disabled_keys.add(
            at::autocast::get_autocast_dispatch_key_from_device_type(
                DEVICES[i]));
      }
    }
  }
};

// TODO (janimesh) - Remove the PyObject_HEAD part when C++ guard manager is
// merged.
// NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
struct GlobalStateGuard {
  PyObject_HEAD

  void init() {
    auto& ctx = at::globalContext();
    _grad_mode = at::GradMode::is_enabled();
    _autocast_state = AutocastState();
    // The below two flags disambiguate
    // if torch function disabled state is
    // 1) enabled, 2) all disabled, 3) subclasses disabled
    // we guard on the stack separately
    _torch_function = torch::torch_function_enabled();
    _torch_function_all_disabled = at::impl::torch_function_all_disabled();
    _deterministic_algorithms = ctx.deterministicAlgorithms();
    _deterministic_algorithms_warn_only = ctx.deterministicAlgorithmsWarnOnly();
    // Under an override, the global setter does not change the resolved
    // setting, so a traced setter-then-getter is only valid for the same
    // override state.
    _deterministic_algorithms_override_set =
        at::getDeterministicAlgorithmsOverride().has_value();
    _cuda_matmul_precision =
        ctx.float32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL);
    _uses_legacy_allow_tf32 = false;
    _allow_fp16_reduce = ctx.allowFP16ReductionCuBLAS();
    _allow_bf16_reduce = ctx.allowBF16ReductionCuBLAS();
    _num_threads = at::get_num_threads();
    _default_dtype = at::get_default_dtype();
  }

  bool cudaMatmulPrecisionMatches(const at::Context& ctx) const {
    const auto precision =
        ctx.float32Precision(at::Float32Backend::CUDA, at::Float32Op::MATMUL);
    return _uses_legacy_allow_tf32
        ? precision != at::Float32Precision::BF16X9 &&
            (_cuda_matmul_precision == at::Float32Precision::TF32) ==
                (precision == at::Float32Precision::TF32)
        : _cuda_matmul_precision == precision;
  }

  bool check() const {
    auto& ctx = at::globalContext();
    return (_grad_mode == at::GradMode::is_enabled() &&
            _autocast_state.matches_current() &&
            _torch_function == torch::torch_function_enabled() &&
            _torch_function_all_disabled ==
                at::impl::torch_function_all_disabled() &&
            _deterministic_algorithms == ctx.deterministicAlgorithms() &&
            _deterministic_algorithms_warn_only ==
                ctx.deterministicAlgorithmsWarnOnly() &&
            _deterministic_algorithms_override_set ==
                at::getDeterministicAlgorithmsOverride().has_value() &&
            cudaMatmulPrecisionMatches(ctx) &&
            _allow_fp16_reduce == ctx.allowFP16ReductionCuBLAS() &&
            _allow_bf16_reduce == ctx.allowBF16ReductionCuBLAS() &&
            _num_threads == at::get_num_threads()) &&
        _default_dtype == at::get_default_dtype();
  }

  std::string reason() const {
    std::ostringstream os;
    auto& ctx = at::globalContext();
    if (_grad_mode != at::GradMode::is_enabled())
      os << "grad_mode ";
    if (!_autocast_state.matches_current())
      os << _autocast_state.reason(AutocastState{});
    if (_torch_function != torch::torch_function_enabled())
      os << "torch_function ";
    if (_deterministic_algorithms != ctx.deterministicAlgorithms())
      os << "deterministic_algorithms ";
    if (_deterministic_algorithms_warn_only !=
        ctx.deterministicAlgorithmsWarnOnly())
      os << "deterministic_algorithms_warn_only ";
    if (_deterministic_algorithms_override_set !=
        at::getDeterministicAlgorithmsOverride().has_value())
      os << "deterministic_algorithms_override ";
    if (!cudaMatmulPrecisionMatches(ctx))
      os << "cuda_matmul_precision ";
    if (_allow_fp16_reduce != ctx.allowFP16ReductionCuBLAS())
      os << "allow_fp16_reduce ";
    if (_allow_bf16_reduce != ctx.allowBF16ReductionCuBLAS())
      os << "allow_bf16_reduce ";
    if (_num_threads != at::get_num_threads())
      os << "num_threads ";
    if (_default_dtype != at::get_default_dtype())
      os << "default_dtype ";
    return std::move(os).str();
  }

  template <typename T>
  friend void to_json(T& json_j, const GlobalStateGuard& json_t) {
    json_j["grad_mode"] = json_t._grad_mode;
    json_j["autocast_state"] = json_t._autocast_state;
    json_j["torch_function"] = json_t._torch_function;
    json_j["torch_function_all_disabled"] = json_t._torch_function_all_disabled;
    json_j["deterministic_algorithms"] = json_t._deterministic_algorithms;
    json_j["deterministic_algorithms_warn_only"] =
        json_t._deterministic_algorithms_warn_only;
    json_j["deterministic_algorithms_override_set"] =
        json_t._deterministic_algorithms_override_set;
    if (json_t._uses_legacy_allow_tf32) {
      json_j["allow_tf32"] =
          json_t._cuda_matmul_precision == at::Float32Precision::TF32;
    } else {
      // Older readers cannot represent BF16X9, so make them reject that
      // payload instead of treating it as allow_tf32=false.
      if (json_t._cuda_matmul_precision != at::Float32Precision::BF16X9) {
        json_j["allow_tf32"] =
            json_t._cuda_matmul_precision == at::Float32Precision::TF32;
      }
      json_j["cuda_matmul_precision"] =
          static_cast<int64_t>(json_t._cuda_matmul_precision);
    }
    json_j["allow_fp16_reduce"] =
        static_cast<int64_t>(json_t._allow_fp16_reduce);
    json_j["allow_bf16_reduce"] =
        static_cast<int64_t>(json_t._allow_bf16_reduce);
    json_j["num_threads"] = json_t._num_threads;
    json_j["default_dtype"] = json_t._default_dtype.toScalarType();
  }

  template <typename T>
  friend void from_json(const T& json_j, GlobalStateGuard& json_t) {
    json_t._grad_mode = json_j.at("grad_mode");
    json_t._autocast_state = json_j.at("autocast_state");
    json_t._torch_function = json_j.at("torch_function");
    json_t._torch_function_all_disabled =
        json_j.at("torch_function_all_disabled");
    json_t._deterministic_algorithms = json_j.at("deterministic_algorithms");
    json_t._deterministic_algorithms_warn_only =
        json_j.at("deterministic_algorithms_warn_only");
    json_t._deterministic_algorithms_override_set =
        json_j.contains("deterministic_algorithms_override_set") &&
        json_j.at("deterministic_algorithms_override_set").template get<bool>();
    if (json_j.contains("cuda_matmul_precision")) {
      json_t._cuda_matmul_precision = static_cast<at::Float32Precision>(
          static_cast<int64_t>(json_j.at("cuda_matmul_precision")));
      json_t._uses_legacy_allow_tf32 = false;
    } else {
      const bool allow_tf32 = json_j.at("allow_tf32");
      json_t._cuda_matmul_precision =
          allow_tf32 ? at::Float32Precision::TF32 : at::Float32Precision::IEEE;
      json_t._uses_legacy_allow_tf32 = true;
    }
    json_t._allow_fp16_reduce = static_cast<at::CuBLASReductionOption>(
        static_cast<int64_t>(json_j.at("allow_fp16_reduce")));
    json_t._allow_bf16_reduce = static_cast<at::CuBLASReductionOption>(
        static_cast<int64_t>(json_j.at("allow_bf16_reduce")));
    json_t._num_threads = json_j.at("num_threads");
    json_t._default_dtype =
        caffe2::TypeMeta::fromScalarType(json_j.at("default_dtype"));
  }

  bool _grad_mode;
  AutocastState _autocast_state;
  bool _torch_function;
  bool _torch_function_all_disabled;
  bool _deterministic_algorithms;
  bool _deterministic_algorithms_warn_only;
  bool _deterministic_algorithms_override_set;
  at::Float32Precision _cuda_matmul_precision;
  bool _uses_legacy_allow_tf32;
  at::CuBLASReductionOption _allow_fp16_reduce;
  at::CuBLASReductionOption _allow_bf16_reduce;
  int _num_threads;
  caffe2::TypeMeta _default_dtype;
  // TODO(jansel): we should guard on more state as inductor starts using it
};

int GlobalStateGuard_init(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  self->init();
  return 0;
}

PyObject* GlobalStateGuard_check(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  if (self->check()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
}

PyObject* GlobalStateGuard_reason(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  return PyUnicode_FromString(self->reason().c_str());
}

PyObject* GlobalStateGuard_dump(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  return PyUnicode_FromString(nlohmann::json(*self).dump().c_str());
}

PyObject* GlobalStateGuard_load(
    GlobalStateGuard* self,
    PyObject* args,
    PyObject* kwargs) {
  char* json;
  TORCH_CHECK(
      PyArg_ParseTuple(args, "s", &json), "Cannot parse as json string.");
  nlohmann::json::parse(json).get_to(*self);
  Py_RETURN_NONE;
}

// NOLINTNEXTLINE(*array*)
static PyMethodDef GlobalStateGuard_methods[] = {
    {"check",
     (PyCFunction)(void*)GlobalStateGuard_check,
     METH_NOARGS,
     "Return true if global state was the same as at creation time"},
    {"reason",
     (PyCFunction)(void*)GlobalStateGuard_reason,
     METH_NOARGS,
     "Return string reason for guard check failing"},
    {"__getstate__",
     (PyCFunction)(void*)GlobalStateGuard_dump,
     METH_NOARGS,
     "Return serialized json format"},
    {"__setstate__",
     (PyCFunction)(void*)GlobalStateGuard_load,
     METH_VARARGS,
     "Parse serialized json format"},
    {nullptr}};
static PyTypeObject GlobalStateGuardType = {PyVarObject_HEAD_INIT(nullptr, 0)
};

static PyObject* check_type_id(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  // faster `lambda obj, expected: id(type(obj)) == expected`
  HANDLE_TH_ERRORS
  TORCH_CHECK(nargs == 2, "check_type_id expects two arguments");

  auto expected{PyLong_AsVoidPtr(args[1])};
  if (!expected && PyErr_Occurred()) {
    return nullptr;
  }

  if (Py_TYPE(args[0]) == expected) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* check_obj_id(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  // faster `lambda obj, expected: id(obj) == expected`
  HANDLE_TH_ERRORS
  TORCH_CHECK(nargs == 2, "check_obj_id expects two arguments");

  auto expected{PyLong_AsVoidPtr(args[1])};
  if (!expected && PyErr_Occurred()) {
    return nullptr;
  }

  if (args[0] == expected) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

#if IS_PYTHON_3_12_PLUS

struct DictVersionState {
  std::unordered_map<PyObject*, uint64_t> map;
  uint64_t next_id = 1;
};

static c10::Synchronized<DictVersionState> dict_version_state;
static int dict_version_watcher_id;
static int dict_recursive_tag_watcher_id;
static int dict_version_watch_callback(
    PyDict_WatchEvent event,
    PyObject* dict,
    PyObject* key,
    PyObject* new_value) noexcept {
  dict_version_state.withLock([&](DictVersionState& state) {
    if (event == PyDict_EVENT_DEALLOCATED) {
      state.map.erase(dict);
    } else if (event != PyDict_EVENT_CLONED) {
      state.map[dict] = state.next_id++;
    }
  });
  return 0;
}

#endif

static uint64_t get_dict_version_unchecked(PyObject* dict) {
#if IS_PYTHON_3_12_PLUS

  TORCH_CHECK(
      !PyDict_Watch(dict_version_watcher_id, dict),
      "failed to add version watcher to dict!");
  return dict_version_state.withLock([&](DictVersionState& state) -> uint64_t {
    auto [it, inserted] = state.map.try_emplace(dict, state.next_id);
    if (inserted) {
      state.next_id++;
    }
    return it->second;
  });

#else

  return ((PyDictObject*)dict)->ma_version_tag;

#endif
}

static PyObject* dict_version(PyObject* dummy, PyObject* obj) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(PyDict_Check(obj), "dict_version expects a dict");
  return THPUtils_packUInt64(get_dict_version_unchecked(obj));
  END_HANDLE_TH_ERRORS
}

static bool check_size_stride(
    PyObject* item,
    PyObject* size,
    PyObject* stride,
    const char* op_name) {
  /*
   Assert that a given tensor has a given size/stride, but ignore strides
   of size==1 dimensions.  Implemented in C++ as this is on the hot path.
  */
  if (!THPVariable_CheckExact(item) && !THPVariable_Check(item)) {
    std::ostringstream msg;
    msg << "expected Tensor()";
    if (op_name) {
      msg << " for op: " << op_name;
    }
    PyErr_SetString(PyExc_TypeError, std::move(msg).str().c_str());
    return false;
  }
  if (!PyTuple_CheckExact(size) || !PyTuple_CheckExact(stride)) {
    std::ostringstream msg;
    msg << "expected tuple()";
    if (op_name) {
      msg << " for op: " << op_name;
    }
    PyErr_SetString(PyExc_TypeError, std::move(msg).str().c_str());
    return false;
  }
  const auto& tensor{THPVariable_Unpack(item)};
  int64_t ndim = tensor.ndimension();
  if (PyTuple_GET_SIZE(size) != ndim || PyTuple_GET_SIZE(stride) != ndim) {
    std::ostringstream msg;
    msg << "wrong number of dimensions" << ndim;
    if (op_name) {
      msg << " for op: " << op_name;
    }
    PyErr_SetString(PyExc_AssertionError, std::move(msg).str().c_str());
    return false;
  }

  // We may add the size/stride assert at compile time due to unbacked symint,
  // but at runtime, the tensor can be empty.
  if (tensor.numel() == 0) {
    return true;
  }

  std::optional<std::ostringstream> msg;
  int num_errors = 0;
  auto sizes = tensor.sizes();
  auto strides = tensor.strides();
  for (auto i : c10::irange(ndim)) {
    int64_t want_size = THPUtils_unpackLong(PyTuple_GET_ITEM(size, i));
    int64_t want_stride = THPUtils_unpackLong(PyTuple_GET_ITEM(stride, i));
    auto actual_size = sizes[i];
    auto actual_stride = strides[i];
    if (want_size != actual_size ||
        // ignore stride differences when size is 1
        (want_stride != actual_stride && actual_size > 1)) {
      if (!msg) {
        msg.emplace();
      }
      if (num_errors > 0) {
        *msg << "; ";
      }
      *msg << "expected size " << actual_size << "==" << want_size
           << ", stride " << actual_stride << "==" << want_stride
           << " at dim=" << i;
      num_errors++;
    }
  }

  if (num_errors) {
    if (op_name) {
      *msg << "\nError in op: " << op_name;
    }
    *msg
        << "\nThis error most often comes from a incorrect fake (aka meta) kernel for a custom op.";
    *msg << "\nUse torch.library.opcheck to test your custom op.";
    *msg
        << "\nSee https://pytorch.org/docs/stable/library.html#torch.library.opcheck";
    PyErr_SetString(PyExc_AssertionError, std::move(*msg).str().c_str());
    return false;
  }

  return true;
}

static PyObject* assert_size_stride(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      nargs == 3 || nargs == 4, "expect 3 args, with 1 optional str arg");
  auto item{args[0]};
  auto size{args[1]};
  auto stride{args[2]};

  const char* op_name{
      nargs == 4 ? PyUnicode_AsUTF8AndSize(args[3], nullptr) : nullptr};
  if (nargs == 4 && !op_name) {
    return nullptr;
  }

  if (!check_size_stride(item, size, stride, op_name)) {
    return nullptr;
  }

  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

static Py_ssize_t tuple_or_list_size(PyObject* obj) {
  if (PyTuple_CheckExact(obj)) {
    return PyTuple_GET_SIZE(obj);
  }
  if (PyList_CheckExact(obj)) {
    return PyList_GET_SIZE(obj);
  }
  return -1;
}

static PyObject* tuple_or_list_get_item(PyObject* obj, Py_ssize_t index) {
  if (PyTuple_CheckExact(obj)) {
    return PyTuple_GET_ITEM(obj, index);
  }
  return PyList_GET_ITEM(obj, index);
}

static PyObject* assert_size_stride_grouped(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      nargs == 3 || nargs == 4, "expect 3 args, with 1 optional str arg");
  auto items{args[0]};
  auto sizes{args[1]};
  auto strides{args[2]};

  const char* op_name{
      nargs == 4 ? PyUnicode_AsUTF8AndSize(args[3], nullptr) : nullptr};
  if (nargs == 4 && !op_name) {
    return nullptr;
  }

  Py_ssize_t num_items = tuple_or_list_size(items);
  Py_ssize_t num_sizes = tuple_or_list_size(sizes);
  Py_ssize_t num_strides = tuple_or_list_size(strides);
  if (num_items < 0 || num_sizes < 0 || num_strides < 0) {
    std::ostringstream msg;
    msg << "expected tuple() or list()";
    if (op_name) {
      msg << " for op: " << op_name;
    }
    PyErr_SetString(PyExc_TypeError, msg.str().c_str());
    return nullptr;
  }
  if (num_sizes != num_items || num_strides != num_items) {
    std::ostringstream msg;
    msg << "expected equal numbers of items, sizes, and strides";
    if (op_name) {
      msg << " for op: " << op_name;
    }
    PyErr_SetString(PyExc_TypeError, msg.str().c_str());
    return nullptr;
  }

  for (const auto i : c10::irange(num_items)) {
    if (!check_size_stride(
            tuple_or_list_get_item(items, i),
            tuple_or_list_get_item(sizes, i),
            tuple_or_list_get_item(strides, i),
            op_name)) {
      return nullptr;
    }
  }

  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

static PyObject* assert_alignment(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  /*
   * Asserts that a given tensor meets certain alignment.
   * This C++ version of torch._inductor.utils.tensor_is_aligned
   */
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      nargs == 2 || nargs == 3, "expect 2 args, with 1 optional str arg");
  auto item{args[0]};
  auto alignment{THPUtils_unpackUInt64(args[1])};
  const char* op_name{
      nargs == 3 ? PyUnicode_AsUTF8AndSize(args[2], nullptr) : nullptr};
  if (nargs == 3 && !op_name) {
    return nullptr;
  }

  if (alignment == 0) {
    std::ostringstream msg;
    msg << "alignment cannot be 0";
    if (op_name) {
      msg << " in op: " << op_name;
    }
    PyErr_SetString(PyExc_AssertionError, std::move(msg).str().c_str());
    return nullptr;
  }

  if (item == Py_None) {
    Py_RETURN_TRUE;
  }

  if (!THPVariable_CheckExact(item) && !THPVariable_Check(item)) {
    std::ostringstream msg;
    msg << "expected Tensor()";
    if (op_name) {
      msg << " for op: " << op_name;
    }
    PyErr_SetString(PyExc_TypeError, std::move(msg).str().c_str());
    return nullptr;
  }

  const auto& tensor{THPVariable_Unpack(item)};
  int64_t storage_offset = tensor.storage_offset();
  size_t itemsize = tensor.itemsize();
  if (storage_offset * itemsize % alignment != 0) {
    std::ostringstream msg;
    if (op_name) {
      msg << "\nError in op: " << op_name;
    }
    msg << "\nExpect the tensor to be " << alignment
        << " bytes aligned. Fail due to storage_offset=" << storage_offset
        << " itemsize=" << itemsize;
    PyErr_SetString(PyExc_AssertionError, std::move(msg).str().c_str());
    return nullptr;
  }

  Py_RETURN_TRUE;
  END_HANDLE_TH_ERRORS
}

static PyObject* copy_if_misaligned(PyObject* /*self*/, PyObject* item) {
  /*
   * If the tensor's data pointer is not 16-byte aligned, return a
   * clone that preserves strides. Otherwise return the original
   * tensor (new reference).  Implemented in C++ so the aligned
   * fast-path is just a pointer check with minimal Python overhead.
   *
   * NOTE: kAlignment is hardcoded to match torch._inductor.utils.ALIGNMENT.
   * If alignment requirements ever change or become per-platform, this
   * constant must be updated (or turned into a parameter).
   */
  constexpr size_t kAlignment = 16;

  if (!THPVariable_CheckExact(item) && !THPVariable_Check(item)) {
    PyErr_SetString(PyExc_TypeError, "expected Tensor()");
    return nullptr;
  }

  const auto& tensor{THPVariable_Unpack(item)};

  if (reinterpret_cast<uintptr_t>(tensor.data_ptr()) % kAlignment == 0) {
    // Already aligned – return the original tensor.
    return Py_NewRef(item);
  }

  // Misaligned – clone while preserving strides.
  // Same logic as torch._inductor.utils.clone_preserve_strides.
  int64_t needed_size = 0;
  if (tensor.numel() > 0) {
    auto sizes = tensor.sizes();
    auto strides = tensor.strides();
    for (const auto i : c10::irange(tensor.dim())) {
      needed_size += (sizes[i] - 1) * strides[i];
    }
    needed_size += 1;
  }
  at::Tensor flat = at::as_strided(tensor, {needed_size}, {1}).clone();
  at::Tensor result = at::as_strided(flat, tensor.sizes(), tensor.strides());
  return THPVariable_Wrap(std::move(result));
}

static at::SmallVector<int64_t, 8> unwrap_size_tuple(PyObject* obj) {
  TORCH_CHECK(PyTuple_CheckExact(obj));
  auto len{PyTuple_GET_SIZE(obj)};
  at::SmallVector<int64_t, 8> ret;
  ret.reserve(len);
  for (const auto i : c10::irange(len)) {
    auto result{PyLong_AsSsize_t(PyTuple_GET_ITEM(obj, i))};
    TORCH_CHECK(result >= 0);
    ret.emplace_back(result);
  }
  return ret;
}

template <c10::DeviceType device_type>
static PyObject* _empty_strided_device(
    PyObject* const* args,
    Py_ssize_t nargs,
    bool is_pinned = false) {
  HANDLE_TH_ERRORS;
  TORCH_CHECK(nargs == 3);

  auto sizes{unwrap_size_tuple(args[0])};
  auto strides{unwrap_size_tuple(args[1])};

  auto* py_dtype{args[2]};
  TORCH_CHECK(THPDtype_Check(py_dtype));
  auto dtype{reinterpret_cast<THPDtype*>(py_dtype)->scalar_type};

  if constexpr (device_type == c10::DeviceType::CPU) {
    return THPVariable_Wrap(
        at::detail::empty_strided_cpu(sizes, strides, dtype, is_pinned));
  }
#ifdef USE_CUDA
  else if constexpr (device_type == c10::DeviceType::CUDA) {
    return THPVariable_Wrap(at::detail::empty_strided_cuda(
        sizes, strides, dtype, c10::DeviceType::CUDA));
  }
#endif
#ifdef USE_XPU
  else if constexpr (device_type == c10::DeviceType::XPU) {
    return THPVariable_Wrap(at::detail::empty_strided_xpu(
        sizes, strides, dtype, c10::DeviceType::XPU));
  }
#endif
#ifdef USE_MTIA
  else if constexpr (device_type == c10::DeviceType::MTIA) {
    return THPVariable_Wrap(at::detail::empty_strided_mtia(
        sizes, strides, dtype, c10::DeviceType::MTIA));
  }
#endif
#ifdef USE_MPS
  else if constexpr (device_type == c10::DeviceType::MPS) {
    return THPVariable_Wrap(at::detail::empty_strided_mps(
        sizes, strides, dtype, c10::DeviceType::MPS));
  }
#endif
  else {
    TORCH_CHECK(
        false, "PyTorch compiled without support for the specified device.");
  }

  END_HANDLE_TH_ERRORS;
}

static PyObject* _empty_strided_cpu(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  // at::empty_strided is surprising slow.  This is a lower-overhead
  // version that saves ~2us on every allocation.
  return _empty_strided_device<c10::DeviceType::CPU>(args, nargs);
}

static PyObject* _empty_strided_cpu_pinned(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  // at::empty_strided is surprising slow.  This is a lower-overhead
  // version that saves ~2us on every allocation.
  return _empty_strided_device<c10::DeviceType::CPU>(
      args, nargs, /*is_pinned=*/true);
}

static PyObject* _empty_strided_cuda(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  // at::empty_strided is surprising slow.  This is lower-overhead.
  return _empty_strided_device<c10::DeviceType::CUDA>(args, nargs);
}

static PyObject* _empty_strided_xpu(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  // at::empty_strided is surprising slow.  This is lower-overhead.
  return _empty_strided_device<c10::DeviceType::XPU>(args, nargs);
}

static PyObject* _empty_strided_mtia(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  return _empty_strided_device<c10::DeviceType::MTIA>(args, nargs);
}

static PyObject* _empty_strided_mps(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  return _empty_strided_device<c10::DeviceType::MPS>(args, nargs);
}

static PyObject* _alloc_from_pool(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  HANDLE_TH_ERRORS;
  TORCH_CHECK(
      nargs == 5, "expects 5 args: pool, offset_bytes, dtype, size, stride");

  TORCH_CHECK(THPVariable_Check(args[0]));
  const auto& pool{THPVariable_Unpack(args[0])};

  auto offset_bytes{PyLong_AsLongLong(args[1])};
  if (offset_bytes == -1 && PyErr_Occurred()) {
    return nullptr;
  }

  TORCH_CHECK(THPDtype_Check(args[2]));
  auto dtype{reinterpret_cast<THPDtype*>(args[2])->scalar_type};

  auto sizes{unwrap_size_tuple(args[3])};
  auto strides{unwrap_size_tuple(args[4])};

  return THPVariable_Wrap(torch::inductor::_alloc_from_pool(
      pool, offset_bytes, dtype, sizes, strides));
  END_HANDLE_TH_ERRORS;
}

static PyObject* _reinterpret_tensor(
    PyObject* /*self*/,
    PyObject* const* args,
    Py_ssize_t nargs) {
  HANDLE_TH_ERRORS;
  TORCH_CHECK(
      nargs == 3 || nargs == 4, "expects 3 args, with 1 optional int arg");

  TORCH_CHECK(THPVariable_CheckExact(args[0]) || THPVariable_Check(args[0]));
  const auto& self{THPVariable_Unpack(args[0])};

  auto sizes{unwrap_size_tuple(args[1])};
  auto strides{unwrap_size_tuple(args[2])};

  auto offset_increment{nargs == 4 ? PyLong_AsLongLong(args[3]) : 0};
  if (offset_increment == -1 && PyErr_Occurred()) {
    return nullptr;
  }

  return THPVariable_Wrap(torch::inductor::_reinterpret_tensor(
      self, sizes, strides, offset_increment));
  END_HANDLE_TH_ERRORS;
}

std::string get_exception_message() {
  PyObject *ptype = nullptr, *pvalue = nullptr, *ptraceback = nullptr;
  PyErr_Fetch(&ptype, &pvalue, &ptraceback);

  PyObject* exc_message_pyobj = PyObject_Str(pvalue);
  std::string exc_message = PyUnicode_AsUTF8(exc_message_pyobj);

  Py_DECREF(exc_message_pyobj);
  Py_XDECREF(ptype);
  Py_XDECREF(pvalue);
  Py_XDECREF(ptraceback);
  return exc_message;
}

bool is_immutable_object(py::handle example_value) {
  py::object config_module = py::module_::import("torch._dynamo.config");

  bool is_tensor_immutable =
      config_module.attr("skip_tensor_guards_with_matching_dict_tags")
          .cast<bool>();

  if (PyTuple_Check(example_value.ptr())) {
    // Check that each element is immutable
    for (Py_ssize_t i = 0; i < PyTuple_Size(example_value.ptr()); ++i) {
      if (!is_immutable_object(
              py::handle(PyTuple_GetItem(example_value.ptr(), i)))) {
        return false;
      }
    }
    return true;
  }

  return (Py_IsNone(example_value.ptr())) ||
      PyLong_Check(example_value.ptr()) || PyFloat_Check(example_value.ptr()) ||
      PyBool_Check(example_value.ptr()) ||
      PyUnicode_Check(example_value.ptr()) ||
      PyCode_Check(example_value.ptr()) ||
      (Py_TYPE(example_value.ptr()) == &PyCFunction_Type) ||
      (is_tensor_immutable && THPVariable_Check(example_value.ptr()));
}

bool is_parameter(py::handle tensor) {
  py::object parameter = py::module::import("torch.nn").attr("Parameter");
  return py::isinstance(tensor, parameter);
}

/**
 * Dispatches metadata functions to the methods that return integer values,
 * i.e. used whenever static shapes are being used.
 *
 * These are used by the tensor storage overlapping check. Even though their
 * symbolic counterpart does work whenever static shapes are being used, the
 * introduced overhead might significantly worsen the performance.
 */
struct StaticMeta {
  static int64_t numel(const Tensor& t) {
    return t.numel();
  }

  static int64_t storage_offset(const Tensor& t) {
    return t.storage_offset();
  }

  static int64_t size(const Tensor& t, int64_t i) {
    return t.size(i);
  }

  static int64_t stride(const Tensor& t, int64_t i) {
    return t.stride(i);
  }
};

/**
 * Dispatches metadata functions to the methods that return c10::SymInt
 * values, i.e. used whenever dynamic shapes are being used.
 */
struct DynamicMeta {
  static SymInt numel(const Tensor& t) {
    return t.sym_numel();
  }

  static SymInt storage_offset(const Tensor& t) {
    return t.sym_storage_offset();
  }

  static SymInt size(const Tensor& t, int64_t i) {
    return t.sym_size(i);
  }

  static SymInt stride(const Tensor& t, int64_t i) {
    return t.sym_stride(i);
  }
};

// Offset of the last element of a non-empty tensor.
template <class Meta>
auto last_element_offset(const Tensor& t) {
  auto last = Meta::storage_offset(t);
  for (const auto i : c10::irange(t.dim())) {
    last += (Meta::size(t, i) - 1) * Meta::stride(t, i);
  }
  return last;
}

// Below this many tensors in one storage, checking all pairs is cheaper than
// sorting. It also keeps two-tensor callers (e.g. Inductor reinplacing) on the
// direct pairwise check. Exposed as overlap_sweep_min_bucket_size for tests.
constexpr size_t kSweepMinBucketSize = 8;

// Note [Disjoint element ranges never overlap]
// compute_overlapping_tensor_groups sweeps buckets of kSweepMinBucketSize or
// more tensors and skips pairs whose [storage_offset, last_element_offset]
// ranges are disjoint, so tensors_definitely_do_not_overlap must report no
// overlap for all such pairs. The contiguous shortcut satisfies this because
// storage_offset + numel == last_element_offset + 1 for a contiguous tensor.

/**
 * Assumption: x and y are known to share a storage, and we are trying to
 * determine if their memory is actually completely disjoint, based on
 * sizes/strides/storage_offset
 *
 * "Meta" should be one of the "*Meta" classes above. They dictate which
 * version of the metadata functions we should be using (symbolic vs.
 * concrete). Even though they have the same apparent behavior, the symbolic
 * version introduces a bit of overhead. Such an overhead might end up
 * becoming relevant if it's run enough times.
 *
 * See Note [Disjoint element ranges never overlap].
 */
template <class Meta>
bool tensors_definitely_do_not_overlap(const Tensor& x, const Tensor& y) {
  if (x.is_same(y)) {
    return false;
  }
  if (Meta::numel(x) == 0 || Meta::numel(y) == 0) {
    return true;
  }

  // Make x always on the left
  if (Meta::storage_offset(x) > Meta::storage_offset(y)) {
    return tensors_definitely_do_not_overlap<Meta>(y, x);
  }

  // Short-circuit in the "obvious" overlapping case: both tensors are
  // contiguous
  if (x.is_contiguous() && y.is_contiguous()) {
    if (Meta::storage_offset(x) + Meta::numel(x) > Meta::storage_offset(y)) {
      // definitely overlap
      return false;
    } else {
      // definitely no overlap
      return true;
    }
  }

  // Short-circuit: if last memory address of x is < start of y, then not
  // overlapping.
  if (last_element_offset<Meta>(x) < Meta::storage_offset(y)) {
    return true;
  }

  if (x.dim() == 2 && y.dim() == 2 && Meta::stride(x, 1) == 1 &&
      Meta::stride(y, 1) == 1) {
    // This cases is needed for the shampoo optimizer.
    // All tensors are 2d (non-contiguous), have the same outer stride, and have
    // an inner stride of 1 (so rows are contiguous)
    if (Meta::stride(x, 0) == Meta::stride(y, 0)) {
      auto offset_delta = Meta::storage_offset(y) - Meta::storage_offset(x);
      if (offset_delta < Meta::size(x, 1)) {
        // definitely overlaps (row 0 of y overlaps with row 0 of x)
        // Example:
        //   base = torch.arange(32).reshape(4, 8)
        //   x = base.narrow(1, 0, 4)
        //     x: size=(4, 4), stride=(8, 1), offset=0
        //   y = base.narrow(1, 3, 4)
        //     y: size=(4, 4), stride=(8, 1), offset=3
        return false;
      }
      auto x_total_elems_covered =
          Meta::stride(x, 0) * (Meta::size(x, 0) - 1) + Meta::size(x, 1);
      if (x_total_elems_covered <= offset_delta) {
        // definitely does not overlap (last byte of x is before start of y)
        // Example:
        //   x: size=(4, 4), stride=(8, 1), offset=0 (last byte is 27)
        //   y: size=(4, 4), stride=(8, 1), offset=28 (start byte is 28)
        return true;
      }
      // At this point, we want to check if the 0th row of y
      // overlaps with **some** row of x.
      // We can check this by shifting y backward by the shared stride,
      // repeatedly, until the first row of y is before the first row of x. Then
      // we can check if these rows overlap. We can accomplish this by modding
      // our offset by the stride.
      auto offset_delta_mod = offset_delta % Meta::stride(x, 0);
      // Example:
      // 0 1 2 3
      // 9 10 11 12
      // 18 19 20 21
      // 27 28 29 30
      //   x: size=(4, 4), stride=(9, 1), offset=0
      //   y: size=(4, 4), stride=(9, 1), offset=22 (this would not overlap)
      //   y: size=(4, 4), stride=(9, 1), offset=23 (this would not overlap)
      //   y: size=(4, 4), stride=(9, 1), offset=24 (this would overlap)
      //   y: size=(4, 4), stride=(9, 1), offset=25 (this would overlap)
      // If the interval [modded_offset, modded_offset + x_size] falls entirely
      // without
      if (offset_delta_mod + Meta::size(y, 1) <= Meta::stride(x, 0)) {
        return true;
      }
    }
  }
  return false;
}

// Union-find over tensor indices, merging tensors that might overlap into
// connected components.
class OverlapComponents {
 public:
  explicit OverlapComponents(size_t n) : parents_(n) {
    std::iota(parents_.begin(), parents_.end(), 0);
  }

  int64_t find(int64_t i) {
    while (parents_[i] != i) {
      parents_[i] = parents_[parents_[i]];
      i = parents_[i];
    }
    return i;
  }

  void merge(int64_t i, int64_t j) {
    const auto root_i = find(i);
    const auto root_j = find(j);
    if (root_i != root_j) {
      parents_[root_j] = root_i;
    }
  }

  // The size of each index's component, indexed by root.
  std::vector<int64_t> sizes() {
    std::vector<int64_t> size(parents_.size(), 0);
    for (const auto i : c10::irange(parents_.size())) {
      size[find(static_cast<int64_t>(i))]++;
    }
    return size;
  }

 private:
  std::vector<int64_t> parents_;
};

/**
 * For every pair of tensors in `bucket` that might overlap, merges them in
 * `components`.
 *
 * `bucket` lists indices into `tensors`, in ascending order, of tensors that
 * share one storage.
 *
 * Small buckets (fewer than kSweepMinBucketSize tensors) check every pair.
 * Larger buckets sort the tensors by first element and sweep, running the
 * pairwise check only on pairs whose [first, last] element ranges intersect.
 * Pairs with disjoint ranges can't overlap (see Note [Disjoint element ranges
 * never overlap]), so the result is the same as checking every pair.
 *
 * Under DynamicMeta, if shape guards aren't suppressed, the sweep installs
 * different guards than checking every pair would: it compares element ranges
 * and skips disjoint pairs and pairs already in one group. Like the pairwise
 * check, it only asks whether a later tensor's offset is greater than an
 * earlier one's, so it never forces two offsets to be equal.
 */
template <class Meta>
void merge_overlapping_bucket(
    const std::vector<Tensor>& tensors,
    c10::ArrayRef<int64_t> bucket,
    OverlapComponents& components) {
  // The pairwise check is called with the later tensor first.
  const auto merge_if_overlapping = [&](int64_t later, int64_t earlier) {
    if (!tensors_definitely_do_not_overlap<Meta>(
            tensors[later], tensors[earlier])) {
      components.merge(later, earlier);
    }
  };

  if (bucket.size() < kSweepMinBucketSize) {
    for (const auto a : c10::irange(bucket.size())) {
      for (const auto b : c10::irange(a)) {
        merge_if_overlapping(bucket[a], bucket[b]);
      }
    }
    return;
  }

  // Mark repeated copies of the same tensor as overlapping and build a list of
  // distinct candidates. Copies are merged without reading their metadata,
  // which a sparse or unbacked tensor may not have usable.
  ska::flat_hash_map<c10::TensorImpl*, int64_t> first_copy;
  first_copy.reserve(bucket.size());
  std::vector<int64_t> candidates;
  for (const auto i : bucket) {
    const auto [it, inserted] =
        first_copy.emplace(tensors[i].unsafeGetTensorImpl(), i);
    if (inserted) {
      candidates.push_back(i);
    } else {
      components.merge(i, it->second);
    }
  }
  // Read numel only with two distinct tensors, and offsets only with two
  // non-empty ones. An unbacked numel can't be compared with 0, which the
  // pairwise check also hits with two distinct tensors. Once that's fixed
  // (https://github.com/pytorch/pytorch/issues/206650), the first
  // `candidates.size() >= 2` condition can go.
  if (candidates.size() >= 2) {
    candidates.erase(
        std::remove_if(
            candidates.begin(),
            candidates.end(),
            [&](int64_t i) { return Meta::numel(tensors[i]) == 0; }),
        candidates.end());
  }
  if (candidates.size() < 2) {
    return;
  }

  using Offset = decltype(Meta::storage_offset(std::declval<const Tensor&>()));
  struct Range {
    Offset first;
    Offset last;
    int64_t index;
  };
  std::vector<Range> ranges;
  ranges.reserve(candidates.size());
  for (const auto i : candidates) {
    const auto& t = tensors[i];
    auto first = Meta::storage_offset(t);
    // For a contiguous tensor, use numel like the pairwise check's contiguous
    // shortcut does, which reads no strides.
    auto last = t.is_contiguous() ? first + Meta::numel(t) - 1
                                  : last_element_offset<Meta>(t);
    ranges.push_back({std::move(first), std::move(last), i});
  }

  // Sort by first element, ties by descending index. Like the pairwise check,
  // only ask whether the later tensor's offset is greater, and never compare
  // last elements, so no tie-break guard is added.
  std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
    if (a.index == b.index) {
      return false;
    }
    return a.index < b.index ? bool(b.first > a.first)
                             : !bool(a.first > b.first);
  });
  std::vector<const Range*> active;
  for (const auto& range : ranges) {
    active.erase(
        std::remove_if(
            active.begin(),
            active.end(),
            [&](const Range* other) { return other->last < range.first; }),
        active.end());
    for (const auto* other : active) {
      // A pair already in one group can't change the partition.
      if (components.find(range.index) != components.find(other->index)) {
        merge_if_overlapping(
            std::max(range.index, other->index),
            std::min(range.index, other->index));
      }
    }
    active.push_back(&range);
  }
}

struct TensorStorageRange {
  int64_t begin;
  int64_t end;
  size_t index;
};

constexpr size_t kMinStorageRangeSortSize = 9;

bool has_plain_static_metadata(const Tensor& tensor) {
  const auto* impl = tensor.unsafeGetTensorImpl();
  // Metadata access can dispatch to Python even with an exact TensorImpl.
  return typeid(*impl) == typeid(c10::TensorImpl) &&
      !impl->is_python_dispatch() && !impl->has_symbolic_sizes_strides();
}

template <typename GetTensor>
bool try_get_sorted_contiguous_ranges(
    size_t size,
    GetTensor get_tensor,
    c10::SmallVectorImpl<TensorStorageRange>& ranges) {
  ranges.clear();
  ranges.reserve(size);
  const auto dtype = get_tensor(0).dtype();
  for (const auto i : c10::irange(size)) {
    const auto& tensor = get_tensor(i);
    if (!has_plain_static_metadata(tensor) || tensor.dtype() != dtype ||
        !tensor.is_contiguous()) {
      return false;
    }
    const auto begin = tensor.storage_offset();
    const auto numel = tensor.numel();
    // The pairwise path handles repeated references to an empty tensor.
    if (numel == 0) {
      return false;
    }
    ranges.push_back({begin, begin + numel, i});
  }

  std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
    return a.begin < b.begin;
  });
  return true;
}

/**
 * Computes connected groups of tensors that might overlap.
 *
 * Tensors are first bucketed by storage, and tensors on different storages
 * are never reported as overlapping. Tensors without a storage (e.g. sparse)
 * share one bucket. Within each bucket, overlapping tensors are merged into
 * connected components (see merge_overlapping_bucket).
 *
 * So, for example, if tensor 1 overlaps with tensor 2, and tensor 3 with
 * tensor 4, the output contains the groups [1, 2] and [3, 4].
 *
 * The output is canonical, so partitions can be compared with ==: singletons
 * are omitted, each group is ascending, and groups are ordered by their
 * smallest index.
 */
template <class Meta>
std::vector<std::vector<int64_t>> compute_overlapping_tensor_groups(
    const std::vector<Tensor>& tensors) {
  const auto n = static_cast<int64_t>(tensors.size());

  // Bucket by storage: sorting by (StorageImpl*, index) makes each bucket a
  // contiguous, ascending run, which avoids a hash map and a vector allocation
  // per storage. Buckets are visited in order of their smallest index, so that
  // with DynamicMeta the guards installed don't depend on heap addresses.
  std::vector<std::pair<c10::StorageImpl*, int64_t>> by_storage;
  by_storage.reserve(n);
  for (const auto i : c10::irange(n)) {
    by_storage.emplace_back(
        tensors[i]
            .unsafeGetTensorImpl()
            ->unsafe_storage()
            .unsafeGetStorageImpl(),
        i);
  }
  std::sort(by_storage.begin(), by_storage.end());
  std::vector<int64_t> order;
  order.reserve(n);
  std::vector<std::pair<int64_t, int64_t>> buckets;
  for (const auto pos : c10::irange(n)) {
    order.push_back(by_storage[pos].second);
    if (pos == 0 || by_storage[pos].first != by_storage[pos - 1].first) {
      if (!buckets.empty()) {
        buckets.back().second = pos;
      }
      buckets.emplace_back(pos, n);
    }
  }
  std::sort(buckets.begin(), buckets.end(), [&](const auto& a, const auto& b) {
    return order[a.first] < order[b.first];
  });

  OverlapComponents components(n);
  for (const auto& [begin, end] : buckets) {
    merge_overlapping_bucket<Meta>(
        tensors,
        c10::ArrayRef<int64_t>(order).slice(begin, end - begin),
        components);
  }

  // Visiting tensors in index order keeps each group sorted and orders the
  // groups by their smallest index.
  const auto component_size = components.sizes();
  std::vector<std::vector<int64_t>> overlapping_groups;
  std::vector<int64_t> group_of_root(n, -1);
  for (const auto i : c10::irange(n)) {
    const auto root = components.find(i);
    if (component_size[root] < 2) {
      continue;
    }
    if (group_of_root[root] == -1) {
      group_of_root[root] = static_cast<int64_t>(overlapping_groups.size());
      overlapping_groups.emplace_back().reserve(component_size[root]);
    }
    overlapping_groups[group_of_root[root]].push_back(i);
  }
  return overlapping_groups;
}

// The indices of the tensors that might overlap some other tensor: the union
// of compute_overlapping_tensor_groups.
template <class Meta>
std::unordered_set<int64_t> compute_overlapping_tensors(
    const std::vector<Tensor>& tensors) {
  std::unordered_set<int64_t> aliased_tensor_indices;
  for (const auto& group : compute_overlapping_tensor_groups<Meta>(tensors)) {
    aliased_tensor_indices.insert(group.begin(), group.end());
  }
  return aliased_tensor_indices;
}

/**
 * Checks whether the storage overlapping relation is preserved.
 *
 * At this point, `non_overlapping` represents the tensors that should not
 * have overlapping storages. Similarly, `overlapping` represents the tensors
 * that should have overlapping storage in some way (or that we can't be sure).
 * All of them shared one storage at compile time and must still share one.
 *
 * This function checks whether the assumption above is true or not.
 */
bool check_overlapping(
    const std::vector<Tensor>& overlapping,
    const std::vector<Tensor>& non_overlapping) {
  // Merge the tensor lists.
  std::vector<Tensor> tensors;
  tensors.reserve(overlapping.size() + non_overlapping.size());
  tensors.insert(tensors.end(), overlapping.begin(), overlapping.end());
  tensors.insert(tensors.end(), non_overlapping.begin(), non_overlapping.end());
  // With overlapping inputs, AOTAutograd's merge_view_inputs rebuilds all of
  // them, overlapping or not, from one synthetic base. Without, the graph
  // treats them as independent, which a tensor moved onto another group's
  // storage might not be. Either way they must still share a storage.
  if (!tensors.empty()) {
    const auto* storage = tensors[0]
                              .unsafeGetTensorImpl()
                              ->unsafe_storage()
                              .unsafeGetStorageImpl();
    for (const auto& t : tensors) {
      if (t.unsafeGetTensorImpl()->unsafe_storage().unsafeGetStorageImpl() !=
          storage) {
        return false;
      }
    }
  }
  // This runs on every call of the compiled frame, so with one storage known,
  // merge the single bucket directly instead of building groups.
  std::vector<int64_t> bucket(tensors.size());
  std::iota(bucket.begin(), bucket.end(), 0);
  OverlapComponents components(tensors.size());
  merge_overlapping_bucket<StaticMeta>(tensors, bucket, components);
  // The `overlapping` tensors, which come first, must each overlap some other
  // tensor, and the rest none.
  const auto component_size = components.sizes();
  for (const auto i : c10::irange(tensors.size())) {
    const bool overlaps =
        component_size[components.find(static_cast<int64_t>(i))] > 1;
    if (overlaps != (i < overlapping.size())) {
      return false;
    }
  }
  return true;
}

/**
 * Class responsible for collecting and checking the storage overlap relations.
 *
 * The way GuardManager is implemented, when STORAGE_OVERLAPPING guard check is
 * run on a given tensor, we don't know if it is an overlapping or
 * non-overlapping tensor. There's no order to which GuardManager runs the guard
 * check so that we can split it in 2.
 *
 * Since we are only interested in the classification of each tensor (not
 * necessarily the order), we can just issue 2 STORAGE_OVERLAPPING guards
 * representing the overlapping tensors and the non-overlapping ones.
 *
 * In order to collect the information from both guards (so that we can call
 * `check_overlapping` function correctly), we need this class which stores
 * both kinds of tensors, and knows when it has collected each one of them.
 */
class StorageOverlapChecker {
 public:
  StorageOverlapChecker(
      size_t expected_overlapping,
      size_t expected_non_overlapping)
      : _expected_overlapping(expected_overlapping),
        _expected_non_overlapping(expected_non_overlapping) {}

  std::shared_ptr<StorageOverlapChecker> clone() const {
    return std::make_shared<StorageOverlapChecker>(
        _expected_overlapping, _expected_non_overlapping);
  }

  /**
   * Adds a tensor to the corresponding storage, based on whether it should be
   * an `overlapping` tensor or not.
   */
  void add(PyObject* obj, bool overlapping) {
    // Just check that `obj` is actually a tensor, so that we can keep it alive
    // by incrementing its ref-count.
    TORCH_CHECK(THPVariable_CheckExact(obj) || THPVariable_Check(obj));
    Py_INCREF(obj);
    _get(overlapping).push_back(obj);
  }

  void reset(bool overlapping) {
    auto& vec = _get(overlapping);
    for (auto item : vec) {
      Py_DECREF(item);
    }
    vec.clear();
  }

  /**
   * Maybe checks the storage overlapping relation.
   *
   * Before actually calling `check_overlapping` function, this function makes
   * sure it has collected all expected tensors.
   */
  bool maybe_check() {
    TORCH_CHECK(_expected_overlapping >= _overlapping.size());
    TORCH_CHECK(_expected_non_overlapping >= _non_overlapping.size());
    if (_expected_overlapping == _overlapping.size() &&
        _expected_non_overlapping == _non_overlapping.size()) {
      // Transform each list of PyObject* into an actual list of Tensors.
      auto overlapping_tensors = _tensors_from(_overlapping);
      auto non_overlapping_tensors = _tensors_from(_non_overlapping);
      return check_overlapping(overlapping_tensors, non_overlapping_tensors);
    } else {
      // If we haven't collected them all yet, keep on running.
      return true;
    }
  }

 private:
  /**
   * Returns a reference to the container that corresponds to the given
   * overlapping relation.
   */
  std::vector<PyObject*>& _get(bool overlapping) {
    return overlapping ? _overlapping : _non_overlapping;
  }

  /**
   * Transforms a given list of PyObject* into a list of Tensor.
   */
  std::vector<Tensor> _tensors_from(const std::vector<PyObject*>& objects) {
    return c10::fmap(
        objects, [](PyObject* obj) { return THPVariable_Unpack(obj); });
  }

  // Expected number of possibly overlapping tensors.
  size_t _expected_overlapping;
  // Expected number of non-overlapping tensors.
  size_t _expected_non_overlapping;
  // Collected possibly overlapping tensors.
  std::vector<PyObject*> _overlapping;
  // Collected non-overlapping tensors.
  std::vector<PyObject*> _non_overlapping;
};

/**
 * Stores relevant guard debug information, e.g., failure str for a LeafGuard
 * failure. The data structure is also accessible in Python.
 */

class GuardDebugInfo {
 public:
  GuardDebugInfo(
      bool result,
      py::list verbose_code_parts,
      int num_guards_executed,
      py::object user_stack = py::none())
      : result(result),
        verbose_code_parts(std::move(verbose_code_parts)),
        num_guards_executed(num_guards_executed),
        user_stack(std::move(user_stack)) {}

  // This constructor is used when guard succeeds.
  GuardDebugInfo(bool result, int num_guards_executed)
      : result(result),
        num_guards_executed(num_guards_executed),
        user_stack(py::none()) {}

  GuardDebugInfo(
      bool result,
      const std::string& failed_reason,
      int num_guards_executed)
      : GuardDebugInfo(result, num_guards_executed) {
    verbose_code_parts.append(failed_reason);
  }

  std::string to_string() {
    std::stringstream ss;
    ss << "GuardDebugInfo(\n"
       << "result=" << result << ",\n"
       << "verbose_code_parts=" << verbose_code_parts << ",\n"
       << "num_guards_executed=" << num_guards_executed << ",\n"
       << "user_stack=" << user_stack << ")\n";
    return std::move(ss).str();
  }

  // Whether the guard passed or failed.
  bool result;

  // This is a list of verbose_code_parts for the failed guard. When there are
  // more than one verbose_code_parts, then recompilation reasoning infra on the
  // Python side can iterate over this list and eval each string to pinpoint the
  // exact code part that failed.
  py::list verbose_code_parts;

  // Total number of executed guards so far. This is helpful in debugging if
  // shuffling is working.
  int num_guards_executed;

  // User stack trace information for the guard.
  py::object user_stack;
};

class GuardManager;
class RootGuardManager;
class DictGuardManager;

// Global registry used by the *recursive-dict-tag* optimisation.
//
// Key   : `PyObject*` pointing to a watched `dict`
// Value : list of `GuardManager*` instances that have recorded that dict
//
// Why is this global?
// -------------------
// * CPython allows only a small, fixed number of dict-watcher IDs (≈64).
//   All `GuardManager`s therefore share a single watcher callback.
// * Different guard managers (possibly across different frames) can end up
//   watching the same dictionary pointer. Therefore, we have a list of guard
//   managers for each dict pointer.
//
// When is watch registered?
//  * During the recording phase of recursive dict tag matching in GuardManager.
//
// When are they watched?
//  * In the dict_recursive_tag_watch_callback function.
//
// When are the dict pointers unwatched?
//  * If a dict is mutated or the guard manager deallocates.
//  * Read `unwatch_all_saved_dict_pointers` docstring for more details.
//
// Expected size
// -------------
// Every compilation frame contributes its tag-safe dicts to this registry, so
// the container can grow large over the lifetime of the process.  That’s
// acceptable: lookup is by pointer (hash/equals = identity) and each entry
// stores only lightweight pointers.
using DictToGuardManagersMap =
    std::unordered_map<PyObject*, std::list<GuardManager*>>;
c10::Synchronized<DictToGuardManagersMap> dict_to_guard_managers;

// Compare two Python objects for equality. Returns true if equal, false
// otherwise. If false_on_error is true, any Python exception raised
// during comparison is cleared — this is the right behavior for guard checks
// where an exception just means "these don't match" and we want guard failure
// (recompile), not a crash. Set false_on_error to false if the caller wants to
// handle exceptions themselves.
static bool py_equals(PyObject* a, PyObject* b, bool false_on_error) {
  int eq = PyObject_RichCompareBool(a, b, Py_EQ);
  if (false_on_error && eq == -1)
    PyErr_Clear();
  return eq == 1;
}

/**
 * Base class for the leaf guard in the GuardManager hierarchy.
 */
class LeafGuard {
 public:
  LeafGuard(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : _root_guard_manager(root_guard_manager),
        _verbose_code_parts(std::move(verbose_code_parts)),
        _user_stack(std::move(user_stack)) {}

  // check function could be called from python. This is useful for debugging
  // purpose.
  bool check(py::handle value) {
    return check_nopybind(value.ptr());
  }

  GuardDebugInfo check_verbose(py::handle value) {
    return check_verbose_nopybind(value.ptr());
  }

  virtual GuardDebugInfo check_verbose_nopybind(
      PyObject* value) { // borrowed ref
    bool result = check_nopybind(value);
    if (!result) {
      return GuardDebugInfo(result, _verbose_code_parts, 0, get_user_stack());
    }
    return GuardDebugInfo(true, 0);
  }

  py::list verbose_code_parts() const {
    return _verbose_code_parts;
  }

  py::object get_user_stack() const {
    return _user_stack;
  }

  // This is on the hot path and avoids any refcounting code from pybind. This
  // is not exposed to Python and can only be called from C++.
  virtual bool check_nopybind(PyObject* value) = 0;
  virtual bool check_nopybind(FrameLocalsMapping* map) {
    // Could fallback to running check on the Python dict (lazily constructed)
    return check_nopybind((PyObject*)map->to_dict());
  }

  virtual ~LeafGuard() = default;

 protected:
  // RootGuardManager has state that is common across all guards like
  // LocalState.
  RootGuardManager* _root_guard_manager{nullptr};

 private:
  // This is set while constructing the leaf guard. This is used for identifying
  // the cause of recompilation.
  py::list _verbose_code_parts;
  py::object _user_stack;
};

/**
 * Represents a leaf guard that accepts the python guard check function. We
 * would like to have most of the guards in C++ (to avoid a Python function
 * call).  But, it will take some time to reach that goal. Also, there might be
 * cases where its too tedious to write an equivalent C++ guard.
 *
 * LAMBDA_GUARD allows us to gradually move to C++. We can start from all
 * guards of type PythonLambaGuard and incrementally move expensive guards to
 * C++.
 */
class LAMBDA_GUARD : public LeafGuard {
 public:
  LAMBDA_GUARD(
      RootGuardManager* root_guard_manager,
      py::object guard_check_fn,
      py::object verbose_code_parts,
      py::object user_stack,
      bool takes_value = true)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _takes_value(takes_value) {
    if (py::isinstance<py::function>(guard_check_fn)) {
      _guard_check_fn = py::cast<py::function>(std::move(guard_check_fn));
    } else {
      TORCH_CHECK_TYPE(false, "LAMBDA_GUARD expects (callable, str)");
    }
  }

  // Runs the lambda function with the current f_locals value.
  bool check_nopybind(PyObject* value) override { // borrowed ref
    PyObject* x = call(value); // new ref
    if (x == nullptr) {
      // An exception is caught in the lambda function.
      PyErr_Clear();
      return false;
    }
    bool result = PyObject_IsTrue(x);
    Py_DECREF(x);
    return result;
  }

  // Only materialize f_locals as a dict for a lambda that reads them.
  bool check_nopybind(FrameLocalsMapping* map) override {
    PyDictObject* f_locals = _takes_value ? map->to_dict() : nullptr;
    return check_nopybind(reinterpret_cast<PyObject*>(f_locals));
  }

  GuardDebugInfo check_verbose_nopybind(PyObject* value) override {
    PyObject* x = call(value); // new ref
    if (x == nullptr) {
      // An exception is caught in the lambda function.
      std::string exc_message = get_exception_message();
      PyErr_Clear();
      return GuardDebugInfo(false, exc_message, 0);
    }
    bool result = PyObject_IsTrue(x);
    Py_DECREF(x);
    if (result) {
      return GuardDebugInfo(true, 0);
    }
    return GuardDebugInfo(false, verbose_code_parts(), 0);
  }

 private:
  PyObject* call(PyObject* value) {
    return _takes_value ? PyObject_CallOneArg(_guard_check_fn.ptr(), value)
                        : PyObject_CallNoArgs(_guard_check_fn.ptr());
  }

  // The user provided lambda function for check_fn.
  py::function _guard_check_fn;
  bool _takes_value;
};

// Prefixes of CPython's private structs in Objects/odictobject.c, unchanged
// from Python 3.11 through 3.15:
// https://github.com/python/cpython/blob/v3.11.0/Objects/odictobject.c
// The public OrderedDict iterator hashes each key. Walking the nodes directly
// avoids invoking user hash/equality callbacks.
#if !IS_PYTHON_3_16_PLUS
struct OrderedDictNodePrefix {
  PyObject* key;
  Py_hash_t hash;
  OrderedDictNodePrefix* next;
};

struct OrderedDictObjectPrefix {
  PyDictObject dict;
  OrderedDictNodePrefix* first;
};

template <typename Item>
static std::optional<std::vector<Item>> ordered_dict_snapshot(
    py::handle value,
    bool empty_only) {
  TORCH_CHECK_TYPE(PyODict_Check(value.ptr()), "expected an OrderedDict");
  std::optional<std::vector<Item>> result;
  const auto size =
      empty_only ? 0 : static_cast<size_t>(PyDict_Size(value.ptr()));
  std::vector<Item> keys;
  // Allocate outside the critical section: an exception must not bypass its
  // end.
  keys.reserve(size);
  Py_BEGIN_CRITICAL_SECTION(value.ptr());
  if (static_cast<size_t>(PyDict_GET_SIZE(value.ptr())) == size) {
    auto* node = reinterpret_cast<OrderedDictObjectPrefix*>(value.ptr())->first;
    [[maybe_unused]] Py_ssize_t storage_pos = 0;
    while (node != nullptr && keys.size() < size) {
      if constexpr (std::is_same_v<Item, py::object>) {
        keys.emplace_back(py::reinterpret_borrow<py::object>(node->key));
      } else {
        // Base dict mutations can give a linked key a different stored hash.
        if (!THP_PyDict_NextKeyMatches(
                value.ptr(), &storage_pos, node->key, node->hash)) {
          break;
        }
        keys.emplace_back(
            py::reinterpret_borrow<py::object>(node->key), node->hash);
      }
      node = node->next;
    }
    if (node == nullptr && keys.size() == size) {
      result = std::move(keys);
    }
  }
  Py_END_CRITICAL_SECTION();
  return result;
}

#else
template <typename Item>
static std::optional<std::vector<Item>> ordered_dict_snapshot(
    py::handle value,
    bool) {
  TORCH_CHECK(false, "Python 3.16+ OrderedDict snapshots are not supported");
}
#endif

// Order records dense storage indices in linked order, independent of key IDs.
// Replay this leaf on tag-cache hits: move_to_end does not change dict tags.
class ORDERED_DICT_ORDER_MATCH : public LeafGuard {
 public:
  ORDERED_DICT_ORDER_MATCH(
      RootGuardManager* root_guard_manager,
      std::vector<Py_ssize_t> order,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _order(std::move(order)) {
    std::vector<bool> seen(_order.size(), false);
    for (const auto i : c10::irange(_order.size())) {
      const auto index = _order[i];
      TORCH_CHECK_VALUE(
          index >= 0 && static_cast<size_t>(index) < _order.size() &&
              !seen[index],
          "OrderedDict order must be a permutation of its storage positions");
      seen[index] = true;
      _storage_order &= static_cast<size_t>(index) == i;
    }
  }

  bool check_nopybind(PyObject* value) override {
#if IS_PYTHON_3_16_PLUS
    TORCH_CHECK(
        false, "Python 3.16+ OrderedDict order guards are not supported");
#else
    if (!PyODict_Check(value)) {
      return false;
    }
    // Cloned roots share this leaf; scratch space must be per-thread, not
    // per-leaf. Grow before taking the lock so allocation failure cannot bypass
    // its end.
    static thread_local std::vector<PyObject*> keys;
    if (!_storage_order && keys.size() < _order.size()) {
      keys.resize(_order.size());
    }
    bool result;
    // CPython 3.14.1+ protects OrderedDict mutations with this lock.
    // Older free-threaded releases have upstream OrderedDict races.
    // No Python callbacks run while the lock is held.
    Py_BEGIN_CRITICAL_SECTION(value);
    result = check_order(value, keys.data());
    Py_END_CRITICAL_SECTION();
    return result;
#endif
  }

 private:
#if !IS_PYTHON_3_16_PLUS
  bool check_order(PyObject* value, PyObject** keys) const {
    if (PyDict_GET_SIZE(value) != static_cast<Py_ssize_t>(_order.size())) {
      return false;
    }
    auto* node = reinterpret_cast<OrderedDictObjectPrefix*>(value)->first;
    PyObject *key = nullptr, *item = nullptr;
    Py_ssize_t pos = 0;
    if (_storage_order) {
      while (PyDict_Next(value, &pos, &key, &item)) {
        if (node == nullptr || node->key != key) {
          return false;
        }
        node = node->next;
      }
    } else {
      size_t index = 0;
      while (PyDict_Next(value, &pos, &key, &item)) {
        keys[index++] = key;
      }
      for (const auto index : _order) {
        if (node == nullptr || node->key != keys[index]) {
          return false;
        }
        node = node->next;
      }
    }
    return node == nullptr;
  }

#endif

  std::vector<Py_ssize_t> _order;
  bool _storage_order = true;
};

class TYPE_MATCH : public LeafGuard {
 public:
  // type_id = id(type(obj))
  TYPE_MATCH(
      RootGuardManager* root_guard_manager,
      py::object type_id,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _expected(py::cast<intptr_t>(std::move(type_id))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return Py_TYPE(value) == (void*)_expected;
  }

 private:
  // id of the type of the original object.
  intptr_t _expected;
};

// Type match that unwraps FakeScriptObject before checking. During outer
// AOTAutograd tracing, opaque objects (e.g. DeviceMesh) are wrapped in a
// FakeScriptObject for FX tracing; at runtime Dynamo sees the real object.
// The guard must pass in both cases.
class FAKE_SCRIPT_TYPE_MATCH : public LeafGuard {
 public:
  FAKE_SCRIPT_TYPE_MATCH(
      RootGuardManager* root_guard_manager,
      py::object fake_script_object_type,
      py::object type_id,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _fake_script_object_type(std::move(fake_script_object_type)),
        _expected(py::cast<intptr_t>(std::move(type_id))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    int is_fake = PyObject_IsInstance(value, _fake_script_object_type.ptr());
    if (is_fake == -1) {
      PyErr_Clear();
      return false;
    }
    if (is_fake == 1) {
      PyObject* real_obj = PyObject_GetAttrString(value, "real_obj");
      if (real_obj == nullptr) {
        PyErr_Clear();
        return false;
      }
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      bool result = Py_TYPE(real_obj) == (void*)_expected;
      Py_DECREF(real_obj);
      return result;
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return Py_TYPE(value) == (void*)_expected;
  }

 private:
  // The FakeScriptObject Python class, used for the isinstance check.
  py::object _fake_script_object_type;
  // id of the expected (unwrapped) type.
  intptr_t _expected;
};

class ID_MATCH : public LeafGuard {
 public:
  // obj_id = id(obj)
  ID_MATCH(
      RootGuardManager* root_guard_manager,
      py::object obj_id,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _expected(py::cast<intptr_t>(std::move(obj_id))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    return value == (void*)_expected;
  }

 private:
  // id of the original object.
  intptr_t _expected;
};

class NONE_MATCH : public LeafGuard {
 public:
  NONE_MATCH(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return Py_IsNone(value);
  }
};

// Checks whether a tensor is a C++ fake. TENSOR_MATCH ignores the Fake key, so
// that guards built from C++ fakes match real tensors.
class FAKE_TENSOR_MATCH : public LeafGuard {
 public:
  FAKE_TENSOR_MATCH(
      RootGuardManager* root_guard_manager,
      bool expected,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _expected(expected) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return THPVariable_Check(value) &&
        THPVariable_Unpack(value).is_fake() == _expected;
  }

 private:
  bool _expected;
};

class TRUE_MATCH : public LeafGuard {
 public:
  TRUE_MATCH(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return Py_IsTrue(value);
  }
};

class FALSE_MATCH : public LeafGuard {
 public:
  FALSE_MATCH(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return Py_IsFalse(value);
  }
};

class EQUALS_MATCH : public LeafGuard {
 public:
  EQUALS_MATCH(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _value(value),
        _value_type(Py_TYPE(value.ptr())) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // Fast path - pointer equality check. Pointer equality checks are ok
    // because objects guarded with EQUALS_MATCH are immutable.
    if (value != _value.ptr()) {
      // Check type
      if (Py_TYPE(value) != _value_type) {
        return false;
      }
      // Python float eq is not value-identity: -0.0 == 0.0, but a graph
      // specialized on 0.0 must not be reused for -0.0 (e.g. copysign,
      // 1/x). Compare float/complex bitwise. NaN constants never reach
      // EQUALS_MATCH (they use FLOAT_IS_NAN/COMPLEX_IS_NAN guards).
      if (PyFloat_CheckExact(value)) {
        return bits_of(PyFloat_AS_DOUBLE(value)) ==
            bits_of(PyFloat_AS_DOUBLE(_value.ptr()));
      }
      if (PyComplex_CheckExact(value)) {
        Py_complex a = PyComplex_AsCComplex(value);
        Py_complex b = PyComplex_AsCComplex(_value.ptr());
        return bits_of(a.real) == bits_of(b.real) &&
            bits_of(a.imag) == bits_of(b.imag);
      }
      return py_equals(value, _value.ptr(), /*false_on_error=*/true);
    }
    return true;
  }

  static uint64_t bits_of(double x) {
    uint64_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
  }

 private:
  // value to compare against. This is py::object so that we hold on to the
  // original value and prevent garbage collection. We run EQUALS_MATCH only on
  // selected objects which do not have high memory footprint, so holding on to
  // these objects is ok.
  py::object _value;

  // Type of the value
  PyTypeObject* _value_type;
};

class NATIVE_METHOD_MATCH : public LeafGuard {
 public:
  NATIVE_METHOD_MATCH(
      RootGuardManager* root,
      py::handle method,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(root, std::move(verbose_code_parts), std::move(user_stack)) {
    TORCH_CHECK(
        PyCFunction_CheckExact(method.ptr()), "Expected a builtin method");
    PyObject* receiver = PyCFunction_GET_SELF(method.ptr());
    TORCH_CHECK(receiver, "Expected a builtin method with a receiver");
    class_bound_ = PyType_Check(receiver);
    // Keep the class alive without extending the lifetime of an instance.
    owner_ = py::reinterpret_borrow<py::object>(
        class_bound_ ? receiver
                     : reinterpret_cast<PyObject*>(Py_TYPE(receiver)));
    receiver_id_ = reinterpret_cast<uintptr_t>(receiver);
    function_ = PyCFunction_GET_FUNCTION(method.ptr());
    name_ = reinterpret_cast<PyCFunctionObject*>(method.ptr())->m_ml->ml_name;
  }

  bool check_nopybind(PyObject* value) override {
    if (!PyCFunction_CheckExact(value)) {
      return false;
    }
    PyObject* receiver = PyCFunction_GET_SELF(value);
    return reinterpret_cast<uintptr_t>(receiver) == receiver_id_ &&
        (class_bound_ ||
         reinterpret_cast<PyObject*>(Py_TYPE(receiver)) == owner_.ptr()) &&
        PyCFunction_GET_FUNCTION(value) == function_ &&
        name_ == reinterpret_cast<PyCFunctionObject*>(value)->m_ml->ml_name;
  }

 private:
  py::object owner_;
  uintptr_t receiver_id_;
  PyCFunction function_;
  std::string name_;
  bool class_bound_;
};

class RANGE_ITERATOR_MATCH : public LeafGuard {
 public:
  RANGE_ITERATOR_MATCH(
      RootGuardManager* root_guard_manager,
      py::object start,
      py::object stop,
      py::object step,
      py::object type_id,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _type_id(py::cast<intptr_t>(std::move(type_id))) {
    PyObject* start_obj = start.ptr();
    PyObject* stop_obj = stop.ptr();
    PyObject* step_obj = step.ptr();
    _start = THPUtils_unpackLong(start_obj);
    _stop = THPUtils_unpackLong(stop_obj);
    _step = THPUtils_unpackLong(step_obj);
    TORCH_CHECK(
        !PyErr_Occurred(), "values of start/stop/step must fit in a long type");
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // Do a type match first.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    if (Py_TYPE(value) != (void*)_type_id) {
      return false;
    }
    _PyRangeIterObject* iter = (_PyRangeIterObject*)value;

#if IS_PYTHON_3_12_PLUS
    long start = iter->start;
#else
    long start = iter->start + iter->index * iter->step;
#endif // IS_PYTHON_3_12_PLUS

    long stop = iter->start + iter->len * iter->step;
    return start == _start && stop == _stop && iter->step == _step;
  }

 private:
  intptr_t _type_id;
  // Normalized representation of a range iterator.
  long _start;
  long _stop;
  long _step;
};

class TUPLE_ITERATOR_LEN : public LeafGuard {
 public:
  TUPLE_ITERATOR_LEN(
      RootGuardManager* root_guard_manager,
      py::object length,
      py::object type_id,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _length(py::cast<Py_ssize_t>(std::move(length))),
        _type_id(py::cast<intptr_t>(std::move(type_id))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // Do a type match first.
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    if (Py_TYPE(value) != (void*)_type_id) {
      return false;
    }
    _PyTupleIterObject* it = (_PyTupleIterObject*)value;
    Py_ssize_t length = 0;
    if (it->it_seq)
      length = PyTuple_GET_SIZE(it->it_seq) - it->it_index;
    return length == _length;
  }

 private:
  // Length of the guarded list
  Py_ssize_t _length;
  intptr_t _type_id;
};

class LENGTH_CHECK : public LeafGuard {
 public:
  LENGTH_CHECK(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _length(py::cast<Py_ssize_t>(std::move(value))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // PySequence_Length returns -1 if the object is not a sequence. So, we
    // don't have to test for PySequence_Check.
    Py_ssize_t length{
        PyAnySet_Check(value) ? PySet_Size(value) : PySequence_Length(value)};
    if (length == -1) {
      PyErr_Clear();
      return false;
    }
    return length == _length;
  }

 private:
  // Length of the guarded list
  Py_ssize_t _length;
};

class DICT_LENGTH : public LeafGuard {
 public:
  DICT_LENGTH(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _length(py::cast<Py_ssize_t>(std::move(value))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return PyDict_Check(value) && PyDict_Size(value) == _length;
  }

 private:
  // Length of the guarded dict
  Py_ssize_t _length;
};

class NOT_NONE : public LeafGuard {
 public:
  NOT_NONE(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return !Py_IsNone(value);
  }
};

class MAPPING_KEYS_MATCH : public LeafGuard {
 public:
  MAPPING_KEYS_MATCH(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {
    // This is ok to stash in the state because we only support
    // MappingProxyType objects with constant keys. So, the mem overhead is
    // negligible.
    _keys = py::list(value.attr("keys")());
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    PyObject* keys = PyMapping_Keys(value); // new ref
    bool match = py_equals(keys, _keys.ptr(), /*false_on_error=*/false);
    Py_DECREF(keys);
    return match;
  }

 private:
  py::object _keys;
};

class DEFAULT_DEVICE : public LeafGuard {
 public:
  DEFAULT_DEVICE(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {
    py::handle device_module = py::module::import("torch.utils._device");
    // Save the dict using py::object
    _utils_device_dict = device_module.attr("__dict__");
    _device = _utils_device_dict["CURRENT_DEVICE"];
  }

  template <typename T>
  bool check_nopybind_template(T* value) { // borrowed ref
    // Create a static interned string. Interned string is faster than creating
    // a new string every time. Even though its a new reference, we don't dec
    // ref it. Interned strings are used for things like variable names and are
    // leaked by design.
    static PyObject* current_device_str =
        THPUtils_internString("CURRENT_DEVICE");
    PyObject* device = PyDict_GetItem(
        _utils_device_dict.ptr(), current_device_str); // borrowed ref
    if (device != _device.ptr()) {
      return py_equals(device, _device.ptr(), /*false_on_error=*/true);
    }
    return true;
  }

  bool check_nopybind(PyObject* value) override {
    return check_nopybind_template(value);
  }

  bool check_nopybind(FrameLocalsMapping* value) override {
    return check_nopybind_template(value);
  }

 private:
  // Save the current device and the module dict during the guard construction.
  py::object _utils_device_dict;
  py::object _device;
};

// Checks torch.fx.traceback._get_current_annotation() == expected without
// calling into Python. That function returns None when current_meta["custom"]
// is missing or empty, and a copy of it otherwise.
class FX_ANNOTATION : public LeafGuard {
 public:
  FX_ANNOTATION(
      RootGuardManager* root_guard_manager,
      py::object expected,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        // traceback.py rebinds current_meta, so keep its module dict instead.
        _traceback_dict(
            py::module::import("torch.fx.traceback").attr("__dict__")),
        _expected(std::move(expected)) {}

  template <typename T>
  bool check_nopybind_template(T* value) { // borrowed ref
    static PyObject* current_meta_str = THPUtils_internString("current_meta");
    py::object meta = get_item(_traceback_dict.ptr(), current_meta_str);
    if (!meta || !PyDict_Check(meta.ptr())) {
      return false;
    }

    static PyObject* custom_str = THPUtils_internString("custom");
    py::object custom_ref = get_item(meta.ptr(), custom_str);
    PyObject* custom = custom_ref.ptr();
    if (!custom || (PyDict_Check(custom) && !PyDict_GET_SIZE(custom))) {
      return _expected.is_none();
    }

    // If == raises (e.g. multi-element tensor values), the guard fails, so the
    // frame recompiles.
    return py_equals(custom, _expected.ptr(), /*false_on_error=*/true);
  }

  bool check_nopybind(PyObject* value) override {
    return check_nopybind_template(value);
  }

  bool check_nopybind(FrameLocalsMapping* value) override {
    return check_nopybind_template(value);
  }

 private:
  // Returns an owned reference, or an empty object if key is missing. Owning it
  // keeps a free-threaded build safe when another thread rebinds current_meta
  // or custom mid-check.
  static py::object get_item(PyObject* dict, PyObject* key) {
    PyObject* item = nullptr;
    if (PyDict_GetItemRef(dict, key, &item) < 0) {
      PyErr_Clear();
    }
    return py::reinterpret_steal<py::object>(item);
  }

  py::object _traceback_dict;
  py::object _expected;
};

class GLOBAL_STATE : public LeafGuard {
 public:
  GLOBAL_STATE(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _guard(PyObject_New(GlobalStateGuard, &GlobalStateGuardType)) {
    _guard->init();
    owner_ = py::reinterpret_steal<py::object>((PyObject*)_guard);
  }

  GLOBAL_STATE(
      RootGuardManager* root,
      py::object initial_state,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(root, std::move(verbose_code_parts), std::move(user_stack)),
        owner_(std::move(initial_state)),
        _guard((GlobalStateGuard*)owner_.ptr()) {
    TORCH_CHECK_TYPE(
        PyObject_TypeCheck(owner_.ptr(), &GlobalStateGuardType),
        "GLOBAL_STATE expects a GlobalStateGuard");
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // Ignore value arg, this is just to satisfy the interface.
    return _guard->check();
  }

  bool check_nopybind(FrameLocalsMapping* value) override {
    // Ignore value arg, this is just to satisfy the interface.
    return _guard->check();
  }

  GuardDebugInfo check_verbose_nopybind(PyObject* value) override {
    if (!_guard->check()) {
      return GuardDebugInfo(
          false, "GLOBAL_STATE changed: " + _guard->reason(), 0);
    }
    return GuardDebugInfo(true, 1);
  }

 private:
  py::object owner_;
  GlobalStateGuard* _guard;
};

// Checks that an attr is absent in the object. We don't need the opposite
// HASATTR guard because we can just rely on GetAttrGuardAccessor to act as
// HASATTR guard.
class NO_HASATTR : public LeafGuard {
 public:
  NO_HASATTR(
      RootGuardManager* root_guard_manager,
      py::object attr_name,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _attr_name(std::move(attr_name)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    return PyObject_HasAttr(value, _attr_name.ptr()) == 0;
  }

 private:
  py::object _attr_name;
};

// Check the native slot directly, without invoking custom attribute lookup.
class SLOT_PRESENCE : public LeafGuard {
 public:
  SLOT_PRESENCE(
      RootGuardManager* root,
      py::str name,
      bool present,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(root, std::move(verbose_code_parts), std::move(user_stack)),
        name_(std::move(name)),
        present_(present) {}

  bool check_nopybind(PyObject* value) override {
    THPObjectPtr member(THP_PyObject_LookupMember(value, name_.ptr()));
    if (!member) {
      return false;
    }
    THPObjectPtr result(Py_TYPE(member.get())
                            ->tp_descr_get(
                                member.get(),
                                value,
                                reinterpret_cast<PyObject*>(Py_TYPE(value))));
    if (result) {
      return present_;
    }
    const bool absent = PyErr_ExceptionMatches(PyExc_AttributeError);
    PyErr_Clear();
    return absent && !present_;
  }

 private:
  py::str name_;
  bool present_;
};

// Checks that dict contains or does not contain a key. This happens for
// PythonSysModulesVariable tracker.
// TODO(janimesh) - Check if we can use DictGuardManager. The downside could be
// large number of keys for sys module, so DICT_CONTAINS might still end up
// being faster.
class DICT_CONTAINS : public LeafGuard {
 public:
  DICT_CONTAINS(
      RootGuardManager* root_guard_manager,
      bool contains,
      py::object key,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _contains(contains ? 1 : 0),
        _key(std::move(key)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    int result = PyDict_Check(value) && PyDict_Contains(value, _key.ptr());
    if (result == -1) {
      PyErr_Clear();
      return false;
    }
    return result == _contains;
  }

 private:
  int _contains;
  py::object _key;
};

// Check that set contains an item.
class SET_CONTAINS : public LeafGuard {
 public:
  SET_CONTAINS(
      RootGuardManager* root_guard_manager,
      bool contains,
      py::object item,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _contains(contains ? 1 : 0),
        _item(std::move(item)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    int result = (PySet_Check(value) || PyFrozenSet_Check(value)) &&
        PySet_Contains(value, _item.ptr());
    if (result == -1) {
      PyErr_Clear();
      return false;
    }
    return result == _contains;
  }

 private:
  int _contains;
  py::object _item;
};

// Check that a nan float constant matches bitwise. isnan alone is not
// enough: nan sign and payload are observable (math.copysign,
// torch.tensor(x).view(int64)), so a graph specialized on one nan must not
// be reused for a different nan bit pattern.
class FLOAT_IS_NAN : public LeafGuard {
 public:
  FLOAT_IS_NAN(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _value_bits(EQUALS_MATCH::bits_of(PyFloat_AsDouble(value.ptr()))) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    if (!PyFloat_CheckExact(value)) {
      return false;
    }
    return EQUALS_MATCH::bits_of(PyFloat_AS_DOUBLE(value)) == _value_bits;
  }

 private:
  uint64_t _value_bits;
};

// Check that a complex constant with a nan component matches bitwise.
// nan == nan is false, so a py_equals-style check would always fail; and a
// bare "any component is nan" check would wrongly match complex(7.0, nan)
// against a guard on complex(5.0, nan). Bitwise comparison also
// distinguishes nan sign/payload, which are observable (see FLOAT_IS_NAN).
class COMPLEX_IS_NAN : public LeafGuard {
 public:
  COMPLEX_IS_NAN(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _value(PyComplex_AsCComplex(value.ptr())) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    if (!PyComplex_CheckExact(value)) {
      return false;
    }
    Py_complex c_value = PyComplex_AsCComplex(value);
    return EQUALS_MATCH::bits_of(c_value.real) ==
        EQUALS_MATCH::bits_of(_value.real) &&
        EQUALS_MATCH::bits_of(c_value.imag) ==
        EQUALS_MATCH::bits_of(_value.imag);
  }

 private:
  Py_complex _value;
};

// Check if the dual level is the same as the one in fx graph
class DUAL_LEVEL_MATCH : public LeafGuard {
 public:
  DUAL_LEVEL_MATCH(
      RootGuardManager* root_guard_manager,
      int64_t level,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _level(level) {
    forward_ad_module = py::module_::import("torch.autograd.forward_ad");
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    // Ignore value arg, this is just to satisfy the interface.
    return _check();
  }

  bool check_nopybind(FrameLocalsMapping* value) override {
    // Ignore value arg, this is just to satisfy the interface.
    return _check();
  }

  bool _check() {
    // Interned once; PyObject_GetAttrString builds a new string every call.
    static PyObject* current_level_name =
        THPUtils_internString("_current_level");
    PyObject* current_level = PyObject_GetAttr(
        forward_ad_module.ptr(), current_level_name); // new ref
    if (current_level == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return false;
    }
    if (!PyLong_CheckExact(current_level)) {
      Py_DECREF(current_level);
      return false;
    } else {
      int64_t current_level_int = PyLong_AsLongLong(current_level);
      Py_DECREF(current_level);
      return current_level_int == _level;
    }
  }

 private:
  int64_t _level;
  py::object forward_ad_module;
};

// Checks if the autograd saved tensor hooks have changed.
class AUTOGRAD_SAVED_TENSORS_HOOKS : public LeafGuard {
 public:
  AUTOGRAD_SAVED_TENSORS_HOOKS(
      RootGuardManager* root_guard_manager,
      py::object graph_module_type_obj,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard{root_guard_manager, std::move(verbose_code_parts), std::move(user_stack)},
        graph_module_type{py::cast<py::type>(std::move(graph_module_type_obj))},
        guard_hooks_ids{get_guard_hooks_ids()} {}

  bool check_nopybind(PyObject* value) override {
    // Ignore value arg, this is just to satisfy the interface.
    return guard_hooks_ids == get_guard_hooks_ids();
  }

  bool check_nopybind(FrameLocalsMapping* map) override {
    // Ignore value arg, this is just to satisfy the interface.
    return guard_hooks_ids == get_guard_hooks_ids();
  }

 private:
  py::type graph_module_type;
  std::array<PyObject*, 2> guard_hooks_ids;

  std::array<PyObject*, 2> get_guard_hooks_ids() {
    auto hooks{at::SavedTensorDefaultHooks::get_hooks(true)};
    if (!hooks) {
      return {};
    }

    auto is_graph_module{[&](PyObject* o) {
      return PyType_IsSubtype(
          Py_TYPE(o), reinterpret_cast<PyTypeObject*>(graph_module_type.ptr()));
    }};
    auto* pack{hooks->first.ptr(&hooks->first.pyinterpreter())};
    auto* unpack{hooks->second.ptr(&hooks->second.pyinterpreter())};
    if (!is_graph_module(pack) || !is_graph_module(unpack)) {
      return {};
    }

    // Only the addresses are kept, without a reference. A freed hook's
    // address can be reused by new hooks, so this comparison relies on
    // AUTOGRAD_SAVED_TENSORS_HOOKS in torch/_dynamo/guards.py registering
    // both hooks with id_ref, which invalidates the entry when one is freed.
    return std::array<PyObject*, 2>{pack, unpack};
  }
};

/**
 * Relational guards compare more than one value. We implement Relational
 * guards by capturing some state in the guard object. For example for tensor
 * aliasing guards - tensor X is not tensor Y - we construct one leaf guard
 * and install it at as a leaf of two guard managers (one for X and
 * another for Y). Therefore, this guard is run twice. In the first
 * invocation, it saves the first value (state) and returns True. In the
 * second invocation, it compares the saved value with the new value and
 * returns True if they do not alias.
 *
 * RootGuardManager calls reset_state() before every exit, including success,
 * rejection and exceptions, so a later check starts with no retained state.
 *
 */
class RelationalGuard : public LeafGuard {
 public:
  RelationalGuard(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {}

  // Reset per-check state after success, rejection, or an exception.
  virtual void reset_state() = 0;

  virtual std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) = 0;

  virtual const void* group_identity() const {
    return this;
  }
};

// Shared state for one ordered receiver-alias pattern.
struct ObjectAliasPatternState {
  using Peers = std::vector<std::unordered_set<size_t>>;
  ObjectAliasPatternState(size_t size, std::shared_ptr<const Peers> peers)
      : representatives(size), peers(std::move(peers)) {
    if (this->peers) {
      observations.reserve(size);
    } else {
      classes.reserve(size);
    }
  }

  bool check(PyObject* value, size_t alias) {
    dirty = true;
    if (peers) {
      // Only labels that observed the same object can violate an inequality.
      auto& [object, labels] = observations[value];
      if (!object) {
        object = py::reinterpret_borrow<py::object>(value);
      }
      for (size_t other : labels) {
        if (alias == other) {
          return true;
        }
        if ((*peers)[alias].count(other)) {
          return false;
        }
      }
      labels.push_back(alias);
      return true;
    }
    if (representatives[alias]) {
      return representatives[alias].ptr() == value;
    }
    if (!classes.emplace(value, alias).second) {
      return false;
    }
    // Accessors can return temporary objects; keep them alive until reset.
    representatives[alias] = py::reinterpret_borrow<py::object>(value);
    return true;
  }

  void reset() {
    if (!dirty) {
      return;
    }
    if (peers) {
      observations.clear();
    } else {
      classes.clear();
      for (auto& value : representatives) {
        value = py::object();
      }
    }
    dirty = false;
  }

  std::vector<py::object> representatives;
  ska::flat_hash_map<PyObject*, size_t> classes;
  std::shared_ptr<const Peers> peers;
  ska::flat_hash_map<
      PyObject*,
      std::pair<py::object, c10::SmallVector<size_t, 2>>>
      observations;
  bool dirty = false;
};

class OBJECT_ALIAS_PATTERN : public RelationalGuard {
 public:
  OBJECT_ALIAS_PATTERN(
      RootGuardManager* root,
      std::shared_ptr<ObjectAliasPatternState> state,
      size_t alias,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _state(std::move(state)),
        _alias(alias) {}

  bool check_nopybind(PyObject* value) override {
    return _state->check(value, _alias);
  }

  void reset_state() final {
    _state->reset();
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

  const void* group_identity() const override {
    return _state.get();
  }

 private:
  std::shared_ptr<ObjectAliasPatternState> _state;
  size_t _alias;
};

// Root checks serialize this cache; callers hold both dictionary critical
// sections.
struct NNModuleHookFlagsValidation {
  // Borrowed identity; unique version IDs protect against address reuse.
  PyObject* dictionary{nullptr};
  uint64_t version{0};
  Py_ssize_t size{-1};
  bool valid{false};

  bool check(PyObject* flags) {
    const auto current_size = PyDict_GET_SIZE(flags);
#if IS_PYTHON_3_12_PLUS
    // Inspecting a singleton is cheaper than watching and checking its version.
    if (current_size <= 1) {
      PyObject *key = nullptr, *value = nullptr;
      Py_ssize_t pos = 0;
      return current_size == 0 ||
          (PyDict_Next(flags, &pos, &key, &value) && PyLong_CheckExact(key));
    }
#endif
    const auto current_version = get_dict_version_unchecked(flags);
    if (current_version != 0 && dictionary == flags &&
        version == current_version && size == current_size) {
      return valid;
    }
    // A clone into an empty watched dict need not change its tag, but changes
    // size.
    dictionary = flags;
    version = current_version;
    size = current_size;
    valid = true;
    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t pos = 0;
    while (PyDict_Next(flags, &pos, &key, &value)) {
      if (!PyLong_CheckExact(key)) {
        valid = false;
        break;
      }
    }
    return valid;
  }
};

struct NNModuleHookMembership {
  py::object hooks;
  py::object flags;
  std::vector<bool> expected;
  std::shared_ptr<NNModuleHookFlagsValidation> flags_validation;

  bool check() const {
    if (PyDict_GET_SIZE(hooks.ptr()) !=
        static_cast<Py_ssize_t>(expected.size())) {
      return false;
    }
#if IS_PYTHON_3_12_PLUS
    // A single hook and flag need only an exact-integer comparison, not
    // hashing.
    if (expected.size() == 1 && PyDict_GET_SIZE(flags.ptr()) == 1) {
      PyObject *hook_key = nullptr, *flag_key = nullptr, *value = nullptr;
      Py_ssize_t hook_pos = 0, flag_pos = 0;
      PyDict_Next(hooks.ptr(), &hook_pos, &hook_key, &value);
      PyDict_Next(flags.ptr(), &flag_pos, &flag_key, &value);
      if (!PyLong_CheckExact(hook_key) || !PyLong_CheckExact(flag_key)) {
        return false;
      }
      const int contains = hook_key == flag_key
          ? 1
          : PyObject_RichCompareBool(hook_key, flag_key, Py_EQ);
      if (contains < 0) {
        PyErr_Clear();
        return false;
      }
      return static_cast<bool>(contains) == expected[0];
    }
#endif
    if (!flags_validation->check(flags.ptr())) {
      return false;
    }
    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t pos = 0;
    size_t index = 0;
    while (PyDict_Next(hooks.ptr(), &pos, &key, &value)) {
      if (!PyLong_CheckExact(key)) {
        return false;
      }
      const int contains = PyDict_Contains(flags.ptr(), key);
      if (contains < 0) {
        PyErr_Clear();
        return false;
      }
      if (index >= expected.size() ||
          static_cast<bool>(contains) != expected[index++]) {
        return false;
      }
    }
    return index == expected.size();
  }
};

// Compare membership by storage position, independently of the actual hook IDs.
class NN_MODULE_HOOK_MEMBERSHIP : public RelationalGuard {
 public:
  NN_MODULE_HOOK_MEMBERSHIP(
      RootGuardManager* root,
      std::shared_ptr<NNModuleHookMembership> state,
      bool is_hooks,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _state(std::move(state)),
        _is_hooks(is_hooks) {}

  bool check_nopybind(PyObject* value) override {
    if (!PyDict_Check(value)) {
      return false;
    }
    (_is_hooks ? _state->hooks : _state->flags) =
        py::reinterpret_borrow<py::object>(value);
    if (!_state->hooks || !_state->flags) {
      return true;
    }
#ifdef Py_GIL_DISABLED
    PyCriticalSection2 section;
    PyCriticalSection2_Begin(
        &section, _state->hooks.ptr(), _state->flags.ptr());
    auto unlock =
        c10::make_scope_exit([&] { PyCriticalSection2_End(&section); });
#endif
    return _state->check();
  }

  void reset_state() final {
    (_is_hooks ? _state->hooks : _state->flags) = py::object();
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

  const void* group_identity() const override {
    return _state.get();
  }

 private:
  std::shared_ptr<NNModuleHookMembership> _state;
  bool _is_hooks;
};

/** Checks that object x is object y. */
class OBJECT_ALIASING : public RelationalGuard {
 public:
  OBJECT_ALIASING(
      RootGuardManager* root_guard_manager,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {}

  bool check_nopybind(PyObject* value) override { // borrowed ref
    if (!_first_value) {
      // Keep temporary accessor results alive. The slot is empty on this path.
      _first_value.ptr() = Py_NewRef(value);
      return true;
    }
    return _first_value.ptr() == value;
  }

  void reset_state() final {
    _first_value = py::object();
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

 private:
  py::object _first_value;
};

/**
 * Checks that none of the tensors alias.
 */
class NO_TENSOR_ALIASING : public RelationalGuard {
 public:
  NO_TENSOR_ALIASING(
      RootGuardManager* root_guard_manager,
      const py::list& tensor_names,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _tensor_names(tensor_names) {
    _unique_tensors.reserve(tensor_names.size());
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    auto insertion = _unique_tensors.insert({value, nullptr});
    if (!insertion.second) {
      // No need to clear _unique_tensors, reset_state will do
      // it.
      return false;
    }
    return true;
  }

  GuardDebugInfo check_verbose_nopybind(PyObject* value) override {
    bool result = check_nopybind(value);

    if (!result) {
      return GuardDebugInfo(
          false, "Duplicate tensor found where not expected!", 0);
    }
    return GuardDebugInfo(true, 1);
  }

  void reset_state() final {
    _unique_tensors.clear();
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

 private:
  py::list _tensor_names;
  ska::flat_hash_map<PyObject*, std::nullptr_t> _unique_tensors;
};

/**
 * Checks the storage overlapping relation of input tensors.
 *
 * This guard is always installed in pairs: one for the possibly overlapping
 * tensors, and another one for the non-overlapping tensors. This is so we can
 * correctly identify the given tensor in the check method as one of the 2
 * classes mentioned above.
 *
 * In the end, the one responsible for storing and checking is the
 * `StorageOverlapChecker` class.
 */
class STORAGE_OVERLAPPING : public RelationalGuard {
 public:
  STORAGE_OVERLAPPING(
      RootGuardManager* root_guard_manager,
      bool overlapping,
      std::shared_ptr<StorageOverlapChecker> checker,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _overlapping(overlapping),
        _checker(std::move(checker)) {}

  bool check_nopybind(PyObject* value) override {
    _checker->add(value, _overlapping);
    return _checker->maybe_check();
  }

  void reset_state() final {
    _checker->reset(_overlapping);
  }

  const void* group_identity() const override {
    return _checker.get();
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

 private:
  // Flag that indicates which kind of tensor this guard is collecting:
  //   1. Possibly overlapping tensors; or
  //   2. Non-overlapping tensors.
  bool _overlapping;
  // Actual checker for this guard.
  std::shared_ptr<StorageOverlapChecker> _checker;
};

// The views share storage and have plain, concrete metadata. Return whether
// they are disjoint, or std::nullopt if the row-band check is inconclusive.
template <typename GetTensor>
std::optional<bool> try_check_disjoint_row_tiles(
    size_t size,
    GetTensor get_tensor) {
  const auto& first = get_tensor(0);
  if (first.dim() != 2) {
    return std::nullopt;
  }
  const auto row_stride = first.strides()[0];
  if (row_stride <= 0) {
    return std::nullopt;
  }
  const auto dtype = first.dtype();
  struct Tile {
    int64_t row;
    int64_t last_row;
    int64_t col;
    int64_t col_end;
  };
  c10::SmallVector<Tile, 16> tiles;
  tiles.reserve(size);
  for (const auto i : c10::irange(size)) {
    const auto& tensor = get_tensor(i);
    if (tensor.dim() != 2 || tensor.dtype() != dtype) {
      return std::nullopt;
    }
    const auto strides = tensor.strides();
    if (strides[0] != row_stride || strides[1] != 1) {
      return std::nullopt;
    }
    const auto sizes = tensor.sizes();
    const auto offset = tensor.storage_offset();
    const auto height = sizes[0];
    const auto width = sizes[1];
    // The pairwise path handles repeated references to an empty tensor.
    if (height == 0 || width == 0) {
      return std::nullopt;
    }
    const auto row = offset / row_stride;
    const auto col = offset % row_stride;
    if (width > row_stride - col) {
      return std::nullopt;
    }
    tiles.push_back({row, row + (height - 1), col, col + width});
  }
  std::sort(tiles.begin(), tiles.end(), [](const auto& a, const auto& b) {
    return std::tie(a.row, a.col) < std::tie(b.row, b.col);
  });
  int64_t band_row = -1;
  int64_t last_row = -1;
  int64_t col_end = 0;
  for (const auto& tile : tiles) {
    if (tile.row != band_row) {
      if (tile.row <= last_row) {
        return std::nullopt;
      }
      band_row = tile.row;
    } else if (tile.col < col_end) {
      return false;
    }
    last_row = std::max(last_row, tile.last_row);
    col_end = tile.col_end;
  }
  return true;
}

class StorageOverlapPartitionChecker {
 public:
  StorageOverlapPartitionChecker(
      size_t expected_inputs,
      std::vector<std::vector<int64_t>> expected_partition,
      std::vector<std::vector<int64_t>> expected_storage_groups)
      : _expected_partition(std::move(expected_partition)),
        _expected_storage_groups(std::move(expected_storage_groups)),
        _inputs(expected_inputs, nullptr),
        _track_storages(
            _expected_partition.empty() &&
            expected_inputs >= kMinStorageRangeSortSize) {
    if (_track_storages) {
      _storages.resize(expected_inputs);
    }
  }

  std::shared_ptr<StorageOverlapPartitionChecker> clone() const {
    return std::make_shared<StorageOverlapPartitionChecker>(
        _inputs.size(), _expected_partition, _expected_storage_groups);
  }

  void add(PyObject* obj, size_t input_index) {
    TORCH_CHECK(input_index < _inputs.size());
    TORCH_CHECK(_inputs[input_index] == nullptr);
    Py_INCREF(obj);
    _inputs[input_index] = obj;
    _seen++;
    if (_track_storages) {
      track_storage(obj, input_index);
    }
  }

  void reset(size_t input_index) {
    TORCH_CHECK(input_index < _inputs.size());
    if (_inputs[input_index] != nullptr) {
      Py_DECREF(_inputs[input_index]);
      _inputs[input_index] = nullptr;
      _seen--;
    }
  }

  bool maybe_check() {
    if (_seen < _inputs.size()) {
      return true;
    }

    if (!storage_groups_unchanged()) {
      return false;
    }

    if (_track_storages) {
      // Inputs on distinct storages can't overlap. Distinctness depends only
      // on the pointers, so skip the sort when they match the last distinct
      // set, as they do when the same tensors are passed every call.
      if (_storages == _distinct_storages) {
        return true;
      }
      if (std::find(_storages.begin(), _storages.end(), nullptr) ==
          _storages.end()) {
        auto sorted = _storages;
        std::sort(sorted.begin(), sorted.end(), std::less<>{});
        if (std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) {
          _distinct_storages = _storages;
          return true;
        }
      }
      if (auto disjoint = try_check_disjoint()) {
        return *disjoint;
      }
    }

    std::vector<Tensor> tensors;
    std::vector<int64_t> tensor_positions;
    tensors.reserve(_inputs.size());
    tensor_positions.reserve(_inputs.size());
    for (const auto i : c10::irange(_inputs.size())) {
      auto* obj = _inputs[i];
      TORCH_CHECK(obj != nullptr);
      if (THPVariable_CheckExact(obj) || THPVariable_Check(obj)) {
        tensors.push_back(THPVariable_Unpack(obj));
        tensor_positions.push_back(static_cast<int64_t>(i));
      }
    }

    auto partition = compute_overlapping_tensor_groups<StaticMeta>(tensors);
    for (auto& group : partition) {
      for (auto& index : group) {
        index = tensor_positions[index];
      }
    }
    return partition == _expected_partition;
  }

 private:
  // Runs while the input is still in cache from its other guards, so the
  // common case, all inputs on distinct storages, needs no pass over the
  // inputs at the end. Inputs the fast path can't handle record nullptr.
  void track_storage(PyObject* obj, size_t input_index) {
    const c10::StorageImpl* storage = nullptr;
    if (THPVariable_CheckExact(obj)) {
      const auto& tensor = THPVariable_Unpack(obj);
      if (has_plain_static_metadata(tensor)) {
        storage = tensor.unsafeGetTensorImpl()
                      ->unsafe_storage()
                      .unsafeGetStorageImpl();
      }
    }
    _storages[input_index] = storage;
  }

  std::optional<bool> try_check_disjoint() const {
    // Check all inputs before allocating scratch space. The generic type
    // check can invoke __class__, so leave it to the fallback.
    for (auto* obj : _inputs) {
      TORCH_CHECK(obj != nullptr);
      if (!THPVariable_CheckExact(obj)) {
        return std::nullopt;
      }
      const auto& tensor = THPVariable_Unpack(obj);
      if (!has_plain_static_metadata(tensor)) {
        return std::nullopt;
      }
      if (!tensor.unsafeGetTensorImpl()
               ->unsafe_storage()
               .unsafeGetStorageImpl()) {
        return std::nullopt;
      }
    }

    struct StorageInput {
      const c10::StorageImpl* storage;
      size_t index;
      const Tensor* tensor;
    };

    // The guard holds the Python owners until reset.
    std::vector<StorageInput> inputs;
    inputs.reserve(_inputs.size());
    for (const auto i : c10::irange(_inputs.size())) {
      const auto& tensor = THPVariable_Unpack(_inputs[i]);
      const auto* storage =
          tensor.unsafeGetTensorImpl()->unsafe_storage().unsafeGetStorageImpl();
      inputs.push_back({storage, i, &tensor});
    }
    // Keep the original pair order within each storage for the fallback.
    std::sort(inputs.begin(), inputs.end(), [](const auto& a, const auto& b) {
      return a.storage == b.storage
          ? a.index < b.index
          : std::less<const c10::StorageImpl*>{}(a.storage, b.storage);
    });

    // An empty partition only requires detecting the first overlapping pair.
    c10::SmallVector<TensorStorageRange, 16> ranges;
    for (size_t end = 0; end < inputs.size();) {
      const auto begin = end++;
      while (end < inputs.size() &&
             inputs[end].storage == inputs[begin].storage) {
        ++end;
      }
      const auto size = end - begin;
      if (size == 1) {
        continue;
      }
      const auto get_tensor = [&](size_t i) -> const Tensor& {
        return *inputs[begin + i].tensor;
      };
      if (size >= kMinStorageRangeSortSize) {
        if (try_get_sorted_contiguous_ranges(size, get_tensor, ranges)) {
          for (const auto i : c10::irange(1, size)) {
            if (ranges[i].begin < ranges[i - 1].end) {
              return false;
            }
          }
          continue;
        }
        if (auto disjoint = try_check_disjoint_row_tiles(size, get_tensor)) {
          if (!*disjoint) {
            return false;
          }
          continue;
        }
        // compute_overlapping_tensor_groups sweeps large buckets that the
        // fast paths can't prove disjoint.
        return std::nullopt;
      }

      for (const auto i : c10::irange(size)) {
        for (const auto j : c10::irange(i)) {
          if (!tensors_definitely_do_not_overlap<StaticMeta>(
                  get_tensor(i), get_tensor(j))) {
            return false;
          }
        }
      }
    }
    return true;
  }

  // AOTAutograd rebuilds the views of a storage from one synthetic base, so
  // inputs that shared a storage at compile time must still share one. A view
  // moved onto another storage changes the partition only if it overlaps
  // something there, which the partition check catches.
  bool storage_groups_unchanged() const {
    for (const auto& group : _expected_storage_groups) {
      const c10::StorageImpl* storage = nullptr;
      for (const auto k : c10::irange(group.size())) {
        auto* obj = _inputs[group[k]];
        if (!THPVariable_CheckExact(obj) && !THPVariable_Check(obj)) {
          return false;
        }
        const auto* impl = THPVariable_Unpack(obj)
                               .unsafeGetTensorImpl()
                               ->unsafe_storage()
                               .unsafeGetStorageImpl();
        if (k == 0) {
          storage = impl;
        } else if (impl != storage) {
          return false;
        }
      }
    }
    return true;
  }

  std::vector<std::vector<int64_t>> _expected_partition;
  std::vector<std::vector<int64_t>> _expected_storage_groups;
  std::vector<PyObject*> _inputs;
  size_t _seen{0};

  const bool _track_storages;
  std::vector<const c10::StorageImpl*> _storages;
  std::vector<const c10::StorageImpl*> _distinct_storages;
};

class STORAGE_OVERLAP_PARTITION : public RelationalGuard {
 public:
  STORAGE_OVERLAP_PARTITION(
      RootGuardManager* root_guard_manager,
      size_t input_index,
      std::shared_ptr<StorageOverlapPartitionChecker> checker,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _input_index(input_index),
        _checker(std::move(checker)) {}

  bool check_nopybind(PyObject* value) override {
    _checker->add(value, _input_index);
    return _checker->maybe_check();
  }

  void reset_state() final {
    _checker->reset(_input_index);
  }

  const void* group_identity() const override {
    return _checker.get();
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

 private:
  size_t _input_index;
  std::shared_ptr<StorageOverlapPartitionChecker> _checker;
};

/**
 * Symbolic Shape Guard.
 */
class SYMBOLIC_SHAPE_GUARD : public RelationalGuard {
 public:
  SYMBOLIC_SHAPE_GUARD(
      RootGuardManager* root_guard_manager,
      py::int_ nargs_int,
      py::int_ nargs_float,
      py::int_ py_addr,
      py::object py_addr_keep_alive,
      py::object verbose_code_parts,
      py::object user_stack)
      : RelationalGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _py_addr_keep_alive(std::move(py_addr_keep_alive)) {
    _nargs_int = PyLong_AsSize_t(nargs_int.ptr());
    _nargs_float = PyLong_AsSize_t(nargs_float.ptr());
    _nargs = _nargs_int + _nargs_float;
    TORCH_CHECK_VALUE(
        !PyErr_Occurred(),
        "SYMBOLIC_SHAPE_GUARD expected a non-negative number of arguments.");
    uintptr_t addr = PyLong_AsUnsignedLongLong(py_addr.ptr());
    TORCH_CHECK_VALUE(
        !PyErr_Occurred(),
        "SYMBOLIC_SHAPE_GUARD expected an address to a C function.");
    _guard_check_fn = reinterpret_cast<int8_t (*)(int64_t*, double*)>(addr);
    _args_int = std::vector<int64_t>(_nargs_int);
    _args_float = std::vector<double>(_nargs_float);
  }

  SYMBOLIC_SHAPE_GUARD(
      RootGuardManager* root,
      const SYMBOLIC_SHAPE_GUARD& other)
      : RelationalGuard(
            root,
            other.verbose_code_parts(),
            other.get_user_stack()),
        _py_addr_keep_alive(other._py_addr_keep_alive),
        _nargs_float(other._nargs_float),
        _nargs_int(other._nargs_int),
        _nargs(other._nargs),
        _args_int(_nargs_int),
        _args_float(_nargs_float),
        _guard_check_fn(other._guard_check_fn) {}

  bool check_nopybind(PyObject* value) override {
    // We know that these arguments came from
    // IndexedSource(TensorPropertyGuard) and therefore no need to check that
    // the value is a Tuple[int, int].
    PyObject* py_idx = PyTuple_GET_ITEM(value, 0);
    PyObject* py_val = PyTuple_GET_ITEM(value, 1);
    size_t iarg = PyLong_AsSize_t(py_idx);
    if (iarg < _nargs_int) {
      if (!PyLong_Check(py_val)) {
        return false;
      }
      _args_int[iarg] = PyLong_AsLongLong(py_val);
    } else {
      if (!PyFloat_Check(py_val)) {
        return false;
      }
      _args_float[iarg - _nargs_int] = PyFloat_AS_DOUBLE(py_val);
    }
    _args_seen++;

    if (_args_seen == _nargs) {
      _args_seen = 0;
      return _guard_check_fn(_args_int.data(), _args_float.data());
    } else {
      // We don't have all the values yet. Return true until we get all.
      return true;
    }
  }

  GuardDebugInfo check_verbose_nopybind(PyObject* value) override {
    if (!PyTuple_Check(value)) {
      return GuardDebugInfo(false, "Non tuple found!", 0);
    } else if (PyTuple_Size(value) != 2) {
      return GuardDebugInfo(false, "Tuple of size not 2 found!", 0);
    } else {
      PyObject* py_idx = PyTuple_GET_ITEM(value, 0);
      PyObject* py_val = PyTuple_GET_ITEM(value, 1);
      if (!PyLong_Check(py_idx)) {
        return GuardDebugInfo(false, "Non integer index found!", 0);
      }
      size_t iarg = PyLong_AsSize_t(py_idx);
      if (iarg >= _nargs) {
        return GuardDebugInfo(false, "Index out of bounds!", 0);
      } else if (iarg < _nargs_int && !PyLong_Check(py_val)) {
        return GuardDebugInfo(false, "Non integer found!", 0);
      } else if (iarg >= _nargs_int && !PyFloat_Check(py_val)) {
        return GuardDebugInfo(false, "Non float found!", 0);
      }
    }
    bool result = check_nopybind(value);

    if (!result) {
      std::string msg = "\"Shape guard failed with values: ";
      for (auto v : _args_int) {
        msg += std::to_string(v) + ",";
      }
      for (auto v : _args_float) {
        msg += std::to_string(v) + ",";
      }
      msg.pop_back();
      msg += '"';
      auto msgs = py::list();
      for (auto code_part : verbose_code_parts()) {
        msgs.append(code_part);
      }
      msgs.append(msg);
      return GuardDebugInfo(false, msgs, 0);
    }
    return GuardDebugInfo(true, 1);
  }

  void reset_state() final {
    _args_seen = 0;
  }

  std::shared_ptr<RelationalGuard> clone(RootGuardManager* root) override;

 private:
  py::object _py_addr_keep_alive;
  size_t _args_seen{0}, _nargs_float, _nargs_int, _nargs;
  std::vector<int64_t> _args_int;
  std::vector<double> _args_float;
  std::function<int8_t(int64_t*, double*)> _guard_check_fn;
};

// DIMENSION_DYNAMIC_MARKING_GUARD: A unified C++ guard for all dimension
// marking attributes set by mark_dynamic, mark_static, mark_unbacked, and
// maybe_mark_dynamic. Instead of installing separate Python lambda guards for
// each marking attribute on every input tensor, this guard consolidates all
// checks into a single C++ call — eliminating Python interpreter round-trips
// on the hot path.
//
// The guard receives three categories of compile-time marking info:
//   - expected_attrs: attributes present at compile time (runtime markings
//     must be a SUBSET of compiled markings; absent at runtime means
//     "unspecified = don't care", passes). Subset semantics mean marking APIs
//     express additive constraints — mark_dynamic(x, [0]) means "ensure dim 0
//     is dynamic", not "only dim 0 is dynamic".
//   - absent_attrs: attributes absent at compile time (must remain absent)
//   - dependent_attrs: attributes gated on another attribute (e.g.,
//     _dynamo_shape_ids is only checked when _dynamo_unbacked_indices exists)
//
// Optimization 1: When we compile with a tensor that has no
// _has_dynamo_dim_marking (the common case — the vast majority of tensors),
// the guard only checks whether _has_dynamo_dim_marking is absent at runtime.
// If absent, the guard passes with a single PyObject_HasAttr call — instead
// of checking 4+ individual attributes. If present, the user added markings
// at runtime that weren't there at compile time, so we recompile.
//
// Optimization 2: When we compile with a tensor that has markings
// (_has_dynamo_dim_marking present), but the runtime tensor does not have
// _has_dynamo_dim_marking, the guard passes immediately — "unspecified =
// don't care" means the runtime tensor is happy to reuse whatever compiled
// graph is available, skipping all detailed attribute checks.
//
// See [Note: Dimension Marking Guards] in torch/_dynamo/guards.py.

class DIMENSION_DYNAMIC_MARKING_GUARD : public LeafGuard {
 public:
  // expected_attrs: dict {attr_name: expected_value} - attrs present at compile
  //   time. Runtime: if attr present -> runtime must be subset; if absent ->
  //   pass.
  // absent_attrs: list of attr_name strings - attrs absent at compile time.
  //   Runtime: must NOT have attr.
  // dependent_attrs: dict {attr_name: (expected_value, gate_attr_name)} -
  //   checked only when gate attribute is present on runtime tensor.
  DIMENSION_DYNAMIC_MARKING_GUARD(
      RootGuardManager* root_guard_manager,
      py::dict expected_attrs,
      py::list absent_attrs,
      py::dict dependent_attrs,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {
    // Pre-intern all attribute name strings for fast lookup on hot path.
    for (auto& item : expected_attrs) {
      PyObject* key = THPUtils_internString(py::cast<std::string>(item.first));
      _expected_attrs.emplace_back(
          key, py::reinterpret_borrow<py::object>(item.second));
    }
    for (auto& item : absent_attrs) {
      PyObject* key = THPUtils_internString(py::cast<std::string>(item));
      _absent_attrs.emplace_back(key);
    }
    for (auto& item : dependent_attrs) {
      py::tuple val = py::cast<py::tuple>(item.second);
      PyObject* attr_key =
          THPUtils_internString(py::cast<std::string>(item.first));
      PyObject* gate_key = THPUtils_internString(py::cast<std::string>(val[1]));
      _dependent_attrs.emplace_back(
          attr_key, py::reinterpret_borrow<py::object>(val[0]), gate_key);
    }
    // Fast path: when compiled without any markings (all absent, no expected
    // or dependent), we only need to check _has_dynamo_dim_marking.
    _all_absent = _expected_attrs.empty() && _dependent_attrs.empty();
  }

  bool check_nopybind(PyObject* value) override {
    // Fast path for the common case: tensor compiled without any markings.
    // Just check the single flag — if absent, no markings were added at
    // runtime either, so the guard passes. If present, recompile.
    if (_all_absent) {
      return !PyObject_HasAttr(value, has_marking_str());
    }

    // Compiled with markings. If runtime tensor has no markings at all,
    // that means "unspecified = don't care" — the guard passes.
    if (!PyObject_HasAttr(value, has_marking_str())) {
      return true;
    }

    // Both compiled and runtime have markings — need subset match.
    // Check expected attrs: if runtime has attr -> runtime must be a subset
    // of compiled (runtime asks for fewer-or-equal marked dims);
    // if runtime doesn't have attr -> pass (unspecified = don't care).
    for (auto& [attr_str, expected] : _expected_attrs) {
      PyObject* actual = PyObject_GetAttr(value, attr_str);
      if (actual == nullptr) {
        // PyObject_GetAttr sets an AttributeError when the attr is missing.
        // Clear it so the stale exception doesn't propagate to Python later.
        PyErr_Clear();
        continue; // absent = don't care
      }
      // Runtime markings must be a subset of compiled markings.
      // PyObject_CallMethodObjArgs calls actual.issubset(expected).
      PyObject* result = PyObject_CallMethodObjArgs(
          actual, issubset_str(), expected.ptr(), nullptr);
      Py_DECREF(actual);
      TORCH_INTERNAL_ASSERT(
          result != nullptr,
          "issubset call failed unexpectedly in DIMENSION_DYNAMIC_MARKING_GUARD");
      bool is_subset = PyObject_IsTrue(result);
      Py_DECREF(result);
      if (!is_subset)
        return false;
    }

    // Check absent attrs: runtime must NOT have these.
    for (auto& attr_str : _absent_attrs) {
      if (PyObject_HasAttr(value, attr_str)) {
        return false;
      }
    }

    // Check dependent attrs: only check if gate attr is present.
    for (auto& [attr_str, expected, gate_str] : _dependent_attrs) {
      if (!PyObject_HasAttr(value, gate_str)) {
        continue; // gate absent = don't care
      }
      PyObject* actual = PyObject_GetAttr(value, attr_str);
      if (actual == nullptr) {
        // PyObject_GetAttr sets an AttributeError when the attr is missing.
        // Clear it so the stale exception doesn't propagate to Python later.
        PyErr_Clear();
        // Runtime has gate but not the dependent attr.
        // expected could be None (compile-time also didn't have it) -> pass.
        // expected could be non-None -> fail.
        if (expected.is_none()) {
          continue;
        }
        return false;
      }
      bool match = py_equals(actual, expected.ptr(), /*false_on_error=*/false);
      Py_DECREF(actual);
      if (!match)
        return false;
    }

    return true;
  }

  GuardDebugInfo check_verbose_nopybind(PyObject* value) override {
    // Fast path: no markings at compile time.
    if (_all_absent) {
      if (PyObject_HasAttr(value, has_marking_str())) {
        return GuardDebugInfo(
            false,
            "_has_dynamo_dim_marking is present on runtime tensor but was "
            "absent at compile time",
            0);
      }
      return GuardDebugInfo(true, 0);
    }

    // Compiled with markings, runtime has none -> pass (unspecified = don't
    // care).
    if (!PyObject_HasAttr(value, has_marking_str())) {
      return GuardDebugInfo(true, 0);
    }

    // Both have markings — check expected attrs (subset match)
    for (auto& [attr_str, expected] : _expected_attrs) {
      PyObject* actual = PyObject_GetAttr(value, attr_str);
      if (actual == nullptr) {
        // PyObject_GetAttr sets an AttributeError when the attr is missing.
        // Clear it so the stale exception doesn't propagate to Python later.
        PyErr_Clear();
        continue;
      }
      // Runtime markings must be a subset of compiled markings.
      PyObject* result = PyObject_CallMethodObjArgs(
          actual, issubset_str(), expected.ptr(), nullptr);
      TORCH_INTERNAL_ASSERT(
          result != nullptr,
          "issubset call failed unexpectedly in DIMENSION_DYNAMIC_MARKING_GUARD");
      bool is_subset = PyObject_IsTrue(result);
      Py_DECREF(result);
      if (!is_subset) {
        std::string attr_name = PyUnicode_AsUTF8(attr_str);
        std::string actual_str =
            py::repr(py::reinterpret_borrow<py::object>(actual))
                .cast<std::string>();
        Py_DECREF(actual);
        return GuardDebugInfo(
            false,
            attr_name + " not a subset: runtime " + actual_str +
                " is not a subset of compiled " +
                py::repr(expected).cast<std::string>(),
            0);
      }
      Py_DECREF(actual);
    }

    // Check absent attrs
    for (auto& attr_str : _absent_attrs) {
      if (PyObject_HasAttr(value, attr_str)) {
        std::string attr_name = PyUnicode_AsUTF8(attr_str);
        return GuardDebugInfo(
            false,
            attr_name + " should be absent but is present on runtime tensor",
            0);
      }
    }

    // Check dependent attrs
    for (auto& [attr_str, expected, gate_str] : _dependent_attrs) {
      if (!PyObject_HasAttr(value, gate_str)) {
        continue;
      }
      PyObject* actual = PyObject_GetAttr(value, attr_str);
      if (actual == nullptr) {
        // PyObject_GetAttr sets an AttributeError when the attr is missing.
        // Clear it so the stale exception doesn't propagate to Python later.
        PyErr_Clear();
        if (!expected.is_none()) {
          std::string attr_name = PyUnicode_AsUTF8(attr_str);
          return GuardDebugInfo(
              false,
              attr_name + " expected " +
                  py::repr(expected).cast<std::string>() +
                  " but attribute is absent on runtime tensor",
              0);
        }
        continue;
      }
      bool match = py_equals(actual, expected.ptr(), /*false_on_error=*/false);
      if (!match) {
        std::string attr_name = PyUnicode_AsUTF8(attr_str);
        Py_DECREF(actual);
        return GuardDebugInfo(
            false,
            attr_name + " mismatch: expected " +
                py::repr(expected).cast<std::string>(),
            0);
      }
      Py_DECREF(actual);
    }

    return GuardDebugInfo(true, 0);
  }

 private:
  // Pre-interned attr names + expected values
  std::vector<std::pair<PyObject*, py::object>> _expected_attrs;
  std::vector<PyObject*> _absent_attrs;
  // (attr_name, expected_value, gate_attr_name)
  std::vector<std::tuple<PyObject*, py::object, PyObject*>> _dependent_attrs;
  // True when compiled without any markings (common case fast path).
  bool _all_absent;
  // Lazy-init interned strings. Must not intern at static init time because
  // the Python interpreter may not be active yet (causes segfault on load).
  static PyObject* has_marking_str() {
    static PyObject* s = THPUtils_internString("_has_dynamo_dim_marking");
    return s;
  }
  static PyObject* issubset_str() {
    static PyObject* s = THPUtils_internString("issubset");
    return s;
  }
};

class DICT_VERSION : public LeafGuard {
 public:
  DICT_VERSION(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {
    TORCH_CHECK_TYPE(PyDict_Check(value.ptr()), "DICT_VERSION expects a dict");
    _tag = get_dict_version_unchecked(value.ptr());
  }
  bool check_nopybind(PyObject* value) override { // borrowed ref
    return PyDict_Check(value) && get_dict_version_unchecked(value) == _tag;
  }

  // Saved dict version.
  uint64_t _tag;
};

// GuardManager can be a pointer to DictGuardManager, but at this point the
// compiler does not know that DictGuardManager is a derived class of
// GuardManager (no way to define inheritance relationships in forward
// declarations), so we forward declare a factory function and define it when
// both DictGuardManager and GuardManager are fully defined.
std::unique_ptr<GuardManager> make_guard_manager(
    RootGuardManager* root,
    std::string source,
    py::handle example_value,
    py::handle guard_manager_enum);

// Forward declarations for tag safe related helpers. All of these require some
// interaction between RootGuardManager and GuardManager. Since both of the
// classes are forward declared, we have to forward declare these helpers as
// well.
void start_recording_dict_pointers(
    RootGuardManager* root,
    GuardManager* tag_safe_root);
void stop_recording_dict_pointers(
    RootGuardManager* root,
    PyObject* value,
    bool result);
bool is_recording_dict_pointers(RootGuardManager* root);
void record_dict_pointer(RootGuardManager* root, PyObject* dict_pointer);
void record_tensor_pointer(RootGuardManager* root, PyObject* tensor_pointer);
void record_tensor_metadata(RootGuardManager* root, PyObject* tensor_pointer);
using RecordedDictTagGuard = std::pair<std::shared_ptr<LeafGuard>, PyObject*>;
void record_dict_tag_guard(
    RootGuardManager* root,
    const std::shared_ptr<LeafGuard>& guard,
    PyObject* dictionary);

GuardManager* clone_guard_manager(
    GuardManager* from,
    RootGuardManager* root,
    const py::function& clone_filter_fn);

void add_relational_guard_resetter_to_cloned_root(
    RootGuardManager* root,
    std::shared_ptr<RelationalGuard> guard);
std::shared_ptr<RelationalGuard> get_no_tensor_aliasing_guard(
    RootGuardManager* _root);
const LocalState& get_local_state(RootGuardManager* root);
// std::string get_compile_id(RootGuardManager* root);

struct WeakEntry {
  PyObject* wr; // weakref
  PyObject* cap; // capsule whose m_self is used by the callback
};

// Convert concrete sizes/strides to the optional<SymInt> vectors that
// TensorCheck expects.  All dimensions are treated as static (no nullopt).
inline std::vector<std::optional<c10::SymInt>> to_opt_symint(
    c10::IntArrayRef vals) {
  std::vector<std::optional<c10::SymInt>> out;
  out.reserve(vals.size());
  for (auto v : vals) {
    out.emplace_back(c10::SymInt(v));
  }
  return out;
}

// Build a TensorCheck that validates all concrete metadata (dispatch key,
// dtype, device, requires_grad, sizes, strides) for the dict-tag fast path.
inline TensorCheck make_tensor_check(
    const LocalState& state,
    const at::Tensor& tensor,
    bool device_index_is_current) {
  auto layout = tensor.layout();
  bool sparse = layout == c10::kSparseCsr || layout == c10::kSparseCsc ||
      layout == c10::kSparseBsc || layout == c10::kSparseBsr;
  // Sparse layouts don't support strides; use nullopt per dim so
  // TensorCheck skips stride comparison for each dimension.
  auto strides = sparse
      ? std::vector<std::optional<c10::SymInt>>(tensor.dim(), std::nullopt)
      : to_opt_symint(tensor.strides());
  return TensorCheck(
      state,
      /*pt=*/nullptr,
      tensor,
      tensor.key_set(),
      to_opt_symint(tensor.sizes()),
      std::move(strides),
      device_index_is_current);
}

// Mirrors _guard_device_index_is_current in torch/_dynamo/guards.py: under
// compile_on_one_rank an accelerator tensor's index is the compiling rank's and
// carries no information, so the snapshot has to compare against the runtime
// current device the way the TENSOR_MATCH leaf does. Pinning it here instead
// would let the unchanged-dict-tag fast path accept a tensor left behind on
// another device, which the leaf itself rejects.
inline bool coor_device_index_is_current(
    bool compile_on_one_rank,
    const at::Tensor& tensor) {
  if (!compile_on_one_rank) {
    return false;
  }
  auto acc = at::accelerator::getAccelerator(false);
  return acc.has_value() && tensor.device().type() == acc.value();
}

struct RecordedTensorMetadata {
  py::weakref tensor_weakref;
  TensorCheck check;
};

/**
 * Base class representing a pair of accessor and the associated guard
 * manager. The accessor defines how to access the child value from the
 * py::object given to the parent check function.
 *
 * GuardAccessors can be considered equivalent to name() method of Source
 * objects in guards.py. In python, name() method returns a str which we can
 * then eval in f_locals and f_globals to retrieve the actual py object.
 * GuardAccessor serves the same purpose. The minor difference is that
 * GuardManager is a tree structure, so a GuardAccessor just has to retrieve
 * the value in the next level in this tree and pass it to the child
 * GuardAccessor.
 *
 * GuardAccessor also owns the GuardManager associated with the retrieved
 * value from the GuardAccessor.
 */
class GuardAccessor {
 public:
  GuardAccessor(
      RootGuardManager* root,
      py::object accessor_key,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum);

  // Return by reference as GuardAccessor owns the GuardManager.
  std::unique_ptr<GuardManager>& get_guard_manager() {
    return _guard_manager;
  }

  bool matches_key(const py::handle& key) const {
    return _accessor_key.equal(key);
  }

  std::string get_source() {
    return _source;
  }

  // matches_dict_tag is used by the DictGetItemGuardAccessor to skip the guard
  // subtree on immutable dict getitems.
  virtual bool check_nopybind(PyObject* obj, bool matches_dict_tag = false) = 0;
  virtual bool check_nopybind(FrameLocalsMapping* map, bool matches_dict_tag) {
    // Could fallback to running check on the Python dict (lazily constructed)
    return check_nopybind((PyObject*)map->to_dict(), matches_dict_tag);
  }
  virtual GuardDebugInfo check_verbose_nopybind(PyObject* obj) = 0;
  virtual std::string repr() const = 0;

  virtual ~GuardAccessor() = default;

  // Cloning related functions
  GuardAccessor(GuardManager* guard_manager, GuardAccessor* from);

  virtual GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) = 0;

  void clone_visitor(GuardAccessor* to) {
    to->_source = this->_source;
    to->_accessor_key = this->_accessor_key;
  }

  template <typename DerivedGuardAccessor>
  GuardAccessor* clone_common(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) {
    GuardManager* cloned_mgr = clone_guard_manager(
        get_guard_manager().get(), cloned_root, clone_filter_fn);
    if (cloned_mgr == nullptr) {
      return nullptr;
    }
    DerivedGuardAccessor* cloned_accessor =
        new DerivedGuardAccessor(cloned_mgr, (DerivedGuardAccessor*)this);
    return cloned_accessor;
  }

 protected:
  // Guard manager corresponding to the retrieved value from the
  // GuardAccessor.
  std::unique_ptr<GuardManager> _guard_manager;
  // accessor key could be py::str for getattr, getitem or py::function for
  // lambda accessor. It is a py::object because we need to keep these accessor
  // keys alive.
  py::object _accessor_key;

  // A string that can be eval'd on f_locals or f_globals to access the variable
  // value. Only used for debugging.
  std::string _source;
};

/**
 * GuardManager encapsulates all the guards related to a particular
 * py::object. It is a tree structure and consists of 1) Leaf guards - Guards
 * that are run on the user given object 2) Accessors - Guard accessors (like
 * getattr, getitem) to access the next value in the tree hierarchy. Accessor
 * object also holds the child GuardManager.
 *
 * Lets look at an example to understand how it works.
 * class Pair:
 *     int x = 1;
 *     int y = 2;
 *
 * At compile time
 * >> guard_manager = GuardManager()
 * >> guard_manager.x.add_lambda_guard(
 *        lambda x: isinstance(x, Pair),
 *        lambda x: f"expected Pair, found {type(x)}"
 *    )
 * >> guard_manager.x.add_lambda_guard(lambda x: x == 1, lambda x: f"found
 * {x}, expected 1")
 * >> guard_manager.y.add_lambda_guard(lambda x: x == 2, lambda x: f"found
 * {x}, expected 2")
 *
 * At runtime
 * >> guard_manager.check(Pair())
 *
 * At compile time we build the tree structure. When we do `guard_manager.x`,
 * it creates an AttrGuardAccessorNode, initializes a child guard manager with
 * this accessor node, and adds it as a child. When we do
 * `guard_manager.x.add_lambda_guard`, we call add_lambda_guard on the newly
 * created guard manager and register a new leaf guard on it.
 *
 * At runtime, the accessor node has an important function of providing a way
 * to access the value for the child guard. In the above example,
 * guard_manager.x adds an AttrGuardAccessorNode with attr_name x. When check
 * function is called, parent GuardManager calls getattr(value, "x") on its
 * value passed to the check function to call the check function of the child
 * guard manager.
 *
 * Performance optimization for fail fast - An optimization for runtime here is
 * to sort the execution of child guards depending on the failure count.  This
 * ensures that we run the guards that are more prone to fail statistically
 * first. This can improve the cache lookup time when we have multiple cache
 * entries.
 */

class DictGetItemGuardAccessor;
class FrameLocalsGuardAccessor;

// NOLINTNEXTLINE(cppcoreguidelines-special-member-functions)
class GuardManager {
 public:
  GuardManager() = delete;
  GuardManager(RootGuardManager* root, std::string source)
      : _root(root), _source(std::move(source)) {}

  GuardManager(
      RootGuardManager* root,
      std::string source,
      py::handle example_value)
      : _root(root),
        _source(std::move(source)),
        _is_dict(py::isinstance<py::dict>(example_value)),
        _is_immutable(is_immutable_object(example_value)) {
    if (_is_dict) {
      _dict_tag = get_dict_version_unchecked(example_value.ptr());
    }
    py::object typ = py::type::of(example_value);
    py::object weakref_mod = py::module_::import("weakref");
    _weak_type = weakref_mod.attr("ref")(typ);
    py::object config_module = py::module_::import("torch._dynamo.config");
    _max_saved_pointers_for_recursive_dict_tags_check =
        config_module.attr("max_saved_pointers_for_recursive_dict_tags_check")
            .cast<uint64_t>();
  }

  GuardManager(const GuardManager& m) = delete;
  GuardManager& operator=(const GuardManager&) = delete;

  virtual ~GuardManager() {
    cleanup_tag_safe_entries();
    disable_recursive_dict_tag_optimization();
  }

  void cleanup_tag_safe_entries() {
    for (auto& e : _tag_safe_entries) {
      // unset the pycapsule to make it invalid. This ensures that the weakref
      // callback does not look into a dangling pointer.
      if (PyCapsule_IsValid(e.cap, "GuardManager*")) {
        PyCapsule_SetName(e.cap, "DeadGuardManager");
      }
      Py_DECREF(e.cap);
      Py_CLEAR(e.wr); // kills weakref (may remove callback)
    }
    _tag_safe_entries.clear();
  }

  RootGuardManager* get_root() {
    return _root;
  }

  std::string get_source() {
    return _source;
  }

  virtual void add_leaf_guard(std::shared_ptr<LeafGuard> leaf_guard) {
    record_leaf_guard_properties(leaf_guard);
    _leaf_guards.emplace_back(std::move(leaf_guard));
  }

 public:
  // relational guard helpers
  bool has_object_aliasing_guard() {
    return _has_object_aliasing_guard;
  }

  bool has_no_tensor_aliasing_guard() {
    return _has_no_tensor_aliasing_guard;
  }

  bool has_unoptimized_relational_guard() {
    return _has_unoptimized_relational_guard;
  }

 public:
  // type related helpers
  bool is_guarded_value_immutable() {
    return _is_immutable;
  }

  bool is_recursive_dict_tag_matching_disabled() {
    return _disable_dict_tag_matching;
  }

  py::object get_type_of_guarded_value() {
    if (!_weak_type || _weak_type.is_none()) {
      return py::type::of(py::none());
    }

    TORCH_CHECK_TYPE(
        PyCallable_Check(_weak_type.ptr()), "_weak_type is not callable");
    return _weak_type();
  }

 public:
  // tag safety related helpers
  // Seen docstring in guards.py ``find_tag_safe_roots`` for full context
  void mark_tag_safe() {
    _is_tag_safe = true;
  }

  void mark_tag_safe_root() {
    TORCH_CHECK(
        _is_tag_safe, "Marking a node tag_safe_root when its not tag safe");
    _is_tag_safe_root = true;
  }

  bool is_tag_safe() {
    return _is_tag_safe;
  }

  bool is_tag_safe_root() {
    return _is_tag_safe_root;
  }

 public:
  // tag safe optimizations
  void stash_dict_pointers(
      PyObject* value,
      std::vector<std::pair<PyObject*, uint64_t>> dict_pointers) {
    _dict_pointers[value] = dict_pointers;
  }

  void stash_tensor_pointers(
      PyObject* value,
      std::vector<py::weakref> tensor_pointers) {
    _tensor_pointers[value] = std::move(tensor_pointers);
  }

  void stash_tensor_metadata(
      PyObject* value,
      std::vector<RecordedTensorMetadata>&& tensor_metadata) {
    _tensor_metadata_pointers[value] = std::move(tensor_metadata);
  }

  void stash_dict_tag_guards(
      PyObject* value,
      std::vector<RecordedDictTagGuard>&& guards) {
    _dict_tag_guards[value] = std::move(guards);
  }

  void disable_recursive_dict_tag_optimization() {
    dict_to_guard_managers.withLock([&](DictToGuardManagersMap& map) {
      disable_recursive_dict_tag_optimization(map);
    });
  }

  // Caller must hold dict_to_guard_managers lock.
  void disable_recursive_dict_tag_optimization(DictToGuardManagersMap& map) {
    unwatch_all_saved_dict_pointers(map);
    _disable_dict_tag_matching = true;
  }

 public:
  // For cloning
  GuardManager(
      RootGuardManager* root,
      std::string source,
      bool is_dict,
      bool is_immutable,
      py::object weak_type)
      : _root(root),
        _source(std::move(source)),
        _is_dict(is_dict),
        _is_immutable(is_immutable),
        _weak_type(std::move(weak_type)) {}

  void clone_common(
      RootGuardManager* cloned_root,
      GuardManager* cloned_mgr,
      const py::function& clone_filter_fn) {
    cloned_mgr->_uses_dict_tag = _uses_dict_tag;
    for (const auto& guard : _leaf_guards) {
      auto cloned_guard = guard;
      if (auto relational = std::dynamic_pointer_cast<RelationalGuard>(guard)) {
        cloned_guard = relational->clone(cloned_root);
      }
      cloned_mgr->_leaf_guards.emplace_back(cloned_guard);
      // Clones do not own the root's dedicated tensor-alias replay guard.
      cloned_mgr->record_leaf_guard_properties(cloned_guard, /*is_clone=*/true);
      if (auto relational_guard =
              std::dynamic_pointer_cast<RelationalGuard>(cloned_guard)) {
        add_relational_guard_resetter_to_cloned_root(
            cloned_root, relational_guard);
      }
    }

    for (const auto& accessor : _accessors) {
      GuardAccessor* cloned_accessor =
          accessor->clone(cloned_root, clone_filter_fn);
      if (cloned_accessor != nullptr) {
        cloned_mgr->_accessors.emplace_back(
            std::unique_ptr<GuardAccessor>(cloned_accessor));
      }
    }
  }

  virtual GuardManager* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) {
    if (!py::cast<bool>(clone_filter_fn(this))) {
      return nullptr;
    }
    GuardManager* cloned_mgr = new GuardManager(
        cloned_root, _source, _is_dict, _is_immutable, _weak_type);
    if (is_tag_safe()) {
      cloned_mgr->mark_tag_safe();
      if (is_tag_safe_root()) {
        cloned_mgr->mark_tag_safe_root();
      }
    }
    clone_common(cloned_root, cloned_mgr, clone_filter_fn);
    return cloned_mgr;
  }

  /**
   * Adds a new guard manager with appropriate Accessor. If the accessor is
   * already present, we just return the guard manager.
   */
  template <typename GuardAccessorT>
  GuardManager* get_child_manager(
      const py::object& accessor_key,
      const std::string& source,
      py::handle example_value,
      py::handle guard_manager_enum) {
    // accessor_key type depends on the GuardAccessorT
    // for example for GetAttrGuardAccessor - py::str name

    // Return the manager if the guard accessor exists
    for (const auto& accessor : _accessors) {
      if (accessor->matches_key(accessor_key) &&
          source == accessor->get_source()) {
        return accessor->get_guard_manager().get();
      }
    }

    // Only dictionary item and frame-local lookups consume matches_dict_tag.
    if constexpr (
        std::is_same_v<GuardAccessorT, DictGetItemGuardAccessor> ||
        std::is_same_v<GuardAccessorT, FrameLocalsGuardAccessor>) {
      _uses_dict_tag = _is_dict;
    }
    // Construct a new guard accessor
    _accessors.emplace_back(std::make_unique<GuardAccessorT>(
        _root,
        std::move(accessor_key),
        source,
        example_value,
        guard_manager_enum));
    return _accessors.back()->get_guard_manager().get();
  }

  // Runs the leaf guards check and then child managers check function.
  //
  // NB: There is some code DUPLICATION between this and check_verbose
  // function. This is intentional. check function is in the hot path and is
  // kept very simple. The purpose of check_verbose function is to get guard
  // failure reasoning to understand recompilations. check_verbose function
  // does not change the state of the guard, e.g., it does not shuffle the
  // guards and does not change the fail count. For simplicity, we duplicate
  // the code here.
  template <typename T>
  bool check_nopybind_template(T* value) { // borrowed ref

    if (!this->check_leaf_guards_nopybind(value)) {
      return false;
    }

    return this->check_accessors_nopybind(value);
  }

  bool check_dict_pointer_tags(PyObject* value) {
    if (_dict_callback_installed) {
      // This means that for 3.12+, there are callbacks watching dict pointers.
      return true;
    }
    for (auto& kv : _dict_pointers[value]) {
      PyObject* dict_pointer = kv.first;
      uint64_t old_tag = kv.second;
      uint64_t new_tag = get_dict_version_unchecked(dict_pointer);
      if (old_tag != new_tag) {
        return false;
      }
    }
    return true;
  }

  bool check_tensor_metadata_fast(PyObject* value) {
    auto it = _tensor_metadata_pointers.find(value);
    if (it == _tensor_metadata_pointers.end()) {
      return true;
    }
    for (auto& recorded_tensor : it->second) {
      PyObject* tensor_ptr = nullptr;
      if (PyWeakref_GetRef(recorded_tensor.tensor_weakref.ptr(), &tensor_ptr) ==
          0) {
        _disable_dict_tag_matching = true;
        return false;
      }
      bool ok = THPVariable_Check(tensor_ptr) &&
          recorded_tensor.check.check(
              get_local_state(_root), THPVariable_Unpack(tensor_ptr));
      Py_DECREF(tensor_ptr);
      if (!ok) {
        return false;
      }
    }
    return true;
  }

  std::optional<bool> check_no_tensor_aliasing_guards_fast(PyObject* value) {
    auto it = _tensor_pointers.find(value);
    if (it == _tensor_pointers.end() || it->second.empty()) {
      return true;
    }
    std::shared_ptr<RelationalGuard> no_tensor_aliasing_guard =
        get_no_tensor_aliasing_guard(_root);
    if (no_tensor_aliasing_guard == nullptr) {
      // Cloned roots do not own this guard. Tell the caller that the fast path
      // is unavailable so it can fall back to the full recursive check.
      return std::nullopt;
    }
    for (auto& tensor_weakref : it->second) {
      PyObject* tensor_ptr = nullptr;
      if (PyWeakref_GetRef(tensor_weakref.ptr(), &tensor_ptr) == 0) {
        _disable_dict_tag_matching = true;
        return false;
      }
      bool ok = no_tensor_aliasing_guard->check_nopybind(tensor_ptr);
      Py_DECREF(tensor_ptr);
      if (!ok) {
        return false;
      }
    }
    return true;
  }

  bool check_dict_tag_guards_fast(PyObject* value) {
    auto it = _dict_tag_guards.find(value);
    if (it != _dict_tag_guards.end()) {
      for (auto& [guard, dictionary] : it->second) {
        if (!guard->check_nopybind(dictionary)) {
          return false;
        }
      }
    }
    return true;
  }

  virtual bool check_nopybind(PyObject* value) {
    // -----------------------------------------------------------------------------
    // Recursive Dict‑Tag Matching
    // -----------------------------------------------------------------------------
    // The GuardManager implements recursive dictionary‑tag matching.
    // During compilation we pre‑compute every `tag_safe_node` and its
    // corresponding `tag_safe_root` (see `find_tag_safe_nodes` in guards.py).
    // These annotations allow the runtime to validate large subtrees with a
    // single, cheap check.
    //
    // Key idea
    // --------
    // For a `tag_safe_root`, the input pointer called `value`, the object the
    // guard is inspecting, serves as a proxy for the entire nested dictionary
    // structure beneath that node.  If this `value` pointer is one we have
    // already recorded, then verifying each dictionary’s tag plus the cached
    // tensor metadata is sufficient to prove that nothing inside the subtree
    // has changed.
    //
    // Runtime flow
    // -------------
    // 1) Previously‑seen `value` pointer
    //    • Look up the current `value` pointer in our cache.
    //    • If found, perform a recursive tag comparison on the cached subtree
    //      and revalidate recorded tensor metadata.
    //      All checks passing means guard passes with no further traversal.
    //
    // 2) First‑time `value` pointer
    //    • Enter recording mode; walk the subtree, each tag safe root collects
    //      dict tag, and cache the new `value` pointer.
    //    • Future executions with this pointer now hit the fast path above.
    //
    // 3) Supporting multiple pointers
    //    • We deliberately cache a bounded number of distinct `value` pointers
    //      to enable regional compilation. Compiling one transformer layer and
    //      reusing it for many identical layers in an LLM requires saving
    //      multiple `value` pointers. This is done by storing `value` pointers
    //      in a dictionary.
    //    • A small fixed cap prevents unbounded growth of the cache.
    //
    // 4) Weak‑reference safety
    //    • Each cached `value` pointer is stored as a weak reference with a
    //      callback.  When the underlying Python object is garbage‑collected,
    //      the callback automatically disables dict‑tag matching for the
    //      entire guard manager.
    //    • This guards against aliasing bugs: CPython can recycle a freed
    //      memory address, so a new object might otherwise appear to match an
    //      old pointer.
    //
    // 5) Guard failure
    //    • If a tag check ever fails for this root, we conservatively disable
    //      dict‑tag matching for that node. In the common case, failures are
    //      rare, so the optimization remains effective.
    //
    // Result
    // ------
    // This strategy shrinks guard‑evaluation overhead to recursive dict tag
    // matching, instead of a full recursive value check on every invocation,
    // yielding significant speed‑ups in torch.compile’s Guard Tree.
    // -----------------------------------------------------------------------------
    bool is_recording = false;
    if (!_disable_dict_tag_matching) {
      if (_is_tag_safe_root) {
        // Check if the `value` object was recorded earlier
        if (_dict_pointers.contains(value)) {
          // Check for fast path
          // if (is_weakref_valid(value) && check_dict_pointer_tags(value)) {
          if (check_dict_pointer_tags(value) &&
              check_tensor_metadata_fast(value)) {
            std::optional<bool> no_tensor_aliasing_result =
                check_no_tensor_aliasing_guards_fast(value);
            if (no_tensor_aliasing_result.has_value()) {
              if (*no_tensor_aliasing_result &&
                  check_dict_tag_guards_fast(value)) {
                return true;
              }
              _disable_dict_tag_matching = true;
              return false;
            }
          }
          // Something changed, very likely the dict tag checking will fail in
          // future. So disable the recursive tag matching.
          _disable_dict_tag_matching = true;
        } else if (
            _dict_pointers.size() ==
            _max_saved_pointers_for_recursive_dict_tags_check) {
          // Bound the cache size. If there are too many new `value` pointers to
          // be recorded, it is a sign that dict tag matching will never
          // succeed.
          _disable_dict_tag_matching = true;
        } else {
          // Start the recording
          start_recording_dict_pointers(_root, this);
          is_recording = true;
        }
      } else if (_is_tag_safe && is_recording_dict_pointers(_root)) {
        // This is a tag safe node, record the dict pointer
        if (_is_dict) {
          record_dict_pointer(_root, value);
        } else if (_has_no_tensor_aliasing_guard) {
          record_tensor_pointer(_root, value);
        }
        // Dict tags do not capture linked order. Replay these leaves on tag
        // hits.
        for (const auto& guard : _dict_tag_replay_guards) {
          record_dict_tag_guard(_root, guard, value);
        }
        // Tensor metadata can mutate in-place without changing dict tags.
        if (_is_immutable && THPVariable_Check(value)) {
          record_tensor_metadata(_root, value);
        }
      }
    }

    bool result = check_nopybind_template(value);

    if (is_recording) {
      stop_recording_dict_pointers(_root, value, result);
      if (result) {
        // something bad happened, disable the dict tag optimization
        TORCH_CHECK(
            register_weakref_callback(value),
            "Could not register a callback for recursive dict tag optimization");
#if IS_PYTHON_3_12_PLUS
        // Ideally we don't need to even register a weakref callback for value.
        // But it does not hurt to be more cautious
        _dict_callback_installed = watch_dict_pointers(value);
#endif
      }
    }
    if (!result) {
      _disable_dict_tag_matching = true;
    }
    return result;
  }

  static PyObject* disable_dict_tag_matching_callback(
      PyObject* self_capsule,
      PyObject* weakref) {
    if (!PyCapsule_IsValid(self_capsule, "GuardManager*")) {
      Py_RETURN_NONE;
    }
    GuardManager* guard_manager = static_cast<GuardManager*>(
        PyCapsule_GetPointer(self_capsule, "GuardManager*"));
    if (guard_manager) {
      guard_manager->disable_recursive_dict_tag_optimization();
    }
    Py_RETURN_NONE;
  }

  bool register_weakref_callback(PyObject* target) {
    // Store a weakref on value PyObject, and register a callback which
    // disables the dict tag optimization if value PyObject gets
    // deallocated. This guards against aliasing bugs: CPython can recycle a
    // freed memory address, so a new object might otherwise appear to match
    // an old pointer.

    // Implementation note - Create a capsule object that will be passed on to
    // the weakref callback.  The capsule wraps the ``this`` GuardManager
    // object, so that we can access the C++ object and set
    // _disable_dict_tag_matching member in the callback.

    // Alternatively, we could have checked that the weakref is valid at
    // runtime. But that would increase latency on the hot path. So we opted for
    // the callback option.
    PyObject* capsule =
        PyCapsule_New(this, "GuardManager*", nullptr); // new reference
    if (!capsule) {
      PyErr_Clear();
      return false;
    }

    static PyMethodDef cb_def = {
        "_guard_manager_gc_callback", // name (unused)
        &GuardManager::disable_dict_tag_matching_callback,
        METH_O,
        "internal weakref callback"};

    PyObject* py_cb = PyCFunction_New(&cb_def, capsule);
    Py_DECREF(capsule); // py_cb holds the capsule object
    if (!py_cb) {
      PyErr_Clear();
      return false;
    }

    PyObject* wr = PyWeakref_NewRef(target, py_cb); // new ref
    Py_DECREF(py_cb); // weakref holds py_cb ref

    if (wr == nullptr) {
      PyErr_Clear();
      return false;
    }
    // These will be decrefed in destructor
    Py_INCREF(capsule);
    _tag_safe_entries.push_back({wr, capsule});
    return true;
  }

  bool watch_dict_pointers(PyObject* value) {
#if IS_PYTHON_3_12_PLUS
    // -----------------------------------------------------------------------------
    // CPython 3.12 dict-watcher integration
    // -----------------------------------------------------------------------------
    //
    // We register a single watcher on all every dictionary pointer recorded by
    // a tag-safe root.  The watcher callback fires *once* for any structural
    // change to those dictionaries
    //
    // Fast-path benefit
    // -----------------
    // In steady state we no longer need to iterate over the recorded
    // dictionaries and compare their `ma_version_tag`s (the
    // “are-tags-unchanged” loop that used to dominate the fast-path guard
    // evaluation).  The presence of an *active watcher* is itself a guarantee
    // that none of the dicts has mutated; if one **does** mutate, the callback
    // simply flips `_disable_dict_tag_matching = true`, causing the next guard
    // evaluation to skip the recursive-dict-tag optimisation entirely.
    for (auto& kv : _dict_pointers[value]) {
      PyObject* dict_pointer = kv.first;
      int rc = PyDict_Watch(dict_recursive_tag_watcher_id, dict_pointer);
      if (rc != 0) {
        PyErr_Clear();
        return false;
      }
      dict_to_guard_managers.withLock([&](DictToGuardManagersMap& map) {
        map[dict_pointer].push_back(this);
      });
    }
#endif
    return true;
  }

  // Caller must hold dict_to_guard_managers lock.
  //
  // This function does two things; they must be gated differently.
  //
  // 1) Map cleanup: remove `this` from `map[dict]` for every dict this
  //    manager watched. Must always run -- including when
  //    `_disable_dict_tag_matching` is already true -- otherwise a later
  //    watch callback on a still-live dict would dereference the freed
  //    manager (heap-use-after-free at the `_disable_dict_tag_matching`
  //    read in this function).
  //
  // 2) PyDict_Unwatch + erase of the dict-keyed map entry: only safe
  //    when the dict pointer is still alive. The watch callback sets
  //    `_disable_dict_tag_matching = true` on every event, including
  //    `PyDict_EVENT_DEALLOCATED`. Once the flag is set, dict pointers
  //    in our map may have been freed, so PyDict_Unwatch on them would
  //    crash. When the flag is true, the dict's eventual deallocation
  //    will tear down the watch automatically; skipping PyDict_Unwatch
  //    here only loses an early-cleanup optimisation.
  void unwatch_all_saved_dict_pointers(DictToGuardManagersMap& map) {
#if IS_PYTHON_3_12_PLUS
    for (auto& value_stashed_pointers : _dict_pointers) {
      auto stashed_pointers = value_stashed_pointers.second;

      for (auto& stashed_pointer : stashed_pointers) {
        PyObject* dict_pointer = stashed_pointer.first;
        auto& managers = map[dict_pointer];

        // (1) Always: remove this manager from the per-dict list.
        auto it = std::find(managers.begin(), managers.end(), this);
        if (it != managers.end()) {
          managers.erase(it);
        }

        // (2) Only when the dict is still guaranteed alive: unwatch and
        // erase the now-empty map entry. The map.erase below invalidates
        // the `managers` reference, so it must be the last use.
        if (!_disable_dict_tag_matching && managers.empty()) {
          PyDict_Unwatch(dict_recursive_tag_watcher_id, dict_pointer);
          map.erase(dict_pointer);
        }
      }
    }
#endif
  }

  virtual bool check_nopybind(FrameLocalsMapping* value) {
    return check_nopybind_template(value);
  }

  template <typename T>
  bool check_leaf_guards_nopybind(T* value) {
    // Iterate over leaf guards
    for (const auto& guard : _leaf_guards) {
      if (!guard->check_nopybind(value)) { // early exit
        _fail_count += 1;
        // no need of sorting, just return.
        return false;
      }
    }

    return true;
  }

  template <typename T>
  bool check_accessors_nopybind(T* value) {
    bool matches_dict_tag = false;
    uint64_t new_tag = 0;
    if constexpr (std::is_same_v<T, PyObject>) {
      if (_uses_dict_tag) {
        // Check if the dict tag matches. If it does, propagate to the child
        // accessors. This will pass to the child manager via
        // DictGetItemGuardManager.
        // Relational Guards need to keep state, so do not send matches_dict_tag
        // to avoid early exits when dict_tag matches and the object is
        // immutable.
        new_tag = get_dict_version_unchecked(value);
        matches_dict_tag = (new_tag == _dict_tag);
      }
    }

    // Iterate over accessors.
    bool result = true;
    bool failed_on_first = true;
    for (const auto& accessor : _accessors) {
      if (!accessor->check_nopybind(value, matches_dict_tag)) { // early exit
        _fail_count += 1;
        result = false;
        // need to sort, so break the loop.
        break;
      }
      failed_on_first = false;
    }

    // failed_on_first is just an optimization to avoid sorting if we are
    // failing on the first accessor itself. This is helpful when we have
    // already sorted the guards once, and don't need to sort again.
    if (!result && !failed_on_first) {
      // Inplace sort the child guards by fail count. This moves the guard
      // with higher fail count earlier in the queue, and enables fail fast
      // for the next check_verbose.

      // An alternate implementation was to use priority queue directly on
      // _accessors, but it was rejected because of the complexity of
      // popping and creating a new pq on each run_guards. Moreover, this sort
      // is happening on the unhappy path when check_verbose guard
      // fails. So, its probably ok.
      std::sort(
          _accessors.begin(),
          _accessors.end(),
          [](const std::unique_ptr<GuardAccessor>& a,
             const std::unique_ptr<GuardAccessor>& b) {
            return a->get_guard_manager()->fail_count() >
                b->get_guard_manager()->fail_count();
          });
    }

    if (_uses_dict_tag && result) {
      // If result is true, reset the _dict_tag. This is useful if there is a
      // mutation on the dict but it does not change the attr values (like
      // swapping).
      _dict_tag = new_tag;
    }

    return result;
  }

  // This function has some code duplication with function check. This is
  // deliberate to keep check function simple and fast.
  virtual GuardDebugInfo check_verbose_nopybind(
      PyObject* value) { // borrowed ref
    int num_guards_executed = 0;

    const GuardDebugInfo& debug_info =
        check_leaf_guards_verbose_nopybind(value, num_guards_executed);
    if (!debug_info.result) {
      return debug_info;
    }

    return check_accessors_verbose_nopybind(value, num_guards_executed);
  }

  GuardDebugInfo check_leaf_guards_verbose_nopybind(
      PyObject* value,
      int& num_guards_executed) {
    // Iterate over leaf guards
    for (const auto& guard : _leaf_guards) {
      const GuardDebugInfo& debug_info = guard->check_verbose_nopybind(value);
      num_guards_executed++;
      if (!debug_info.result) {
        return GuardDebugInfo(
            false,
            debug_info.verbose_code_parts,
            num_guards_executed,
            debug_info.user_stack);
      }
    }

    return GuardDebugInfo(true, num_guards_executed);
  }

  GuardDebugInfo check_accessors_verbose_nopybind(
      PyObject* value,
      int& num_guards_executed) {
    // Iterate over accessors
    for (const auto& accessor : _accessors) {
      const GuardDebugInfo& debug_info =
          accessor->check_verbose_nopybind(value);
      num_guards_executed += debug_info.num_guards_executed;
      if (!debug_info.result) {
        return GuardDebugInfo(
            false,
            debug_info.verbose_code_parts,
            num_guards_executed,
            debug_info.user_stack);
      }
    }

    return GuardDebugInfo(true, num_guards_executed);
  }

  bool has_no_leaf_guards() const {
    return _leaf_guards.empty();
  }

  bool has_no_accessors() const {
    return _accessors.empty();
  }

  int64_t fail_count() const {
    return _fail_count;
  }

  // DEBUG function - Returning raw pointers because we can't return unique_ptr
  // and pybind does not accept a unique_ptr reference return type.
  virtual std::vector<GuardAccessor*> get_accessors() const {
    std::vector<GuardAccessor*> ret;
    ret.reserve(_accessors.size());
    for (const auto& accessor : _accessors) {
      ret.emplace_back(accessor.get());
    }
    return ret;
  }

  // DEBUG function - Returning raw pointers because we can't return unique_ptr
  // and pybind does not accept a unique_ptr reference return type.
  virtual std::vector<GuardManager*> get_child_managers() {
    std::vector<GuardManager*> ret;
    ret.reserve(_accessors.size());
    for (const auto& accessor : _accessors) {
      ret.emplace_back(accessor->get_guard_manager().get());
    }
    return ret;
  }

  // DEBUG function - Returning raw pointers because we can't return unique_ptr
  // and pybind does not accept a unique_ptr reference return type.
  std::vector<LeafGuard*> get_leaf_guards() const {
    std::vector<LeafGuard*> ret;
    ret.reserve(_leaf_guards.size());
    for (const auto& guard : _leaf_guards) {
      ret.push_back(guard.get());
    }
    return ret;
  }

  bool is_leaf_guard_present(const std::string& guard_name) {
    return _inserted_leaf_guards.contains(guard_name);
  }

  void insert_leaf_guard(const std::string& guard_name) {
    _inserted_leaf_guards.insert(guard_name);
  }

  void add_permitted_leaf_guard(std::shared_ptr<LeafGuard> leaf_guard) {
    // Selectively called for permitted guards. This is used by DictGuardManager
    // which overrides the add_leaf_guard manager to raise a runtime error.
    GuardManager::add_leaf_guard(std::move(leaf_guard));
  }

 protected:
  void add_dict_tag_replay_guard(const std::shared_ptr<LeafGuard>& guard) {
#if defined(Py_GIL_DISABLED) || !IS_PYTHON_3_12_PLUS
    // Replay requires live watched dictionaries and the GIL. Python 3.11 has
    // no watchers; a replacement can free the cached borrowed pointer.
    _has_unoptimized_relational_guard = true;
#else
    _dict_tag_replay_guards.push_back(guard);
#endif
  }

  void record_leaf_guard_properties(
      const std::shared_ptr<LeafGuard>& leaf_guard,
      bool is_clone = false) {
    if (std::dynamic_pointer_cast<ORDERED_DICT_ORDER_MATCH>(leaf_guard)) {
      add_dict_tag_replay_guard(leaf_guard);
    }
    std::shared_ptr<RelationalGuard> relational_guard =
        std::dynamic_pointer_cast<RelationalGuard>(leaf_guard);
    if (relational_guard == nullptr) {
      return;
    }

    if (!is_clone &&
        std::dynamic_pointer_cast<OBJECT_ALIASING>(relational_guard) !=
            nullptr) {
      _has_object_aliasing_guard = true;
    }
    if (std::dynamic_pointer_cast<NN_MODULE_HOOK_MEMBERSHIP>(
            relational_guard)) {
      add_dict_tag_replay_guard(relational_guard);
    } else if (
        std::dynamic_pointer_cast<NO_TENSOR_ALIASING>(relational_guard) !=
        nullptr) {
      _has_no_tensor_aliasing_guard = !is_clone;
    } else {
      _has_unoptimized_relational_guard = true;
    }
  }

  // Keeps a count of how many times this guard manager check function returns
  // False. This is used for sorting optimization.
  int64_t _fail_count{0};

 private:
  // Root of the guard manager, this is the used to install the relational
  // guard resetters.
  RootGuardManager* _root;

  // A string that can be used to eval on f_locals or f_globals to get the
  // value. This is used only to pass on debugging information.
  std::string _source;

  // A map of which leaf guards are inserted. This is to prevent duplicate
  // guards like TYPE_MATCH.
  std::unordered_set<std::string> _inserted_leaf_guards;

  // Leaf guards are the terminal guards on this object, e.g, type check on a
  // list. These guards have to be run before any children are run.
  //
  // These leaf guards are not shufflable. In almost all cases, these guards
  // will have an order, e,g., type(x) is int guard and x == 5 guard. We also
  // expect very few leaf guards per GuardManager node.
  //
  // NB: Why are leaf guards shared ptr? This is primarily to enable relational
  // guards like `tensor X is not tensor Y`. These guards require multiple
  // values. We handle it by creating one guard object that holds state and this
  // guard is installed in many guard managers, hence a shared ptr.
  std::vector<std::shared_ptr<LeafGuard>> _leaf_guards;

  // GuardAccessors nodes to access the child guards. These guards are
  // shufflable. On a guard failure, they are sorted based on their fail count
  // to enable fail fast for the next check.
  std::vector<std::unique_ptr<GuardAccessor>> _accessors;

  // relational guard helpers
  bool _has_object_aliasing_guard = false;
  bool _has_no_tensor_aliasing_guard = false;
  bool _has_unoptimized_relational_guard = false;

  bool _is_dict = false;
  bool _uses_dict_tag = false;
  bool _is_immutable = false;
  uint64_t _dict_tag{0};
  uint64_t _max_saved_pointers_for_recursive_dict_tags_check = 0;

  // tag safe markers
  bool _is_tag_safe = false;
  bool _is_tag_safe_root = false;
  bool _disable_dict_tag_matching = false;
  std::unordered_map<PyObject*, std::vector<std::pair<PyObject*, uint64_t>>>
      _dict_pointers;
  std::unordered_map<PyObject*, std::vector<py::weakref>> _tensor_pointers;
  std::unordered_map<PyObject*, std::vector<RecordedTensorMetadata>>
      _tensor_metadata_pointers;
  std::vector<WeakEntry> _tag_safe_entries;
  std::vector<std::shared_ptr<LeafGuard>> _dict_tag_replay_guards;
  // Ownership paths and watched dictionary tags protect these borrowed
  // pointers.
  std::unordered_map<PyObject*, std::vector<RecordedDictTagGuard>>
      _dict_tag_guards;

  // 3.12+ related helper
  bool _dict_callback_installed = false;

 protected:
  // weakref to the type of guarded value
  // protected because it is used for cloning by DictGuardManager
  py::object _weak_type;
};

GuardAccessor::GuardAccessor(
    RootGuardManager* root,
    py::object accessor_key,
    std::string source,
    py::handle example_value,
    py::handle guard_manager_enum)
    : _guard_manager(
          make_guard_manager(root, source, example_value, guard_manager_enum)),
      _accessor_key(std::move(accessor_key)),
      _source(std::move(source)) {}

// Cloning related functions
GuardAccessor::GuardAccessor(GuardManager* guard_manager, GuardAccessor* from)
    : _guard_manager(std::unique_ptr<GuardManager>(guard_manager)) {
  from->clone_visitor(this);
}

/**
 Note on [Ownership with cloning] - GuardManagers have the facility to clone
 itself. This is useful for cloning a subset of the guard manager in diff guard
 manager.

 As the ownership goes, the model is exactly same as before. We have unique_ptr
 for GuardAccessor and GuardManagers. So, any state required for the accessors
 and managers is copied over using constructors and clone_visitor functions.
 Leaf guards normally share ownership with cloned managers. A relational guard
 clones its mutable state for each new root. All
 participants of that guard share the same new state. The root's temporary
 construction map is cleared before the clone is returned.
*/

/**
 * RootGuardManager is the root of the guard tree. This is primarily
 * constructed to hold the relational guard pointers so that we can reset the
 * state of those guards after each check. All the other important
 * implementation is in GuardManager class.
 */

class RootGuardManager : public GuardManager {
 public:
  // This is the root node, set its _root member to nullptr
  RootGuardManager() : GuardManager(this, "L") {}

  LocalState get_local_state() const {
    return _local_state;
  }

  void set_local_state(const LocalState& local_state) {
    _local_state = local_state;
  }

  void add_no_tensor_aliasing_guard(
      std::shared_ptr<RelationalGuard> no_tensor_aliasing_guard) {
    // stash a pointer to the _no_tensor_aliasing_guard
    _no_tensor_aliasing_guard = no_tensor_aliasing_guard;
    this->add_relational_guard_resetter(std::move(no_tensor_aliasing_guard));
  }

  std::shared_ptr<RelationalGuard> get_no_tensor_aliasing_guard() {
    return _no_tensor_aliasing_guard;
  }

  template <typename Factory>
  auto clone_relational_state(const void* key, Factory factory) {
    using State = typename decltype(factory())::element_type;
    auto [it, inserted] = _relational_state_clones.try_emplace(key);
    if (inserted) {
      it->second = factory();
    }
    return std::static_pointer_cast<State>(it->second);
  }

  std::shared_ptr<NNModuleHookFlagsValidation> hook_flags_validation(
      GuardManager* manager) {
    auto& validation = _hook_flags_validations[manager];
    if (!validation) {
      validation = std::make_shared<NNModuleHookFlagsValidation>();
    }
    return validation;
  }

  // Adds the relational guard resetter
  void add_relational_guard_resetter(
      std::shared_ptr<RelationalGuard> relational_guard) {
    _relational_guard_resetters.emplace_back(std::move(relational_guard));
  }

  // Python visible API to check guard function.
  bool check(py::handle value) {
    return check_nopybind(value.ptr());
  }

  // Python visible API to check_verbose guard function.
  GuardDebugInfo check_verbose(py::handle value) {
    return check_verbose_nopybind(value.ptr());
  }

  // Fast check function.
  template <typename T>
  bool check_nopybind_template(T* value) { // borrowed ref
    auto lock_guard = acquire_lock();

    auto reset_relational_guards =
        c10::make_scope_exit([this] { _reset_relational_guard_state(); });

    // Clean up dict pointer recording for tag safe roots
    reset_dict_tag_recording_variables();

    // Get the local state. This will be used for TENSOR_MATCH guards.
    if (_init_local_state) {
      LocalState state;
      _local_state = state;
    }
    CurrentDeviceIndexCacheScope current_device_index_cache_scope;

    if (!GuardManager::check_leaf_guards_nopybind(value)) {
      return false;
    }

    // Run accessor guards without TorchFunction enabled
    // Dynamo should only be adding guards on values without
    // torch function at this point, because if there
    // was a torch function, we should've traced through it
    // Restored by scope exit so a C++ throw out of an accessor (a TORCH_CHECK
    // in TENSOR_MATCH on a nested tensor, say) cannot leave the calling thread
    // ALL_DISABLED.
    const at::impl::TorchFunctionDisabledState old_state =
        at::impl::PythonTorchFunctionTLS::get_disabled_state();
    at::impl::PythonTorchFunctionTLS::set_disabled_state(
        at::impl::TorchFunctionDisabledState::ALL_DISABLED);
    auto restore_torch_function = c10::make_scope_exit([old_state] {
      at::impl::PythonTorchFunctionTLS::set_disabled_state(old_state);
    });

    if (!GuardManager::check_accessors_nopybind(value)) {
      return false;
    }

    // Iterate over epilogue leaf guards.
    for (const auto& guard : _epilogue_lambda_guards) {
      if (!guard->check_nopybind(value)) { // early exit
        return false;
      }
    }

    return true;
  }

  bool check_nopybind(PyObject* value) override {
    return check_nopybind_template(value);
  }

  bool check_nopybind(FrameLocalsMapping* value) override {
    return check_nopybind_template(value);
  }

  // Fast check_verbose function.
  GuardDebugInfo check_verbose_nopybind(
      PyObject* value) override { // borrowed ref
    auto lock_guard = acquire_lock();

    auto reset_relational_guards =
        c10::make_scope_exit([this] { _reset_relational_guard_state(); });

    // Get the local state. This will be used for TENSOR_MATCH guards.
    if (_init_local_state) {
      LocalState state;
      _local_state = state;
    }
    CurrentDeviceIndexCacheScope current_device_index_cache_scope;

    int num_guards_executed = 0;

    // Run leaf guards
    // This includes the GlobalStateGuard and the Torch Function Mode stack
    // guard, which require Torch Function to be in its unmodified state
    const GuardDebugInfo& debug_info_leaf =
        GuardManager::check_leaf_guards_verbose_nopybind(
            value, num_guards_executed);

    if (!debug_info_leaf.result) {
      return debug_info_leaf;
    }

    // Same scope-exit restore as check_nopybind_template above.
    const at::impl::TorchFunctionDisabledState old_state =
        at::impl::PythonTorchFunctionTLS::get_disabled_state();
    at::impl::PythonTorchFunctionTLS::set_disabled_state(
        at::impl::TorchFunctionDisabledState::ALL_DISABLED);
    auto restore_torch_function = c10::make_scope_exit([old_state] {
      at::impl::PythonTorchFunctionTLS::set_disabled_state(old_state);
    });
    const GuardDebugInfo& debug_info_accessors =
        GuardManager::check_accessors_verbose_nopybind(
            value, num_guards_executed);

    if (!debug_info_accessors.result) {
      return debug_info_accessors;
    }

    // Iterate over epilogue leaf guards
    for (const auto& guard : _epilogue_lambda_guards) {
      const GuardDebugInfo& tmp_debug_info =
          guard->check_verbose_nopybind(value);
      num_guards_executed++;
      if (!tmp_debug_info.result) {
        return GuardDebugInfo(
            false,
            tmp_debug_info.verbose_code_parts,
            num_guards_executed,
            tmp_debug_info.user_stack);
      }
    }
    return GuardDebugInfo(true, num_guards_executed);
  }

  void add_epilogue_lambda_guard(std::unique_ptr<LeafGuard> leaf_guard) {
    _epilogue_lambda_guards.emplace_back(std::move(leaf_guard));
  }

  bool has_no_guards() const {
    return has_no_leaf_guards() && has_no_accessors() &&
        _epilogue_lambda_guards.empty();
  }

  void set_init_local_state_flag() {
    _init_local_state = true;
  }

  // See note on [Ownership with cloning]
  std::unique_ptr<RootGuardManager> clone_manager(
      const py::function& clone_filter_fn) {
    // Use clone_filter_fn
    if (!py::cast<bool>(clone_filter_fn(this))) {
      return nullptr;
    }
    std::unique_ptr<RootGuardManager> cloned_root =
        std::make_unique<RootGuardManager>();
    cloned_root->_local_state = _local_state;
    cloned_root->_init_local_state = _init_local_state;
    cloned_root->_compile_on_one_rank = _compile_on_one_rank;
    auto clear_clone_states =
        c10::make_scope_exit([cloned = cloned_root.get()] {
          cloned->_relational_state_clones.clear();
        });
    clone_common(cloned_root.get(), cloned_root.get(), clone_filter_fn);
    // A shared leaf visits several managers but needs only one reset per check.
    std::unordered_set<RelationalGuard*> seen;
    std::erase_if(
        cloned_root->_relational_guard_resetters,
        [&](const auto& guard) { return !seen.insert(guard.get()).second; });
    for (const auto& guard : _epilogue_lambda_guards) {
      cloned_root->_epilogue_lambda_guards.emplace_back(guard);
    }
    return cloned_root;
  }

  // DEBUG function - Returning raw pointers because we can't return unique_ptr
  // and pybind does not accept a unique_ptr reference return type.
  std::vector<LeafGuard*> get_epilogue_lambda_guards() const {
    std::vector<LeafGuard*> ret;
    ret.reserve(_epilogue_lambda_guards.size());
    for (const auto& guard : _epilogue_lambda_guards) {
      ret.push_back(guard.get());
    }
    return ret;
  }

  void attach_compile_id(std::string compile_id) {
    _compile_id = compile_id;
  }

  // std::string get_compile_id() {
  //   return _compile_id;
  // }

 private:
  // Check [Note on GIL interaction with mutex lock] for details on why we
  // need mutex and its interactions with GIL.
  std::unique_lock<std::mutex> acquire_lock() {
    std::unique_lock<std::mutex> lock(_lock, std::try_to_lock);
    if (!lock.owns_lock()) {
      py::gil_scoped_release no_gil;
      lock.lock();
    }
    return lock;
  }

  // Reset the state of all relational guards after every exit.
  void _reset_relational_guard_state() {
    for (auto& guard : _relational_guard_resetters) {
      guard->reset_state();
    }
  }

 public:
  // tag safe optimizations
  void start_recording_dict_pointers(GuardManager* tag_safe_root) {
    _current_tag_safe_root = tag_safe_root;
    _is_recording_dict_pointers = true;
  }

  void reset_dict_tag_recording_variables() {
    _is_recording_dict_pointers = false;
    _current_tag_safe_root = nullptr;
    _recorded_dict_pointers.clear();
    _recorded_tensor_pointers.clear();
    _recorded_tensor_metadata.clear();
    _recorded_dict_tag_guards.clear();
  }

  void stop_recording_dict_pointers(PyObject* value, bool result) {
    if (result) {
      // Stash the pointers only if the guard eval passed
      _current_tag_safe_root->stash_dict_pointers(
          value, _recorded_dict_pointers);
      _current_tag_safe_root->stash_tensor_pointers(
          value, _recorded_tensor_pointers);
      _current_tag_safe_root->stash_tensor_metadata(
          value, std::move(_recorded_tensor_metadata));
      _current_tag_safe_root->stash_dict_tag_guards(
          value, std::move(_recorded_dict_tag_guards));
    }
    reset_dict_tag_recording_variables();
  }

  bool is_recording_dict_pointers() {
    return _is_recording_dict_pointers;
  }

  void record_dict_pointer(PyObject* dict_pointer) {
    _recorded_dict_pointers.emplace_back(
        dict_pointer, get_dict_version_unchecked(dict_pointer));
  }

  void record_tensor_pointer(PyObject* tensor_pointer) {
    _recorded_tensor_pointers.push_back(
        py::weakref(py::handle(tensor_pointer)));
  }

  void record_tensor_metadata(PyObject* tensor_pointer) {
    const at::Tensor& tensor = THPVariable_Unpack(tensor_pointer);
    _recorded_tensor_metadata.push_back(RecordedTensorMetadata{
        py::reinterpret_borrow<py::object>(tensor_pointer),
        make_tensor_check(
            _local_state,
            tensor,
            coor_device_index_is_current(_compile_on_one_rank, tensor)),
    });
  }

  void record_dict_tag_guard(
      const std::shared_ptr<LeafGuard>& guard,
      PyObject* dictionary) {
    _recorded_dict_tag_guards.emplace_back(guard, dictionary);
  }

  // Whether this graph was traced with compile_on_one_rank. Set from Python
  // alongside guard construction; see record_tensor_metadata.
  void set_compile_on_one_rank(bool value) {
    _compile_on_one_rank = value;
  }

 public:
  // Local state for TENSOR_MATCH guards.
  LocalState _local_state;

 private:
  // See set_compile_on_one_rank.
  bool _compile_on_one_rank = false;

  // All relational guards under this manager reset after every check so the
  // next invocation starts without receivers from the preceding invocation.
  std::vector<std::shared_ptr<RelationalGuard>> _relational_guard_resetters;
  // Used only while constructing one clone, never during guard evaluation.
  std::unordered_map<const void*, std::shared_ptr<void>>
      _relational_state_clones;

  // These guards are lambda guards, i.e., the guards that lack C++
  // implementation. For simplicity, we add these guards at the root. They
  // MUST be run after all other guard managers have finished to ensure that
  // the epilogue guards do not step on some nonexistent getattr or getitem.
  // NB - shared_ptr is used to share the epilogue guards with the cloned guard
  // manager.
  std::vector<std::shared_ptr<LeafGuard>> _epilogue_lambda_guards;

  // [Note on GIL interaction with mutex lock]
  // We use std::mutex to prevent multiple threads from running
  // check/check_verbose simultaneously. This is to prevent race condition due
  // to state changes in RelationalGuard.
  //
  // However, we also need to be careful about GIL interaction with mutex. There
  // is a chance of deadlock
  //
  //    Thread 1: has GIL, waiting for lock
  //    Thread 2: has lock, waiting for GIL
  //
  // This can happen when Thread 2 earlier acquired the mutex lock, starting
  // running the critical section of check function and then called some python
  // function (like LAMBDA_GUARD) and reached Cpython codebase that checks if it
  // should release the GIL (typically happens after every few bytecode
  // instructions). Thread 2 here can decide to release the GIL. Thread 1 can
  // acquire GIL and reach the mutex, where it will wait forever.
  //
  // To avoid this, a thread that finds the mutex held releases the GIL while
  // waiting for it, and acquires the GIL again after acquiring the mutex. An
  // uncontended try_lock never blocks, so it can keep the GIL. This avoids the
  // deadlock without a GIL handoff on every check.
  std::mutex _lock;

  // We init LocalState only when this flag it set. This flag is set during
  // TENSOR_MATCH guard init.
  bool _init_local_state = false;

  // debug info
  std::string _compile_id;

  // Pointer to the no tensor relational guard
  std::shared_ptr<RelationalGuard> _no_tensor_aliasing_guard;

  std::
      unordered_map<GuardManager*, std::shared_ptr<NNModuleHookFlagsValidation>>
          _hook_flags_validations;

  // tag safe optimization related members
  bool _is_recording_dict_pointers{false};
  GuardManager* _current_tag_safe_root{nullptr};
  std::vector<std::pair<PyObject*, uint64_t>> _recorded_dict_pointers;
  std::vector<py::weakref> _recorded_tensor_pointers;
  std::vector<RecordedDictTagGuard> _recorded_dict_tag_guards;
  std::vector<RecordedTensorMetadata> _recorded_tensor_metadata;
};

/*
 * Dicts are common in python code. Therefore, we handle guards for dicts
 * differently and use PyDict_* APIs which are faster than PyObject_* APIs
 * because of no ref count increments/decrements.
 *
 * DictGuardManager relies on the order of dict.keys(). It keeps track of the
 * indices of dict.keys() to access the key, value pair.
 */
typedef std::pair<std::unique_ptr<GuardManager>, std::unique_ptr<GuardManager>>
    KeyValueManager;
class DictGuardManager : public GuardManager {
 public:
  DictGuardManager(
      RootGuardManager* root,
      std::string source,
      py::handle example_value)
      : GuardManager(root, std::move(source), example_value),
        _size(PyDict_Size(example_value.ptr())),
        _expected_type(Py_TYPE(example_value.ptr())),
        _is_exact_dict_type(PyDict_CheckExact(example_value.ptr())) {}

  GuardManager* get_key_manager(
      py::object key_index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum) {
    KeyValueManager& key_value_manager =
        _get_index_manager(std::move(key_index));
    if (!key_value_manager.first) {
      key_value_manager.first = make_guard_manager(
          this->get_root(),
          std::move(source),
          example_value,
          guard_manager_enum);
    };
    return key_value_manager.first.get();
  }

  GuardManager* get_value_manager(
      py::object key_index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum) {
    KeyValueManager& key_value_manager =
        _get_index_manager(std::move(key_index));
    if (!key_value_manager.second) {
      key_value_manager.second = make_guard_manager(
          this->get_root(),
          std::move(source),
          example_value,
          guard_manager_enum);
    };
    return key_value_manager.second.get();
  }

  bool check_nopybind(PyObject* obj) override { // borrowed ref
    // TODO(janimesh) - Implement a fast-path using dict versions.

    if (Py_TYPE(obj) != _expected_type) {
      _fail_count += 1;
      return false;
    }

    if (PyDict_Size(obj) != _size) {
      _fail_count += 1;
      return false;
    }

    // Invokes the base class's check_nopybind method. We permit a limited set
    // of leaf guards and accessors within the DictGuardManager framework.
    // Integrating certain guards or accessors directly within the
    // DictGuardManager can be challenging. For instance, `type(dict_object)` as
    // an accessor is permissible, which otherwise would be hard to integrate
    // directly into DictGuardManager.  Similarly, incorporating guards such as
    // DICT_CONTAINS and DICT_VERSION as leaf guards offers a simpler solution
    // than embedding these functionalities within the DictGuardManager itself.
    if (!GuardManager::check_nopybind(obj)) {
      _fail_count += 1;
      // No need to shuffle the child guards, just return.
      return false;
    }

    // Early return
    if (_size == 0) {
      return true;
    }

    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t pos = 0;

    // Points to an element in the _indices vector.
    size_t index_pointer = 0;
    // Points to the key index in the dict
    Py_ssize_t dict_pointer = 0;

    while (index_pointer < _indices.size() &&
           PyDict_Next(obj, &pos, &key, &value)) {
      // Skip if dict_pointer is not a saved index.
      if (dict_pointer == _indices[index_pointer]) {
        index_pointer += 1;
        KeyValueManager& key_value_manager = _key_value_managers[dict_pointer];
        std::unique_ptr<GuardManager>& key_manager = key_value_manager.first;
        if (key_manager && !key_manager->check_nopybind(key)) {
          return false;
        }
        std::unique_ptr<GuardManager>& value_manager = key_value_manager.second;
        if (value_manager && !value_manager->check_nopybind(value)) {
          return false;
        }
      }
      dict_pointer += 1;
    }
    return true;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    if (Py_TYPE(obj) != _expected_type) {
      return GuardDebugInfo(false, "TYPE_MISMATCH(" + get_source() + ")", 0);
    }

    if (PyDict_Size(obj) != _size) {
      if (_length_failure) {
        return *_length_failure;
      }
      return GuardDebugInfo(
          false, "len(" + get_source() + ") != " + std::to_string(_size), 0);
    }

    // Invokes the base class's check_nopybind method. We permit a limited set
    // of leaf guards and accessors within the DictGuardManager framework.
    // Integrating certain guards or accessors directly within the
    // DictGuardManager can be challenging. For instance, `type(dict_object)` as
    // an accessor is permissible, which otherwise would be hard to integrate
    // directly into DictGuardManager.  Similarly, incorporating guards such as
    // DICT_CONTAINS and DICT_VERSION as leaf guards offers a simpler solution
    // than embedding these functionalities within the DictGuardManager itself.
    GuardDebugInfo debug_info = GuardManager::check_verbose_nopybind(obj);
    if (!debug_info.result) {
      return debug_info;
    }

    // Early return
    if (_size == 0) {
      return debug_info;
    }

    PyObject *key = nullptr, *value = nullptr;
    Py_ssize_t pos = 0;

    // Points to an element in the _indices vector.
    size_t index_pointer = 0;
    Py_ssize_t dict_pointer = 0;

    int num_guards_executed = 0;
    while (index_pointer < _indices.size() &&
           PyDict_Next(obj, &pos, &key, &value)) {
      // Skip if pos is not a saved index.
      if (dict_pointer == _indices[index_pointer]) {
        index_pointer += 1;
        KeyValueManager& key_value_manager = _key_value_managers[dict_pointer];
        std::unique_ptr<GuardManager>& key_manager = key_value_manager.first;
        if (key_manager) {
          GuardDebugInfo debug_info = key_manager->check_verbose_nopybind(key);
          num_guards_executed += debug_info.num_guards_executed;
          if (!debug_info.result) {
            return GuardDebugInfo(
                false,
                debug_info.verbose_code_parts,
                num_guards_executed,
                debug_info.user_stack);
          }
        }
        std::unique_ptr<GuardManager>& value_manager = key_value_manager.second;
        if (value_manager) {
          GuardDebugInfo debug_info =
              value_manager->check_verbose_nopybind(value);
          num_guards_executed += debug_info.num_guards_executed;
          if (!debug_info.result) {
            return GuardDebugInfo(
                false,
                debug_info.verbose_code_parts,
                num_guards_executed,
                debug_info.user_stack);
          }
        }
      }
      dict_pointer += 1;
    }
    return GuardDebugInfo(true, num_guards_executed);
  }

  // Type and length are checked inline. Keep the length guard's diagnostic
  // so switching to positional key access preserves its recompilation hint.
  void record_length_check(
      Py_ssize_t,
      py::list verbose_code_parts,
      py::object user_stack) {
    if (!_length_failure && !verbose_code_parts.empty()) {
      _length_failure = std::make_shared<GuardDebugInfo>(
          false, std::move(verbose_code_parts), 0, std::move(user_stack));
    }
  }

  void skip_adding_guard(
      const py::object& a,
      const py::object& b,
      const py::object& c) {}

  void fail_on_get_child_manager(
      const py::object& a,
      const std::string& source,
      const py::object& b) {
    TORCH_CHECK(false, "Can not add an accessor to DictGuardManager");
  }

  void add_leaf_guard(std::shared_ptr<LeafGuard> leaf_guard) override {
    // DictGuardManager handles TYPE_MATCH and LENGTH_CHECK inline.
    // Most leaf guards should go on key/value child managers instead.
    // ID_MATCH is the exception — it guards the container's identity,
    // not its contents, and is needed when user code calls id() on a dict.
    TORCH_CHECK(
        dynamic_cast<ID_MATCH*>(leaf_guard.get()) != nullptr,
        "DictGuardManager only supports ID_MATCH as a leaf guard");
    GuardManager::add_leaf_guard(std::move(leaf_guard));
  }

  // Debug helper - Returning raw pointers because we can't return unique_ptr
  // and pybind does not accept a unique_ptr reference return type.
  std::unordered_map<Py_ssize_t, std::pair<GuardManager*, GuardManager*>>
  get_key_value_managers() {
    std::unordered_map<Py_ssize_t, std::pair<GuardManager*, GuardManager*>> ret;
    for (auto index : _indices) {
      ret[index] = std::make_pair(
          _key_value_managers[index].first.get(),
          _key_value_managers[index].second.get());
    }
    return ret;
  }

  bool is_exact_dict_type() {
    return _is_exact_dict_type;
  }

 public: // cloning functions
  DictGuardManager(
      RootGuardManager* cloned_root,
      std::string source,
      Py_ssize_t size,
      PyTypeObject* expected_type,
      bool is_exact_dict_type,
      std::vector<Py_ssize_t> indices,
      py::object weak_type)
      : GuardManager(
            cloned_root,
            std::move(source),
            true, // _is_dict
            false, // _is_immutable
            weak_type),
        _size(size),
        _expected_type(expected_type),
        _is_exact_dict_type(is_exact_dict_type),
        _indices(std::move(indices)) {}

  template <typename T>
  GuardManager* clone_dict_guard_manager(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) {
    if (!py::cast<bool>(clone_filter_fn(this))) {
      return nullptr;
    }
    T* cloned_mgr = new T(
        cloned_root,
        get_source(),
        _size,
        _expected_type,
        _is_exact_dict_type,
        _indices,
        _weak_type);
    cloned_mgr->_length_failure = _length_failure;
    if (is_tag_safe()) {
      cloned_mgr->mark_tag_safe();
      if (is_tag_safe_root()) {
        cloned_mgr->mark_tag_safe_root();
      }
    }
    clone_common(cloned_root, cloned_mgr, clone_filter_fn);
    for (auto index : _indices) {
      KeyValueManager& key_value_manager = _key_value_managers[index];
      std::unique_ptr<GuardManager>& key_manager = key_value_manager.first;
      std::unique_ptr<GuardManager>& value_manager = key_value_manager.second;

      cloned_mgr->_key_value_managers[index] = std::make_pair(nullptr, nullptr);

      if (key_manager) {
        GuardManager* cloned_key_manager =
            key_manager->clone(cloned_root, clone_filter_fn);
        if (cloned_key_manager) {
          cloned_mgr->_key_value_managers[index].first =
              std::unique_ptr<GuardManager>(cloned_key_manager);
        }
      }

      if (value_manager) {
        GuardManager* cloned_value_manager =
            value_manager->clone(cloned_root, clone_filter_fn);
        if (cloned_value_manager) {
          cloned_mgr->_key_value_managers[index].second =
              std::unique_ptr<GuardManager>(cloned_value_manager);
        }
      }
    }
    return cloned_mgr;
  }

  GuardManager* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_dict_guard_manager<DictGuardManager>(
        cloned_root, clone_filter_fn);
  }

 private:
  /**
   * Adds a new KeyDictGuardAccessor. If the accessor is already present, we
   * just return the guard manager.
   */
  KeyValueManager& _get_index_manager(py::object key_index) {
    // Check if the accessor is already present.
    Py_ssize_t index = py::cast<Py_ssize_t>(std::move(key_index));
    auto it = _key_value_managers.find(index);
    if (it != _key_value_managers.end()) {
      return it->second;
    }
    _indices.push_back(index);
    // Always keep the _indices array sorted
    std::sort(_indices.begin(), _indices.end());
    _key_value_managers[index] = std::make_pair(nullptr, nullptr);
    return _key_value_managers[index];
  }

 protected:
  std::shared_ptr<GuardDebugInfo> _length_failure;
  Py_ssize_t _size;
  // DictGuardManager supports both exact dict type and non-exact dict type.
  // Therefore, we have to compare the type to early exit.
  PyTypeObject* _expected_type;
  bool _is_exact_dict_type; // Useful to check getattr_manager validity.
  std::vector<Py_ssize_t> _indices;
  std::unordered_map<Py_ssize_t, KeyValueManager> _key_value_managers;
};

GuardManager* clone_guard_manager(
    GuardManager* from,
    RootGuardManager* cloned_root,
    const py::function& clone_filter_fn) {
  return from->clone(cloned_root, clone_filter_fn);
}

std::shared_ptr<RelationalGuard> OBJECT_ALIAS_PATTERN::clone(
    RootGuardManager* root) {
  auto state = root->clone_relational_state(_state.get(), [&] {
    return std::make_shared<ObjectAliasPatternState>(
        _state->representatives.size(), _state->peers);
  });
  return root->clone_relational_state(this, [&] {
    return std::make_shared<OBJECT_ALIAS_PATTERN>(
        root, state, _alias, verbose_code_parts(), get_user_stack());
  });
}

std::shared_ptr<RelationalGuard> OBJECT_ALIASING::clone(
    RootGuardManager* root) {
  return root->clone_relational_state(this, [&] {
    return std::make_shared<OBJECT_ALIASING>(
        root, verbose_code_parts(), get_user_stack());
  });
}

std::shared_ptr<RelationalGuard> NO_TENSOR_ALIASING::clone(
    RootGuardManager* root) {
  return root->clone_relational_state(this, [&] {
    return std::make_shared<NO_TENSOR_ALIASING>(
        root, _tensor_names, verbose_code_parts(), get_user_stack());
  });
}

std::shared_ptr<RelationalGuard> STORAGE_OVERLAPPING::clone(
    RootGuardManager* root) {
  auto checker = root->clone_relational_state(
      _checker.get(), [&] { return _checker->clone(); });
  return root->clone_relational_state(this, [&] {
    return std::make_shared<STORAGE_OVERLAPPING>(
        root, _overlapping, checker, verbose_code_parts(), get_user_stack());
  });
}

std::shared_ptr<RelationalGuard> STORAGE_OVERLAP_PARTITION::clone(
    RootGuardManager* root) {
  return std::make_shared<STORAGE_OVERLAP_PARTITION>(
      root,
      _input_index,
      root->clone_relational_state(
          _checker.get(), [&] { return _checker->clone(); }),
      verbose_code_parts(),
      get_user_stack());
}

std::shared_ptr<RelationalGuard> SYMBOLIC_SHAPE_GUARD::clone(
    RootGuardManager* root) {
  return root->clone_relational_state(this, [&] {
    return std::make_shared<SYMBOLIC_SHAPE_GUARD>(root, *this);
  });
}

std::shared_ptr<RelationalGuard> NN_MODULE_HOOK_MEMBERSHIP::clone(
    RootGuardManager* root) {
  // Clone dependencies before the factory: nested insertion can invalidate its
  // iterator.
  auto validation = root->clone_relational_state(
      _state->flags_validation.get(),
      [] { return std::make_shared<NNModuleHookFlagsValidation>(); });
  auto state = root->clone_relational_state(_state.get(), [&] {
    auto copy = std::make_shared<NNModuleHookMembership>();
    copy->expected = _state->expected;
    copy->flags_validation = validation;
    return copy;
  });
  return std::make_shared<NN_MODULE_HOOK_MEMBERSHIP>(
      root, state, _is_hooks, verbose_code_parts(), get_user_stack());
}

void add_relational_guard_resetter_to_cloned_root(
    RootGuardManager* root,
    std::shared_ptr<RelationalGuard> guard) {
  root->add_relational_guard_resetter(std::move(guard));
}

#if IS_PYTHON_3_12_PLUS
static int dict_recursive_tag_watch_callback(
    PyDict_WatchEvent event,
    PyObject* dict,
    PyObject* key,
    PyObject* new_value) noexcept {
  if (event != PyDict_EVENT_CLONED) {
    dict_to_guard_managers.withLock([&](DictToGuardManagersMap& map) {
      auto it = map.find(dict);
      if (it != map.end()) {
        // Copy the list — unwatch_all_saved_dict_pointers may mutate it.
        auto guard_managers = it->second;
        for (auto& guard_manager : guard_managers) {
          if (guard_manager) {
            guard_manager->disable_recursive_dict_tag_optimization(map);
          }
        }
      }
    });
  }
  return 0; // keep watching
}
#endif

std::unique_ptr<GuardManager> make_guard_manager(
    RootGuardManager* root,
    std::string source,
    py::handle example_value,
    py::handle guard_manager_enum) {
#if IS_PYBIND_2_13_PLUS
  using threeobjects = std::tuple<py::object, py::object, py::object>;
  PYBIND11_CONSTINIT static py::gil_safe_call_once_and_store<threeobjects>
      storage;

  auto& [guard_manager_enum_class, base_guard_manager_enum, dict_guard_manager_enum] =
      storage
          .call_once_and_store_result([]() -> threeobjects {
            py::object guard_manager_enum_class =
                py::module_::import("torch._dynamo.guards")
                    .attr("GuardManagerType");
            return {
                guard_manager_enum_class,
                guard_manager_enum_class.attr("GUARD_MANAGER"),
                guard_manager_enum_class.attr("DICT_GUARD_MANAGER")};
          })
          .get_stored();
#else
  static py::object guard_manager_enum_class =
      py::module_::import("torch._dynamo.guards").attr("GuardManagerType");
  static py::object base_guard_manager_enum =
      guard_manager_enum_class.attr("GUARD_MANAGER");
  static py::object dict_guard_manager_enum =
      guard_manager_enum_class.attr("DICT_GUARD_MANAGER");
#endif
  if (py::isinstance<py::dict>(example_value)) {
    if (guard_manager_enum.is(base_guard_manager_enum)) {
      // For dicts that don't need to guard on keys, we can just rely on the
      // base GuardManager.
      return std::make_unique<GuardManager>(
          root, std::move(source), example_value);
    } else if (guard_manager_enum.is(dict_guard_manager_enum)) {
      return std::make_unique<DictGuardManager>(
          root, std::move(source), example_value);
    } else {
      TORCH_CHECK_TYPE(false, "Invalid guard manager enum");
    }
  }
  return std::make_unique<GuardManager>(root, std::move(source), example_value);
}

void start_recording_dict_pointers(
    RootGuardManager* root,
    GuardManager* tag_safe_root) {
  root->start_recording_dict_pointers(tag_safe_root);
}

void stop_recording_dict_pointers(
    RootGuardManager* root,
    PyObject* value,
    bool result) {
  root->stop_recording_dict_pointers(value, result);
}

bool is_recording_dict_pointers(RootGuardManager* root) {
  return root->is_recording_dict_pointers();
}

void record_dict_pointer(RootGuardManager* root, PyObject* dict_pointer) {
  root->record_dict_pointer(dict_pointer);
}

void record_tensor_pointer(RootGuardManager* root, PyObject* tensor_pointer) {
  root->record_tensor_pointer(tensor_pointer);
}

void record_dict_tag_guard(
    RootGuardManager* root,
    const std::shared_ptr<LeafGuard>& guard,
    PyObject* dictionary) {
  root->record_dict_tag_guard(guard, dictionary);
}

void record_tensor_metadata(RootGuardManager* root, PyObject* tensor_pointer) {
  root->record_tensor_metadata(tensor_pointer);
}

std::shared_ptr<RelationalGuard> get_no_tensor_aliasing_guard(
    RootGuardManager* _root) {
  return _root->get_no_tensor_aliasing_guard();
}

const LocalState& get_local_state(RootGuardManager* root) {
  return root->_local_state;
}

// std::string get_compile_id(RootGuardManager* root) {
//   return root->get_compile_id();
// }

class TORCH_FUNCTION_MODE_STACK : public LeafGuard {
 public:
  TORCH_FUNCTION_MODE_STACK(
      RootGuardManager* root_guard_manager,
      const py::list& initial_stack,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {
    Py_ssize_t len = PyList_Size(initial_stack.ptr());
    for (const auto idx : c10::irange(len)) {
      PyObject* mode = PyList_GetItem(initial_stack.ptr(), idx); // borrowed ref
      auto type = Py_TYPE(mode);
      this->_ref_stack.push_back(type);
    }
  }

  template <typename T>
  bool check_nopybind_template(T* value) {
    // Ignore value arg, only used to satisfy the interface
    const size_t len = (size_t)at::impl::PythonTorchFunctionTLS::stack_len();
    const size_t ref_stack_size = this->_ref_stack.size();

    if (len != ref_stack_size) {
      return false;
    }

    for (int64_t idx = 0; (size_t)idx < len; idx++) {
      const auto& mode = at::impl::PythonTorchFunctionTLS::get_stack_at(idx);

      PyTypeObject* mode_type = Py_TYPE(mode->ptr(getPyInterpreter()));
      if (mode_type != _ref_stack.at(idx)) {
        return false;
      }
    }

    return true;
  }

  bool check_nopybind(PyObject* value) override {
    return check_nopybind_template(value);
  }

  bool check_nopybind(FrameLocalsMapping* value) override {
    return check_nopybind_template(value);
  }

 private:
  std::vector<PyTypeObject*> _ref_stack;
};

class DISPATCH_KEY_SET_MATCH : public LeafGuard {
 public:
  DISPATCH_KEY_SET_MATCH(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object verbose_code_parts,
      py::object user_stack)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)) {
    root_guard_manager->set_init_local_state_flag();
    c10::DispatchKeySet value_ = value.cast<c10::DispatchKeySet>();
    raw_repr = _root_guard_manager->_local_state.apply(value_).raw_repr();
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    py::handle handle = py::handle(value);
    c10::DispatchKeySet value_ = handle.cast<c10::DispatchKeySet>();
    return raw_repr ==
        _root_guard_manager->_local_state.apply(value_).raw_repr();
  }

 private:
  uint64_t raw_repr;
};

class TENSOR_MATCH : public LeafGuard {
 public:
  TENSOR_MATCH(
      RootGuardManager* root_guard_manager,
      py::object value,
      py::object dynamic_dims_sizes_py,
      py::object dynamic_dims_strides_py,
      py::object tensor_name,
      py::object verbose_code_parts,
      py::object user_stack,
      py::object pytype,
      py::object dispatch_keys,
      bool device_index_is_current)
      : LeafGuard(
            root_guard_manager,
            std::move(verbose_code_parts),
            std::move(user_stack)),
        _tensor_name(py::cast<std::string>(std::move(tensor_name))) {
    root_guard_manager->set_init_local_state_flag();
    PyObject* item = value.ptr();
    if (!THPVariable_CheckExact(item) && !THPVariable_Check(item)) {
      PyErr_SetString(PyExc_TypeError, "expected Tensor()");
      return;
    }
    if (!PyType_Check(pytype.ptr())) {
      PyErr_SetString(PyExc_TypeError, "expected type object");
      return;
    }
    auto tensor = THPVariable_Unpack(item);

    std::vector<std::optional<c10::SymInt>> tensor_dims_size =
        pyListToVecOptInt(dynamic_dims_sizes_py.ptr());
    std::vector<std::optional<c10::SymInt>> tensor_dims_stride =
        pyListToVecOptInt(dynamic_dims_strides_py.ptr());

    tensor_dims_size = tensor_dims_size.empty()
        ? wrapIntegersInOptional(tensor.sym_sizes())
        : tensor_dims_size;
    tensor_dims_stride = tensor_dims_stride.empty()
        ? wrapIntegersInOptional(tensor.sym_strides())
        : tensor_dims_stride;
    _tensor_check = std::make_unique<TensorCheck>(
        _root_guard_manager->_local_state,
        (PyTypeObject*)pytype.ptr(),
        std::move(tensor),
        dispatch_keys.cast<c10::DispatchKeySet>(),
        std::move(tensor_dims_size),
        std::move(tensor_dims_stride),
        device_index_is_current);
  }

  bool check_nopybind(PyObject* value) override { // borrowed ref
    if (Py_TYPE(value) != _tensor_check->pytype) {
      return false;
    }
    return _tensor_check->check(
        _root_guard_manager->_local_state, THPVariable_Unpack(value));
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* value) override { // borrowed ref

    if (Py_TYPE(value) != _tensor_check->pytype) {
      return GuardDebugInfo(
          false,
          format_tensor_type_mismatch(
              _tensor_name, _tensor_check->pytype, Py_TYPE(value)),
          0);
    }

    std::string fail_reason = _tensor_check->check_verbose(
        _root_guard_manager->_local_state,
        THPVariable_Unpack(value),
        _tensor_name);

    if (!fail_reason.empty()) {
      if (is_parameter(py::handle(value))) {
        fail_reason += ". Guard failed on a parameter, consider using ";
        fail_reason +=
            "torch._dynamo.config.force_parameter_static_shapes = False ";
        fail_reason += "to allow dynamism on parameters.";
      }
      return GuardDebugInfo(false, fail_reason, 0);
    }
    return GuardDebugInfo(true, 1);
  }

 private:
  std::string _tensor_name;
  std::unique_ptr<TensorCheck> _tensor_check;
};

/**
 * Represents __getattr__ accessor.
 */
class GetAttrGuardAccessor : public GuardAccessor {
 public:
  GetAttrGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            name,
            std::move(source),
            example_value,
            guard_manager_enum),
        _attr_name(name.ptr()) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = PyObject_GetAttr(obj, _attr_name); // new ref
    if (x == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyObject_GetAttr(obj, _attr_name); // new ref
    if (x == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return GuardDebugInfo(
          false, "getattr failed on source " + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    // Helpful when printing GuardManager tree structure.
    return "GetAttrGuardAccessor(" + py::str(_attr_name).cast<std::string>() +
        ")";
  }

  std::string get_attr_name() {
    return py::str(_attr_name).cast<std::string>();
  }

 public: // cloning functions
  GetAttrGuardAccessor(GuardManager* guard_manager, GetAttrGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GetAttrGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(GetAttrGuardAccessor* to) {
    to->_attr_name = _attr_name;
  }

 private:
  // no need of py::object here because the attr_name is already passed on to
  // the base class as accessor_key which is a py::object.
  PyObject* _attr_name{nullptr};
};

/**
 * Represents object.__getattribute__(obj, attr_name) accessor.
 */
class GenericGetAttrGuardAccessor : public GuardAccessor {
 public:
  GenericGetAttrGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            name,
            std::move(source),
            example_value,
            guard_manager_enum),
        _attr_name(name.ptr()) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = PyObject_GenericGetAttr(obj, _attr_name); // new ref
    if (x == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyObject_GenericGetAttr(obj, _attr_name); // new ref
    if (x == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return GuardDebugInfo(
          false, "getattr failed on source " + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    // Helpful when printing GuardManager tree structure.
    return "GenericGetAttrGuardAccessor(" +
        py::str(_attr_name).cast<std::string>() + ")";
  }

 public: // cloning functions
  GenericGetAttrGuardAccessor(
      GuardManager* guard_manager,
      GenericGetAttrGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GenericGetAttrGuardAccessor>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(GenericGetAttrGuardAccessor* to) {
    to->_attr_name = _attr_name;
  }

 private:
  // no need of py::object here because the attr_name is already passed on to
  // the base class as accessor_key which is a py::object.
  PyObject* _attr_name{nullptr};
};

/**
 * Represents x.__dict__ accessor.
 */
class GetGenericDictGuardAccessor : public GuardAccessor {
 public:
  GetGenericDictGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    // NOTE for future guard optimization developers - We tried saving the dict
    // pointer and weakref of the original object to avoid calling
    // PyObject_GenericGetDict on a fast path, but this did not lead any
    // meaningful speedups because of 2 reasons
    // 1) Once __dict__ is generated, accessing it the second time is fast.
    // 2) Getting the object from weakref, from 3.13 onwards, requires
    // Py_DECREF, which further eats into the benefit.
    PyObject* x = PyObject_GenericGetDict(obj, nullptr); // new ref
    if (x == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyObject_GenericGetDict(obj, nullptr); // new ref
    if (x == nullptr) {
      // Attribute absent, clear the exception and return false.
      PyErr_Clear();
      return GuardDebugInfo(
          false, "getattr failed on source " + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    // Helpful when printing GuardManager tree structure.
    return "GetGenericDictGuardAccessor";
  }

 public: // cloning functions
  GetGenericDictGuardAccessor(
      GuardManager* guard_manager,
      GetGenericDictGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GetGenericDictGuardAccessor>(
        cloned_root, clone_filter_fn);
  }
};

/**
 * Represents __getitem__ accessor.
 */
class GetItemGuardAccessor : public GuardAccessor {
 public:
  GetItemGuardAccessor(
      RootGuardManager* root,
      py::object name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            name,
            std::move(source),
            example_value,
            guard_manager_enum),
        _attr_name(name.ptr()) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = PyObject_GetItem(obj, _attr_name); // new ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyObject_GetItem(obj, _attr_name); // new ref
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("KeyError on ") + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    return "GetItemGuardAccessor(" + py::str(_attr_name).cast<std::string>() +
        ")";
  }

 public: // cloning functions
  GetItemGuardAccessor(GuardManager* guard_manager, GetItemGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GetItemGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(GetItemGuardAccessor* to) {
    to->_attr_name = _attr_name;
  }

 private:
  // no need of py::object here because the attr_name is already passed on to
  // the base class as accessor_key which is a py::object.
  PyObject* _attr_name{nullptr};
};

/**
 * Represents f_locals[name] accessor. Special handling for frame locals since
 * we avoid converting it to Python as much as possible.
 * NB: We don't check for name order in frame locals since it is constant
 * across frames corresponding to the same code object.
 */
class FrameLocalsGuardAccessor : public GuardAccessor {
 public:
  FrameLocalsGuardAccessor(
      RootGuardManager* root,
      const py::tuple& key,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            key[0],
            std::move(source),
            example_value,
            guard_manager_enum),
        _key(key[0].ptr()),
        _framelocals_idx(key[1].cast<int>()),
        _is_immutable_object(is_immutable_object(example_value)),
        _is_tensor(THPVariable_Check(example_value.ptr())) {}

  // Run as a result of calling run_root_guard_manager/check_nopybind
  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(
      FrameLocalsMapping* obj,
      bool matches_dict_tag = false) override { // borrowed ref
    if (matches_dict_tag && _is_immutable_object && !_is_tensor &&
        _guard_manager->has_no_accessors() &&
        !_guard_manager->has_unoptimized_relational_guard()) {
      return true;
    }

    PyObject* x = obj->get(_framelocals_idx);
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    return _guard_manager->check_nopybind(x);
  }

  // Run as a result of calling check(), e.g. from Python
  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false) override {
    // This should not cause guard failure.
    // If this error is encountered, it probably means
    // we did not convert FrameLocalsMapping to dict (using to_dict()).
    TORCH_CHECK_TYPE(
        PyDict_Check(obj),
        "FrameLocalsGuardAccessor check expected dict() input");

    if (matches_dict_tag && _is_immutable_object && !_is_tensor &&
        _guard_manager->has_no_accessors() &&
        !_guard_manager->has_unoptimized_relational_guard()) {
      return true;
    }

    PyObject* x = PyDict_GetItem(obj, _key); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    return result;
  }

  // If we've reached here, it means the guard failed - `obj` should be the
  // FrameLocalsMapping converted into a Python dict and we should
  // behave like DictGetItemGuardAccessor.
  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    if (!PyDict_Check(obj)) {
      PyErr_Clear();
      return GuardDebugInfo(
          false, "FrameLocalsGuardAccessor check expected dict() input", 0);
    }
    PyObject* x = PyDict_GetItem(obj, _key); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("KeyError on ") + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    return result;
  }

  std::string repr() const override {
    return fmt::format(
        "FrameLocalsGuardAccessor(key={}, framelocals_idx={})",
        py::repr(_key).cast<std::string>(),
        _framelocals_idx);
  }

 public: // cloning functions
  FrameLocalsGuardAccessor(
      GuardManager* guard_manager,
      FrameLocalsGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<FrameLocalsGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(FrameLocalsGuardAccessor* to) {
    to->_key = _key;
    to->_framelocals_idx = _framelocals_idx;
    to->_is_immutable_object = _is_immutable_object;
    to->_is_tensor = _is_tensor;
  }

 private:
  PyObject* _key{nullptr};
  int _framelocals_idx{-1};

  // If immutable object and dict tag matches, we can skip the guard subtree and
  // return true.
  bool _is_immutable_object{false};
  bool _is_tensor{false};
};

/**
 * Represents dict[name] accessor. Needed since DictGuardManager does not
 * support sorting. We differentiate it from GetItemGuardAccessor because
 * PyDict_GetItem should be faster than PyObject_GetItem.
 */
class DictGetItemGuardAccessor : public GuardAccessor {
 public:
  DictGetItemGuardAccessor(
      RootGuardManager* root,
      py::object key,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            key,
            std::move(source),
            example_value,
            guard_manager_enum),
        _key(key.ptr()),
        _is_immutable_object(is_immutable_object(example_value)),
        _is_tensor(THPVariable_Check(example_value.ptr())) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false) override {
    if (matches_dict_tag && _is_immutable_object && !_is_tensor &&
        !is_recording_dict_pointers(get_guard_manager()->get_root()) &&
        _guard_manager->has_no_accessors() &&
        !_guard_manager->has_unoptimized_relational_guard()) {
      return true;
    }

    PyObject* x = PyDict_GetItem(obj, _key); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyDict_GetItem(obj, _key); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("KeyError on ") + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    return result;
  }

  std::string repr() const override {
    return "DictGetItemGuardAccessor(" + py::repr(_key).cast<std::string>() +
        ")";
  }

 public: // cloning functions
  DictGetItemGuardAccessor(
      GuardManager* guard_manager,
      DictGetItemGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<DictGetItemGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(DictGetItemGuardAccessor* to) {
    to->_key = _key;
    to->_is_immutable_object = _is_immutable_object;
    to->_is_tensor = _is_tensor;
  }

 private:
  PyObject* _key{nullptr};

  // If immutable object and dict tag matches, we can skip the guard subtree and
  // return true.
  bool _is_immutable_object{false};
  bool _is_tensor{false};
};

/**
 * Represents list[index] accessor. It is faster than generic
 * GetItemGuardAccessor.
 */
class ListGetItemGuardAccessor : public GuardAccessor {
 public:
  ListGetItemGuardAccessor(
      RootGuardManager* root,
      const py::object& index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            index,
            std::move(source),
            example_value,
            guard_manager_enum),
        _index(py::cast<Py_ssize_t>(index)) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = PyList_GetItem(obj, _index); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyList_GetItem(obj, _index); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("IndexError on ") + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    return result;
  }

  std::string repr() const override {
    return fmt::format("ListGetItemGuardAccessor({})", _index);
  }

 public: // cloning functions
  ListGetItemGuardAccessor(
      GuardManager* guard_manager,
      ListGetItemGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<ListGetItemGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(ListGetItemGuardAccessor* to) {
    to->_index = _index;
  }

 private:
  Py_ssize_t _index{-1};
};

// Compare only exact builtins so a guard never invokes user equality.
static bool set_literal_order_matches(
    py::handle value,
    py::tuple expected,
    bool frozen) {
  if (frozen ? !PyFrozenSet_CheckExact(value.ptr())
             : !PySet_CheckExact(value.ptr())) {
    return false;
  }
  auto* set = reinterpret_cast<PySetObject*>(value.ptr());
  auto size = PyTuple_GET_SIZE(expected.ptr());
  bool matches = true;
  Py_BEGIN_CRITICAL_SECTION(value.ptr());
  if (set->used != size) {
    matches = false;
  } else {
    Py_ssize_t pos = 0;
    for (Py_ssize_t i = 0; i <= set->mask; ++i) {
      const auto& entry = set->table[i];
      if (entry.key == nullptr || entry.hash == -1) {
        continue;
      }
      auto* key = entry.key;
      auto* want = PyTuple_GET_ITEM(expected.ptr(), pos++);
      if (Py_TYPE(key) != Py_TYPE(want) ||
          !(PyLong_CheckExact(key) || PyUnicode_CheckExact(key)) ||
          (key != want && !py_equals(key, want, /*false_on_error=*/true))) {
        matches = false;
        break;
      }
    }
  }
  Py_END_CRITICAL_SECTION();
  return matches;
}

// Iteration order after an insertion also depends on unused and dummy slots.
static bool same_set_layout(py::handle left, py::handle right) {
  if (!PySet_CheckExact(left.ptr()) || !PySet_CheckExact(right.ptr())) {
    return false;
  }
  auto* a = reinterpret_cast<PySetObject*>(left.ptr());
  auto* b = reinterpret_cast<PySetObject*>(right.ptr());
  bool matches = false;
  Py_BEGIN_CRITICAL_SECTION2(left.ptr(), right.ptr());
  if (a->mask == b->mask && a->fill == b->fill && a->used == b->used) {
    matches = true;
    for (Py_ssize_t i = 0; i <= a->mask; ++i) {
      const auto& x = a->table[i];
      const auto& y = b->table[i];
      if ((x.key == nullptr) != (y.key == nullptr) || x.hash != y.hash) {
        matches = false;
        break;
      }
    }
  }
  Py_END_CRITICAL_SECTION2();
  return matches;
}

static PyObject* set_getitem_new_ref(PyObject* obj, Py_ssize_t index) {
  if (index < 0) {
    return nullptr;
  }

  PyObject* iter = nullptr;
  if (PySet_Check(obj)) {
    iter = PySet_Type.tp_iter(obj);
  } else if (PyFrozenSet_Check(obj)) {
    iter = PyFrozenSet_Type.tp_iter(obj);
  } else {
    iter = PyObject_GetIter(obj);
  }
  if (iter == nullptr) {
    return nullptr;
  }

  PyObject* item = nullptr;
  for (Py_ssize_t i = 0; i <= index; i++) {
    Py_XDECREF(item);
    item = PyIter_Next(iter);
    if (item == nullptr) {
      Py_DECREF(iter);
      return nullptr;
    }
  }
  Py_DECREF(iter);
  return item;
}

/**
 * Represents set[index] accessor by walking the set iterator.
 */
class SetGetItemGuardAccessor : public GuardAccessor {
 public:
  SetGetItemGuardAccessor(
      RootGuardManager* root,
      const py::object& index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            index,
            std::move(source),
            example_value,
            guard_manager_enum),
        _index(py::cast<Py_ssize_t>(index)) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref

    PyObject* x = set_getitem_new_ref(obj, _index);
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    // NOLINTNEXTLINE(cppcoreguidelines-init-variables)
    bool result{_guard_manager->check_nopybind(x)};
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref

    PyObject* x = set_getitem_new_ref(obj, _index);

    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(false, 0);
    }
    GuardDebugInfo result{_guard_manager->check_verbose_nopybind(x)};
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    return fmt::format("SetGetItemGuardAccessor(index={})", _index);
  }

 public: // cloning functions
  SetGetItemGuardAccessor(
      GuardManager* guard_manager,
      SetGetItemGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<SetGetItemGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(SetGetItemGuardAccessor* to) {
    to->_index = _index;
  }

 private:
  Py_ssize_t _index{-1};
};

/**
 * Represents tuple[index] accessor. It is faster than generic
 * GetItemGuardAccessor.
 */
class TupleGetItemGuardAccessor : public GuardAccessor {
 public:
  TupleGetItemGuardAccessor(
      RootGuardManager* root,
      const py::object& index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            index,
            std::move(source),
            example_value,
            guard_manager_enum),
        _index(py::cast<Py_ssize_t>(index)) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = PyTuple_GetItem(obj, _index); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyTuple_GetItem(obj, _index); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("IndexError on ") + get_source(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    return result;
  }

  std::string repr() const override {
    return fmt::format("TupleGetItemGuardAccessor({})", _index);
  }

 public: // cloning functions
  TupleGetItemGuardAccessor(
      GuardManager* guard_manager,
      TupleGetItemGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<TupleGetItemGuardAccessor>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(TupleGetItemGuardAccessor* to) {
    to->_index = _index;
  }

 private:
  Py_ssize_t _index{-1};
};

enum class TensorProperty {
  SIZE = 0,
  STRIDE = 1,
  STORAGE_OFFSET = 2,
};

std::string to_string(TensorProperty prop) {
  switch (prop) {
    case TensorProperty::SIZE:
      return "TensorProperty::SIZE";
    case TensorProperty::STRIDE:
      return "TensorProperty::STRIDE";
    case TensorProperty::STORAGE_OFFSET:
      return "TensorProperty::STORAGE_OFFSET";
    default:
      return "TensorProperty::Unknown";
  }
}

/**
 * Represents tensor.size/shape/storage_offset accessor.
 */
template <TensorProperty _prop>
class TensorPropertyGuardAccessor : public GuardAccessor {
 public:
  TensorPropertyGuardAccessor(
      RootGuardManager* root,
      const py::object& index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            index,
            std::move(source),
            example_value,
            guard_manager_enum) {
    if (_prop != TensorProperty::STORAGE_OFFSET) {
      _index = py::cast<Py_ssize_t>(index);
    }
  }
  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    // We need to check here to ensure that `obj` is a tensor
    // Usually we have a TENSOR_MATCH in the parent guard manager
    // but in the case of ``tensor._base` we don't. When the tensor
    // is not a view `tensor._base` is None and we have to check
    // that here.
    if (!THPVariable_CheckExact(obj) && !THPVariable_Check(obj)) {
      return false;
    }
    const at::Tensor& tensor = THPVariable_Unpack(obj);
    std::optional<int64_t> opt_value;
    if (_prop == TensorProperty::SIZE) {
      if (_index >= tensor.dim()) {
        return false;
      }
      opt_value = tensor.sym_size(_index).maybe_as_int();
    } else if (_prop == TensorProperty::STRIDE) {
      if (_index >= tensor.dim()) {
        return false;
      }
      opt_value = tensor.sym_stride(_index).maybe_as_int();
    } else if (_prop == TensorProperty::STORAGE_OFFSET) {
      opt_value = tensor.sym_storage_offset().maybe_as_int();
    } else {
      TORCH_CHECK(false, "Unknown property");
    }

    if (!opt_value.has_value()) {
      return false;
    }

    PyObject* py_value =
        PyLong_FromLongLong(opt_value.value()); // New reference
    bool result = _guard_manager->check_nopybind(py_value);
    Py_DECREF(py_value);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    // check that its a tensor
    if (!THPVariable_CheckExact(obj) && !THPVariable_Check(obj)) {
      return GuardDebugInfo(false, "not a tensor" + get_source(), 0);
    }
    const at::Tensor& tensor = THPVariable_Unpack(obj);
    std::optional<int64_t> opt_value;
    if (_prop == TensorProperty::SIZE) {
      if (_index >= tensor.dim()) {
        return GuardDebugInfo(false, "tensor has too few dimensions", 0);
      }
      opt_value = tensor.sym_size(_index).maybe_as_int();
    } else if (_prop == TensorProperty::STRIDE) {
      if (_index >= tensor.dim()) {
        return GuardDebugInfo(false, "tensor has too few dimensions", 0);
      }
      opt_value = tensor.sym_stride(_index).maybe_as_int();
    } else if (_prop == TensorProperty::STORAGE_OFFSET) {
      opt_value = tensor.sym_storage_offset().maybe_as_int();
    } else {
      return GuardDebugInfo(false, "unknown property", 0);
    }

    if (!opt_value.has_value()) {
      return GuardDebugInfo(false, "symbolic values found", 0);
    }

    PyObject* py_value =
        PyLong_FromLongLong(opt_value.value()); // New reference
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(py_value);
    Py_DECREF(py_value);
    return result;
  }

  std::string repr() const override {
    // Helpful when printing GuardManager tree structure.
    return fmt::format(
        "TensorPropertyGuardAccessor<{}>({})", to_string(_prop), _index);
  }

 public: // cloning functions
  TensorPropertyGuardAccessor(
      GuardManager* guard_manager,
      TensorPropertyGuardAccessor<_prop>* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<TensorPropertyGuardAccessor<_prop>>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(TensorPropertyGuardAccessor<_prop>* to) {
    to->_index = _index;
  }

 private:
  Py_ssize_t _index{-1};
};

/**
 * Indexed Guard Accessor that retrieves a value from the child
 * and sends a (index, source) to the parent.
 */
class IndexedGuardAccessor : public GuardAccessor {
 public:
  IndexedGuardAccessor(
      RootGuardManager* root,
      py::int_ index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            index,
            std::move(source),
            example_value,
            guard_manager_enum),
        _index(index) {}
  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* tuple = PyTuple_Pack(2, _index.ptr(), obj); // New reference
    bool result = _guard_manager->check_nopybind(tuple);
    Py_DECREF(tuple);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* tuple = PyTuple_Pack(2, _index.ptr(), obj); // New reference
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(tuple);
    Py_DECREF(tuple);
    return result;
  }

  std::string repr() const override {
    // Helpful when printing GuardManager tree structure.
    return "IndexedGuardAccesor(" +
        std::to_string(py::cast<Py_ssize_t>(_index)) + ")";
  }

 public: // cloning functions
  IndexedGuardAccessor(GuardManager* guard_manager, IndexedGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<IndexedGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(IndexedGuardAccessor* to) {
    to->_index = _index;
  }

 private:
  py::int_ _index{-1};
};

/**
 * Represents tensor.grad accessor.
 */
class GradGuardAccessor : public GuardAccessor {
 public:
  GradGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    // check that its a tensor
    if (!THPVariable_CheckExact(obj) && !THPVariable_Check(obj)) {
      return false;
    }
    PyObject* grad =
        THPVariable_Wrap(THPVariable_Unpack(obj).grad()); // New reference
    bool result = _guard_manager->check_nopybind(grad);
    // For undefined tensor, THPVariable_Wrap returns Py_RETURN_NONE. So, no
    // need of Py_XDECREF.
    Py_DECREF(grad);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    // check that its a tensor
    if (!THPVariable_CheckExact(obj) && !THPVariable_Check(obj)) {
      return GuardDebugInfo(
          false, "not a tensor - grad field is accessed " + get_source(), 0);
    }
    PyObject* grad =
        THPVariable_Wrap(THPVariable_Unpack(obj).grad()); // New reference
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(grad);
    // For undefined tensor, THPVariable_Wrap returns Py_RETURN_NONE. So, no
    // need of Py_XDECREF.
    Py_DECREF(grad);
    return result;
  }

  std::string repr() const override {
    // Helpful when printing GuardManager tree structure.
    return "GradGuardAccessor(grad)";
  }

 public: // cloning functions
  GradGuardAccessor(GuardManager* guard_manager, GradGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GradGuardAccessor>(cloned_root, clone_filter_fn);
  }
};

/**
 * Represents func.__defaults__ accessor.
 */
class FuncDefaultsGuardAccessor : public GuardAccessor {
 public:
  FuncDefaultsGuardAccessor(
      RootGuardManager* root,
      py::object name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetDefaults(func); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    return _guard_manager->check_nopybind(x);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetDefaults(func);
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false,
          std::string(repr() + ": Not a function on ") + get_source(),
          0);
    }

    return _guard_manager->check_verbose_nopybind(x);
  }

  std::string repr() const override {
    return "FuncDefaultsGuardAccessor";
  }

 public: // cloning functions
  FuncDefaultsGuardAccessor(
      GuardManager* guard_manager,
      FuncDefaultsGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }
  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<FuncDefaultsGuardAccessor>(
        cloned_root, clone_filter_fn);
  }
};

/**
 * Represents func.__kwdefaults__ accessor.
 */
class FuncKwDefaultsGuardAccessor : public GuardAccessor {
 public:
  FuncKwDefaultsGuardAccessor(
      RootGuardManager* root,
      py::object name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetKwDefaults(func); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    return _guard_manager->check_nopybind(x);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetKwDefaults(func);
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false,
          std::string(repr() + ": Not a function on ") + get_source(),
          0);
    }

    return _guard_manager->check_verbose_nopybind(x);
  }

  std::string repr() const override {
    return "FuncKwDefaultsGuardAccessor";
  }

 public: // cloning functions
  FuncKwDefaultsGuardAccessor(
      GuardManager* guard_manager,
      FuncKwDefaultsGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<FuncKwDefaultsGuardAccessor>(
        cloned_root, clone_filter_fn);
  }
};

/**
 * Represents f_globals accessor. This sits as a child accessor of the
 * RootGuardManager.
 */
class GlobalsGuardAccessor : public GuardAccessor {
 public:
  GlobalsGuardAccessor(
      RootGuardManager* root,
      py::dict globals_dict,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            globals_dict,
            std::move(source),
            example_value,
            guard_manager_enum),
        _globals_dict(globals_dict.ptr()) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    // Ignore the obj arg. This is required to satisfy the function signature.
    // Just pass on the globals dict to the child manager.
    return _guard_manager->check_nopybind(_globals_dict);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    // Ignore the obj arg. This is required to satisfy the function signature.
    // Just pass on the globals dict to the child manager.
    return _guard_manager->check_verbose_nopybind(_globals_dict);
  }

  std::string repr() const override {
    return "GlobalsGuardAccessor";
  }

  bool check_nopybind(FrameLocalsMapping* map, bool matches_dict_tag) override {
    // Ensure that we don't construct the framelocals to dict here.
    return _guard_manager->check_nopybind(_globals_dict);
  }

 public: // cloning functions
  GlobalsGuardAccessor(GuardManager* guard_manager, GlobalsGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GlobalsGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(GlobalsGuardAccessor* to) {
    to->_globals_dict = _globals_dict;
  }

 private:
  // no need of py::object here because the globals_dict is already passed on to
  // the base class as accessor_key which is a py::object.
  PyObject* _globals_dict{nullptr};
};

/**
 * Represent type(...) accessor.
 */
class TypeGuardAccessor : public GuardAccessor {
 public:
  // name = __type_accessor__, a unique string used as attribute name.
  TypeGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = (PyObject*)Py_TYPE(obj); // borrowed ref
    return _guard_manager->check_nopybind(x);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = (PyObject*)Py_TYPE(obj); // borrowed ref
    return _guard_manager->check_verbose_nopybind(x);
  }

  std::string repr() const override {
    return "TypeGuardAccessor";
  }

 public: // cloning functions
  TypeGuardAccessor(GuardManager* guard_manager, TypeGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<TypeGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(TypeGuardAccessor* to) {}
};

/**
 * Represent x.__dict__ accessor, where x is type object.
 */
class TypeDictGuardAccessor : public GuardAccessor {
 public:
  // name = __type_dict_accessor__, a unique string used as attribute name.
  TypeDictGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  //
  // In CPython 3.12+, types with Py_TPFLAGS_MANAGED_DICT (e.g. enum.Enum)
  // can have tp_dict=NULL because the dict is lazily materialized. Use
  // PyType_GetDict() which handles this transparently. It returns a new
  // reference, so we must decref after use.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    if (!PyType_Check(obj)) {
      return false;
    }
#if PY_VERSION_HEX >= 0x030C0000
    PyObject* x = PyType_GetDict((PyTypeObject*)obj); // new ref
    if (x == nullptr) {
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
#else
    PyObject* x = ((PyTypeObject*)obj)->tp_dict; // borrowed ref
    if (x == nullptr) {
      return false;
    }
    return _guard_manager->check_nopybind(x);
#endif
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    if (!PyType_Check(obj)) {
      return GuardDebugInfo(false, "expected a type on " + repr(), 0);
    }
#if PY_VERSION_HEX >= 0x030C0000
    PyObject* x = PyType_GetDict((PyTypeObject*)obj); // new ref
    if (x == nullptr) {
      return GuardDebugInfo(false, "null type dict on " + repr(), 0);
    }
    auto result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
#else
    PyObject* x = ((PyTypeObject*)obj)->tp_dict; // borrowed ref
    if (x == nullptr) {
      return GuardDebugInfo(false, "null type dict on " + repr(), 0);
    }
    return _guard_manager->check_verbose_nopybind(x);
#endif
  }

  std::string repr() const override {
    return "TypeDictGuardAccessor";
  }

 public: // cloning functions
  TypeDictGuardAccessor(
      GuardManager* guard_manager,
      TypeDictGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<TypeDictGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(TypeDictGuardAccessor* to) {}
};

/**
 * Represent x.__mro__ accessor, where x is type object.
 */
class TypeMROGuardAccessor : public GuardAccessor {
 public:
  // name = __type_mro_accessor__, a unique string used as attribute name.
  TypeMROGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    if (!PyType_Check(obj)) {
      return false;
    }
    PyObject* x = ((PyTypeObject*)obj)->tp_mro; // borrowed ref
    return x != nullptr && _guard_manager->check_nopybind(x);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    if (!PyType_Check(obj)) {
      return GuardDebugInfo(false, "expected a type on " + repr(), 0);
    }
    PyObject* x = ((PyTypeObject*)obj)->tp_mro; // borrowed ref
    if (x == nullptr) {
      return GuardDebugInfo(false, "null type MRO on " + repr(), 0);
    }
    return _guard_manager->check_verbose_nopybind(x);
  }

  std::string repr() const override {
    return "TypeMROGuardAccessor";
  }

 public: // cloning functions
  TypeMROGuardAccessor(GuardManager* guard_manager, TypeMROGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<TypeMROGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(TypeMROGuardAccessor* to) {}
};

/**
 * Getitem tuple_iterator accessor.
 */
class TupleIteratorGetItemAccessor : public GuardAccessor {
 public:
  TupleIteratorGetItemAccessor(
      RootGuardManager* root,
      py::object index,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            index,
            std::move(source),
            example_value,
            guard_manager_enum),
        _index(py::cast<Py_ssize_t>(std::move(index))) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    _PyTupleIterObject* it = (_PyTupleIterObject*)obj;
    PyObject* x =
        PyTuple_GET_ITEM(it->it_seq, it->it_index + _index); // borrowed ref
    if (x == nullptr) {
      // Out of range.
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    _PyTupleIterObject* it = (_PyTupleIterObject*)obj;
    PyObject* x =
        PyTuple_GET_ITEM(it->it_seq, it->it_index + _index); // borrowed ref
    if (x == nullptr) {
      // Out of range.
      PyErr_Clear();
      return GuardDebugInfo(false, std::string("IndexError ") + repr(), 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    return result;
  }

  std::string repr() const override {
    return fmt::format("TupleIteratorGetItemAccessor({})", _index);
  }

 public: // cloning functions
  TupleIteratorGetItemAccessor(
      GuardManager* guard_manager,
      TupleIteratorGetItemAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<TupleIteratorGetItemAccessor>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(TupleIteratorGetItemAccessor* to) {
    to->_index = _index;
  }

 private:
  Py_ssize_t _index{-1};
};

/**
 * GlobalWeakRef accessor. Dynamo can insert a weakref object into the frame
 * globals. This accessor reads the globals and then calls the weakref object
 * to get the underlying object. This is a child of GlobalsGuardAccessor.
 * Therefore, we will get the globals dict while calling check_nopybind.
 */
class GlobalWeakRefGuardAccessor : public GuardAccessor {
 public:
  GlobalWeakRefGuardAccessor(
      RootGuardManager* root,
      py::object global_name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            global_name,
            std::move(source),
            example_value,
            guard_manager_enum),
        _global_name(global_name.ptr()) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    // obj is globals dict because GlobalWeakRefGuardAccessor has to be a
    // child of GlobalsGuardAccessor.
    PyObject* weakref = PyDict_GetItem(obj, _global_name); // borrowed ref
    if (weakref == nullptr) {
      // The weakref is not in the globals dict.
      PyErr_Clear();
      return false;
    }

    if (!PyWeakref_Check(weakref)) {
      return false;
    }

    PyObject* x = nullptr;
    if (PyWeakref_GetRef(weakref, &x) == -1) { // strong reference
      // error when attempting to call ref
      PyErr_Clear();
      return false;
    }
    if (x == nullptr) {
      // weakref is dead
      x = Py_NewRef(Py_None);
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    // obj is globals dict because GlobalWeakRefGuardAccessor has to be a
    // child of GlobalsGuardAccessor.
    PyObject* weakref = PyDict_GetItem(obj, _global_name); // borrowed ref
    if (weakref == nullptr) {
      // The weakref is not in the globals dict.
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("KeyError on ") + get_source(), 0);
    }

    if (!PyWeakref_Check(weakref)) {
      return GuardDebugInfo(
          false, std::string("Not a weakref ") + get_source(), 0);
    }

    PyObject* x = nullptr;
    if (PyWeakref_GetRef(weakref, &x) == -1) { // strong reference
      // error when attempting to call ref
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("Weakref_GetRef failed ") + get_source(), 0);
    }
    if (x == nullptr) {
      // weakref is dead
      x = Py_NewRef(Py_None);
    }
    auto result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    return "GlobalWeakRefGuardAccessor(" +
        py::str(_global_name).cast<std::string>() + ")";
  }

 public: // cloning functions
  GlobalWeakRefGuardAccessor(
      GuardManager* guard_manager,
      GlobalWeakRefGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }
  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<GlobalWeakRefGuardAccessor>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(GlobalWeakRefGuardAccessor* to) {
    to->_global_name = _global_name;
  }

 private:
  PyObject* _global_name{nullptr};
};

/**
 * Implements weakref call - x_weak()
 */
class WeakRefCallGuardAccessor : public GuardAccessor {
 public:
  WeakRefCallGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    if (!PyWeakref_Check(obj)) {
      return false;
    }

    PyObject* x = nullptr;
    if (PyWeakref_GetRef(obj, &x) == -1) { // strong reference
      // error when attempting to call ref
      PyErr_Clear();
      return false;
    }
    if (x == nullptr) {
      // weakref is dead
      x = Py_NewRef(Py_None);
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    if (!PyWeakref_Check(obj)) {
      return GuardDebugInfo(
          false, std::string("Not a weakref obj ") + get_source(), 0);
    }

    PyObject* x = nullptr;
    if (PyWeakref_GetRef(obj, &x) == -1) { // strong reference
      // error when attempting to call ref
      PyErr_Clear();
      return GuardDebugInfo(
          false, std::string("Weakref_GetRef failed ") + get_source(), 0);
    }
    if (x == nullptr) {
      // weakref is dead
      x = Py_NewRef(Py_None);
    }
    auto result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    return "WeakRefCallGuardAccessor()";
  }

 public: // cloning functions
  WeakRefCallGuardAccessor(
      GuardManager* guard_manager,
      WeakRefCallGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<WeakRefCallGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(WeakRefCallGuardAccessor* to) {}
};

/**
 * Represent x.__code__
 */
class CodeGuardAccessor : public GuardAccessor {
 public:
  // name = __type_mro_accessor__, a unique string used as attribute name.
  CodeGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetCode(func); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    return _guard_manager->check_nopybind(x);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetCode(func);
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false,
          std::string(repr() + ": Not a function on ") + get_source(),
          0);
    }

    return _guard_manager->check_verbose_nopybind(x);
  }

  std::string repr() const override {
    return "CodeGuardAccessor";
  }

 public: // cloning functions
  CodeGuardAccessor(GuardManager* guard_manager, CodeGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<CodeGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(CodeGuardAccessor* to) {}
};

/**
 * Represent x.__closure__
 */
class ClosureGuardAccessor : public GuardAccessor {
 public:
  // name = __type_mro_accessor__, a unique string used as attribute name.
  ClosureGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetClosure(func); // borrowed ref
    if (x == nullptr) {
      PyErr_Clear();
      return false;
    }
    return _guard_manager->check_nopybind(x);
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* func = obj;
    if (PyMethod_Check(obj)) {
      func = PyMethod_GET_FUNCTION(obj); // borrowed ref
    } else if (PyInstanceMethod_Check(obj)) {
      func = PyInstanceMethod_GET_FUNCTION(obj); // borrowed ref
    }
    PyObject* x = PyFunction_GetClosure(func);
    if (x == nullptr) {
      PyErr_Clear();
      return GuardDebugInfo(
          false,
          std::string(repr() + ": Not a function on ") + get_source(),
          0);
    }

    return _guard_manager->check_verbose_nopybind(x);
  }

  std::string repr() const override {
    return "ClosureGuardAccessor";
  }

 public: // cloning functions
  ClosureGuardAccessor(GuardManager* guard_manager, ClosureGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<ClosureGuardAccessor>(cloned_root, clone_filter_fn);
  }

  void clone_visitor(ClosureGuardAccessor* to) {}
};

/**
 * Implements function call no args - e.g, torch.cuda.current_device()
 */
class CallFunctionNoArgsGuardAccessor : public GuardAccessor {
 public:
  CallFunctionNoArgsGuardAccessor(
      RootGuardManager* root,
      py::str name,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            std::move(name),
            std::move(source),
            example_value,
            guard_manager_enum) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    if (!PyCallable_Check(obj)) {
      return false;
    }

    PyObject* x = PyObject_CallNoArgs(obj);
    if (x == nullptr) {
      // Call failed, clear the exception and return false.
      PyErr_Clear();
      return false;
    }

    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    if (!PyCallable_Check(obj)) {
      return GuardDebugInfo(
          false, std::string("Not a callable obj ") + get_source(), 0);
    }

    PyObject* x = PyObject_CallNoArgs(obj);
    if (x == nullptr) {
      // Call failed, clear the exception and return debug info.
      std::string exc_message = get_exception_message();
      PyErr_Clear();
      return GuardDebugInfo(false, exc_message, 0);
    }

    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    return "CallFunctionNoArgsGuardAccessor()";
  }

 public: // cloning functions
  CallFunctionNoArgsGuardAccessor(
      GuardManager* guard_manager,
      CallFunctionNoArgsGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<CallFunctionNoArgsGuardAccessor>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(CallFunctionNoArgsGuardAccessor* to) {}
};

/**
 * Similar to PythonLambdaLeafGuard, this class is a way to allow developers to
 * supply accessor as a python function. This is useful for from_numpy source.
 */
class PythonLambdaGuardAccessor : public GuardAccessor {
 public:
  PythonLambdaGuardAccessor(
      RootGuardManager* root,
      py::function accessor_fn,
      std::string source,
      py::handle example_value,
      py::handle guard_manager_enum)
      : GuardAccessor(
            root,
            accessor_fn,
            std::move(source),
            example_value,
            guard_manager_enum),
        _accessor_fn(std::move(accessor_fn)) {}

  // NB: Intentional duplication between check_nopybind and
  // check_verbose_nopybind.
  bool check_nopybind(PyObject* obj, bool matches_dict_tag = false)
      override { // borrowed ref
    PyObject* x = PyObject_CallOneArg(_accessor_fn.ptr(), obj); // new ref
    if (x == nullptr) {
      // The accessor function failed.
      PyErr_Clear();
      return false;
    }
    bool result = _guard_manager->check_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  GuardDebugInfo check_verbose_nopybind(
      PyObject* obj) override { // borrowed ref
    PyObject* x = PyObject_CallOneArg(_accessor_fn.ptr(), obj); // new ref
    if (x == nullptr) {
      // The accessor function failed.
      std::string exc_message = get_exception_message();
      PyErr_Clear();
      return GuardDebugInfo(false, exc_message, 0);
    }
    GuardDebugInfo result = _guard_manager->check_verbose_nopybind(x);
    Py_DECREF(x);
    return result;
  }

  std::string repr() const override {
    return "PythonLambdaGuardAccessor";
  }

 public: // cloning functions
  PythonLambdaGuardAccessor(
      GuardManager* guard_manager,
      PythonLambdaGuardAccessor* from)
      : GuardAccessor(guard_manager, from) {
    from->clone_visitor(this);
  }

  GuardAccessor* clone(
      RootGuardManager* cloned_root,
      const py::function& clone_filter_fn) override {
    return clone_common<PythonLambdaGuardAccessor>(
        cloned_root, clone_filter_fn);
  }

  void clone_visitor(PythonLambdaGuardAccessor* to) {
    to->_accessor_fn = _accessor_fn;
  }

 private:
  py::object _accessor_fn;
};

void install_object_alias_pattern_guard(
    const std::vector<GuardManager*>& managers,
    const std::vector<size_t>& aliases,
    py::object verbose_code_parts,
    py::object user_stack,
    const std::vector<std::pair<size_t, size_t>>& distinct) {
  TORCH_CHECK(
      !managers.empty() && managers.size() == aliases.size(),
      "Alias guard managers and labels must be nonempty and have the same length");
  TORCH_CHECK(
      std::find(managers.begin(), managers.end(), nullptr) == managers.end(),
      "Alias guard managers must not be None");
  auto* root = managers[0]->get_root();
  // Validate the complete pattern before attaching any participant.
  for (size_t i = 0; i < managers.size(); ++i) {
    TORCH_CHECK(
        managers[i]->get_root() == root,
        "Alias guard managers must share a root");
    TORCH_CHECK(
        aliases[i] <= i && aliases[aliases[i]] == aliases[i],
        "Alias guard labels must identify each class's first participant");
  }
  std::shared_ptr<ObjectAliasPatternState::Peers> peers;
  if (!distinct.empty()) {
    peers = std::make_shared<ObjectAliasPatternState::Peers>(managers.size());
    for (auto [a, b] : distinct) {
      TORCH_CHECK(
          a < aliases.size() && b < aliases.size() && a != b &&
              aliases[a] == a && aliases[b] == b,
          "Distinct pairs must name two different alias labels");
      (*peers)[a].insert(b);
      (*peers)[b].insert(a);
    }
  }
  auto state =
      std::make_shared<ObjectAliasPatternState>(managers.size(), peers);
  std::vector<std::shared_ptr<OBJECT_ALIAS_PATTERN>> guards(managers.size());
  for (size_t i = 0; i < managers.size(); ++i) {
    auto& guard = guards[aliases[i]];
    if (!guard) {
      guard = std::make_shared<OBJECT_ALIAS_PATTERN>(
          root, state, aliases[i], verbose_code_parts, user_stack);
      root->add_relational_guard_resetter(guard);
    }
    managers[i]->add_permitted_leaf_guard(guard);
  }
}

void install_nn_module_hook_membership_guard(
    GuardManager* hooks,
    GuardManager* flags,
    std::vector<bool> expected,
    py::object verbose_code_parts,
    py::object user_stack) {
  TORCH_CHECK(
      hooks != nullptr && flags != nullptr,
      "Hook membership guard managers must not be None");
  TORCH_CHECK(
      hooks->get_root() == flags->get_root(),
      "Hook membership guard managers must share a root");
  auto state = std::make_shared<NNModuleHookMembership>();
  state->expected = std::move(expected);
  state->flags_validation = hooks->get_root()->hook_flags_validation(flags);
  for (bool is_hooks : {true, false}) {
    auto* manager = is_hooks ? hooks : flags;
    auto guard = std::make_shared<NN_MODULE_HOOK_MEMBERSHIP>(
        manager->get_root(), state, is_hooks, verbose_code_parts, user_stack);
    manager->get_root()->add_relational_guard_resetter(guard);
    manager->add_permitted_leaf_guard(std::move(guard));
  }
}

void install_object_aliasing_guard(
    GuardManager* x,
    GuardManager* y,
    py::object verbose_code_parts,
    py::object user_stack) {
  // Adds tensor X is tensor Y guard. This is an example of relational guard.
  // There is one guard object that is shared between two guard managers.
  std::shared_ptr<RelationalGuard> guard = std::make_shared<OBJECT_ALIASING>(
      x->get_root(), std::move(verbose_code_parts), std::move(user_stack));

  // Register the resetter on the root guard manager, so that it can reset
  // the newly added relational guard when the guard eval fails.
  x->get_root()->add_relational_guard_resetter(guard);

  // In case the guard is a DictGuardManager, OBJECT_ALIASING guard is a
  // permitted guard.
  x->add_permitted_leaf_guard(guard);
  y->add_permitted_leaf_guard(guard);
}

void install_no_tensor_aliasing_guard(
    const py::list& guard_managers,
    const py::list& tensor_names,
    py::object verbose_code_parts,
    py::object user_stack) {
  // Adds a guard that checks none of tensors alias. This is an example of
  // relational guard. There is one guard object that is shared between multiple
  // guard managers.
  std::shared_ptr<RelationalGuard> guard = std::make_shared<NO_TENSOR_ALIASING>(
      py::cast<GuardManager*>(guard_managers[0])->get_root(),
      tensor_names,
      std::move(verbose_code_parts),
      std::move(user_stack));

  // Register the resetter on the root guard manager, so that it can reset
  // the newly added relational guard when the guard eval fails.
  py::cast<GuardManager*>(guard_managers[0])
      ->get_root()
      ->add_no_tensor_aliasing_guard(guard);

  for (const auto& guard_manager : guard_managers) {
    py::cast<GuardManager*>(guard_manager)->add_leaf_guard(guard);
  }
}

void install_symbolic_shape_guard(
    const py::list& guard_managers,
    py::int_ nargs_int,
    py::int_ nargs_float,
    py::int_ py_addr,
    py::object py_addr_keep_alive,
    py::object verbose_code_parts,
    py::object user_stack) {
  // Adds a guard that checks symbolic shapes. This is an example of
  // relational guard. There is one guard object that is shared between
  // multiple guard managers.
  std::shared_ptr<RelationalGuard> guard =
      std::make_shared<SYMBOLIC_SHAPE_GUARD>(
          py::cast<GuardManager*>(guard_managers[0])->get_root(),
          std::move(nargs_int),
          std::move(nargs_float),
          std::move(py_addr),
          std::move(py_addr_keep_alive),
          std::move(verbose_code_parts),
          std::move(user_stack));

  // Register the resetter on the root guard manager, so that it can reset
  // the newly added relational guard when the guard eval fails.
  py::cast<GuardManager*>(guard_managers[0])
      ->get_root()
      ->add_relational_guard_resetter(guard);
  for (const auto& guard_manager : guard_managers) {
    py::cast<GuardManager*>(guard_manager)->add_leaf_guard(guard);
  }
}

void install_storage_overlapping_guard_with_checker(
    const std::shared_ptr<StorageOverlapChecker>& checker,
    const py::list& guard_managers,
    const py::object& verbose_code_parts,
    const py::object& user_stack,
    bool overlapping) {
  if (guard_managers.empty()) {
    // If there are no GuardManagers, there's no need to create a
    // STORAGE_OVERLAPPING guard.
    return;
  }

  std::shared_ptr<RelationalGuard> guard =
      std::make_shared<STORAGE_OVERLAPPING>(
          py::cast<GuardManager*>(guard_managers[0])->get_root(),
          overlapping,
          checker,
          verbose_code_parts,
          user_stack);
  py::cast<GuardManager*>(guard_managers[0])
      ->get_root()
      ->add_relational_guard_resetter(guard);
  for (const auto& guard_manager : guard_managers) {
    py::cast<GuardManager*>(guard_manager)->add_leaf_guard(guard);
  }
}

void install_storage_overlapping_guard(
    const py::list& overlapping_guard_managers,
    const py::list& non_overlapping_guard_managers,
    const py::object& verbose_code_parts,
    const py::object& user_stack) {
  // Create a single StorageOverlapChecker that will be shared amongst
  // the 2 STORAGE_OVERLAPPING guards below.
  std::shared_ptr<StorageOverlapChecker> checker =
      std::make_shared<StorageOverlapChecker>(
          overlapping_guard_managers.size(),
          non_overlapping_guard_managers.size());
  // Create the possibly overlapping storage guard.
  install_storage_overlapping_guard_with_checker(
      checker,
      overlapping_guard_managers,
      verbose_code_parts,
      user_stack,
      /* overlapping= */ true);
  // Create the non-overlapping storage guard.
  install_storage_overlapping_guard_with_checker(
      checker,
      non_overlapping_guard_managers,
      verbose_code_parts,
      user_stack,
      /* overlapping= */ false);
}

void install_storage_overlap_partition_guard(
    const py::list& guard_managers,
    const py::object& expected_partition,
    const py::object& expected_storage_groups,
    const py::object& verbose_code_parts,
    const py::object& user_stack) {
  if (guard_managers.empty()) {
    return;
  }

  std::shared_ptr<StorageOverlapPartitionChecker> checker =
      std::make_shared<StorageOverlapPartitionChecker>(
          guard_managers.size(),
          py::cast<std::vector<std::vector<int64_t>>>(expected_partition),
          py::cast<std::vector<std::vector<int64_t>>>(expected_storage_groups));

  for (const auto i : c10::irange(guard_managers.size())) {
    auto* guard_manager = py::cast<GuardManager*>(guard_managers[i]);
    std::shared_ptr<RelationalGuard> guard =
        std::make_shared<STORAGE_OVERLAP_PARTITION>(
            guard_manager->get_root(),
            i,
            checker,
            verbose_code_parts,
            user_stack);
    guard_manager->get_root()->add_relational_guard_resetter(guard);
    guard_manager->add_leaf_guard(guard);
  }
}

C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wdeprecated-volatile")
char flush_cache_by_eviction() {
  constexpr size_t evict_size = 32 * 1024 * 1024;
  std::vector<char> buffer(evict_size, 1);

  volatile char sink = 0;
  for (size_t i = 0; i < buffer.size(); i += 64) {
    sink ^= buffer[i];
  }
  return sink;
}
C10_DIAGNOSTIC_POP()

double profile_guard_manager(
    RootGuardManager* root,
    py::object f_locals,
    int n_iters) {
  PyObject* locals = f_locals.ptr();

  // Warmup to setup fast paths (like dict_tags) for the actual profiling
  for ([[maybe_unused]] const auto _ : c10::irange(5)) {
    root->check_nopybind(locals);
  }

  std::chrono::duration<double> total_elapsed{0.0};
  for ([[maybe_unused]] const auto _ : c10::irange(n_iters)) {
    // Flush the caches to accurately measure the overhead
    // store into a volatile to prevent optimization
    volatile char dummy = flush_cache_by_eviction();
    (void)dummy;

    auto start = std::chrono::high_resolution_clock::now();
    root->check_nopybind(locals);
    auto end = std::chrono::high_resolution_clock::now();
    total_elapsed += end - start;
  }

  // Calculate the average time per iteration in microseconds
  return (total_elapsed.count() * 1e6) / n_iters;
}

} // namespace

// These helpers are exported to Python as raw function pointers on the
// torch._C._dynamo.guards module; see the grouped PyModule_AddObject calls in
// torch_c_dynamo_guards_init below for the rationale.
static void* _torchinductor_pyobject_tensor_data_ptr(PyObject* obj) {
  TORCH_CHECK(
      obj != nullptr && (THPVariable_CheckExact(obj) || THPVariable_Check(obj)),
      "_torchinductor_pyobject_tensor_data_ptr: non-tensor input");
  return THPVariable_Unpack(obj).data_ptr();
}

static PyObject* _torchinductor_thp_device_new(
    int device_type,
    int device_index) {
  return THPDevice_New(
      c10::Device(static_cast<c10::DeviceType>(device_type), device_index));
}

static PyObject* _torchinductor_get_thp_dtype(int dtype) {
  return Py_NewRef(torch::getTHPDtype(static_cast<c10::ScalarType>(dtype)));
}

static PyObject* _torchinductor_get_thp_layout(int layout) {
  return Py_NewRef(torch::getTHPLayout(static_cast<c10::Layout>(layout)));
}

static PyObject* _torchinductor_get_thp_memory_format(int memory_format) {
  return Py_NewRef(torch::utils::getTHPMemoryFormat(
      static_cast<c10::MemoryFormat>(memory_format)));
}

void* convert_to_root_guard_manager(py::object root) {
  // For invalidated guards, return nullptr
  if (root.is(py::none())) {
    return nullptr;
  }
  RootGuardManager* root_mgr = std::move(root).cast<RootGuardManager*>();
  return (void*)root_mgr;
}

bool run_root_guard_manager(void* root, FrameLocalsMapping* f_locals) {
  // for invalidated guards, return false
  if (root == nullptr) {
    return false;
  }

#ifdef GUARD_INSTRUCTION_COUNT
  auto n = count_instructions(
      [&] { ((RootGuardManager*)root)->check_nopybind(f_locals); });
  std::cout << "#instructions in guard eval = " << n << std::endl << std::flush;
#endif

  return ((RootGuardManager*)root)->check_nopybind(f_locals);
}

bool root_guard_manager_has_no_guards(void* root) {
  if (root == nullptr) {
    return false;
  }
  return ((RootGuardManager*)root)->has_no_guards();
}

PyObject* torch_c_dynamo_guards_init() {
  // initialize TensorGuardsType
  TensorGuardsType.tp_name = "torch._C._dynamo.guards.TensorGuards";
  TensorGuardsType.tp_basicsize = sizeof(TensorGuards);
  TensorGuardsType.tp_itemsize = 0;
  TensorGuardsType.tp_dealloc = (destructor)TensorGuards_dealloc;
  TensorGuardsType.tp_flags = Py_TPFLAGS_DEFAULT;
  TensorGuardsType.tp_doc = "Check properties of a torch.Tensor";
  TensorGuardsType.tp_methods = TensorGuards_methods;
  TensorGuardsType.tp_init = (initproc)TensorGuards_init;
  TensorGuardsType.tp_new = TensorGuards_new;

  if (PyType_Ready(&TensorGuardsType) < 0)
    return nullptr;

  GlobalStateGuardType.tp_name = "torch._C._dynamo.guards.GlobalStateGuard";
  GlobalStateGuardType.tp_basicsize = sizeof(GlobalStateGuard);
  GlobalStateGuardType.tp_itemsize = 0;
  GlobalStateGuardType.tp_flags = Py_TPFLAGS_DEFAULT;
  GlobalStateGuardType.tp_doc = "Guard on PyTorch global flags such as no_grad";
  GlobalStateGuardType.tp_methods = GlobalStateGuard_methods;
  GlobalStateGuardType.tp_init = (initproc)GlobalStateGuard_init;
  GlobalStateGuardType.tp_new = PyType_GenericNew;

  if (PyType_Ready(&GlobalStateGuardType) < 0)
    return nullptr;

  static std::array<PyMethodDef, 16> _methods{
      {{"check_type_id",
        castPyCFunctionFast(check_type_id),
        METH_FASTCALL,
        nullptr},
       {"check_obj_id",
        castPyCFunctionFast(check_obj_id),
        METH_FASTCALL,
        nullptr},
       {"assert_size_stride",
        castPyCFunctionFast(assert_size_stride),
        METH_FASTCALL,
        nullptr},
       {"assert_size_stride_grouped",
        castPyCFunctionFast(assert_size_stride_grouped),
        METH_FASTCALL,
        nullptr},
       {"assert_alignment",
        castPyCFunctionFast(assert_alignment),
        METH_FASTCALL,
        nullptr},
       {"copy_if_misaligned", copy_if_misaligned, METH_O, nullptr},
       {"dict_version", dict_version, METH_O, nullptr},
       {"_empty_strided_cpu",
        castPyCFunctionFast(_empty_strided_cpu),
        METH_FASTCALL,
        nullptr},
       {"_empty_strided_cpu_pinned",
        castPyCFunctionFast(_empty_strided_cpu_pinned),
        METH_FASTCALL,
        nullptr},
       {"_empty_strided_cuda",
        castPyCFunctionFast(_empty_strided_cuda),
        METH_FASTCALL,
        nullptr},
       {"_empty_strided_xpu",
        castPyCFunctionFast(_empty_strided_xpu),
        METH_FASTCALL,
        nullptr},
       {"_empty_strided_mtia",
        castPyCFunctionFast(_empty_strided_mtia),
        METH_FASTCALL,
        nullptr},
       {"_empty_strided_mps",
        castPyCFunctionFast(_empty_strided_mps),
        METH_FASTCALL,
        nullptr},
       {"_alloc_from_pool",
        castPyCFunctionFast(_alloc_from_pool),
        METH_FASTCALL,
        nullptr},
       {"_reinterpret_tensor",
        castPyCFunctionFast(_reinterpret_tensor),
        METH_FASTCALL,
        nullptr},
       {nullptr, nullptr, 0, nullptr}}};

  static PyModuleDef _module{
      PyModuleDef_HEAD_INIT,
      "torch._C._dynamo.guards",
      "Module containing checks on tensors",
      -1,
      _methods.data()};

  auto m = PyModule_Create(&_module);
  if (!m)
    return nullptr;

#ifdef Py_GIL_DISABLED
  PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif

  Py_INCREF(&TensorGuardsType);
  if (PyModule_AddObject(m, "TensorGuards", (PyObject*)&TensorGuardsType) < 0) {
    Py_DECREF(&TensorGuardsType);
    Py_DECREF(m);
    return nullptr;
  }

  Py_INCREF(&GlobalStateGuardType);
  if (PyModule_AddObject(
          m, "GlobalStateGuard", (PyObject*)&GlobalStateGuardType) < 0) {
    Py_DECREF(&GlobalStateGuardType);
    Py_DECREF(m);
    return nullptr;
  }

  // Expose helper function pointers on the torch._C._dynamo.guards module so
  // TorchInductor cpp_wrapper generated code can resolve these libtorch_python
  // helpers at runtime instead of at link time. This is required in fbcode,
  // where libtorch_python symbols are absent from the executable's dynamic
  // symbol table, so the generated JIT .so cannot link them directly; it reads
  // the pointers back via PyLong_AsVoidPtr (see the torch_python_* wrappers in
  // torch/csrc/inductor/cpp_wrapper/common.h).
  const auto expose_inductor_symbol = [&](const char* name, auto fn) {
    return PyModule_AddObject(
               m, name, PyLong_FromVoidPtr(reinterpret_cast<void*>(fn))) >= 0;
  };
  if (!expose_inductor_symbol(
          "_torchinductor_pyobject_tensor_data_ptr",
          &_torchinductor_pyobject_tensor_data_ptr) ||
      !expose_inductor_symbol(
          "_torchinductor_thp_device_new", &_torchinductor_thp_device_new) ||
      !expose_inductor_symbol(
          "_torchinductor_get_thp_dtype", &_torchinductor_get_thp_dtype) ||
      !expose_inductor_symbol(
          "_torchinductor_get_thp_layout", &_torchinductor_get_thp_layout) ||
      !expose_inductor_symbol(
          "_torchinductor_get_thp_memory_format",
          &_torchinductor_get_thp_memory_format) ||
      !expose_inductor_symbol(
          "_torchinductor_thp_variable_wrap",
          static_cast<PyObject* (*)(const at::TensorBase&)>(
              &THPVariable_Wrap)) ||
      !expose_inductor_symbol(
          "_torchinductor_thputils_unpack_int",
          static_cast<int32_t (*)(PyObject*)>(&THPUtils_unpackInt))) {
    return nullptr;
  }

  auto py_m = py::handle(m).cast<py::module>();
  py::class_<GuardDebugInfo, std::unique_ptr<GuardDebugInfo>>(
      py_m, "GuardDebugInfo")
      .def(py::init<bool, py::list, int>())
      .def(py::init<bool, py::list, int, py::object>())
      .def("__str__", &GuardDebugInfo::to_string)
      .def_readonly("result", &GuardDebugInfo::result)
      .def_readonly("verbose_code_parts", &GuardDebugInfo::verbose_code_parts)
      .def_readonly("num_guards_executed", &GuardDebugInfo::num_guards_executed)
      .def_readonly("user_stack", &GuardDebugInfo::user_stack);

  py::class_<LocalState>(py_m, "LocalState")
      .def(py::init<>())
      .def(py::pickle(
          [](const LocalState& state) {
            return py::make_tuple(
                state.dispatch_modifier.included_.raw_repr(),
                state.dispatch_modifier.excluded_.raw_repr(),
                state.override_dispatch_key_set.raw_repr(),
                state.grad_mode_enabled,
                state.should_mask_python_keys);
          },
          [](const py::tuple& t) {
            TORCH_CHECK(t.size() == 5, "LocalState expected 5 values");
            LocalState state;
            state.dispatch_modifier.included_ = c10::DispatchKeySet(
                c10::DispatchKeySet::RAW, t[0].cast<uint64_t>());
            state.dispatch_modifier.excluded_ = c10::DispatchKeySet(
                c10::DispatchKeySet::RAW, t[1].cast<uint64_t>());
            state.override_dispatch_key_set = c10::DispatchKeySet(
                c10::DispatchKeySet::RAW, t[2].cast<uint64_t>());
            state.grad_mode_enabled = t[3].cast<bool>();
            state.should_mask_python_keys = t[4].cast<bool>();
            return state;
          }));

  // Leaf Guards
  py::class_<LeafGuard, std::shared_ptr<LeafGuard>>(py_m, "LeafGuard")
      .def("verbose_code_parts", &LeafGuard::verbose_code_parts);
  py::class_<LAMBDA_GUARD, LeafGuard, std::shared_ptr<LAMBDA_GUARD>>(
      py_m, "LAMBDA_GUARD")
      .def(py::init<RootGuardManager*, py::function, py::list, py::object>())
      .def("__call__", &LAMBDA_GUARD::check);
  py::class_<
      ORDERED_DICT_ORDER_MATCH,
      LeafGuard,
      std::shared_ptr<ORDERED_DICT_ORDER_MATCH>>(
      py_m, "ORDERED_DICT_ORDER_MATCH")
      .def(py::init<
           RootGuardManager*,
           std::vector<Py_ssize_t>,
           py::list,
           py::object>())
      .def("__call__", &ORDERED_DICT_ORDER_MATCH::check);
  py_m.def(
      "ordered_dict_keys",
      ordered_dict_snapshot<py::object>,
      py::arg("value"),
      py::kw_only(),
      py::arg("empty_only") = false);
  py_m.def("frozenset_member_hashes", [](py::handle value) {
    TORCH_CHECK_TYPE(PyFrozenSet_Check(value.ptr()), "expected a frozenset");
    py::scoped_critical_section lock(value);
    // Its entries never mutate. Visit them in the same order as
    // frozenset.__iter__.
    auto* set = reinterpret_cast<PySetObject*>(value.ptr());
    std::vector<Py_hash_t> hashes;
    hashes.reserve(set->used);
    for (Py_ssize_t pos = 0; pos <= set->mask; ++pos) {
      const auto& entry = set->table[pos];
      if (entry.key != nullptr && entry.hash != -1) {
        hashes.push_back(entry.hash);
      }
    }
    return hashes;
  });
  py_m.def("frozenset_probe_indices", [](py::handle value, Py_hash_t hash) {
    TORCH_CHECK_TYPE(PyFrozenSet_Check(value.ptr()), "expected a frozenset");
    auto* set = reinterpret_cast<PySetObject*>(value.ptr());
    py::scoped_critical_section lock(value);
    const auto mask = static_cast<size_t>(set->mask);
    std::vector<Py_ssize_t> indices(mask + 1);
    Py_ssize_t index = 0;
    for (size_t i = 0; i <= mask; ++i) {
      if (set->table[i].key != nullptr && set->table[i].hash != -1) {
        indices[i] = index++;
      }
    }
    // Match CPython's set_lookkey probe order without running user comparisons.
    constexpr size_t linear_probes = 9;
    size_t perturb = static_cast<size_t>(hash);
    size_t i = perturb & mask;
    std::vector<Py_ssize_t> result;
    for (;;) {
      size_t end = i + linear_probes <= mask ? i + linear_probes : i;
      for (size_t pos = i; pos <= end; ++pos) {
        const auto& entry = set->table[pos];
        if (entry.key == nullptr) {
          return result;
        }
        if (entry.hash == hash) {
          result.push_back(indices[pos]);
        }
      }
      perturb >>= 5;
      i = (i * 5 + 1 + perturb) & mask;
    }
  });
  py_m.def("same_set_layout", &same_set_layout);
  py_m.def("set_literal_order_matches", &set_literal_order_matches);
  py_m.def("ordered_dict_key_hashes", [](py::handle value) {
    return ordered_dict_snapshot<std::pair<py::object, Py_hash_t>>(
        value, false);
  });
  py::class_<TYPE_MATCH, LeafGuard, std::shared_ptr<TYPE_MATCH>>(
      py_m, "TYPE_MATCH")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &TYPE_MATCH::check);
  py::class_<
      FAKE_SCRIPT_TYPE_MATCH,
      LeafGuard,
      std::shared_ptr<FAKE_SCRIPT_TYPE_MATCH>>(py_m, "FAKE_SCRIPT_TYPE_MATCH")
      .def(py::init<
           RootGuardManager*,
           py::object,
           py::object,
           py::list,
           py::object>())
      .def("__call__", &FAKE_SCRIPT_TYPE_MATCH::check);
  py::class_<ID_MATCH, LeafGuard, std::shared_ptr<ID_MATCH>>(py_m, "ID_MATCH")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &ID_MATCH::check);
  py::class_<NONE_MATCH, LeafGuard, std::shared_ptr<NONE_MATCH>>(
      py_m, "NONE_MATCH")
      .def(py::init<RootGuardManager*, py::list, py::object>())
      .def("__call__", &NONE_MATCH::check);
  py::class_<TRUE_MATCH, LeafGuard, std::shared_ptr<TRUE_MATCH>>(
      py_m, "TRUE_MATCH")
      .def(py::init<RootGuardManager*, py::list, py::object>())
      .def("__call__", &TRUE_MATCH::check);
  py::class_<FALSE_MATCH, LeafGuard, std::shared_ptr<FALSE_MATCH>>(
      py_m, "FALSE_MATCH")
      .def(py::init<RootGuardManager*, py::list, py::object>())
      .def("__call__", &FALSE_MATCH::check);
  py::class_<EQUALS_MATCH, LeafGuard, std::shared_ptr<EQUALS_MATCH>>(
      py_m, "EQUALS_MATCH")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &EQUALS_MATCH::check);
  py::class_<LENGTH_CHECK, LeafGuard, std::shared_ptr<LENGTH_CHECK>>(
      py_m, "LENGTH_CHECK")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &LENGTH_CHECK::check);
  py::class_<DICT_LENGTH, LeafGuard, std::shared_ptr<DICT_LENGTH>>(
      py_m, "DICT_LENGTH")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &DICT_LENGTH::check);
  py::class_<DEFAULT_DEVICE, LeafGuard, std::shared_ptr<DEFAULT_DEVICE>>(
      py_m, "DEFAULT_DEVICE")
      .def(py::init<RootGuardManager*, py::list, py::object>())
      .def("__call__", &DEFAULT_DEVICE::check);
  py::class_<NOT_NONE, LeafGuard, std::shared_ptr<NOT_NONE>>(py_m, "NOT_NONE")
      .def(py::init<RootGuardManager*, py::list, py::object>())
      .def("__call__", &NOT_NONE::check);
  py::class_<
      MAPPING_KEYS_MATCH,
      LeafGuard,
      std::shared_ptr<MAPPING_KEYS_MATCH>>(py_m, "MAPPING_KEYS_MATCH")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &MAPPING_KEYS_MATCH::check);
  py::class_<
      TUPLE_ITERATOR_LEN,
      LeafGuard,
      std::shared_ptr<TUPLE_ITERATOR_LEN>>(py_m, "TUPLE_ITERATOR_LEN")
      .def(py::init<
           RootGuardManager*,
           py::object,
           py::object,
           py::list,
           py::object>())
      .def("__call__", &TUPLE_ITERATOR_LEN::check);
  py::class_<
      RANGE_ITERATOR_MATCH,
      LeafGuard,
      std::shared_ptr<RANGE_ITERATOR_MATCH>>(py_m, "RANGE_ITERATOR_MATCH")
      .def(py::init<
           RootGuardManager*,
           py::object,
           py::object,
           py::object,
           py::object,
           py::list,
           py::object>())
      .def("__call__", &RANGE_ITERATOR_MATCH::check);
  py::class_<GLOBAL_STATE, LeafGuard, std::shared_ptr<GLOBAL_STATE>>(
      py_m, "GLOBAL_STATE")
      .def(py::init<RootGuardManager*, py::list, py::object>())
      .def("check_verbose", &GLOBAL_STATE::check_verbose)
      .def("__call__", &GLOBAL_STATE::check);
  py::class_<
      TORCH_FUNCTION_MODE_STACK,
      LeafGuard,
      std::shared_ptr<TORCH_FUNCTION_MODE_STACK>>(
      py_m, "TORCH_FUNCTION_MODE_STACK")
      .def(py::init<RootGuardManager*, py::list, py::list, py::object>())
      .def("__call__", &TORCH_FUNCTION_MODE_STACK::check);
  py::class_<NO_HASATTR, LeafGuard, std::shared_ptr<NO_HASATTR>>(
      py_m, "NO_HASATTR")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &NO_HASATTR::check);
  py::class_<DICT_CONTAINS, LeafGuard, std::shared_ptr<DICT_CONTAINS>>(
      py_m, "DICT_CONTAINS")
      .def(
          py::init<RootGuardManager*, bool, py::object, py::list, py::object>())
      .def("__call__", &DICT_CONTAINS::check);
  py::class_<SET_CONTAINS, LeafGuard, std::shared_ptr<SET_CONTAINS>>(
      py_m, "SET_CONTAINS")
      .def(
          py::init<RootGuardManager*, bool, py::object, py::list, py::object>())
      .def("__call__", &SET_CONTAINS::check);
  py::class_<DUAL_LEVEL_MATCH, LeafGuard, std::shared_ptr<DUAL_LEVEL_MATCH>>(
      py_m, "DUAL_LEVEL_MATCH")
      .def(py::init<RootGuardManager*, int64_t, py::list, py::object>())
      .def("__call__", &DUAL_LEVEL_MATCH::check);
  py::class_<
      AUTOGRAD_SAVED_TENSORS_HOOKS,
      LeafGuard,
      std::shared_ptr<AUTOGRAD_SAVED_TENSORS_HOOKS>>(
      py_m, "AUTOGRAD_SAVED_TENSORS_HOOKS")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &AUTOGRAD_SAVED_TENSORS_HOOKS::check);
  py::class_<FLOAT_IS_NAN, LeafGuard, std::shared_ptr<FLOAT_IS_NAN>>(
      py_m, "FLOAT_IS_NAN")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &FLOAT_IS_NAN::check);
  py::class_<COMPLEX_IS_NAN, LeafGuard, std::shared_ptr<COMPLEX_IS_NAN>>(
      py_m, "COMPLEX_IS_NAN")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &COMPLEX_IS_NAN::check);
  py::class_<
      DIMENSION_DYNAMIC_MARKING_GUARD,
      LeafGuard,
      std::shared_ptr<DIMENSION_DYNAMIC_MARKING_GUARD>>(
      py_m, "DIMENSION_DYNAMIC_MARKING_GUARD")
      .def(py::init<
           RootGuardManager*,
           py::dict,
           py::list,
           py::dict,
           py::list,
           py::object>())
      .def("__call__", &DIMENSION_DYNAMIC_MARKING_GUARD::check);
  py::class_<DICT_VERSION, LeafGuard, std::shared_ptr<DICT_VERSION>>(
      py_m, "DICT_VERSION")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &DICT_VERSION::check);
  py::class_<
      DISPATCH_KEY_SET_MATCH,
      LeafGuard,
      std::shared_ptr<DISPATCH_KEY_SET_MATCH>>(py_m, "DISPATCH_KEY_SET_MATCH")
      .def(py::init<RootGuardManager*, py::object, py::list, py::object>())
      .def("__call__", &DISPATCH_KEY_SET_MATCH::check);
  py::class_<TENSOR_MATCH, LeafGuard, std::shared_ptr<TENSOR_MATCH>>(
      py_m, "TENSOR_MATCH")
      .def(py::init<
           RootGuardManager*,
           py::object,
           py::object,
           py::object,
           py::str,
           py::list,
           py::object,
           py::type,
           py::object,
           bool>())
      .def("__call__", &TENSOR_MATCH::check);
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<RelationalGuard, LeafGuard, std::shared_ptr<RelationalGuard>>(
      py_m, "RelationalGuard")
      .def("get_group_id", [](const RelationalGuard& guard) {
        return reinterpret_cast<uintptr_t>(guard.group_identity());
      });
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      NN_MODULE_HOOK_MEMBERSHIP,
      RelationalGuard,
      std::shared_ptr<NN_MODULE_HOOK_MEMBERSHIP>>(
      py_m, "NN_MODULE_HOOK_MEMBERSHIP");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      OBJECT_ALIASING,
      RelationalGuard,
      std::shared_ptr<OBJECT_ALIASING>>(py_m, "OBJECT_ALIASING");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      NO_TENSOR_ALIASING,
      RelationalGuard,
      std::shared_ptr<NO_TENSOR_ALIASING>>(py_m, "NO_TENSOR_ALIASING");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      STORAGE_OVERLAPPING,
      RelationalGuard,
      std::shared_ptr<STORAGE_OVERLAPPING>>(py_m, "STORAGE_OVERLAPPING");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      STORAGE_OVERLAP_PARTITION,
      RelationalGuard,
      std::shared_ptr<STORAGE_OVERLAP_PARTITION>>(
      py_m, "STORAGE_OVERLAP_PARTITION");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      SYMBOLIC_SHAPE_GUARD,
      RelationalGuard,
      std::shared_ptr<SYMBOLIC_SHAPE_GUARD>>(py_m, "SYMBOLIC_SHAPE_GUARD");

  // Guard Accessors - These are present so that we can iterate over the
  // GuardManager hierarchy. We intentionally do not provide even an init
  // function on these, because these should be constructed from within C++.
  py::class_<GuardAccessor, std::unique_ptr<GuardAccessor>>(
      py_m, "GuardAccessor")
      .def("repr", &GuardAccessor::repr);
  py::class_<
      GetAttrGuardAccessor,
      GuardAccessor,
      std::unique_ptr<GetAttrGuardAccessor>>(py_m, "GetAttrGuardAccessor")
      .def("get_attr_name", &GetAttrGuardAccessor::get_attr_name);
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      GenericGetAttrGuardAccessor,
      GuardAccessor,
      std::unique_ptr<GenericGetAttrGuardAccessor>>(
      py_m, "GenericGetAttrGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      GetGenericDictGuardAccessor,
      GuardAccessor,
      std::unique_ptr<GetGenericDictGuardAccessor>>(
      py_m, "GetGenericDictGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      GetItemGuardAccessor,
      GuardAccessor,
      std::unique_ptr<GetItemGuardAccessor>>(py_m, "GetItemGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      FrameLocalsGuardAccessor,
      GuardAccessor,
      std::unique_ptr<FrameLocalsGuardAccessor>>(
      py_m, "FrameLocalsGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      DictGetItemGuardAccessor,
      GuardAccessor,
      std::unique_ptr<DictGetItemGuardAccessor>>(
      py_m, "DictGetItemGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      ListGetItemGuardAccessor,
      GuardAccessor,
      std::unique_ptr<ListGetItemGuardAccessor>>(
      py_m, "ListGetItemGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      TupleGetItemGuardAccessor,
      GuardAccessor,
      std::unique_ptr<TupleGetItemGuardAccessor>>(
      py_m, "TupleGetItemGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      FuncDefaultsGuardAccessor,
      GuardAccessor,
      std::unique_ptr<FuncDefaultsGuardAccessor>>(
      py_m, "FuncDefaultsGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      FuncKwDefaultsGuardAccessor,
      GuardAccessor,
      std::unique_ptr<FuncKwDefaultsGuardAccessor>>(
      py_m, "FuncKwDefaultsGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      GlobalsGuardAccessor,
      GuardAccessor,
      std::unique_ptr<GlobalsGuardAccessor>>(py_m, "GlobalsGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      TypeGuardAccessor,
      GuardAccessor,
      std::unique_ptr<TypeGuardAccessor>>(py_m, "TypeGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      TypeDictGuardAccessor,
      GuardAccessor,
      std::unique_ptr<TypeDictGuardAccessor>>(py_m, "TypeDictGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      TypeMROGuardAccessor,
      GuardAccessor,
      std::unique_ptr<TypeMROGuardAccessor>>(py_m, "TypeMROGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      WeakRefCallGuardAccessor,
      GuardAccessor,
      std::unique_ptr<WeakRefCallGuardAccessor>>(
      py_m, "WeakRefCallGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      CallFunctionNoArgsGuardAccessor,
      GuardAccessor,
      std::unique_ptr<CallFunctionNoArgsGuardAccessor>>(
      py_m, "CallFunctionNoArgsGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      TupleIteratorGetItemAccessor,
      GuardAccessor,
      std::unique_ptr<TupleIteratorGetItemAccessor>>(
      py_m, "TupleIteratorGetItemAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      CodeGuardAccessor,
      GuardAccessor,
      std::unique_ptr<CodeGuardAccessor>>(py_m, "CodeGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      ClosureGuardAccessor,
      GuardAccessor,
      std::unique_ptr<ClosureGuardAccessor>>(py_m, "ClosureGuardAccessor");
  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      GlobalWeakRefGuardAccessor,
      GuardAccessor,
      std::unique_ptr<GlobalWeakRefGuardAccessor>>(
      py_m, "GlobalWeakRefGuardAccessor");

  // Guard Manager - No constructor in python, python should use
  // RootGuardManager.
  py::class_<GuardManager, std::unique_ptr<GuardManager>>(py_m, "GuardManager")
      // return by reference because GuardManager has the ownership of accessors
      .def("get_source", &GuardManager::get_source)
      .def("fail_count", &GuardManager::fail_count)
      .def(
          "has_object_aliasing_guard", &GuardManager::has_object_aliasing_guard)
      .def(
          "has_unoptimized_relational_guard",
          &GuardManager::has_unoptimized_relational_guard)
      .def(
          "is_guarded_value_immutable",
          &GuardManager::is_guarded_value_immutable)
      .def("has_no_accessors", &GuardManager::has_no_accessors)
      .def("mark_tag_safe", &GuardManager::mark_tag_safe)
      .def("mark_tag_safe_root", &GuardManager::mark_tag_safe_root)
      .def("is_tag_safe", &GuardManager::is_tag_safe)
      .def("is_tag_safe_root", &GuardManager::is_tag_safe_root)
      .def(
          "is_recursive_dict_tag_matching_disabled",
          &GuardManager::is_recursive_dict_tag_matching_disabled)
      .def(
          "get_type_of_guarded_value", &GuardManager::get_type_of_guarded_value)
      .def(
          "get_accessors",
          &GuardManager::get_accessors,
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of child
      // managers
      .def(
          "get_child_managers",
          &GuardManager::get_child_managers,
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of leaf
      // guards
      .def(
          "get_leaf_guards",
          &GuardManager::get_leaf_guards,
          py::return_value_policy::reference)
      .def(
          "add_lambda_guard",
          [](GuardManager& self,
             py::object lambda,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<LAMBDA_GUARD>(
                self.get_root(),
                std::move(lambda),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_lambda_guard_no_args",
          [](GuardManager& self,
             py::object lambda,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<LAMBDA_GUARD>(
                self.get_root(),
                std::move(lambda),
                std::move(verbose_code_parts),
                std::move(user_stack),
                /*takes_value=*/false));
          })
      .def(
          "add_type_match_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("TYPE_MATCH");
            self.add_leaf_guard(std::make_shared<TYPE_MATCH>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_fake_script_type_match_guard",
          [](GuardManager& self,
             py::object fake_script_object_type,
             py::object type_id,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("FAKE_SCRIPT_TYPE_MATCH");
            self.add_leaf_guard(std::make_shared<FAKE_SCRIPT_TYPE_MATCH>(
                self.get_root(),
                std::move(fake_script_object_type),
                std::move(type_id),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_id_match_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("ID_MATCH");
            self.add_leaf_guard(std::make_shared<ID_MATCH>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_none_match_guard",
          [](GuardManager& self,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("NONE_MATCH");
            self.add_leaf_guard(std::make_shared<NONE_MATCH>(
                self.get_root(),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_fake_tensor_match_guard",
          [](GuardManager& self,
             bool expected,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("FAKE_TENSOR_MATCH");
            self.add_leaf_guard(std::make_shared<FAKE_TENSOR_MATCH>(
                self.get_root(),
                expected,
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_true_match_guard",
          [](GuardManager& self,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("TRUE_MATCH");
            self.add_leaf_guard(std::make_shared<TRUE_MATCH>(
                self.get_root(),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_false_match_guard",
          [](GuardManager& self,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("FALSE_MATCH");
            self.add_leaf_guard(std::make_shared<FALSE_MATCH>(
                self.get_root(),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_native_method_match_guard",
          [](GuardManager& self,
             py::handle method,
             py::object verbose_code_parts,
             py::object user_stack) {
            self.add_leaf_guard(std::make_shared<NATIVE_METHOD_MATCH>(
                self.get_root(),
                method,
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_equals_match_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("EQUALS_MATCH");
            self.add_leaf_guard(std::make_shared<EQUALS_MATCH>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_length_check_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("LENGTH_CHECK");
            self.add_leaf_guard(std::make_shared<LENGTH_CHECK>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_ordered_dict_order_guard",
          [](GuardManager& self,
             std::vector<Py_ssize_t> order,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("ORDERED_DICT_ORDER_MATCH");
            self.add_leaf_guard(std::make_shared<ORDERED_DICT_ORDER_MATCH>(
                self.get_root(),
                std::move(order),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_dict_length_check_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("DICT_LENGTH");
            self.add_leaf_guard(std::make_shared<DICT_LENGTH>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_tuple_iterator_length_guard",
          [](GuardManager& self,
             py::object length,
             py::object type_id,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("TUPLE_ITERATOR_LEN");
            self.add_leaf_guard(std::make_shared<TUPLE_ITERATOR_LEN>(
                self.get_root(),
                std::move(length),
                std::move(type_id),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_range_iterator_match_guard",
          [](GuardManager& self,
             py::object start,
             py::object stop,
             py::object step,
             py::object type_id,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("RANGE_ITERATOR_MATCH");
            self.add_leaf_guard(std::make_shared<RANGE_ITERATOR_MATCH>(
                self.get_root(),
                std::move(start),
                std::move(stop),
                std::move(step),
                std::move(type_id),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_default_device_guard",
          [](GuardManager& self,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<DEFAULT_DEVICE>(
                self.get_root(),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_fx_annotation_guard",
          [](GuardManager& self,
             py::object expected,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<FX_ANNOTATION>(
                self.get_root(),
                std::move(expected),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_not_none_guard",
          [](GuardManager& self,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("NOT_NONE");
            self.add_leaf_guard(std::make_shared<NOT_NONE>(
                self.get_root(),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_mapping_keys_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("MAPPING_KEYS_MATCH");
            self.add_leaf_guard(std::make_shared<MAPPING_KEYS_MATCH>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_dispatch_key_set_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("DISPATCH_KEY_SET_MATCH");
            self.add_leaf_guard(std::make_shared<DISPATCH_KEY_SET_MATCH>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_global_state_guard",
          [](GuardManager& self,
             py::object initial_state,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<GLOBAL_STATE>(
                self.get_root(),
                std::move(initial_state),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_torch_function_mode_stack_guard",
          [](GuardManager& self,
             const py::list& initial_stack,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<TORCH_FUNCTION_MODE_STACK>(
                self.get_root(),
                initial_stack,
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_no_hasattr_guard",
          [](GuardManager& self,
             py::object attr_name,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<NO_HASATTR>(
                self.get_root(),
                std::move(attr_name),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_slot_presence_guard",
          [](GuardManager& self,
             py::str name,
             bool present,
             py::object verbose_code_parts,
             py::object user_stack) {
            self.add_leaf_guard(std::make_shared<SLOT_PRESENCE>(
                self.get_root(),
                std::move(name),
                present,
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_dict_contains_guard",
          [](GuardManager& self,
             bool contains,
             py::object key,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<DICT_CONTAINS>(
                self.get_root(),
                contains,
                std::move(key),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_set_contains_guard",
          [](GuardManager& self,
             bool contains,
             py::object item,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<SET_CONTAINS>(
                self.get_root(),
                contains,
                std::move(item),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_dual_level_match_guard",
          [](GuardManager& self,
             int64_t level,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<DUAL_LEVEL_MATCH>(
                self.get_root(),
                level,
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_autograd_saved_tensors_hooks_guard",
          [](GuardManager& self,
             py::object graph_module_type,
             py::object verbose_code_parts,
             py::object user_stack) {
            self.add_leaf_guard(std::make_shared<AUTOGRAD_SAVED_TENSORS_HOOKS>(
                self.get_root(),
                std::move(graph_module_type),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_float_is_nan_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<FLOAT_IS_NAN>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_complex_is_nan_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(std::make_shared<COMPLEX_IS_NAN>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_dimension_marking_guard",
          [](GuardManager& self,
             py::dict expected_attrs,
             py::list absent_attrs,
             py::dict dependent_attrs,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_leaf_guard(
                std::make_shared<DIMENSION_DYNAMIC_MARKING_GUARD>(
                    self.get_root(),
                    std::move(expected_attrs),
                    std::move(absent_attrs),
                    std::move(dependent_attrs),
                    std::move(verbose_code_parts),
                    std::move(user_stack)));
          })
      .def(
          "add_dict_version_guard",
          [](GuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("DICT_VERSION");
            self.add_leaf_guard(std::make_shared<DICT_VERSION>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_tensor_match_guard",
          [](GuardManager& self,
             py::object value,
             py::object sizes,
             py::object strides,
             py::object tensor_name,
             py::object verbose_code_parts,
             py::object user_stack,
             py::object pytype,
             py::object dispatch_keys,
             bool device_index_is_current) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("TENSOR_MATCH");
            self.add_leaf_guard(std::make_shared<TENSOR_MATCH>(
                self.get_root(),
                std::move(value),
                std::move(sizes),
                std::move(strides),
                std::move(tensor_name),
                std::move(verbose_code_parts),
                std::move(user_stack),
                std::move(pytype),
                std::move(dispatch_keys),
                device_index_is_current));
          },
          py::arg("value"),
          py::arg("sizes"),
          py::arg("strides"),
          py::arg("tensor_name"),
          py::arg("verbose_code_parts"),
          py::arg("user_stack"),
          py::arg("pytype"),
          py::arg("dispatch_keys"),
          py::arg("device_index_is_current") = false)

      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "getitem_manager",
          &GuardManager::get_child_manager<GetItemGuardAccessor>,
          py::arg("key"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "framelocals_manager",
          &GuardManager::get_child_manager<FrameLocalsGuardAccessor>,
          py::arg("key"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "dict_getitem_manager",
          &GuardManager::get_child_manager<DictGetItemGuardAccessor>,
          py::arg("key"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "list_getitem_manager",
          &GuardManager::get_child_manager<ListGetItemGuardAccessor>,
          py::arg("key"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "indexed_manager",
          &GuardManager::get_child_manager<IndexedGuardAccessor>,
          py::arg("idx"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "tensor_property_size_manager",
          &GuardManager::get_child_manager<
              TensorPropertyGuardAccessor<TensorProperty::SIZE>>,
          py::arg("idx"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "tensor_property_stride_manager",
          &GuardManager::get_child_manager<
              TensorPropertyGuardAccessor<TensorProperty::STRIDE>>,
          py::arg("idx"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "tensor_property_storage_offset_manager",
          &GuardManager::get_child_manager<
              TensorPropertyGuardAccessor<TensorProperty::STORAGE_OFFSET>>,
          py::arg("idx"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "tuple_getitem_manager",
          &GuardManager::get_child_manager<TupleGetItemGuardAccessor>,
          py::arg("key"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "func_defaults_manager",
          [](GuardManager& self,
             std::string source,
             py::object example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__defaults_accessor__");
            return self.get_child_manager<FuncDefaultsGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                std::move(example_value),
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)

      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "func_kwdefaults_manager",
          [](GuardManager& self,
             std::string source,
             py::object example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__kwdefaults_accessor__");
            return self.get_child_manager<FuncKwDefaultsGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                std::move(example_value),
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "globals_dict_manager",
          &GuardManager::get_child_manager<GlobalsGuardAccessor>,
          py::arg("f_globals"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "type_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__type_accessor__");
            return self.get_child_manager<TypeGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "type_dict_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__type_dict_accessor__");
            return self.get_child_manager<TypeDictGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "type_mro_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__type_mro_accessor__");
            return self.get_child_manager<TypeMROGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "weakref_call_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__weakref_call_accessor__");
            return self.get_child_manager<WeakRefCallGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "call_function_no_args_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__call_function_no_args_accessor__");
            return self.get_child_manager<CallFunctionNoArgsGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "tuple_iterator_getitem_manager",
          &GuardManager::get_child_manager<TupleIteratorGetItemAccessor>,
          py::arg("index"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      .def(
          "set_getitem_manager",
          &GuardManager::get_child_manager<SetGetItemGuardAccessor>,
          py::arg("index"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "code_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__code_accessor__");
            return self.get_child_manager<CodeGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "closure_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__closure_accessor__");
            return self.get_child_manager<ClosureGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "global_weakref_manager",
          &GuardManager::get_child_manager<GlobalWeakRefGuardAccessor>,
          py::arg("global_name"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "lambda_manager",
          &GuardManager::get_child_manager<PythonLambdaGuardAccessor>,
          py::arg("python_lambda"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "grad_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__grad_accessor__");
            return self.get_child_manager<GradGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "get_generic_dict_manager",
          [](GuardManager& self,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            // A unique key is used to save as the accessor key.
            py::str unique_key("__generic_dict_accessor__");
            return self.get_child_manager<GetGenericDictGuardAccessor>(
                std::move(unique_key),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because C++ GuardManager has the ownership of
      // accessors and guard managers
      .def(
          "generic_getattr_manager",
          &GuardManager::get_child_manager<GenericGetAttrGuardAccessor>,
          py::arg("attr"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because C++ GuardManager has the ownership of
      // accessors and guard managers
      .def(
          "getattr_manager",
          &GuardManager::get_child_manager<GetAttrGuardAccessor>,
          py::arg("attr"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference);

  // Root Guard Manager
  py::class_<RootGuardManager, GuardManager, std::unique_ptr<RootGuardManager>>(
      py_m, "RootGuardManager")
      .def(py::init<>())
      .def("check", &RootGuardManager::check)
      .def("check_verbose", &RootGuardManager::check_verbose)
      .def("attach_compile_id", &RootGuardManager::attach_compile_id)
      .def("get_local_state", &RootGuardManager::get_local_state)
      .def("set_local_state", &RootGuardManager::set_local_state)
      .def(
          "set_compile_on_one_rank", &RootGuardManager::set_compile_on_one_rank)
      .def("clone_manager", &RootGuardManager::clone_manager)
      // return by reference because GuardManager has the ownership of leaf
      // guards
      .def(
          "get_epilogue_lambda_guards",
          &RootGuardManager::get_epilogue_lambda_guards,
          py::return_value_policy::reference)
      .def(
          "add_epilogue_lambda_guard",
          [](RootGuardManager& self,
             py::object lambda,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_epilogue_lambda_guard(std::make_unique<LAMBDA_GUARD>(
                &self,
                std::move(lambda),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          });

  // Dict Guard Manager
  py::class_<DictGuardManager, GuardManager, std::unique_ptr<DictGuardManager>>(
      py_m, "DictGuardManager")
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "get_key_manager",
          [](DictGuardManager& self,
             py::object index,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            return self.get_key_manager(
                std::move(index),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("index"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "get_value_manager",
          [](DictGuardManager& self,
             py::object index,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            return self.get_value_manager(
                std::move(index),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("index"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference)
      // return by reference because GuardManager has the ownership of leaf
      // guards
      .def(
          "get_key_value_managers",
          &DictGuardManager::get_key_value_managers,
          py::return_value_policy::reference)
      // Skipped leaf guards
      .def("add_type_match_guard", &DictGuardManager::skip_adding_guard)
      .def(
          "add_dict_length_check_guard", &DictGuardManager::record_length_check)
      // Permitted leaf guards
      .def(
          "add_ordered_dict_order_guard",
          [](DictGuardManager& self,
             std::vector<Py_ssize_t> order,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("ORDERED_DICT_ORDER_MATCH");
            self.add_permitted_leaf_guard(
                std::make_shared<ORDERED_DICT_ORDER_MATCH>(
                    self.get_root(),
                    std::move(order),
                    std::move(verbose_code_parts),
                    std::move(user_stack)));
          })
      .def(
          "add_dict_contains_guard",
          [](DictGuardManager& self,
             bool contains,
             py::object key,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_permitted_leaf_guard(std::make_shared<DICT_CONTAINS>(
                self.get_root(),
                contains,
                std::move(key),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_dict_version_guard",
          [](DictGuardManager& self,
             py::object value,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            SKIP_IF_GUARD_ALREADY_PRESENT("DICT_VERSION");
            self.add_permitted_leaf_guard(std::make_shared<DICT_VERSION>(
                self.get_root(),
                std::move(value),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      .def(
          "add_no_hasattr_guard",
          [](DictGuardManager& self,
             py::object attr_name,
             py::object verbose_code_parts,
             py::object user_stack) -> void {
            self.add_permitted_leaf_guard(std::make_shared<NO_HASATTR>(
                self.get_root(),
                std::move(attr_name),
                std::move(verbose_code_parts),
                std::move(user_stack)));
          })
      // Not permitted accessors
      .def("lambda_manager", &DictGuardManager::fail_on_get_child_manager)
      .def("getitem_manager", &DictGuardManager::fail_on_get_child_manager)
      .def("dict_getitem_manager", &DictGuardManager::fail_on_get_child_manager)
      .def("globals_dict_manager", &DictGuardManager::fail_on_get_child_manager)
      .def(
          "tuple_iterator_getitem_manager",
          &DictGuardManager::fail_on_get_child_manager)
      .def(
          "global_weakref_manager",
          &DictGuardManager::fail_on_get_child_manager)
      .def("lambda_manager", &DictGuardManager::fail_on_get_child_manager)
      // Permitted accessors (and also type_manager)
      // return by reference because GuardManager has the ownership of accessors
      // and guard managers
      .def(
          "getattr_manager",
          [](DictGuardManager& self,
             py::object attr_name,
             std::string source,
             py::handle example_value,
             py::handle guard_manager_enum) -> GuardManager* {
            TORCH_CHECK(
                !self.is_exact_dict_type(),
                "getattr_manager on a DictGuardManager is supported only for dict subclasses");
            return self.get_child_manager<GetAttrGuardAccessor>(
                std::move(attr_name),
                std::move(source),
                example_value,
                guard_manager_enum);
          },
          py::arg("attr"),
          py::arg("source"),
          py::arg("example_value"),
          py::arg("guard_manager_enum"),
          py::return_value_policy::reference);

  py::class_<
      OBJECT_ALIAS_PATTERN,
      RelationalGuard,
      std::shared_ptr<OBJECT_ALIAS_PATTERN>>(py_m, "OBJECT_ALIAS_PATTERN");
  py_m.def(
      "install_object_alias_pattern_guard",
      install_object_alias_pattern_guard,
      py::arg("guard_managers"),
      py::arg("aliases"),
      py::arg("verbose_code_parts"),
      py::arg("user_stack"),
      py::kw_only(),
      py::arg("distinct") = std::vector<std::pair<size_t, size_t>>{});
  py_m.def(
      "install_nn_module_hook_membership_guard",
      install_nn_module_hook_membership_guard);
  py_m.def("install_object_aliasing_guard", install_object_aliasing_guard);
  py_m.def(
      "install_no_tensor_aliasing_guard", install_no_tensor_aliasing_guard);
  py_m.def(
      "install_storage_overlapping_guard", install_storage_overlapping_guard);
  py_m.def(
      "install_storage_overlap_partition_guard",
      install_storage_overlap_partition_guard);
  py_m.def(
      "compute_overlapping_tensors",
      [](const std::vector<Tensor> tensors, bool symbolic) {
        // Pick the correct Meta class, depending on whether we are
        // dealing with symbolic values or not.
        if (symbolic) {
          return compute_overlapping_tensors<DynamicMeta>(tensors);
        } else {
          return compute_overlapping_tensors<StaticMeta>(tensors);
        }
      },
      py::arg("tensors"),
      py::arg("symbolic") = true);
  py_m.def(
      "compute_overlapping_tensor_groups",
      [](const std::vector<Tensor> tensors, bool symbolic) {
        if (symbolic) {
          return compute_overlapping_tensor_groups<DynamicMeta>(tensors);
        } else {
          return compute_overlapping_tensor_groups<StaticMeta>(tensors);
        }
      },
      py::arg("tensors"),
      py::arg("symbolic") = true);
  py_m.attr("overlap_sweep_min_bucket_size") = kSweepMinBucketSize;
  py_m.def("install_symbolic_shape_guard", install_symbolic_shape_guard);
  py_m.def("profile_guard_manager", profile_guard_manager);

// initialize dict version watcher for 3.12
#if IS_PYTHON_3_12_PLUS

  dict_version_watcher_id = PyDict_AddWatcher(dict_version_watch_callback);
  TORCH_CHECK(
      dict_version_watcher_id != -1,
      "Failed to install dict_version_watch_callback");

  dict_recursive_tag_watcher_id =
      PyDict_AddWatcher(dict_recursive_tag_watch_callback);
  TORCH_CHECK(
      dict_recursive_tag_watcher_id != -1,
      "Failed to install dict_recursive_tag_watch_callback");

#endif

  py_m.def(
      "set_is_in_mode_without_ignore_compile_internals",
      &set_is_in_mode_without_ignore_compile_internals,
      "Set the thread-local cache for whether we're in a mode with ignore_compile_internals=False");

  return m;
}

} // namespace torch::dynamo
