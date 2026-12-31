#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include <torch/csrc/utils/python_dispatch.h>

#include <ATen/DTensorState.h>
#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/TensorSubclassLikeUtils.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/NestedIntSymNodeImpl.h>
#include <ATen/core/PythonFallbackKernel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/dispatch/ObservedOperators.h>
#include <ATen/core/symbol.h>

#include <ATen/functorch/BatchedTensorImpl.h>
#include <torch/library.h>

#include <c10/core/SafePyObject.h>
#include <c10/core/impl/FakeTensorModeTLS.h>
#include <c10/core/impl/TorchDispatchModeTLS.h>
#include <c10/util/SmallVector.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/Layout.h>
#include <torch/csrc/PyInterpreter.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/utils/disable_torch_function.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/pythoncapi_compat.h>
#include <torch/csrc/utils/tensor_new.h>

#include <c10/util/Synchronized.h>
#include <c10/util/flat_hash_map.h>
#include <c10/util/irange.h>
#include <torch/csrc/inductor/aoti_eager/kernel_holder.h>
#include <torch/csrc/utils/python_raii.h>

#include <array>
#include <iostream>
#include <memory>
#include <optional>
#include <utility>

namespace py = pybind11;

namespace torch::impl::dispatch {

// Global storage for leaked Python filenames to ensure they remain valid
// for the lifetime of Library objects. We use unique_ptr<string> rather than
// plain string so that c_str() pointers handed to Library objects remain valid
// when the vector reallocates.
static c10::Synchronized<std::vector<std::unique_ptr<std::string>>>
    leaked_python_filenames_;

// NB: I'd like to index this on OperatorHandle, but I can't, as I can't
// guarantee that the main interpreter has finish doing all registrations before
// the other interpreters start banging on it
static c10::Synchronized<ska::flat_hash_map<
    c10::OperatorName,
    ska::flat_hash_map<c10::DispatchKey, std::shared_ptr<c10::SafePyObject>>>>
    python_registrations_;

static torch::Library::Kind parseKind(const std::string& k) {
  static std::unordered_map<std::string, torch::Library::Kind> kind_map = {
      {"DEF", torch::Library::DEF},
      {"IMPL", torch::Library::IMPL},
      {"FRAGMENT", torch::Library::FRAGMENT},
  };
  auto it = kind_map.find(k);
  TORCH_CHECK(it != kind_map.end(), "could not parse ", k);
  return it->second;
}
static c10::AliasAnalysisKind parseAliasAnalysisKind(const std::string& k) {
  static std::unordered_map<std::string, c10::AliasAnalysisKind> key_map = {
      {"CONSERVATIVE", c10::AliasAnalysisKind::CONSERVATIVE},
      {"FROM_SCHEMA", c10::AliasAnalysisKind::FROM_SCHEMA},
      {"PURE_FUNCTION", c10::AliasAnalysisKind::PURE_FUNCTION},
      {"", c10::AliasAnalysisKind::FROM_SCHEMA}, // default
  };
  auto it = key_map.find(k);
  TORCH_CHECK(it != key_map.end(), "could not parse ", k);
  return it->second;
}

template <typename Func>
inline static torch::CppFunction dispatch_str(const char* key, Func&& raw_f) {
  if (key[0] != '\0') {
    return torch::dispatch(
        c10::parseDispatchKey(key), std::forward<Func>(raw_f));
  } else {
    torch::CppFunction f(std::forward<Func>(raw_f));
    return f;
  }
}

// Whether autograd needs to see a call with these arguments: grad mode is on
// and a Tensor among them (or in a list among them) requires grad.
static bool any_requires_grad(c10::ArrayRef<c10::IValue> arguments) {
  if (!at::GradMode::is_enabled()) {
    return false;
  }
  for (const auto& ivalue : arguments) {
    if (ivalue.isTensor()) {
      if (ivalue.toTensor().requires_grad()) {
        return true;
      }
    } else if (
        ivalue.isList() && !ivalue.isIntList() && !ivalue.isDoubleList() &&
        !ivalue.isBoolList() && !ivalue.isComplexDoubleList() &&
        !ivalue.isSymIntList()) {
      for (const auto& elem : ivalue.toListRef()) {
        if (elem.isTensor() && elem.toTensor().requires_grad()) {
          return true;
        }
      }
    }
  }
  return false;
}

class PythonKernelHolder : public c10::OperatorKernel {
  c10::SafePyObject func_;
  c10::DispatchKey dispatch_key_;
  // If "with_keyset", then we expect a keyset as the first arg.
  bool with_keyset_;
  // If "with_op", then we expect the op as first arg (or second if keyset)
  bool with_op_;
  // Note [Skipping custom_op's Autograd kernel]
  // An Autograd kernel registered with skip_if_no_grad declares that when
  // grad mode is off or no input requires grad, all it does is redispatch
  // below Autograd: keyset & after_autograd_keyset, under
  // AutoDispatchBelowAutograd. Both entry points then do that themselves,
  // without calling into Python: operator() below and the PyObject fast path
  // (except when the one-hop skip_torch_function flag is set on the fast path,
  // which must still invoke the Python kernel so the flag is consumed before
  // any Python runs).
  // So in that case the kernel must have no other effect, and their checks
  // (any_requires_grad, pyobject_dispatch_any_requires_grad) must be at least
  // as strict as its own. The one such kernel is torch.library.custom_op's
  // autograd_impl, in torch/_library/autograd.py. For now,
  // torch.library.register_autograd registers the same kernel for other ops
  // without the flag.
  bool skip_if_no_grad_;

 public:
  PythonKernelHolder(
      py::object func,
      c10::DispatchKey dispatch_key,
      bool with_keyset = false,
      bool with_op = false,
      bool skip_if_no_grad = false)
      : func_(func.release().ptr(), getPyInterpreter()),
        dispatch_key_(dispatch_key),
        with_keyset_(with_keyset),
        with_op_(with_op),
        skip_if_no_grad_(skip_if_no_grad) {}

  PyObject* func(c10::impl::PyInterpreter* interpreter) const {
    return func_.ptr(interpreter);
  }

  bool with_keyset() const {
    return with_keyset_;
  }

  bool with_op() const {
    return with_op_;
  }

  bool skip_if_no_grad() const {
    return skip_if_no_grad_;
  }

  void operator()(
      const c10::OperatorHandle& op,
      c10::DispatchKeySet keyset,
      torch::jit::Stack* stack) {
    if (skip_if_no_grad_ &&
        !any_requires_grad(
            torch::jit::last(*stack, op.schema().arguments().size()))) {
      at::AutoDispatchBelowAutograd guard;
      op.redispatchBoxed(keyset & c10::after_autograd_keyset, stack);
      return;
    }

    // Figure out if we can handle it hermetically, or if we have
    // to double dispatch

    // If Torch Dispatch Mode is active, use its PyInterpreter for dispatch
    const auto mode_stack_len = c10::impl::TorchDispatchModeTLS::stack_len();
    if (mode_stack_len > 0) {
      const auto& cur_torch_dispatch_mode_state =
          c10::impl::TorchDispatchModeTLS::get_stack_at(mode_stack_len - 1);
      cur_torch_dispatch_mode_state->pyinterpreter()
          ->python_op_registration_trampoline(
              op, dispatch_key_, keyset, stack, with_keyset_, with_op_);
      return;
    }

    const auto& schema = op.schema();
    const auto num_arguments = schema.arguments().size();

    // Otherwise, find a PyInterpreter on a Tensor if it has Python key (which
    // means it's a nontrivial tensor subclass)
    for (const auto& ivalue : torch::jit::last(*stack, num_arguments)) {
      if (ivalue.isTensor()) {
        auto* impl = ivalue.unsafeToTensorImpl();
        if (impl->pyobj_slot()->load_pyobj() &&
            impl->key_set().has(at::DispatchKey::Python)) {
          (*c10::impl::getGlobalPyInterpreter())
              ->python_op_registration_trampoline(
                  op, dispatch_key_, keyset, stack, with_keyset_, with_op_);
          return;
        }
      } else if (ivalue.isTensorList() || ivalue.isOptionalTensorList()) {
        // NB: use toListRef as it doesn't induce refcount bumps
        // (toTensorListRef is not a thing)
        for (const auto& nv : ivalue.toListRef()) {
          if (nv.isNone()) {
            continue;
          }
          auto* impl = nv.unsafeToTensorImpl();
          if (impl->pyobj_slot()->load_pyobj() &&
              impl->key_set().has(at::DispatchKey::Python)) {
            (*c10::impl::getGlobalPyInterpreter())
                ->python_op_registration_trampoline(
                    op, dispatch_key_, keyset, stack, with_keyset_, with_op_);
            return;
          }
        }
      }
    }

    // Nothing requires the operator to be homed to a specific interpreter, so
    // run it on the current interpreter

    auto arguments = torch::jit::pop(*stack, op.schema().arguments().size());
    py::gil_scoped_acquire g;
    auto args_kwargs = parseIValuesToPyArgsKwargs(op, arguments);
    auto func =
        py::reinterpret_borrow<py::object>(func_.ptr(getPyInterpreter()));
    auto obj = with_op_ ? with_keyset_
            ? func(
                  keyset,
                  torch::detail::getTorchApiFunction(op),
                  *args_kwargs.first,
                  **args_kwargs.second)
            : func(
                  torch::detail::getTorchApiFunction(op),
                  *args_kwargs.first,
                  **args_kwargs.second)
        : with_keyset_ ? func(keyset, *args_kwargs.first, **args_kwargs.second)
                        : func(*args_kwargs.first, **args_kwargs.second);
    TORCH_CHECK_PYTHON(obj);
    pushPyOutToStack(op, stack, obj, "PythonKernelHolder");
  }
};

// Bumps a mutated Tensor's version counter, as torch.autograd.graph.
// increment_version does: undefined and inference tensors don't have one.
static void bump_mutated_version(const at::Tensor& t) {
  if (t.defined() && !t.is_inference()) {
    torch::autograd::impl::bump_version(t);
  }
}

// The ADInplaceOrView kernel of a custom op that mutates some of its arguments
// and returns no views of them: bumps the version counter of each mutated
// Tensor, then redispatches past ADInplaceOrView. (The generic fallback,
// autogradNotImplementedInplaceOrViewFallback, only bumps mutated returns.)
// PyObject dispatch does the same itself, without leaving the fast path.
class MutationVersionBumpKernel : public c10::OperatorKernel {
 public:
  explicit MutationVersionBumpKernel(std::vector<size_t> mutated_args)
      : mutated_args_(std::move(mutated_args)) {}

  // Indices of the mutated arguments in the schema.
  const std::vector<size_t>& mutated_args() const {
    return mutated_args_;
  }

  void operator()(
      const c10::OperatorHandle& op,
      c10::DispatchKeySet keyset,
      torch::jit::Stack* stack) {
    const auto arguments =
        torch::jit::last(*stack, op.schema().arguments().size());
    for (const auto i : mutated_args_) {
      TORCH_INTERNAL_ASSERT(i < arguments.size());
      const auto& arg = arguments[i];
      if (arg.isTensor()) {
        bump_mutated_version(arg.toTensor());
      } else if (arg.isList()) {
        for (const auto& elem : arg.toListRef()) {
          if (elem.isTensor()) {
            bump_mutated_version(elem.toTensor());
          }
        }
      }
    }
    op.redispatchBoxed(keyset & c10::after_ADInplaceOrView_keyset, stack);
  }

 private:
  std::vector<size_t> mutated_args_;
};

// @todo sahanp: Afait only register is used in the codebase. This can be
// removed / simplified
static torch::_RegisterOrVerify register_or_verify() {
  return torch::_RegisterOrVerify::REGISTER;
}

static py::object ophandle_call_boxed(
    const c10::OperatorHandle& handle,
    const py::args& args,
    const py::kwargs& kwargs) {
  HANDLE_TH_ERRORS
  auto stack = torch::jit::createStackForSchema(
      handle.schema(),
      args,
      kwargs,
      /*self=*/std::nullopt);
  {
    pybind11::gil_scoped_release no_gil_guard;
    handle.callBoxed(stack);
  }
  return torch::jit::createPyObjectForStack(std::move(stack));
  END_HANDLE_TH_ERRORS_PYBIND
}

struct PyObjectDispatchSchema;

// Function that performs PyObject dispatch
struct PyObjectDispatchFunc {
  PyObject_HEAD
  PyObject* cpp_dispatch_fn;
  PyObject* cpp_redispatch_fn;
  // A weak reference to the OpOverload, which __torch_function__ handlers get
  // as `func`. A strong one would be a cycle: the OpOverload holds this object.
  PyObject* op_overload_ref;
  // Whether RecordFunction callbacks see calls to this op (see
  // c10::ObservedOperators).
  bool is_observed;
  // PyObject_New does not run C++ constructors, so keep non-trivial C++
  // state behind pointers and delete it in tp_dealloc.
  c10::OperatorHandle* handle;
  PyObjectDispatchSchema* schema_info;
  uint64_t schema_generation;
  c10::impl::PyInterpreter* interpreter;
  vectorcallfunc vectorcall;
};

// Function that performs PyObject dispatch
struct PyObjectRedispatchFunc {
  PyObject_HEAD
  PyObject* cpp_redispatch_fn;
  // PyObject_New does not run C++ constructors, so keep non-trivial C++
  // state behind pointers and delete it in tp_dealloc.
  c10::OperatorHandle* handle;
  PyObjectDispatchSchema* schema_info;
  uint64_t schema_generation;
  c10::impl::PyInterpreter* interpreter;
  vectorcallfunc vectorcall;
  // Redispatch below Autograd: mask the key set with after_autograd_keyset
  // and exclude the Autograd keys for the call.
  bool below_autograd;
};

// ORs the dispatch keys from `obj` into key_set
static void pyobject_dispatch_collect_keys(PyObject* obj, uint64_t& key_set) {
  if (THPVariable_CheckExact(obj)) [[likely]] {
    key_set |=
        THPVariable_Unpack(obj).unsafeGetTensorImpl()->key_set().raw_repr();
    return;
  }
  if (obj == Py_None) {
    return;
  }
  if (PyList_CheckExact(obj)) {
    Py_ssize_t size = PyList_GET_SIZE(obj);
    for (const auto i : c10::irange(size)) {
      pyobject_dispatch_collect_keys(PyList_GET_ITEM(obj, i), key_set);
    }
    return;
  }
  if (THPVariable_Check(obj)) {
    key_set |=
        THPVariable_Unpack(obj).unsafeGetTensorImpl()->key_set().raw_repr();
  }
}

static c10::DispatchKeySet pyobject_dispatch_compute_keyset(
    const c10::DispatchKeyExtractor& extractor,
    PyObject* const* args,
    Py_ssize_t nargs) {
  uint64_t key_set = 0;
  c10::utils::for_each_set_bit(
      extractor.dispatchArgIndicesReverse(), [&](size_t reverse_arg_index) {
        pyobject_dispatch_collect_keys(
            args[nargs - 1 - static_cast<Py_ssize_t>(reverse_arg_index)],
            key_set);
      });
  return extractor.getDispatchKeySetFromRawDispatchKeySet(
      c10::DispatchKeySet::from_raw_repr(key_set));
}

static bool pyobject_dispatch_arg_has_torch_function(PyObject* arg) {
  if (THPVariable_CheckExact(arg)) {
    return false;
  }
  if (PyList_CheckExact(arg) || PyTuple_CheckExact(arg)) {
    const Py_ssize_t len = PySequence_Fast_GET_SIZE(arg);
    PyObject** items = PySequence_Fast_ITEMS(arg);
    for (const auto i : c10::irange(len)) {
      if (pyobject_dispatch_arg_has_torch_function(items[i])) {
        return true;
      }
    }
    return false;
  }
  return torch::check_has_torch_function(arg, /*ignore_mode=*/true);
}

static bool pyobject_dispatch_has_torch_function(
    PyObject* const* args,
    Py_ssize_t nargs,
    Py_ssize_t nkwargs,
    Py_ssize_t op_args_start) {
  // Callers check the one-hop skip flag first.
  if (!torch::torch_function_enabled()) {
    return false;
  }
  if (at::impl::torch_function_mode_enabled()) {
    return true;
  }
  for (const auto i : c10::irange(op_args_start, nargs + nkwargs)) {
    if (pyobject_dispatch_arg_has_torch_function(args[i])) {
      return true;
    }
  }
  return false;
}

// Hands a call to its __torch_function__ handlers, as the C++ entry point does
// (_maybe_handle_torch_function in pybind_utils.cpp), but without converting
// the arguments for pybind11 or looking the OpOverload up again. Returns a null
// object if no handler applies after all or the OpOverload is gone; the caller
// then uses the C++ entry point.
static py::object pyobject_dispatch_handle_torch_function(
    PyObjectDispatchFunc* self,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames) {
  const Py_ssize_t nkwargs = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
  const auto num_args = static_cast<size_t>(nargs + nkwargs);
  std::vector<PyObject*> overloaded_args;
  for (const auto i : c10::irange(num_args)) {
    is_tensor_and_append_overloaded(args[i], &overloaded_args);
    is_tensor_list_and_append_overloaded(
        args[i], &overloaded_args, num_args, /*throw_error=*/false);
  }
  if (overloaded_args.empty() && !at::impl::torch_function_mode_enabled()) {
    return py::object();
  }
  PyObject* op_overload = nullptr;
  TORCH_CHECK_PYTHON(
      PyWeakref_GetRef(self->op_overload_ref, &op_overload) >= 0);
  if (op_overload == nullptr) {
    return py::object();
  }
  auto func = py::reinterpret_steal<py::object>(op_overload);
  auto py_args =
      py::reinterpret_steal<py::object>(PyTuple_FromArray(args, nargs));
  TORCH_CHECK_PYTHON(py_args);
  py::dict py_kwargs;
  if (kwnames != nullptr) {
    for (const auto i : c10::irange(nkwargs)) {
      TORCH_CHECK_PYTHON(
          PyDict_SetItem(
              py_kwargs.ptr(), PyTuple_GET_ITEM(kwnames, i), args[nargs + i]) >=
          0);
    }
  }
  // With no names, errors name the op by func's __module__ and __name__.
  PyObject* result = handle_torch_function_no_python_arg_parser(
      overloaded_args,
      py_args.ptr(),
      py_kwargs.ptr(),
      /*func_name=*/nullptr,
      func.ptr(),
      /*module_name=*/nullptr);
  TORCH_CHECK_PYTHON(result != nullptr);
  return py::reinterpret_steal<py::object>(result);
}

// MutationVersionBumpKernel's version bumps, on a PyObject dispatch argument.
// A list here is PyObject dispatch's own copy (pyobject_dispatch_check_value),
// holding only Tensors and None, so checking its items can't run Python that
// changes it.
static void pyobject_dispatch_bump_version(PyObject* obj) {
  if (THPVariable_Check(obj)) {
    bump_mutated_version(THPVariable_Unpack(obj));
  } else if (PyList_Check(obj) || PyTuple_Check(obj)) {
    const Py_ssize_t len = PySequence_Fast_GET_SIZE(obj);
    PyObject** items = PySequence_Fast_ITEMS(obj);
    for (const auto i : c10::irange(len)) {
      if (THPVariable_Check(items[i])) {
        bump_mutated_version(THPVariable_Unpack(items[i]));
      }
    }
  }
}

// A Python DispatchKeySet for key_set. Creating a pybind11 instance costs
// ~0.5-1.5 us per call, and Python can't change a DispatchKeySet (its methods
// return new ones), so calls with the same key set share one object; which
// object a call gets isn't part of the contract. Distinct key sets are few
// process-wide, so one small cache bounds the total regardless of thread
// count. Entries left at exit (at most 8) are leaked on purpose, as static
// destructors can run after the interpreter shuts down.
static py::object pyobject_dispatch_key_set_object(
    c10::DispatchKeySet key_set) {
  struct Entry {
    uint64_t raw_repr;
    PyObject* obj;
  };
  static std::array<Entry, 8> cache{};
  static size_t next_slot = 0;
#ifdef Py_GIL_DISABLED
  static PyMutex cache_mutex{};
#endif
  const uint64_t raw_repr = key_set.raw_repr();
  auto lookup = [&]() -> PyObject* {
    for (const auto& entry : cache) {
      if (entry.obj != nullptr && entry.raw_repr == raw_repr) {
        return Py_NewRef(entry.obj);
      }
    }
    return nullptr;
  };
  {
#ifdef Py_GIL_DISABLED
    PyMutex_Lock(&cache_mutex);
#endif
    PyObject* hit = lookup();
#ifdef Py_GIL_DISABLED
    PyMutex_Unlock(&cache_mutex);
#endif
    if (hit != nullptr) {
      return py::reinterpret_steal<py::object>(hit);
    }
  }
  py::object obj = py::cast(key_set);
  PyObject* existing = nullptr;
  PyObject* old = nullptr;
  {
#ifdef Py_GIL_DISABLED
    PyMutex_Lock(&cache_mutex);
#endif
    // Another thread or a reentrant call during py::cast may have cached
    // raw_repr while the cache was unlocked.
    existing = lookup();
    if (existing == nullptr) {
      auto& slot = cache[next_slot];
      next_slot = (next_slot + 1) % cache.size();
      // Releasing the old object can run Python (e.g. a weakref callback) that
      // reenters this; drop it after updating the slot and releasing the lock.
      old = slot.obj;
      slot = {raw_repr, Py_NewRef(obj.ptr())};
    }
#ifdef Py_GIL_DISABLED
    PyMutex_Unlock(&cache_mutex);
#endif
  }
  if (existing != nullptr) {
    return py::reinterpret_steal<py::object>(existing);
  }
  Py_XDECREF(old);
  return obj;
}

static PyObject* pyobject_dispatch_call_redispatch_cpp(
    PyObject* cpp_redispatch_fn,
    c10::DispatchKeySet key_set,
    PyObject* const* args,
    Py_ssize_t nargs,
    Py_ssize_t nkwargs,
    PyObject* kwnames,
    Py_ssize_t op_args_start) {
  py::object py_key_set = pyobject_dispatch_key_set_object(key_set);
  c10::SmallVector<PyObject*, 64> call_args;
  call_args.reserve(1 + nargs - op_args_start + nkwargs);
  call_args.push_back(py_key_set.ptr());
  for (const auto i : c10::irange(op_args_start, nargs + nkwargs)) {
    call_args.push_back(args[i]);
  }
  return PyObject_Vectorcall(
      cpp_redispatch_fn,
      call_args.data(),
      static_cast<size_t>(1 + nargs - op_args_start),
      kwnames);
}

static PyObject* pyobject_dispatch_call_python(
    PyObject* kernel,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames,
    Py_ssize_t op_args_start) {
  return PyObject_Vectorcall(
      kernel,
      args + op_args_start,
      static_cast<size_t>(nargs - op_args_start),
      kwnames);
}

static PyObject* pyobject_dispatch_call_python_with_keyset(
    PyObject* kernel,
    c10::DispatchKeySet key_set,
    PyObject* const* args,
    Py_ssize_t nargs,
    Py_ssize_t nkwargs,
    PyObject* kwnames,
    Py_ssize_t op_args_start) {
  py::object py_key_set = pyobject_dispatch_key_set_object(key_set);
  c10::SmallVector<PyObject*, 64> call_args;
  call_args.reserve(1 + nargs - op_args_start + nkwargs);
  call_args.push_back(py_key_set.ptr());
  for (const auto i : c10::irange(op_args_start, nargs + nkwargs)) {
    call_args.push_back(args[i]);
  }
  return PyObject_Vectorcall(
      kernel,
      call_args.data(),
      static_cast<size_t>(1 + nargs - op_args_start),
      kwnames);
}

// The Python types PyObject dispatch can check a value against cheaply.
struct PyObjectDispatchType {
  enum class Kind : uint8_t {
    Tensor,
    TensorList,
    OptionalTensorList,
    Int,
    Float,
    Bool,
    Str,
    ScalarType,
    Layout,
    Device,
    Scalar,
    IntList,
    FloatList,
    Other,
  };
  Kind kind = Kind::Other;
  bool optional = false;
};

static PyObjectDispatchType pyobject_dispatch_type(c10::TypePtr type) {
  using Kind = PyObjectDispatchType::Kind;
  PyObjectDispatchType result;
  if (const auto* opt = type->castRaw<c10::OptionalType>()) {
    result.optional = true;
    type = opt->getElementType();
  }
  switch (type->kind()) {
    case c10::TypeKind::TensorType:
      result.kind = Kind::Tensor;
      break;
    case c10::TypeKind::IntType:
    case c10::TypeKind::SymIntType:
      result.kind = Kind::Int;
      break;
    case c10::TypeKind::FloatType:
    case c10::TypeKind::SymFloatType:
      result.kind = Kind::Float;
      break;
    case c10::TypeKind::BoolType:
    case c10::TypeKind::SymBoolType:
      result.kind = Kind::Bool;
      break;
    case c10::TypeKind::StringType:
      result.kind = Kind::Str;
      break;
    case c10::TypeKind::ScalarTypeType:
      result.kind = Kind::ScalarType;
      break;
    case c10::TypeKind::LayoutType:
      result.kind = Kind::Layout;
      break;
    case c10::TypeKind::DeviceObjType:
      result.kind = Kind::Device;
      break;
    case c10::TypeKind::NumberType:
      result.kind = Kind::Scalar;
      break;
    case c10::TypeKind::ListType: {
      const auto& elem = type->castRaw<c10::ListType>()->getElementType();
      switch (elem->kind()) {
        case c10::TypeKind::TensorType:
          result.kind = Kind::TensorList;
          break;
        case c10::TypeKind::IntType:
        case c10::TypeKind::SymIntType:
          result.kind = Kind::IntList;
          break;
        case c10::TypeKind::FloatType:
          result.kind = Kind::FloatList;
          break;
        case c10::TypeKind::OptionalType:
          if (elem->castRaw<c10::OptionalType>()->getElementType()->kind() ==
              c10::TypeKind::TensorType) {
            result.kind = Kind::OptionalTensorList;
          }
          break;
        default:
          break;
      }
      break;
    }
    default:
      break;
  }
  return result;
}

// NOTE [PyObject dispatch argument normalization]
// Before calling a Python kernel, the C++ Dispatcher converts (args, kwargs)
// to IValues and back (see parseIValuesToPyArgsKwargs), which normalizes them:
// - every argument is filled in, omitted ones from their defaults;
// - the kernel gets the positional arguments up to the last one that differs
//   from its default, and the kwarg-only arguments that differ from their
//   defaults, as kwargs;
// - values are converted to the schema's types, e.g. "cuda" for a Device
//   becomes a torch.device and a tuple for an int[] becomes a list.
// PyObject dispatch does the same without IValues when every argument already
// has the Python type that the round trip would produce (an exact int for an
// int, a list or tuple of Tensors for a Tensor[], ...). Otherwise
// pyobject_dispatch_try_normalize_args returns false and the caller falls back
// to the C++ Dispatcher. So does any call to an op with a default that isn't
// built here (e.g. a Device or MemoryFormat default), passed or omitted. One
// difference is left: the kernel gets the caller's own immutable objects, and
// the shared default object for an omitted argument, rather than equal copies.
struct PyObjectDispatchArg {
  PyObjectDispatchType type;
  bool has_default = false;
  // The default as a Python object, or null if there's no default or it isn't
  // a kind of default built here.
  py::object default_value;
  py::object name;
};

struct PyObjectDispatchSchema {
  std::vector<PyObjectDispatchArg> args;
  std::vector<PyObjectDispatchType> returns;
  // The common case of a single, non-optional Tensor return.
  bool returns_one_tensor = false;
  // What the op's Python entry point sets ToIValueAllowNumbersAsTensors to.
  bool allow_numbers_as_tensors = false;
  // Arguments before this index are positional, the rest kwarg-only.
  size_t num_positional = 0;
  // Every argument is a positional Tensor or Tensor? without a default, so a
  // call passing them all positionally needs no normalization.
  bool only_tensors = true;
};

static py::object pyobject_dispatch_default(
    PyObjectDispatchType type,
    const c10::IValue& value) {
  using Kind = PyObjectDispatchType::Kind;
  if (value.isNone()) {
    // A None default for a type that isn't optional (e.g. int n=None) doesn't
    // convert to the argument's type, so such calls fall back.
    return type.optional ? py::none() : py::object();
  }
  // The schema parser doesn't check these, so e.g. ScalarType dtype=100 parses.
  const auto in_range = [&](auto num_options) {
    return value.isInt() && value.toInt() >= 0 &&
        value.toInt() < static_cast<int64_t>(num_options);
  };
  try {
    switch (type.kind) {
      case Kind::Int:
        return value.isInt() ? torch::jit::toPyObject(value) : py::object();
      case Kind::Float:
        return value.isDouble() ? torch::jit::toPyObject(value) : py::object();
      case Kind::Bool:
        return value.isBool() ? torch::jit::toPyObject(value) : py::object();
      case Kind::Str: {
        if (!value.isString()) {
          return py::object();
        }
        // Decode strictly rather than via toPyObject, which honors thread-local
        // getUTF8DecodingIgnore() and would silently strip invalid UTF-8 bytes
        // instead of leaving the default unbuilt.
        const std::string& s = value.toStringRef();
        PyObject* obj = PyUnicode_DecodeUTF8(
            s.data(), static_cast<Py_ssize_t>(s.size()), nullptr);
        if (obj == nullptr) {
          PyErr_Clear();
          return py::object();
        }
        return py::reinterpret_steal<py::object>(obj);
      }
      case Kind::Scalar:
        return value.isInt() || value.isDouble() || value.isBool()
            ? torch::jit::toPyObject(value)
            : py::object();
      case Kind::IntList:
      case Kind::FloatList:
        return value.isList() ? torch::jit::toPyObject(value) : py::object();
      case Kind::ScalarType:
        return in_range(c10::ScalarType::NumOptions)
            ? py::reinterpret_borrow<py::object>(
                  reinterpret_cast<PyObject*>(torch::getTHPDtype(
                      static_cast<c10::ScalarType>(value.toInt()))))
            : py::object();
      case Kind::Layout:
        return in_range(c10::Layout::NumOptions)
            ? py::reinterpret_borrow<py::object>(reinterpret_cast<PyObject*>(
                  torch::getTHPLayout(static_cast<c10::Layout>(value.toInt()))))
            : py::object();
      default:
        return py::object();
    }
  } catch (const std::exception&) {
    // E.g. a dtype with no Python object. Calls to the op fall back.
    return py::object();
  }
}

static bool pyobject_dispatch_is_int64(PyObject* obj) {
  if (!PyLong_CheckExact(obj)) {
    return false;
  }
  int overflow = 0;
  PyLong_AsLongLongAndOverflow(obj, &overflow);
  return overflow == 0;
}

// The round trip encodes a str as UTF-8, which fails e.g. for a lone
// surrogate.
static bool pyobject_dispatch_is_utf8_str(PyObject* obj) {
  if (!PyUnicode_CheckExact(obj)) {
    return false;
  }
  if (PyUnicode_AsUTF8AndSize(obj, nullptr) == nullptr) {
    PyErr_Clear();
    return false;
  }
  return true;
}

static std::unique_ptr<PyObjectDispatchSchema> make_pyobject_dispatch_schema(
    const c10::FunctionSchema& schema,
    bool include_args = true) {
  auto info = std::make_unique<PyObjectDispatchSchema>();
  if (include_args) {
    for (const auto& arg : schema.arguments()) {
      PyObjectDispatchArg a;
      a.type = pyobject_dispatch_type(arg.real_type());
      if (arg.default_value().has_value()) {
        a.has_default = true;
        a.default_value =
            pyobject_dispatch_default(a.type, *arg.default_value());
      }
      info->only_tensors = info->only_tensors &&
          a.type.kind == PyObjectDispatchType::Kind::Tensor && !a.has_default &&
          !arg.kwarg_only();
      a.name = py::reinterpret_steal<py::object>(
          PyUnicode_InternFromString(arg.name().c_str()));
      if (!a.name) {
        throw py::error_already_set();
      }
      if (!arg.kwarg_only()) {
        info->num_positional++;
      }
      info->args.push_back(std::move(a));
    }
  }
  for (const auto& ret : schema.returns()) {
    info->returns.push_back(pyobject_dispatch_type(ret.real_type()));
  }
  info->returns_one_tensor = info->returns.size() == 1 &&
      info->returns[0].kind == PyObjectDispatchType::Kind::Tensor &&
      !info->returns[0].optional;
  info->allow_numbers_as_tensors = torch::jit::opAllowsNumbersAsTensors(
      c10::Symbol::fromQualString(schema.name()));
  return info;
}

static bool pyobject_dispatch_scalar_ok(
    PyObjectDispatchType::Kind kind,
    PyObject* obj) {
  using Kind = PyObjectDispatchType::Kind;
  switch (kind) {
    case Kind::Tensor:
      return THPVariable_Check(obj);
    case Kind::Int:
      return pyobject_dispatch_is_int64(obj);
    case Kind::Float:
      return PyFloat_CheckExact(obj);
    case Kind::Bool:
      return PyBool_Check(obj);
    case Kind::Str:
      return pyobject_dispatch_is_utf8_str(obj);
    default:
      return false;
  }
}

// Returns whether `obj` is exactly what the IValue round trip would give the
// kernel for `arg`. Lists are replaced by a new list, as the round trip does.
static bool pyobject_dispatch_check_value(
    const PyObjectDispatchArg& arg,
    PyObject*& obj,
    std::vector<py::object>& owned_args) {
  using Kind = PyObjectDispatchType::Kind;
  if (obj == Py_None) {
    return arg.type.optional;
  }
  switch (arg.type.kind) {
    case Kind::Tensor:
    case Kind::Int:
    case Kind::Float:
    case Kind::Bool:
    case Kind::Str:
      return pyobject_dispatch_scalar_ok(arg.type.kind, obj);
    case Kind::ScalarType:
      return THPDtype_Check(obj);
    case Kind::Layout:
      return THPLayout_Check(obj);
    case Kind::Device:
      return THPDevice_Check(obj);
    case Kind::Scalar:
      return PyBool_Check(obj) || PyFloat_CheckExact(obj) ||
          pyobject_dispatch_is_int64(obj);
    case Kind::TensorList:
    case Kind::OptionalTensorList:
    case Kind::IntList:
    case Kind::FloatList: {
      if (!PyList_CheckExact(obj) && !PyTuple_CheckExact(obj)) {
        return false;
      }
      PyObject* list = PySequence_List(obj);
      if (list == nullptr) {
        PyErr_Clear();
        return false;
      }
      owned_args.emplace_back(py::reinterpret_steal<py::object>(list));
      for (Py_ssize_t i = 0; i < PyList_GET_SIZE(list); ++i) {
        PyObject* item = PyList_GET_ITEM(list, i);
        bool ok = false;
        switch (arg.type.kind) {
          case Kind::TensorList:
            ok = THPVariable_Check(item);
            break;
          case Kind::OptionalTensorList:
            ok = item == Py_None || THPVariable_Check(item);
            break;
          case Kind::IntList:
            ok = pyobject_dispatch_is_int64(item);
            break;
          default:
            ok = PyFloat_CheckExact(item);
            break;
        }
        if (!ok) {
          return false;
        }
      }
      obj = list;
      return true;
    }
    case Kind::Other:
      return false;
  }
  return false;
}

// Whether `obj` is equal to arg's default, compared the way the C++
// Dispatcher compares IValues. False for an argument with no default; an
// argument with a default that isn't built here never gets here (see
// pyobject_dispatch_try_normalize_args).
static bool pyobject_dispatch_is_default(
    const PyObjectDispatchArg& arg,
    PyObject* obj) {
  PyObject* default_value = arg.default_value.ptr();
  if (default_value == nullptr) {
    return false;
  }
  if (obj == default_value) {
    return true;
  }
  if (obj == Py_None || default_value == Py_None ||
      Py_TYPE(obj) != Py_TYPE(default_value)) {
    return false;
  }
  const int result = PyObject_RichCompareBool(obj, default_value, Py_EQ);
  if (result < 0) {
    // Can't happen for the exact types that get here; treat as not equal.
    PyErr_Clear();
    return false;
  }
  return result == 1;
}

// A fast-path call's arguments after pyobject_dispatch_try_normalize_args.
struct PyObjectDispatchArgs {
  // Every argument in schema order, for the dispatch key set and C++ kernels.
  PyObject* const* all = nullptr;
  // The kernel's vectorcall arguments: the positional ones, then the values
  // for `kwnames`.
  PyObject* const* call = nullptr;
  Py_ssize_t call_nargs = 0;
  PyObject* kwnames = nullptr;
  // Backing storage for `all`, `call` and `kwnames`.
  c10::SmallVector<PyObject*, 64> all_storage;
  c10::SmallVector<PyObject*, 64> call_storage;
  py::object kwnames_storage;
  std::vector<py::object> owned;
};

// The common case, which needs no normalization: the operator only takes
// Tensors, and they are all passed positionally.
static bool pyobject_dispatch_only_tensors(
    const PyObjectDispatchSchema& info,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames) {
  if (!info.only_tensors || kwnames != nullptr ||
      static_cast<size_t>(nargs) != info.args.size()) {
    return false;
  }
  for (const auto i : c10::irange(nargs)) {
    PyObject* obj = args[i];
    if (!(obj == Py_None && info.args[i].type.optional) &&
        !THPVariable_Check(obj)) {
      return false;
    }
  }
  return true;
}

// See NOTE [PyObject dispatch argument normalization].
static bool pyobject_dispatch_try_normalize_args(
    const c10::FunctionSchema& schema,
    const PyObjectDispatchSchema& info,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames,
    PyObjectDispatchArgs& out) {
  const size_t num_args = info.args.size();
  if (static_cast<size_t>(nargs) > info.num_positional) {
    return false;
  }
  auto& all_args = out.all_storage;
  all_args.assign(num_args, nullptr);
  std::copy(args, args + nargs, all_args.begin());
  const Py_ssize_t nkwargs = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
  for (Py_ssize_t k = 0; k < nkwargs; ++k) {
    PyObject* key = PyTuple_GET_ITEM(kwnames, k);
    size_t idx = num_args;
    for (size_t i = 0; i < num_args; ++i) {
      if (info.args[i].name.ptr() == key) {
        idx = i;
        break;
      }
    }
    if (idx == num_args) {
      for (size_t i = 0; i < num_args; ++i) {
        int cmp = PyUnicode_Compare(info.args[i].name.ptr(), key);
        if (cmp == 0 && !PyErr_Occurred()) {
          idx = i;
          break;
        }
        if (cmp == -1 && PyErr_Occurred()) {
          PyErr_Clear();
          return false;
        }
      }
    }
    if (idx == num_args || all_args[idx] != nullptr) {
      return false;
    }
    all_args[idx] = args[nargs + k];
  }
  for (const auto i : c10::irange(num_args)) {
    const auto& arg = info.args[i];
    if (all_args[i] == nullptr) {
      if (!arg.default_value) {
        return false;
      }
      all_args[i] = arg.default_value.ptr();
    } else if (
        (arg.has_default && !arg.default_value) ||
        !pyobject_dispatch_check_value(arg, all_args[i], out.owned)) {
      return false;
    }
  }

  const auto split = splitPythonKernelArgs(schema, [&](size_t i) {
    return pyobject_dispatch_is_default(info.args[i], all_args[i]);
  });
  auto& call_args = out.call_storage;
  call_args.assign(all_args.begin(), all_args.begin() + split.num_positional);
  // An omitted list argument was filled in with the operator's default list.
  // Give the kernel its own copy, as the IValue round trip does, so mutating it
  // can't change the default.
  for (const auto i : c10::irange(split.num_positional)) {
    if (call_args[i] == info.args[i].default_value.ptr() &&
        PyList_CheckExact(call_args[i])) {
      PyObject* copy =
          PyList_GetSlice(call_args[i], 0, PyList_GET_SIZE(call_args[i]));
      if (copy == nullptr) {
        PyErr_Clear();
        return false;
      }
      out.owned.emplace_back(py::reinterpret_steal<py::object>(copy));
      call_args[i] = copy;
    }
  }
  out.call_nargs = static_cast<Py_ssize_t>(split.num_positional);
  c10::SmallVector<size_t, 8> kwarg_indices;
  for (size_t i = split.kwarg_only_start; i < num_args; ++i) {
    if (!pyobject_dispatch_is_default(info.args[i], all_args[i])) {
      kwarg_indices.push_back(i);
    }
  }
  if (!kwarg_indices.empty()) {
    PyObject* names =
        PyTuple_New(static_cast<Py_ssize_t>(kwarg_indices.size()));
    if (names == nullptr) {
      PyErr_Clear();
      return false;
    }
    out.kwnames_storage = py::reinterpret_steal<py::object>(names);
    out.kwnames = names;
    for (const auto j : c10::irange(kwarg_indices.size())) {
      PyObject* name = info.args[kwarg_indices[j]].name.ptr();
      Py_INCREF(name);
      PyTuple_SET_ITEM(names, static_cast<Py_ssize_t>(j), name);
      call_args.push_back(all_args[kwarg_indices[j]]);
    }
  }
  out.all = all_args.data();
  out.call = call_args.data();
  return true;
}

// Whether a kernel's return value is already what the C++ Dispatcher's round
// trip through IValues would give the caller. For a Tensor[], pass a copy,
// which is what the round trip returns.
static bool pyobject_dispatch_result_ok(
    const PyObjectDispatchType& type,
    PyObject* obj) {
  using Kind = PyObjectDispatchType::Kind;
  if (obj == Py_None) {
    return type.optional;
  }
  switch (type.kind) {
    case Kind::Tensor:
    case Kind::Int:
    case Kind::Float:
    case Kind::Bool:
    case Kind::Str:
      return pyobject_dispatch_scalar_ok(type.kind, obj);
    case Kind::TensorList:
      if (!PyList_CheckExact(obj)) {
        return false;
      }
      for (Py_ssize_t i = 0; i < PyList_GET_SIZE(obj); ++i) {
        if (!THPVariable_Check(PyList_GET_ITEM(obj, i))) {
          return false;
        }
      }
      return true;
    default:
      return false;
  }
}

// Raises a pybind11 builtin exception (e.g. the TypeError for a return value
// that doesn't cast) as its own Python type, as the C++ Dispatcher's pybind11
// entry points do, not as HANDLE_TH_ERRORS's RuntimeError. Rethrown as the
// pending Python error, so that HANDLE_TH_ERRORS still handles C++ warnings.
[[noreturn]] static void pyobject_dispatch_raise(
    const py::builtin_exception& e) {
  e.set_error();
  throw py::error_already_set();
}

// The C++ Dispatcher converts a Python kernel's return value to IValues
// (pushPyOutToStack) and back (createPyObjectForStack). Return `result` (a
// new reference) if it already is what that would produce; otherwise do
// exactly that round trip, including its errors. Differences: a CPU
// wrapped-number Tensor is returned as is, where the round trip gives a Python
// number, and an immutable value of the right type is the kernel's own object.
static PyObject* pyobject_dispatch_normalize_result(
    const c10::OperatorHandle& op,
    const PyObjectDispatchSchema& info,
    PyObject* result,
    const char* source = "PythonKernelHolder") {
  // Owned first: THPVariable_Check can throw.
  auto owned = py::reinterpret_steal<py::object>(result);
  if (info.returns_one_tensor && THPVariable_Check(result)) [[likely]] {
    return owned.release().ptr();
  }
  const auto& returns = info.returns;
  if (returns.empty()) {
    if (result == Py_None) {
      return owned.release().ptr();
    }
  } else if (returns.size() == 1) {
    const auto& type = returns[0];
    if (type.kind == PyObjectDispatchType::Kind::TensorList &&
        PyList_CheckExact(result)) {
      // Checking an item can run Python, which could change the kernel's list.
      auto copy = py::reinterpret_steal<py::object>(
          PyList_GetSlice(result, 0, PyList_GET_SIZE(result)));
      if (!copy) {
        throw py::error_already_set();
      }
      if (pyobject_dispatch_result_ok(type, copy.ptr())) {
        return copy.release().ptr();
      }
    } else if (pyobject_dispatch_result_ok(type, result)) {
      return owned.release().ptr();
    }
  } else if (
      PyTuple_CheckExact(result) &&
      static_cast<size_t>(PyTuple_GET_SIZE(result)) == returns.size()) {
    bool ok = true;
    for (size_t i = 0; i < returns.size() && ok; ++i) {
      ok =
          returns[i].kind != PyObjectDispatchType::Kind::TensorList &&
          pyobject_dispatch_result_ok(
              returns[i], PyTuple_GET_ITEM(result, static_cast<Py_ssize_t>(i)));
    }
    if (ok) {
      return owned.release().ptr();
    }
  }
  torch::jit::Stack stack;
  try {
    pushPyOutToStack(op, &stack, std::move(owned), source);
  } catch (const py::builtin_exception& e) {
    pyobject_dispatch_raise(e);
  }
  return torch::jit::createPyObjectForStack(std::move(stack)).release().ptr();
}

// Common non-Tensor arguments, which THPVariable_Check only rejects after an
// isinstance call.
static bool pyobject_dispatch_is_scalar(PyObject* obj) {
  return obj == Py_None || PyLong_CheckExact(obj) || PyFloat_CheckExact(obj) ||
      PyBool_Check(obj) || PyUnicode_CheckExact(obj);
}

// Whether autograd needs to see a call with these arguments; like
// any_requires_grad, but for the PyObject arguments of a fast-path call.
static bool pyobject_dispatch_any_requires_grad(
    PyObject* const* args,
    Py_ssize_t n) {
  if (!at::GradMode::is_enabled()) {
    return false;
  }
  for (const auto i : c10::irange(n)) {
    PyObject* obj = args[i];
    if (pyobject_dispatch_is_scalar(obj)) {
      continue;
    }
    if (THPVariable_Check(obj)) {
      if (THPVariable_Unpack(obj).requires_grad()) {
        return true;
      }
    } else if (PyList_Check(obj) || PyTuple_Check(obj)) {
      // By index, holding each item: checking an item can run Python, which
      // can change a list.
      for (Py_ssize_t j = 0; j < PySequence_Fast_GET_SIZE(obj); ++j) {
        auto item = py::reinterpret_borrow<py::object>(
            PySequence_Fast_GET_ITEM(obj, j));
        if (!pyobject_dispatch_is_scalar(item.ptr()) &&
            THPVariable_Check(item.ptr()) &&
            THPVariable_Unpack(item.ptr()).requires_grad()) {
          return true;
        }
      }
    }
  }
  return false;
}

// The kernel for the dispatch key set is a C++ kernel, which needs IValues
// anyway: convert the arguments here and call the Dispatcher, instead of going
// back through the Python entry point. `args` are all of the operator's
// arguments, in schema order, with no kwargs.
static PyObject* pyobject_dispatch_call_cpp(
    const c10::OperatorHandle& op,
    c10::DispatchKeySet key_set,
    PyObject* const* args,
    Py_ssize_t nargs) {
  const auto& schema = op.schema();
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      static_cast<size_t>(nargs) == schema.arguments().size());
  torch::jit::Stack stack;
  stack.reserve(nargs);
  for (const auto i : c10::irange(nargs)) {
    stack.push_back(torch::jit::argumentToIValue(schema, i, args[i]));
  }
  try {
    pybind11::gil_scoped_release no_gil;
    // Not callBoxed: the key set is already computed, and PyObject dispatch
    // has already sampled (and, if sampled, recorded) the call.
    op.redispatchBoxed(key_set, &stack);
  } catch (const py::builtin_exception& e) {
    // A torch::jit::JITException still becomes a RuntimeError here, where
    // redispatch_boxed raised torch.jit.Error.
    pyobject_dispatch_raise(e);
  }
  return torch::jit::createPyObjectForStack(std::move(stack)).release().ptr();
}

// The keys above the Python key, which pythonFallback excludes while
// __torch_dispatch__ runs (after_Python_keyset in PythonFallbackKernel.cpp).
constexpr c10::DispatchKeySet kKeysAbovePython =
    c10::DispatchKeySet(c10::DispatchKeySet::FULL) ^
    (c10::DispatchKeySet(
         c10::DispatchKeySet::FULL_AFTER,
         c10::DispatchKey::Python) |
     c10::DispatchKeySet(c10::DispatchKey::Python));

// Adds arg's Tensors with the Python key to overloaded_args, as
// PyInterpreter's dispatch does for an argument. With check_dtensor, returns
// false for a DTensor, whose C++ dispatch needs the call as IValues.
static bool pyobject_dispatch_collect_python_tensors(
    PyObject* arg,
    bool check_dtensor,
    std::vector<PyObject*>& overloaded_args) {
  if (THPVariable_Check(arg)) {
    if (THPVariable_Unpack(arg).unsafeGetTensorImpl()->key_set().has(
            c10::DispatchKey::Python)) {
      if (check_dtensor && torch::is_dtensor(arg)) {
        return false;
      }
      torch::append_overloaded_tensor(&overloaded_args, arg);
    }
  } else if (PyList_CheckExact(arg) || PyTuple_CheckExact(arg)) {
    const Py_ssize_t len = PySequence_Fast_GET_SIZE(arg);
    PyObject** items = PySequence_Fast_ITEMS(arg);
    for (const auto i : c10::irange(len)) {
      if (THPVariable_Check(items[i]) &&
          !pyobject_dispatch_collect_python_tensors(
              items[i], check_dtensor, overloaded_args)) {
        return false;
      }
    }
  }
  return true;
}

// The Python key's kernel for a top-level call: pythonFallback and
// PyInterpreter's dispatch, but on the call's PyObjects instead of IValues.
// call_args are in the form those pass to __torch_dispatch__
// (parseIValuesToPyArgsKwargs). Returns nullptr without an error if the C++
// Dispatcher should take the call instead.
static PyObject* pyobject_dispatch_python_key(
    PyObjectDispatchFunc* self,
    PyObject* const* all_args,
    PyObject* const* call_args,
    Py_ssize_t call_nargs,
    PyObject* call_kwnames) {
  const auto& info = *self->schema_info;
  const bool has_mode = c10::impl::TorchDispatchModeTLS::stack_len() > 0;
  std::vector<PyObject*> overloaded_args;
  for (const auto i : c10::irange(info.args.size())) {
    // A mode runs first. If every mode returns NotImplemented,
    // handle_torch_function_no_python_arg_parser still dispatches a DTensor
    // correctly, on its slower path without the op and stack.
    if (!pyobject_dispatch_collect_python_tensors(
            all_args[i], /*check_dtensor=*/!has_mode, overloaded_args)) {
      return nullptr;
    }
  }
  // With no mode and no Tensor to dispatch on, pythonFallback redispatches
  // without the Python key.
  if (overloaded_args.empty() && !has_mode) {
    return nullptr;
  }
  PyObject* op_overload = nullptr;
  TORCH_CHECK_PYTHON(
      PyWeakref_GetRef(self->op_overload_ref, &op_overload) >= 0);
  if (op_overload == nullptr) {
    return nullptr;
  }
  auto func = py::reinterpret_steal<py::object>(op_overload);
  // Handlers get the lists in all_args and can empty them, but dispatch reads
  // overloaded_args again after a handler returns NotImplemented.
  std::vector<py::object> overloaded_refs;
  overloaded_refs.reserve(overloaded_args.size());
  for (PyObject* arg : overloaded_args) {
    overloaded_refs.push_back(py::reinterpret_borrow<py::object>(arg));
  }

  at::impl::MaybeSetTLSOnEntryGuard tls_guard;
  c10::impl::ExcludeDispatchKeyGuard exclude_guard(kKeysAbovePython);
  // RecordFunction keeps a reference to its inputs until it ends.
  torch::jit::Stack record_inputs;
  std::optional<at::RecordFunction> record;
  if (auto step_callbacks =
          at::getStepCallbacksUnlessEmptyInline(at::RecordScope::FUNCTION)) {
    record.emplace(std::move(*step_callbacks));
    const char* name = has_mode ? "PythonDispatchMode" : "PythonSubclass";
    if (record->needsInputs()) {
      const auto& schema = self->handle->schema();
      record_inputs.reserve(info.args.size());
      for (const auto i : c10::irange(info.args.size())) {
        record_inputs.push_back(
            torch::jit::argumentToIValue(schema, i, all_args[i]));
      }
      record->before(
          name,
          c10::ArrayRef<const c10::IValue>(
              record_inputs.data(), record_inputs.size()));
    } else {
      record->before(name);
    }
  }

  auto py_args = py::reinterpret_steal<py::object>(PyTuple_New(call_nargs));
  TORCH_CHECK_PYTHON(py_args);
  for (const auto i : c10::irange(call_nargs)) {
    PyTuple_SET_ITEM(py_args.ptr(), i, Py_NewRef(call_args[i]));
  }
  py::dict py_kwargs;
  if (call_kwnames != nullptr) {
    for (const auto i : c10::irange(PyTuple_GET_SIZE(call_kwnames))) {
      TORCH_CHECK_PYTHON(
          PyDict_SetItem(
              py_kwargs.ptr(),
              PyTuple_GET_ITEM(call_kwnames, i),
              call_args[call_nargs + i]) >= 0);
    }
  }
  PyObject* result = handle_torch_function_no_python_arg_parser(
      overloaded_args,
      py_args.ptr(),
      py_kwargs.ptr(),
      /*func_name=*/nullptr,
      func.ptr(),
      /*module_name=*/nullptr,
      TorchFunctionName::TorchDispatch);
  TORCH_CHECK_PYTHON(result != nullptr);
  return pyobject_dispatch_normalize_result(
      *self->handle, info, result, "__torch_dispatch__");
}

template <typename Func>
static PyObject* pyobject_dispatch_with_keyset(
    Func* self,
    c10::DispatchKeySet key_set,
    bool skip_torch_function,
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames,
    Py_ssize_t op_args_start,
    // For a top-level dispatch: every argument in schema order. Null
    // otherwise.
    PyObject* const* all_args) {
  Py_ssize_t nkwargs = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
  if (key_set.has(c10::DispatchKey::Python)) [[unlikely]] {
    bool run_kernel = false;
    // Only top-level calls have their arguments in the form __torch_dispatch__
    // gets; see pyobject_dispatch_python_key.
    if constexpr (std::is_same_v<Func, PyObjectDispatchFunc>) {
      if (all_args != nullptr && !skip_torch_function) {
        const auto key = key_set.highestPriorityTypeId();
        // The two fallbacks reimplemented here run only for ops without a
        // kernel of their own for the key; the C++ Dispatcher calls that one.
        switch (key) {
          case c10::DispatchKey::PythonTLSSnapshot: {
            if (self->handle->hasKernelForDispatchKey(key)) {
              break;
            }
            // pythonTLSSnapshotFallback: keep the dispatch TLS on entry for
            // __torch_dispatch__ (torch.overrides.enable_reentrant_dispatch),
            // before the keys above Python change it.
            at::impl::MaybeSetTLSOnEntryGuard guard;
            return pyobject_dispatch_with_keyset(
                self,
                key_set &
                    c10::DispatchKeySet(
                        c10::DispatchKeySet::FULL_AFTER,
                        c10::DispatchKey::PythonTLSSnapshot),
                skip_torch_function,
                args,
                nargs,
                kwnames,
                op_args_start,
                all_args);
          }
          case c10::DispatchKey::Python:
            if (self->handle->hasKernelForDispatchKey(key)) {
              break;
            }
            // Top-level calls have no leading arguments before the op's.
            TORCH_INTERNAL_ASSERT_DEBUG_ONLY(op_args_start == 0);
            if (PyObject* result = pyobject_dispatch_python_key(
                    self, all_args, args, nargs, kwnames)) {
              return result;
            }
            break;
          default:
            // The kernels of the keys above Python run as usual below.
            run_kernel = true;
        }
      }
    }
    if (!run_kernel) {
      return pyobject_dispatch_call_redispatch_cpp(
          self->cpp_redispatch_fn,
          key_set,
          args,
          nargs,
          nkwargs,
          kwnames,
          op_args_start);
    }
  }
  const auto& kernel_function = self->handle->lookup(key_set);
  // If there's no Python kernel, call back to the C++ Dispatcher
  const auto* holder =
      kernel_function.template boxedKernelFunctor<PythonKernelHolder>();
  if (holder == nullptr && all_args != nullptr && !skip_torch_function) {
    if (const auto* bump =
            kernel_function
                .template boxedKernelFunctor<MutationVersionBumpKernel>()) {
      for (const auto i : bump->mutated_args()) {
        TORCH_INTERNAL_ASSERT(i < self->schema_info->args.size());
        pyobject_dispatch_bump_version(all_args[i]);
      }
      // Without all_args, a C++ kernel below is called through
      // redispatch_boxed, with this key set.
      return pyobject_dispatch_with_keyset(
          self,
          key_set & c10::after_ADInplaceOrView_keyset,
          skip_torch_function,
          args,
          nargs,
          kwnames,
          op_args_start,
          /*all_args=*/nullptr);
    }
    return pyobject_dispatch_call_cpp(
        *self->handle,
        key_set,
        all_args,
        static_cast<Py_ssize_t>(self->schema_info->args.size()));
  }
  if (holder == nullptr || holder->with_op()) [[unlikely]] {
    return pyobject_dispatch_call_redispatch_cpp(
        self->cpp_redispatch_fn,
        key_set,
        args,
        nargs,
        nkwargs,
        kwnames,
        op_args_start);
  }
  // When skip_torch_function is set, fall through to the Python kernel call
  // below so consume_should_skip_torch_function() runs before any Python
  // executes (recursing into a C++ kernel / redispatch_boxed wouldn't).
  if (holder->skip_if_no_grad() && !skip_torch_function &&
      !pyobject_dispatch_any_requires_grad(
          args + op_args_start, nargs - op_args_start + nkwargs)) {
    // See Note [Skipping custom_op's Autograd kernel].
    at::AutoDispatchBelowAutograd guard;
    return pyobject_dispatch_with_keyset(
        self,
        key_set & c10::after_autograd_keyset,
        skip_torch_function,
        args,
        nargs,
        kwnames,
        op_args_start,
        all_args);
  }
  // Otherwise, just directly invoke the Python kernel.
  auto* kernel = holder->func(self->interpreter);
  TORCH_INTERNAL_ASSERT(kernel != nullptr);
  if (skip_torch_function) [[unlikely]] {
    torch::consume_should_skip_torch_function();
  }
  PyObject* result = nullptr;
  if (holder->with_keyset()) [[unlikely]] {
    result = pyobject_dispatch_call_python_with_keyset(
        kernel, key_set, args, nargs, nkwargs, kwnames, op_args_start);
  } else {
    result = pyobject_dispatch_call_python(
        kernel, args, nargs, kwnames, op_args_start);
  }
  if (result == nullptr) {
    return nullptr;
  }
  return pyobject_dispatch_normalize_result(
      *self->handle, *self->schema_info, result);
}

// A top-level PyObject dispatch, recorded with RecordFunction as
// Dispatcher::callBoxed records a call. Unlike there, the callbacks run with
// the GIL held.
static PyObject* pyobject_dispatch_recorded(
    PyObjectDispatchFunc* self,
    at::StepCallbacks step_callbacks,
    c10::DispatchKeySet key_set,
    PyObject* const* all_args,
    PyObject* const* call_args,
    Py_ssize_t call_nargs,
    PyObject* call_kwnames) {
  const auto& handle = *self->handle;
  const auto& schema = handle.schema();
  at::RecordFunction guard(std::move(step_callbacks));
  const auto sequence_nr =
      c10::Dispatcher::sequenceNumberForRunningRecordFunction(
          key_set.highestPriorityTypeId(), key_set);
  if (guard.needsInputs()) {
    torch::jit::Stack inputs;
    inputs.reserve(schema.arguments().size());
    for (const auto i : c10::irange(schema.arguments().size())) {
      inputs.push_back(torch::jit::argumentToIValue(schema, i, all_args[i]));
    }
    guard.before(
        std::cref(schema),
        c10::ArrayRef<const c10::IValue>(inputs.data(), inputs.size()),
        sequence_nr);
  } else {
    guard.before(std::cref(schema), sequence_nr);
  }
  auto result = py::reinterpret_steal<py::object>(pyobject_dispatch_with_keyset(
      self,
      key_set,
      /*skip_torch_function=*/false,
      call_args,
      call_nargs,
      call_kwnames,
      0,
      all_args));
  if (!result) {
    // The end callbacks run now, without the Python error set.
    py::error_scope error;
    guard.end();
    return nullptr;
  }
  if (C10_UNLIKELY(guard.needsOutputs())) {
    // Best effort: a C++ kernel's result comes back as PyObjects, and not all
    // of it converts back. A wrapped-number Tensor comes back as a Python
    // number, which numbers_as_tensors turns into a Tensor again, but an
    // undefined Tensor in a list comes back as None. The callbacks then get no
    // outputs.
    torch::jit::ToIValueAllowNumbersAsTensors numbers_as_tensors(true);
    torch::jit::Stack outputs;
    bool converted = true;
    try {
      pushPyOutToStack(handle, &outputs, result, "PyObject dispatch");
    } catch (const std::exception&) {
      PyErr_Clear();
      converted = false;
    }
    if (converted) {
      guard.setOutputs(std::move(outputs));
    }
  }
  return result.release().ptr();
}

static PyObject* pyobject_dispatch_vectorcall(
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  HANDLE_TH_ERRORS
  auto* self = reinterpret_cast<PyObjectDispatchFunc*>(callable);
  // For the whole call, as the C++ Dispatcher's Python entry point does; a
  // redispatch keeps it, as redispatch_boxed does.
  torch::jit::ToIValueAllowNumbersAsTensors numbers_as_tensors(
      self->schema_info->allow_numbers_as_tensors);
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  // A __torch_function__ handler set the one-hop flag to skip
  // __torch_function__ for this call (torch.overrides); the C++ entry point
  // consumes it.
  if (torch::peek_should_skip_torch_function()) [[unlikely]] {
    return PyObject_Vectorcall(
        self->cpp_dispatch_fn, args, static_cast<size_t>(nargs), kwnames);
  }
  Py_ssize_t nkwargs = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
  const bool has_tf =
      pyobject_dispatch_has_torch_function(args, nargs, nkwargs, 0);
  // Check after pyobject_dispatch_has_torch_function because __torch_function__
  // attribute lookup can run arbitrary Python and mutate the op's schema.
  if (self->handle->schemaGeneration() != self->schema_generation)
      [[unlikely]] {
    return PyObject_Vectorcall(
        self->cpp_dispatch_fn, args, static_cast<size_t>(nargs), kwnames);
  }
  if (has_tf) [[unlikely]] {
    if (auto result = pyobject_dispatch_handle_torch_function(
            self, args, nargs, kwnames)) {
      return result.release().ptr();
    }
    return PyObject_Vectorcall(
        self->cpp_dispatch_fn, args, static_cast<size_t>(nargs), kwnames);
  }
  const auto& info = *self->schema_info;
  const auto num_args = static_cast<Py_ssize_t>(info.args.size());
  auto dispatch = [&](PyObject* const* all_args,
                      PyObject* const* call_args,
                      Py_ssize_t call_nargs,
                      PyObject* call_kwnames) {
    auto key_set = pyobject_dispatch_compute_keyset(
        self->handle->dispatchKeyExtractor(), all_args, num_args);
#ifndef PYTORCH_DISABLE_PER_OP_PROFILING
    // Record the call for profilers and other observers, as
    // Dispatcher::callBoxed does. This samples callbacks only for calls the
    // fast path handles, so calls it hands to the C++ entry point
    // (cpp_dispatch_fn) are sampled once, there.
    auto step_callbacks =
        at::getStepCallbacksUnlessEmptyInline(at::RecordScope::FUNCTION);
    if (step_callbacks.has_value() && self->is_observed) [[unlikely]] {
      return pyobject_dispatch_recorded(
          self,
          std::move(*step_callbacks),
          key_set,
          all_args,
          call_args,
          call_nargs,
          call_kwnames);
    }
#endif
    return pyobject_dispatch_with_keyset(
        self,
        key_set,
        /*skip_torch_function=*/false,
        call_args,
        call_nargs,
        call_kwnames,
        0,
        all_args);
  };
  if (pyobject_dispatch_only_tensors(info, args, nargs, kwnames)) [[likely]] {
    return dispatch(args, args, nargs, nullptr);
  }
  PyObjectDispatchArgs normalized;
  if (!pyobject_dispatch_try_normalize_args(
          self->handle->schema(), info, args, nargs, kwnames, normalized)) {
    return PyObject_Vectorcall(
        self->cpp_dispatch_fn, args, static_cast<size_t>(nargs), kwnames);
  }
  return dispatch(
      normalized.all,
      normalized.call,
      normalized.call_nargs,
      normalized.kwnames);
  END_HANDLE_TH_ERRORS
}

static PyObject* pyobject_redispatch_vectorcall(
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  HANDLE_TH_ERRORS
  auto* self = reinterpret_cast<PyObjectRedispatchFunc*>(callable);
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);
  Py_ssize_t nkwargs = kwnames == nullptr ? 0 : PyTuple_GET_SIZE(kwnames);
  const char* name =
      self->below_autograd ? "redispatch_below_autograd" : "redispatch";
  if (nargs == 0) {
    PyErr_Format(
        PyExc_TypeError,
        "%s() expected %s(keyset, *args, **kwargs)",
        name,
        name);
    return nullptr;
  }
  // Use pybind11's caster directly so type-checking and unboxing happen in one
  // lookup on this hot redispatch path (instead of py::isinstance + py::cast).
  py::detail::make_caster<c10::DispatchKeySet> key_set_caster;
  if (!key_set_caster.load(py::handle(args[0]), /*convert=*/false)) {
    PyErr_Format(
        PyExc_TypeError,
        "%s() expected a DispatchKeySet as its first argument, but got %s",
        name,
        Py_TYPE(args[0])->tp_name);
    return nullptr;
  }
  auto key_set =
      py::detail::cast_op<c10::DispatchKeySet>(std::move(key_set_caster));
  std::optional<at::AutoDispatchBelowAutograd> below_autograd_guard;
  if (self->below_autograd) {
    below_autograd_guard.emplace();
    key_set = key_set & c10::after_autograd_keyset;
  }
  bool skip_torch_function = torch::peek_should_skip_torch_function();
  if (skip_torch_function) [[unlikely]] {
    key_set = key_set.remove(c10::DispatchKey::Python);
  }
  // Check schemaGeneration() after pyobject_dispatch_has_torch_function so a
  // re-entrant schema change during __torch_function__ lookup still falls back.
  if ((!skip_torch_function &&
       pyobject_dispatch_has_torch_function(args, nargs, nkwargs, 1)) ||
      self->handle->schemaGeneration() != self->schema_generation)
      [[unlikely]] {
    return pyobject_dispatch_call_redispatch_cpp(
        self->cpp_redispatch_fn, key_set, args, nargs, nkwargs, kwnames, 1);
  }
  return pyobject_dispatch_with_keyset(
      self,
      key_set,
      skip_torch_function,
      args,
      nargs,
      kwnames,
      1,
      /*all_args=*/nullptr);
  END_HANDLE_TH_ERRORS
}

static void pyobject_dispatch_dealloc(PyObjectDispatchFunc* self) {
  Py_XDECREF(self->cpp_dispatch_fn);
  Py_XDECREF(self->cpp_redispatch_fn);
  Py_XDECREF(self->op_overload_ref);
  delete self->handle;
  delete self->schema_info;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static void pyobject_redispatch_dealloc(PyObjectRedispatchFunc* self) {
  Py_XDECREF(self->cpp_redispatch_fn);
  delete self->handle;
  delete self->schema_info;
  Py_TYPE(self)->tp_free(reinterpret_cast<PyObject*>(self));
}

static PyTypeObject PyObjectDispatchFuncType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

static PyTypeObject PyObjectRedispatchFuncType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

static PyObject* make_pyobject_dispatch_func(
    const c10::OperatorHandle& handle,
    PyObject* cpp_dispatch_fn,
    PyObject* cpp_redispatch_fn,
    PyObject* op_overload,
    vectorcallfunc vectorcall) {
  auto owned_handle = std::make_unique<c10::OperatorHandle>(handle);
  const uint64_t schema_generation = handle.schemaGeneration();
  auto schema_info = make_pyobject_dispatch_schema(handle.schema());
  auto op_overload_ref =
      py::reinterpret_steal<py::object>(PyWeakref_NewRef(op_overload, nullptr));
  TORCH_CHECK_PYTHON(op_overload_ref);
  auto* result = PyObject_New(PyObjectDispatchFunc, &PyObjectDispatchFuncType);
  TORCH_CHECK_PYTHON(result != nullptr);
  Py_INCREF(cpp_dispatch_fn);
  Py_INCREF(cpp_redispatch_fn);
  result->cpp_dispatch_fn = cpp_dispatch_fn;
  result->cpp_redispatch_fn = cpp_redispatch_fn;
  result->op_overload_ref = op_overload_ref.release().ptr();
  result->is_observed =
      c10::ObservedOperators::isObserved(handle.operator_name());
  result->handle = owned_handle.release();
  result->schema_info = schema_info.release();
  result->schema_generation = schema_generation;
  result->interpreter = getPyInterpreter();
  result->vectorcall = vectorcall;
  return reinterpret_cast<PyObject*>(result);
}

static PyObject* make_pyobject_redispatch_func(
    const c10::OperatorHandle& handle,
    PyObject* cpp_redispatch_fn,
    vectorcallfunc vectorcall,
    bool below_autograd) {
  auto owned_handle = std::make_unique<c10::OperatorHandle>(handle);
  const uint64_t schema_generation = handle.schemaGeneration();
  auto schema_info =
      make_pyobject_dispatch_schema(handle.schema(), /*include_args=*/false);
  auto* result =
      PyObject_New(PyObjectRedispatchFunc, &PyObjectRedispatchFuncType);
  TORCH_CHECK_PYTHON(result != nullptr);
  Py_INCREF(cpp_redispatch_fn);
  result->cpp_redispatch_fn = cpp_redispatch_fn;
  result->handle = owned_handle.release();
  result->schema_info = schema_info.release();
  result->schema_generation = schema_generation;
  result->interpreter = getPyInterpreter();
  result->vectorcall = vectorcall;
  result->below_autograd = below_autograd;
  return reinterpret_cast<PyObject*>(result);
}

static py::tuple make_pyobj_dispatch_fns(
    const py::object& py_handle,
    const py::object& cpp_dispatch_fn,
    const py::object& cpp_redispatch_fn,
    const py::object& op_overload) {
  TORCH_CHECK(
      PyCallable_Check(cpp_dispatch_fn.ptr()),
      "cpp_dispatch_fn must be callable");
  TORCH_CHECK(
      PyCallable_Check(cpp_redispatch_fn.ptr()),
      "cpp_redispatch_fn must be callable");
  const auto& handle = py_handle.cast<c10::OperatorHandle&>();
  auto dispatch = py::reinterpret_steal<py::object>(make_pyobject_dispatch_func(
      handle,
      cpp_dispatch_fn.ptr(),
      cpp_redispatch_fn.ptr(),
      op_overload.ptr(),
      pyobject_dispatch_vectorcall));
  auto make_redispatch = [&](bool below_autograd) {
    return py::reinterpret_steal<py::object>(make_pyobject_redispatch_func(
        handle,
        cpp_redispatch_fn.ptr(),
        pyobject_redispatch_vectorcall,
        below_autograd));
  };
  return py::make_tuple(
      std::move(dispatch), make_redispatch(false), make_redispatch(true));
}

// _AutoDispatchBelowAutograd, as a plain extension type: it's entered on hot
// paths (custom op and higher-order op autograd), and a pybind11 class costs
// several times as much to create, enter and exit. Like the
// py_context_manager_DEPRECATED binding it replaces, it takes the guard when
// created and releases it on __exit__ or when destroyed.
using AutoDispatchBelowAutogradGuard =
    std::optional<at::AutoDispatchBelowAutograd>;

struct PyAutoDispatchBelowAutograd {
  PyObject_HEAD
  // Constructed in auto_dispatch_below_autograd_new; tp_alloc doesn't run C++
  // constructors.
  AutoDispatchBelowAutogradGuard guard;
};

static PyObject* auto_dispatch_below_autograd_new(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwargs) {
  if (PyTuple_GET_SIZE(args) != 0 ||
      (kwargs != nullptr && PyDict_GET_SIZE(kwargs) != 0)) {
    PyErr_SetString(
        PyExc_TypeError, "_AutoDispatchBelowAutograd() takes no arguments");
    return nullptr;
  }
  PyObject* self = type->tp_alloc(type, 0);
  if (self != nullptr) {
    new (&reinterpret_cast<PyAutoDispatchBelowAutograd*>(self)->guard)
        AutoDispatchBelowAutogradGuard(std::in_place);
  }
  return self;
}

static void auto_dispatch_below_autograd_dealloc(PyObject* self) {
  reinterpret_cast<PyAutoDispatchBelowAutograd*>(self)
      ->guard.~AutoDispatchBelowAutogradGuard();
  Py_TYPE(self)->tp_free(self);
}

static PyObject* auto_dispatch_below_autograd_enter(
    PyObject* /*self*/,
    PyObject* /*unused*/) {
  Py_RETURN_NONE;
}

static PyObject* auto_dispatch_below_autograd_exit(
    PyObject* self,
    PyObject* const* /*args*/,
    Py_ssize_t /*nargs*/) {
  reinterpret_cast<PyAutoDispatchBelowAutograd*>(self)->guard.reset();
  Py_RETURN_NONE;
}

static std::array<PyMethodDef, 3> auto_dispatch_below_autograd_methods = {{
    {"__enter__", auto_dispatch_below_autograd_enter, METH_NOARGS, nullptr},
    {"__exit__",
     castPyCFunctionFast(auto_dispatch_below_autograd_exit),
     METH_FASTCALL,
     nullptr},
    {nullptr, nullptr, 0, nullptr},
}};

static PyTypeObject PyAutoDispatchBelowAutogradType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
};

// A small RAII guard that lets you explicitly *remove* a key from the TLS
// exclude set.
class SetExcludeDispatchKeyGuard {
 public:
  SetExcludeDispatchKeyGuard(at::DispatchKey k, bool set_excluded)
      : k(k), old(c10::impl::tls_is_dispatch_key_excluded(k)) {
    c10::impl::tls_set_dispatch_key_excluded(k, set_excluded);
  }
  ~SetExcludeDispatchKeyGuard() {
    c10::impl::tls_set_dispatch_key_excluded(k, old);
  }
  SetExcludeDispatchKeyGuard(const SetExcludeDispatchKeyGuard&) = delete;
  SetExcludeDispatchKeyGuard operator=(const SetExcludeDispatchKeyGuard&) =
      delete;
  SetExcludeDispatchKeyGuard(SetExcludeDispatchKeyGuard&&) = delete;
  SetExcludeDispatchKeyGuard operator=(SetExcludeDispatchKeyGuard&&) = delete;

 private:
  at::DispatchKey k;
  bool old;
};

// What FakeTensorMode's in_kernel_invocation_manager sets up to run a kernel
// on a FakeTensor's meta storage, as one guard: __torch_dispatch__ disabled and
// Meta in the TLS include set. On exit it restores the TLS dispatch keys rather
// than removing Meta, which could leave Dense (implied by Meta) included.
class MetaKernelInvocationGuard {
 public:
  MetaKernelInvocationGuard() {
    auto local_keyset = c10::impl::tls_local_dispatch_key_set();
    local_keyset.included_ =
        local_keyset.included_ | c10::DispatchKeySet(c10::DispatchKey::Meta);
    c10::impl::_force_tls_local_dispatch_key_set(local_keyset);
  }

 private:
  // Declared in this order so the preserved TLS state excludes Python.
  torch::DisableTorchDispatch disable_torch_dispatch_;
  // Makes C++ fakes report meta too, see Note [C++ in_kernel_invocation].
  c10::impl::InKernelInvocationGuard in_kernel_invocation_;
  c10::impl::ForceDispatchKeyGuard preserve_dispatch_keys_;
};

// Thread-local stack used to save/restore the local dispatch key set around a
// torch.compile'd call (see compile_wrapper in eval_frame.py). Keeping the
// saved keyset in C++ avoids materializing it as a (registered) pybind11
// instance on every compiled call, and a stack supports nested compiled calls.
static std::vector<c10::impl::LocalDispatchKeySet>& dynamoDispatchKeySetStack() {
  static thread_local std::vector<c10::impl::LocalDispatchKeySet> stack;
  return stack;
}

// Save the current local dispatch key set onto a C++ thread-local stack, to be
// restored by _dynamo_restore_local_dispatch_key_set. torch.compile's per-call
// wrapper uses these to preserve dispatch state across the compiled call, so
// they are raw C functions rather than pybind11 bindings, whose dispatch costs
// more than the work.
static PyObject* dynamo_save_local_dispatch_key_set(
    PyObject* /*self*/,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  dynamoDispatchKeySetStack().push_back(
      c10::impl::tls_local_dispatch_key_set());
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* dynamo_restore_local_dispatch_key_set(
    PyObject* /*self*/,
    PyObject* /*noargs*/) {
  HANDLE_TH_ERRORS
  auto& stack = dynamoDispatchKeySetStack();
  TORCH_CHECK(
      !stack.empty(),
      "_dynamo_restore_local_dispatch_key_set called with an empty stack");
  c10::impl::_force_tls_local_dispatch_key_set(stack.back());
  stack.pop_back();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

void initDispatchBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();

  PyObjectDispatchFuncType.tp_name = "torch._C._PyObjectDispatchFunc";
  PyObjectDispatchFuncType.tp_basicsize = sizeof(PyObjectDispatchFunc);
  PyObjectDispatchFuncType.tp_dealloc =
      reinterpret_cast<destructor>(pyobject_dispatch_dealloc);
  PyObjectDispatchFuncType.tp_flags =
      Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
  PyObjectDispatchFuncType.tp_call = PyVectorcall_Call;
  PyObjectDispatchFuncType.tp_vectorcall_offset =
      offsetof(PyObjectDispatchFunc, vectorcall);
  TORCH_CHECK_PYTHON(PyType_Ready(&PyObjectDispatchFuncType) >= 0);

  PyObjectRedispatchFuncType.tp_name = "torch._C._PyObjectRedispatchFunc";
  PyObjectRedispatchFuncType.tp_basicsize = sizeof(PyObjectRedispatchFunc);
  PyObjectRedispatchFuncType.tp_dealloc =
      reinterpret_cast<destructor>(pyobject_redispatch_dealloc);
  PyObjectRedispatchFuncType.tp_flags =
      Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL;
  PyObjectRedispatchFuncType.tp_call = PyVectorcall_Call;
  PyObjectRedispatchFuncType.tp_vectorcall_offset =
      offsetof(PyObjectRedispatchFunc, vectorcall);
  TORCH_CHECK_PYTHON(PyType_Ready(&PyObjectRedispatchFuncType) >= 0);

  PyAutoDispatchBelowAutogradType.tp_name =
      "torch._C._AutoDispatchBelowAutograd";
  PyAutoDispatchBelowAutogradType.tp_basicsize =
      sizeof(PyAutoDispatchBelowAutograd);
  PyAutoDispatchBelowAutogradType.tp_flags = Py_TPFLAGS_DEFAULT;
  PyAutoDispatchBelowAutogradType.tp_new = auto_dispatch_below_autograd_new;
  PyAutoDispatchBelowAutogradType.tp_dealloc =
      auto_dispatch_below_autograd_dealloc;
  PyAutoDispatchBelowAutogradType.tp_methods =
      auto_dispatch_below_autograd_methods.data();
  TORCH_CHECK_PYTHON(
      PyModule_AddType(module, &PyAutoDispatchBelowAutogradType) >= 0);

  py::class_<c10::OperatorHandle>(m, "_DispatchOperatorHandle")
      .def("schema", &c10::OperatorHandle::schema)
      .def("debug", &c10::OperatorHandle::debug)
      .def(
          "redispatch_boxed",
          [](const py::object& self,
             c10::DispatchKeySet keyset,
             const py::args& args,
             const py::kwargs& kwargs) {
            HANDLE_TH_ERRORS
            auto& handle = self.cast<c10::OperatorHandle&>();
            auto stack = torch::jit::createStackForSchema(
                handle.schema(),
                args,
                kwargs,
                /*self=*/std::nullopt);
            {
              pybind11::gil_scoped_release no_gil_guard;
              handle.redispatchBoxed(keyset, &stack);
            }
            return torch::jit::createPyObjectForStack(std::move(stack));
            END_HANDLE_TH_ERRORS_PYBIND
          });

  m.def("_dispatch_call_boxed", &ophandle_call_boxed);
  m.def("_dispatch_make_pyobj_dispatch_fns", &make_pyobj_dispatch_fns);

  // TODO: figure out how to do chaining
  py::class_<torch::Library>(m, "_DispatchModule")
      .def(
          "reset",
          [](const py::object& self) {
            self.cast<torch::Library&>().reset();
            return;
          },
          "")
      // Some of these APIs are only for testing and do not work in
      // multipy environment  // codespell:ignore multipy
      .def(
          "def_",
          [](py::object self, const char* schema, const char* alias) {
            self.cast<torch::Library&>().def(
                torch::schema(schema, parseAliasAnalysisKind(alias)));
            return self;
          },
          "",
          py::arg("schema"),
          py::arg("alias") = "")
      // Simulated "legacy" def where alias analysis kind is not set.
      // Ordinarily this can only be exercised from RegisterOperators() API
      // but I am not going to bind that here
      .def(
          "def_legacy",
          [](py::object self, const char* schema) {
            self.cast<torch::Library&>().def(torch::jit::parseSchema(schema));
            return self;
          },
          "",
          py::arg("schema"))
      // We can't conveniently turn Python functions into valid functions
      // in the dispatcher.  So instead we provide a bunch of precanned
      // functions for testing purposes.  You're NOT intended to actually
      // call these functions; they're just here so we can actually register
      // something
      //
      // Mangling scheme: args_rets.  One character per.
      //  t = Tensor
      .def(
          "def_name_t_t",
          [](py::object self,
             const char* name,
             const char* dispatch,
             const char* debug) {
            self.cast<torch::Library&>().def(
                name, dispatch_str(dispatch, [](const at::Tensor& a) {
                        return a;
                      }).debug(debug));
            return self;
          },
          "",
          py::arg("name"),
          py::arg("dispatch") = "",
          py::arg("debug") = "default_def_name_t_t")
      .def(
          "def_schema_t_t",
          [](py::object self,
             const char* schema,
             const char* dispatch,
             const char* alias,
             const char* debug) {
            self.cast<torch::Library&>().def(
                torch::schema(schema, parseAliasAnalysisKind(alias)),
                dispatch_str(dispatch, [](const at::Tensor& a) {
                  return a;
                }).debug(debug));
            return self;
          },
          "",
          py::arg("name"),
          py::arg("dispatch") = "",
          py::arg("alias") = "",
          py::arg("debug") = "default_def_schema_t_t")
      // TODO: maybe consider deduplicating the definitions here, it's getting
      // pretty long
      .def(
          "impl_t_t",
          [](py::object self,
             const char* name,
             const char* dispatch,
             const char* debug) {
            self.cast<torch::Library&>().impl(
                name, dispatch_str(dispatch, [](const at::Tensor& a) {
                        return a;
                      }).debug(debug));
            return self;
          },
          "",
          py::arg("name"),
          py::arg("dispatch") = "",
          py::arg("debug") = "impl_t_t")
      .def(
          "impl_with_aoti_compile",
          [](const py::object& self,
             const char* ns,
             const char* op_name_with_overload,
             c10::DispatchKey dispatch) {
            HANDLE_TH_ERRORS
            std::string reg_op_name =
                std::string(ns).append("::").append(op_name_with_overload);

            auto& lib = self.cast<torch::Library&>();
            lib.impl(
                reg_op_name.c_str(),
                torch::dispatch(
                    dispatch,
                    CppFunction::makeFromBoxedFunctor(
                        std::make_unique<
                            torch::inductor::AOTIPythonKernelHolder>(
                            dispatch, ns, op_name_with_overload))),
                register_or_verify());
            END_HANDLE_TH_ERRORS_PYBIND
          },
          "",
          py::arg("ns"),
          py::arg("op_name_with_overload"),
          py::arg("dispatch"))
      .def(
          "impl",
          [](const py::object& self,
             const char* name,
             // TODO: empty string no longer works
             c10::DispatchKey dispatch,
             py::object func,
             bool with_keyset,
             bool skip_if_no_grad) {
            HANDLE_TH_ERRORS
            // isIncludedInAlias is true for any alias key.
            TORCH_CHECK_VALUE(
                !skip_if_no_grad || dispatch == c10::DispatchKey::Autograd ||
                    (!c10::isAliasDispatchKey(dispatch) &&
                     c10::isIncludedInAlias(
                         dispatch, c10::DispatchKey::Autograd)),
                "skip_if_no_grad for '",
                name,
                "' needs an Autograd dispatch key, got ",
                dispatch);
            auto& lib = self.cast<torch::Library&>();
            if (func.is(py::module::import("torch.library")
                            .attr("fallthrough_kernel"))) {
              TORCH_CHECK_VALUE(
                  !skip_if_no_grad,
                  "skip_if_no_grad is not supported with fallthrough_kernel for '",
                  name,
                  "'");
              lib.impl(
                  name,
                  torch::dispatch(dispatch, CppFunction::makeFallthrough()),
                  register_or_verify());
            } else {
              lib.impl(
                  name,
                  torch::dispatch(
                      dispatch,
                      CppFunction::makeFromBoxedFunctor(
                          std::make_unique<PythonKernelHolder>(
                              func,
                              dispatch,
                              with_keyset,
                              /*with_op=*/false,
                              skip_if_no_grad))),
                  register_or_verify());
              python_registrations_.withLock([&](auto& regs) {
                regs[lib._resolve(name)].insert_or_assign(
                    dispatch,
                    std::make_shared<c10::SafePyObject>(
                        func.release().ptr(), getPyInterpreter()));
              });
            }
            END_HANDLE_TH_ERRORS_PYBIND
          },
          "",
          py::arg("name"),
          py::arg("dispatch"),
          py::arg("func"),
          py::arg("with_keyset") = false,
          py::arg("skip_if_no_grad") = false)
      .def(
          "define",
          [](const py::object& self,
             const char* schema,
             const char* alias_analysis,
             const std::vector<at::Tag>& tags) {
            auto parsed_schema =
                torch::schema(schema, parseAliasAnalysisKind(alias_analysis));
            self.cast<torch::Library&>().def(
                std::move(parsed_schema), tags, register_or_verify());
            // TODO: this is dumb, had to make a second copy
            return torch::schema(schema, parseAliasAnalysisKind(alias_analysis))
                .name();
          },
          "",
          py::arg("schema"),
          py::arg("alias_analysis") = "",
          py::arg("tags") = std::vector<at::Tag>())
      .def(
          "fallback_fallthrough",
          [](py::object self, const char* dispatch) {
            self.cast<torch::Library&>().fallback(
                dispatch_str(dispatch, CppFunction::makeFallthrough()));
            return self;
          },
          "",
          py::arg("dispatch") = "")
      .def(
          "fallback",
          [](const py::object& self,
             c10::DispatchKey dispatch,
             const py::object& func,
             bool with_keyset) {
            HANDLE_TH_ERRORS
            auto& lib = self.cast<torch::Library&>();
            if (func.is(py::module::import("torch.library")
                            .attr("fallthrough_kernel"))) {
              lib.fallback(
                  torch::dispatch(dispatch, CppFunction::makeFallthrough()));
            } else {
              lib.fallback(torch::dispatch(
                  dispatch,
                  CppFunction::makeFromBoxedFunctor(
                      std::make_unique<PythonKernelHolder>(
                          func, dispatch, with_keyset, /*with_op*/ true))));
            }
            END_HANDLE_TH_ERRORS_PYBIND
          },
          "",
          py::arg("dispatch"),
          py::arg("func"),
          py::arg("with_keyset") = false)
      .def(
          "register_ad_inplace_or_view_fallback",
          [](const py::object& self, const char* name) {
            HANDLE_TH_ERRORS
            auto& lib = self.cast<torch::Library&>();
            lib.impl(
                name,
                c10::DispatchKey::ADInplaceOrView,
                torch::autograd::autogradNotImplementedInplaceOrViewFallback());
            END_HANDLE_TH_ERRORS_PYBIND
          },
          "",
          py::arg("name"))
      .def(
          "register_mutation_version_bump",
          [](const py::object& self, const char* name) {
            HANDLE_TH_ERRORS
            auto& lib = self.cast<torch::Library&>();
            const auto op_name = lib._resolve(name);
            const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
                op_name.name.c_str(), op_name.overload_name.c_str());
            const auto& schema = op.schema();
            std::vector<size_t> mutated_args;
            for (const auto i : c10::irange(schema.arguments().size())) {
              if (schema.is_mutable({c10::SchemaArgType::input, i})) {
                mutated_args.push_back(i);
              }
            }
            lib.impl(
                name,
                c10::DispatchKey::ADInplaceOrView,
                torch::CppFunction::makeFromBoxedFunctor(
                    std::make_unique<MutationVersionBumpKernel>(
                        std::move(mutated_args))));
            END_HANDLE_TH_ERRORS_PYBIND
          },
          "",
          py::arg("name"));

  m.def(
      "_dispatch_library",
      [](const char* kind,
         const std::string& name,
         const char* dispatch,
         const char* file,
         uint32_t linenum) {
        HANDLE_TH_ERRORS
        // Store the file string in global storage to ensure it remains valid
        // for the lifetime of the Library object
        const char* leaked_file =
            leaked_python_filenames_.withLock([&](auto& filenames) {
              filenames.push_back(std::make_unique<std::string>(file));
              return filenames.back()->c_str();
            });

        return std::make_unique<torch::Library>(
            parseKind(kind),
            name,
            std::string(dispatch).empty()
                ? std::nullopt
                : std::make_optional(c10::parseDispatchKey(dispatch)),
            leaked_file,
            linenum);
        END_HANDLE_TH_ERRORS_PYBIND
      },
      "",
      py::arg("kind"),
      py::arg("name"),
      py::arg("dispatch"),
      py::arg("file") = "/dev/null",
      py::arg("linenum") = 0);

  m.def(
      "_dispatch_clear_leaked_python_filenames",
      []() { leaked_python_filenames_.withLock([](auto& f) { f.clear(); }); },
      "Clear the global storage of leaked Python filenames. "
      "WARNING: Only call this if you're sure no Library objects are still using the filenames.");

  m.def(
      "_dispatch_find_schema_or_throw",
      [](const char* name, const char* overload_name) -> c10::OperatorHandle {
        return c10::Dispatcher::singleton().findSchemaOrThrow(
            name, overload_name);
      });

  m.def("_dispatch_dump", [](const char* name) -> std::string {
    auto op = c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
    if (!op) {
      return "";
    } else {
      return op->dumpState();
    }
  });

  m.def("_dispatch_dump_table", [](const char* name) -> std::string {
    auto op = c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
    if (!op) {
      return "";
    } else {
      return op->dumpComputedTable();
    }
  });

  m.def("_dispatch_check_invariants", [](const char* name) {
    auto op = c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
    if (op) {
      op->checkInvariants();
    }
  });

  m.def("_dispatch_check_all_invariants", []() {
    c10::Dispatcher::singleton().checkInvariants();
  });

  m.def("_dispatch_has_kernel", [](const char* name) -> bool {
    auto op = c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
    return static_cast<bool>(op);
  });

  m.def(
      // Returns whether or not a direct kernel registration exists
      // for this <op_name, dispatch_key> pair.
      "_dispatch_has_kernel_for_dispatch_key",
      [](const char* name, c10::DispatchKey dispatch) -> bool {
        auto op =
            c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
        TORCH_CHECK(op, "operator ", name, " does not exist");
        return op->hasKernelForDispatchKey(dispatch);
      });

  m.def(
      // Returns whether or not the kernel for this dispatch key is a
      // fallthrough kernel
      "_dispatch_kernel_for_dispatch_key_is_fallthrough",
      [](const char* name, c10::DispatchKey dispatch) -> bool {
        auto op =
            c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
        return op->isKernelFallthroughKernel(dispatch);
      });

  m.def(
      "_dispatch_has_kernel_for_any_dispatch_key",
      [](const char* name, c10::DispatchKeySet ks) -> bool {
        auto op =
            c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
        TORCH_CHECK(op, "operator ", name, " does not exist");
        return op->hasKernelForAnyDispatchKey(ks);
      });

  m.def(
      // Returns whether or not there is an entry in the runtime computed
      // dispatch table, for this <op_name, dispatch_key> pair. For example, if
      // "op" has a `CompositeImplicitAutograd` kernel, Then
      // _dispatch_has_computed_kernel_for_dispatch_key(op, backend) will return
      // true for all backends that are part of the alias set for
      // CompositeImplicitAutograd.
      "_dispatch_has_computed_kernel_for_dispatch_key",
      [](const char* name, const char* dispatch) -> bool {
        auto op =
            c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
        TORCH_CHECK(op, "operator ", name, " does not exist");
        return op->hasComputedKernelForDispatchKey(
            c10::parseDispatchKey(dispatch));
      });

  const auto call_safe_kernel = [](const c10::SafeKernelFunction& self,
                                   c10::DispatchKeySet keyset,
                                   const py::args& args,
                                   const py::kwargs& kwargs,
                                   bool allow_numbers) {
    const auto& op = self.opHandle();
    auto stack = [&] {
      torch::jit::ToIValueAllowNumbersAsTensors guard(allow_numbers);
      return torch::jit::createStackForSchema(
          op.schema(), args, kwargs, /*self=*/std::nullopt);
    }();
    self.callBoxed(op, keyset, &stack);
    return torch::jit::createPyObjectForStack(std::move(stack));
  };

  // Bind SafeKernelFunction class
  py::class_<c10::SafeKernelFunction>(m, "_SafeKernelFunction")
      .def(
          "call_boxed",
          [call_safe_kernel](
              const c10::SafeKernelFunction& self,
              c10::DispatchKeySet keyset,
              const py::args& args,
              const py::kwargs& kwargs) {
            const auto& op = self.opHandle();
            const auto symbol = c10::Symbol::fromQualString(op.schema().name());
            const bool allow_numbers =
                torch::jit::opAllowsNumbersAsTensors(symbol);
            return call_safe_kernel(self, keyset, args, kwargs, allow_numbers);
          })
      .def(
          "_call_boxed_from_python_kernel",
          [call_safe_kernel](
              const c10::SafeKernelFunction& self,
              c10::DispatchKeySet keyset,
              const py::args& args,
              const py::kwargs& kwargs) {
            // Python kernels receive wrapped Tensor scalars as numbers.
            return call_safe_kernel(self, keyset, args, kwargs, true);
          })
      .def(
          "__repr__",
          [](const c10::SafeKernelFunction& self) {
            return "SafeKernelFunction(debug='" + self.debug() + "')";
          })
      .def_property_readonly(
          "op_handle", [](const c10::SafeKernelFunction& self) -> py::object {
            return py::cast(self.opHandle());
          });

  m.def(
      "_dispatch_get_computed_kernel_for_dispatch_key",
      [](const char* name,
         c10::DispatchKey dispatch) -> c10::SafeKernelFunction {
        auto op =
            c10::Dispatcher::singleton().findOp(torch::jit::parseName(name));
        TORCH_CHECK(op, "operator ", name, " does not exist");
        return op->getComputedKernelForDispatchKey(dispatch);
      });

  m.def("_dispatch_find_dangling_impls", []() -> std::vector<std::string> {
    auto danglingImpls = c10::Dispatcher::singleton().findDanglingImpls();

    std::vector<std::string> states;
    states.reserve(danglingImpls.size());
    for (auto& danglingImpl : danglingImpls) {
      states.emplace_back(danglingImpl.dumpState());
    }

    return states;
  });

  m.def("_dispatch_get_all_op_names", []() -> std::vector<std::string> {
    auto op_names = c10::Dispatcher::singleton().getAllOpNames();

    std::vector<std::string> names;
    names.reserve(op_names.size());
    for (auto& op : op_names) {
      std::stringstream ss;
      ss << op.name;
      if (!op.overload_name.empty()) {
        ss << '.' << op.overload_name;
      }
      names.emplace_back(std::move(ss).str());
    }

    return names;
  });

  m.def(
      "_dispatch_tls_set_dispatch_key_excluded",
      [](c10::DispatchKey dispatch_key, bool desired_state) {
        c10::impl::tls_set_dispatch_key_excluded(dispatch_key, desired_state);
      });
  m.def(
      "_dispatch_tls_is_dispatch_key_excluded",
      [](c10::DispatchKey dispatch_key) {
        return c10::impl::tls_is_dispatch_key_excluded(dispatch_key);
      });
  m.def(
      "_dispatch_tls_set_dispatch_key_included",
      [](c10::DispatchKey dispatch_key, bool desired_state) {
        c10::impl::tls_set_dispatch_key_included(dispatch_key, desired_state);
      });
  m.def(
      "_dispatch_tls_is_dispatch_key_included",
      [](c10::DispatchKey dispatch_key) {
        return c10::impl::tls_is_dispatch_key_included(dispatch_key);
      });

  m.def("_dispatch_isTensorSubclassLike", [](const at::Tensor& tensor) {
    return at::isTensorSubclassLike(tensor);
  });

  m.def("_dispatch_key_name", [](c10::DispatchKey k) {
    return c10::toString(k);
  });
  m.def("_dispatch_key_parse", [](c10::DispatchKey k) { return k; });
  m.def("_to_functionality_key", [](c10::DispatchKey k) {
    return c10::toFunctionalityKey(k);
  });
  // E.g. given `DispatchKey::AutogradFunctionality`, returns a keyset of:
  //  AutogradCPU
  //  AutogradCUDA
  //  ...
  //  AutogradPrivateUse3
  m.def("_functionality_to_backend_keys", [](c10::DispatchKey key) {
    std::vector<c10::DispatchKey> keys;
    if (c10::isPerBackendFunctionalityKey(key)) {
      auto ks = c10::DispatchKeySet(key) |
          c10::DispatchKeySet(c10::DispatchKeySet::RAW, c10::full_backend_mask);
      for (auto k : ks) {
        keys.push_back(k);
      }
    } else {
      keys.push_back(key);
    }
    return keys;
  });
  m.def("_dispatch_num_backends", []() { return c10::num_backends; });

#define DEF_ONE(n) .value(#n, c10::DispatchKey::n)

  py::enum_<c10::DispatchKey>(m, "DispatchKey")
      // clang-format off
      DEF_ONE(Undefined)
      DEF_ONE(CompositeExplicitAutogradNonFunctional)
      DEF_ONE(CompositeExplicitAutograd)
      DEF_ONE(CompositeImplicitAutogradNestedTensor)
      DEF_ONE(CompositeImplicitAutograd)
      // NestedTensor is not a backend key
      DEF_ONE(AutogradNestedTensor)
      DEF_ONE(AutogradOther)
      DEF_ONE(Autograd)
      DEF_ONE(Conjugate)
      DEF_ONE(ZeroTensor)
      DEF_ONE(Negative)
      DEF_ONE(BackendSelect)
      DEF_ONE(ADInplaceOrView)
      DEF_ONE(PythonTLSSnapshot)
      DEF_ONE(Python)
      DEF_ONE(FuncTorchDynamicLayerFrontMode)
      DEF_ONE(FuncTorchDynamicLayerBackMode)
      DEF_ONE(FuncTorchBatchedDecomposition)
      DEF_ONE(FuncTorchBatched)
      DEF_ONE(FuncTorchVmapMode)
      DEF_ONE(FuncTorchGradWrapper)
      DEF_ONE(PythonDispatcher)
      // Export DispatchKey::Fake to Python so Python guards and dispatch
      // utilities can construct, inspect, include, or exclude that key.
      DEF_ONE(Fake)
      DEF_ONE(PreDispatch)
      DEF_ONE(Functionalize)
      DEF_ONE(AutocastCPU)
      DEF_ONE(AutocastMPS)
      DEF_ONE(AutocastXPU)
      DEF_ONE(AutocastHPU)
      DEF_ONE(AutocastIPU)
      DEF_ONE(AutocastCUDA)
      DEF_ONE(AutocastPrivateUse1)
  // clang-format on

#define DEF_SINGLE(n, prefix) .value(#prefix #n, c10::DispatchKey::prefix##n)
#define DEF_MULTIPLE(fullname, prefix)              \
  DEF_SINGLE(, fullname)                            \
  DEF_SINGLE(, StartOf##fullname##Backends)         \
  C10_FORALL_BACKEND_COMPONENTS(DEF_SINGLE, prefix) \
  DEF_SINGLE(, EndOf##fullname##Backends)

      // clang-format off
  C10_FORALL_FUNCTIONALITY_KEYS(DEF_MULTIPLE)
  // clang-format on

#undef DEF_MULTIPLE
#undef DEF_SINGLE
          ;

  py::class_<c10::DispatchKeySet>(m, "DispatchKeySet")
      .def(py::init<c10::DispatchKey>())
      .def("__or__", &c10::DispatchKeySet::operator|)
      .def("__sub__", &c10::DispatchKeySet::operator-)
      .def("__and__", &c10::DispatchKeySet::operator&)
      .def("raw_repr", &c10::DispatchKeySet::raw_repr)
      .def("highestPriorityTypeId", &c10::DispatchKeySet::highestPriorityTypeId)
      .def(
          "remove",
          [](c10::DispatchKeySet self, c10::DispatchKey k) {
            return self.remove(k);
          })
      .def(
          "add",
          [](c10::DispatchKeySet self, c10::DispatchKey k) {
            return self.add(k);
          })
      .def("has", &c10::DispatchKeySet::has)
      .def("__repr__", [](c10::DispatchKeySet d) { return c10::toString(d); })
      .def(
          "__eq__",
          [](c10::DispatchKeySet self, c10::DispatchKeySet other) {
            return self.raw_repr() == other.raw_repr();
          })
      .def(py::pickle(
          [](const c10::DispatchKeySet&
                 obj) { // __getstate__ : creates tuple of state
            return py::make_tuple(obj.raw_repr());
          },
          [](const py::tuple& t) { // __setstate__ : restores state from tuple
            TORCH_CHECK(
                t.size() == 1, "__setstate__ expected tuple with one element");
            return c10::DispatchKeySet::from_raw_repr(t[0].cast<uint64_t>());
          }))
      .def_static("from_raw_repr", &c10::DispatchKeySet::from_raw_repr);

  m.attr("_dispatch_autogradother_backends") =
      py::cast(c10::autogradother_backends);

  m.attr("_additional_keys_to_prop_for_wrapper_tensors") =
      py::cast(at::functorch::kKeysToPropagateToWrapper);

  m.attr("_after_autograd_keyset") = py::cast(c10::after_autograd_keyset);
  m.attr("_after_ADInplaceOrView_keyset") =
      py::cast(c10::after_ADInplaceOrView_keyset);

  m.def("_dispatch_has_backend_fallback", [](c10::DispatchKey t) {
    return c10::Dispatcher::singleton().hasBackendFallbackForDispatchKey(t);
  });

  m.def("_dispatch_keyset_full_after", [](c10::DispatchKey t) {
    return c10::DispatchKeySet(c10::DispatchKeySet::FULL_AFTER, t);
  });

  m.def("_dispatch_keyset_full", []() {
    return c10::DispatchKeySet(c10::DispatchKeySet::FULL);
  });

  m.def("_dispatch_is_alias_key", c10::isAliasDispatchKey);

  m.def("_dispatch_keyset_to_string", [](c10::DispatchKeySet keyset) {
    return c10::toString(keyset);
  });

  m.def("_dispatch_get_backend_keyset_from_autograd", [](c10::DispatchKey k) {
    return c10::getBackendKeySetFromAutograd(k);
  });

  m.def("_dispatch_keys", [](const at::Tensor& tensor) {
    auto* impl = tensor.unsafeGetTensorImpl();
    return impl->key_set();
  });
  static auto dynamo_dispatch_key_set_methods = std::to_array<PyMethodDef>({
      {"_dynamo_save_local_dispatch_key_set",
       dynamo_save_local_dispatch_key_set,
       METH_NOARGS,
       nullptr},
      {"_dynamo_restore_local_dispatch_key_set",
       dynamo_restore_local_dispatch_key_set,
       METH_NOARGS,
       nullptr},
      {nullptr, nullptr, 0, nullptr},
  });
  TORCH_CHECK(
      PyModule_AddFunctions(module, dynamo_dispatch_key_set_methods.data()) ==
          0,
      "failed to add dispatch key set functions to torch._C");
  m.def("_dispatch_tls_local_include_set", []() {
    return c10::impl::tls_local_dispatch_key_set().included_;
  });
  m.def("_dispatch_tls_local_exclude_set", []() {
    return c10::impl::tls_local_dispatch_key_set().excluded_;
  });
  m.def("_functionalization_reapply_views_tls", []() {
    return at::functionalization::impl::getFunctionalizationReapplyViewsTLS();
  });
  m.def(
      "_dispatch_is_included_in_alias",
      [](c10::DispatchKey a, c10::DispatchKey b) {
        return c10::isIncludedInAlias(a, b);
      });

  // DEPRECATED, please don't use this. Instead use
  // torch._C._ExcludeDispatchKeyGuard
  py_context_manager_DEPRECATED<
      c10::impl::ExcludeDispatchKeyGuard,
      c10::DispatchKeySet>(m, "ExcludeDispatchKeyGuard");

  py_context_manager<
      c10::impl::ForceDispatchKeyGuard,
      c10::DispatchKeySet,
      c10::DispatchKeySet>(m, "_ForceDispatchKeyGuard");
  py_context_manager<c10::impl::ForceDispatchKeyGuard>(
      m, "_PreserveDispatchKeyGuard");
  py_context_manager<MetaKernelInvocationGuard>(
      m, "_MetaKernelInvocationGuard");
  py_context_manager<c10::impl::IncludeDispatchKeyGuard, c10::DispatchKey>(
      m, "_IncludeDispatchKeyGuard");
  py_context_manager<c10::impl::ExcludeDispatchKeyGuard, c10::DispatchKeySet>(
      m, "_ExcludeDispatchKeyGuard");
  py_context_manager<SetExcludeDispatchKeyGuard, c10::DispatchKey, bool>(
      m, "_SetExcludeDispatchKeyGuard");

  py_context_manager<at::AutoDispatchBelowADInplaceOrView>(
      m, "_AutoDispatchBelowADInplaceOrView");

  // Prints out the name of every operator that has a kernel registered to the
  // Dispatcher under [dispatch_key]. If no arguments are specified, it'll print
  // out the name of every operator that the Dispatcher knows of. This can be
  // useful to answer questions like "list all operators that do not have a CPU
  // kernel".
  m.def(
      "_dispatch_print_registrations_for_dispatch_key",
      [](const char* dispatch_key = "") {
        auto k = std::string(dispatch_key).empty()
            ? std::nullopt
            : std::make_optional(c10::parseDispatchKey(dispatch_key));
        auto op_names =
            c10::Dispatcher::singleton().getRegistrationsForDispatchKey(k);
        for (auto& op : op_names) {
          std::cout << op << '\n';
        }
      },
      py::arg("dispatch_key") = static_cast<const char*>(""));

  m.def(
      "_parse_dispatch_key",
      [](const char* dispatch_key) -> std::optional<c10::DispatchKey> {
        try {
          return c10::parseDispatchKey(dispatch_key);
        } catch (const c10::Error& e) {
          (void)e;
          return std::nullopt;
        }
      });

  m.def(
      "_dispatch_get_registrations_for_dispatch_key",
      [](const char* dispatch_key = "") {
        auto k = std::string(dispatch_key).empty()
            ? std::nullopt
            : std::make_optional(c10::parseDispatchKey(dispatch_key));
        auto op_names =
            c10::Dispatcher::singleton().getRegistrationsForDispatchKey(k);
        std::vector<std::string> names;
        names.reserve(op_names.size());
        for (auto& op : op_names) {
          names.emplace_back(
              op.name +
              (op.overload_name.empty() ? "" : "." + op.overload_name));
        }
        return names;
      },
      py::arg("dispatch_key") = static_cast<const char*>(""));
  m.def(
      "_dispatch_set_report_error_callback",
      [](c10::OperatorHandle& handle, py::object callback) {
        auto obj = callback.release().ptr();
        auto callback_obj =
            std::make_unique<c10::SafePyObject>(obj, getPyInterpreter());
        handle.setReportErrorCallback_(std::move(callback_obj));
      });

  m.def("_dispatch_pystub", [](const char* name, const char* overload) {
    return c10::Dispatcher::singleton().getPyStub(
        c10::OperatorName(name, overload));
  });

  m.def("_replace_", [](const at::Tensor& a, const at::Tensor& b) {
    at::functionalization::impl::replace_(a, b);
  });
  m.def("_propagate_xla_data", [](const at::Tensor& a, const at::Tensor& b) {
    at::functionalization::impl::propagate_xla_data(a, b);
  });
  m.def("_commit_update", [](const at::Tensor& a) {
    at::functionalization::impl::commit_update(a);
  });
  m.def("_unsafe_reset_storage", [](const at::Tensor& a) {
    at::functionalization::impl::unsafe_reset_storage(a);
  });

  m.def("_dispatch_key_for_device", [](const std::string& device_type) {
    auto device = c10::Device(device_type);
    TORCH_CHECK(
        !device.has_index(),
        "Expected device_type string to not have a device index; got ",
        device_type);
    return c10::toString(
        c10::computeDispatchKey(std::nullopt, std::nullopt, device));
  });

  m.def("_are_functorch_transforms_active", []() {
    auto include_set = c10::impl::tls_local_dispatch_key_set().included_;
    return (
        include_set.has(c10::DispatchKey::FuncTorchDynamicLayerFrontMode) ||
        include_set.has(c10::DispatchKey::FuncTorchDynamicLayerBackMode));
  });

  m.def("_autocast_supported_devices", []() {
    std::vector<std::string> result;
    for (const auto device_type : at::autocast::_AUTOCAST_SUPPORTED_DEVICES) {
      result.emplace_back(
          c10::DeviceTypeName(device_type, /*lower_case*/ true));
    }
    return result;
  });

  m.def("_get_nested_int", [](int64_t data, int64_t coeff) {
    return c10::SymInt(c10::SymNode(
        c10::make_intrusive<c10::NestedIntSymNodeImpl>(data, coeff)));
  });

  m.def("_get_constant_bool_symnode", [](int64_t data) {
    return c10::SymNode(
        c10::make_intrusive<c10::ConstantSymNodeImpl<bool>>(data));
  });

  m.def("_non_sym_sizes", [](const at::Tensor& a) {
    return a.sizes(); // NB: NOT sym_size
  });

  m.def("_set_throw_on_mutable_data_ptr", [](const at::Tensor& t) {
    if (!t.unsafeGetTensorImpl()->has_storage()) {
      // If the Tensor doesn't have a storage, then accessing .data_ptr()
      // will already raise an error.
      return;
    }
    // Otherwise, set (on the StorageImpl) that accessing (mutable) data_ptr
    // will throw.
    t.unsafeGetTensorImpl()
        ->storage()
        .unsafeGetStorageImpl()
        ->set_throw_on_mutable_data_ptr();
  });

  // Invariant: you must ONLY call this with FakeTensors.
  m.def("_set_warn_deprecated_on_mutable_data_ptr", [](const at::Tensor& t) {
    if (!t.unsafeGetTensorImpl()->has_storage()) {
      // If the Tensor doesn't have a storage, then accessing .data_ptr()
      // will already raise an error.
      return;
    }
    t.unsafeGetTensorImpl()
        ->storage()
        .unsafeGetStorageImpl()
        ->set_warn_deprecated_on_mutable_data_ptr();
  });

  m.def("_only_lift_cpu_tensors", &torch::utils::only_lift_cpu_tensors);
  m.def("_set_only_lift_cpu_tensors", &torch::utils::set_only_lift_cpu_tensors);

  m.def(
      "_get_dtensor_allow_implicit_replication",
      &at::get_dtensor_allow_implicit_replication);
  m.def(
      "_set_dtensor_allow_implicit_replication",
      &at::set_dtensor_allow_implicit_replication);

  using c10::impl::TorchDispatchModeKey;
  py::enum_<TorchDispatchModeKey>(m, "_TorchDispatchModeKey")
      .value("FUNCTIONAL", TorchDispatchModeKey::FUNCTIONAL)
      .value("PROXY", TorchDispatchModeKey::PROXY)
      .value("FAKE", TorchDispatchModeKey::FAKE);
}

// TODO: dedupe with the kernel
// NOLINTNEXTLINE(misc-use-internal-linkage)
void python_op_registration_trampoline_impl(
    const c10::OperatorHandle& op,
    c10::DispatchKey key,
    c10::DispatchKeySet keyset,
    torch::jit::Stack* stack,
    bool with_keyset,
    bool with_op) {
  auto arguments = torch::jit::pop(*stack, op.schema().arguments().size());
  py::gil_scoped_acquire g;
  auto args_kwargs = parseIValuesToPyArgsKwargs(op, arguments);
  auto func = python_registrations_.withLock(
      [&](auto& regs) { return regs[op.operator_name()][key]; });
  TORCH_INTERNAL_ASSERT(func != nullptr);
  auto* pyobj = func->ptr(getPyInterpreter());
  TORCH_INTERNAL_ASSERT(pyobj != nullptr);
  auto callable = py::reinterpret_borrow<py::object>(pyobj);
  auto obj = with_op ? with_keyset ? callable(
                                         keyset,
                                         torch::detail::getTorchApiFunction(op),
                                         *args_kwargs.first,
                                         **args_kwargs.second)
                                   : callable(
                                         torch::detail::getTorchApiFunction(op),
                                         *args_kwargs.first,
                                         **args_kwargs.second)
      : with_keyset ? callable(keyset, *args_kwargs.first, **args_kwargs.second)
                    : callable(*args_kwargs.first, **args_kwargs.second);
  TORCH_CHECK_PYTHON(obj);
  pushPyOutToStack(op, stack, obj, "PythonKernelHolder");
}

} // namespace torch::impl::dispatch
