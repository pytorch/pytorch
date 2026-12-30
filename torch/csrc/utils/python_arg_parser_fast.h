#pragma once

#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/ScalarOps.h>
#include <ATen/core/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/Layout.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/Scalar.h>
#include <c10/core/ScalarType.h>
#include <c10/core/SymInt.h>
#include <c10/macros/Macros.h>
#include <c10/util/SmallVector.h>
#include <pybind11/pytypes.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/Export.h>
#include <torch/csrc/Layout.h>
#include <torch/csrc/MemoryFormat.h>
#include <torch/csrc/Size.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/python_arg_parser.h>

#include <atomic>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace torch::fast_parse {

TORCH_PYTHON_API extern std::atomic<bool> g_fast_parse_enabled;
// Negative disables hit counting (default); >= 0 counts fast-path hits for
// tests without atomic RMW overhead when disabled.
TORCH_PYTHON_API extern std::atomic<int64_t> g_fast_parse_hits;
TORCH_PYTHON_API void record_fast_parse_hit_slow();

inline void record_fast_parse_hit() {
  if (C10_UNLIKELY(g_fast_parse_hits.load(std::memory_order_relaxed) >= 0)) {
    record_fast_parse_hit_slow();
  }
}

// Pass the bound Tensor for Tensor methods and nullptr for module functions
// (never a module object, or THPVariable_CheckExact will always reject it).
// THPVariable_CheckExact accepts exact Tensor and nn.Parameter (matching
// PythonArgs::tensor); Tensor/Parameter subclasses and custom objects fall
// back to PythonArgParser. Checking peek_skip_next() is safe only because
// callers must fall through to PythonArgParser on false so it consumes the
// one-hop skip flag.
inline bool can_use_fast_path(PyObject* self) {
  if (C10_UNLIKELY(!g_fast_parse_enabled.load(std::memory_order_relaxed))) {
    return false;
  }
  if (self != nullptr && !THPVariable_CheckExact(self)) {
    return false;
  }
  return C10_LIKELY(
      !at::impl::torch_function_mode_enabled() &&
      !at::impl::PythonTorchFunctionTLS::peek_skip_next());
}

using torch::detail::try_unpack_exact_int64;

// Interned keyword name helpers for common ATen kwargs, evaluated lazily on
// first keyword call (only when kwnames != nullptr).
#define TORCH_FAST_PARSE_KW(NAME)                      \
  inline PyObject* kw_##NAME() {                       \
    static PyObject* const cache = []() -> PyObject* { \
      PyObject* s = PyUnicode_InternFromString(#NAME); \
      TORCH_CHECK_PYTHON(s != nullptr);                \
      return s;                                        \
    }();                                               \
    return cache;                                      \
  }

TORCH_FAST_PARSE_KW(out)
TORCH_FAST_PARSE_KW(alpha)
TORCH_FAST_PARSE_KW(beta)
TORCH_FAST_PARSE_KW(dtype)
TORCH_FAST_PARSE_KW(device)
TORCH_FAST_PARSE_KW(dim)
TORCH_FAST_PARSE_KW(keepdim)
TORCH_FAST_PARSE_KW(memory_format)
TORCH_FAST_PARSE_KW(layout)
TORCH_FAST_PARSE_KW(pin_memory)
TORCH_FAST_PARSE_KW(requires_grad)
TORCH_FAST_PARSE_KW(implicit)
TORCH_FAST_PARSE_KW(value)
TORCH_FAST_PARSE_KW(diagonal)

#undef TORCH_FAST_PARSE_KW

// Compile-time argument tags performing single-pass exact validation and
// unpacking. Any non-exact Python value (Tensor/Parameter subclass, SymInt,
// 0-d Tensor coercion, int64 overflow, etc.) returns false to fall back to
// PythonArgParser. None of these tags invoke Python conversion protocols
// (__index__, __torch_function__, etc.).

// Owns an at::Tensor copy taken while the GIL is held (matching
// PythonArgs::tensor), keeping use_count >= 2 across gil_scoped_release so
// kernels (SavedVariable, owning TensorIterator) avoid 1->2->1 GIL
// re-acquisitions and torch.utils.swap_tensors's in-use guard holds.
struct TensorArg {
  using Storage = at::Tensor;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (C10_LIKELY(THPVariable_CheckExact(obj))) {
      out = THPVariable_Unpack(obj);
      return true;
    }
    return false;
  }
};

// Owns an at::Tensor copy (or defers wrapped_scalar_tensor until dispatch for
// exact primitives so failed later args do not allocate); used for ops in
// should_allow_numbers_as_tensors.
struct TensorOrNumberArg {
  struct Storage {
    at::Tensor tensor;
    at::Scalar scalar;
    bool is_scalar = false;
    inline at::Tensor to_tensor() && {
      return C10_UNLIKELY(is_scalar) ? at::native::wrapped_scalar_tensor(scalar)
                                     : std::move(tensor);
    }
  };
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (TensorArg::try_unpack(obj, out.tensor)) {
      out.is_scalar = false;
      return true;
    }
    if (torch::detail::try_unpack_exact_scalar(obj, out.scalar)) {
      out.is_scalar = true;
      return true;
    }
    return false;
  }
};

// Same owning contract as TensorArg; sets out to an undefined Tensor on None.
struct OptionalTensorArg {
  using Storage = at::Tensor;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (Py_IsNone(obj)) {
      out = at::Tensor();
      return true;
    }
    return TensorArg::try_unpack(obj, out);
  }
};

struct Int64Arg {
  using Storage = int64_t;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    return try_unpack_exact_int64(obj, out);
  }
};

struct SymIntArg {
  using Storage = c10::SymInt;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    int64_t v = 0;
    if (try_unpack_exact_int64(obj, v)) {
      out = c10::SymInt(v);
      return true;
    }
    return false;
  }
};

struct DoubleArg {
  using Storage = double;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (C10_LIKELY(PyFloat_CheckExact(obj))) {
      out = PyFloat_AS_DOUBLE(obj);
      return true;
    }
    if (PyLong_CheckExact(obj)) {
      double v = PyLong_AsDouble(obj);
      if (C10_LIKELY(v != -1.0 || !PyErr_Occurred())) {
        out = v;
        return true;
      }
      PyErr_Clear();
    }
    return false;
  }
};

struct BoolArg {
  using Storage = bool;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (Py_IsTrue(obj)) {
      out = true;
      return true;
    }
    if (Py_IsFalse(obj)) {
      out = false;
      return true;
    }
    return false;
  }
};

// Leaves out untouched on None (relies on pre-initialized default).
struct OptionalBoolWithDefaultArg {
  using Storage = bool;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    return Py_IsNone(obj) || BoolArg::try_unpack(obj, out);
  }
};

struct ScalarArg {
  using Storage = at::Scalar;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    return torch::detail::try_unpack_exact_scalar(obj, out);
  }
};

struct DtypeArg {
  using Storage = at::ScalarType;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (C10_LIKELY(THPDtype_Check(obj))) {
      out = reinterpret_cast<THPDtype*>(obj)->scalar_type;
      return true;
    }
    return false;
  }
};

struct MemoryFormatArg {
  using Storage = at::MemoryFormat;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (C10_LIKELY(THPMemoryFormat_Check(obj))) {
      out = reinterpret_cast<THPMemoryFormat*>(obj)->memory_format;
      return true;
    }
    return false;
  }
};

struct LayoutArg {
  using Storage = at::Layout;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (C10_LIKELY(THPLayout_Check(obj))) {
      out = reinterpret_cast<THPLayout*>(obj)->layout;
      return true;
    }
    return false;
  }
};

struct OptionalDeviceArg {
  using Storage = std::optional<at::Device>;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (Py_IsNone(obj)) {
      out = std::nullopt;
      return true;
    }
    if (C10_LIKELY(THPDevice_Check(obj))) {
      out = reinterpret_cast<THPDevice*>(obj)->device;
      return true;
    }
    // Exact ASCII names forbidden to register_privateuse1_backend
    // (DeviceType.cpp), plus "meta" when no privateuse1 backend is registered.
    if (!PyUnicode_CheckExact(obj) || !PyUnicode_IS_ASCII(obj)) {
      return false;
    }
    std::string_view s(
        reinterpret_cast<const char*>(PyUnicode_1BYTE_DATA(obj)),
        static_cast<size_t>(PyUnicode_GET_LENGTH(obj)));
    using DT = c10::DeviceType;
    if (s == "cpu") {
      out.emplace(DT::CPU);
    } else if (s == "cuda") {
      out.emplace(DT::CUDA);
    } else if (
        s.size() == 6 && s.substr(0, 5) == "cuda:" && s[5] >= '0' &&
        s[5] <= '9') {
      out.emplace(DT::CUDA, static_cast<c10::DeviceIndex>(s[5] - '0'));
    } else if (s == "mps") {
      out.emplace(DT::MPS);
    } else if (s == "xpu") {
      out.emplace(DT::XPU);
    } else if (
        s == "meta" && C10_LIKELY(!c10::is_privateuse1_backend_registered())) {
      out.emplace(DT::Meta);
    } else {
      return false;
    }
    return true;
  }
};

template <typename InnerTag>
struct OptionalArg {
  using Storage = std::optional<typename InnerTag::Storage>;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    if (Py_IsNone(obj)) {
      out = std::nullopt;
      return true;
    }
    typename InnerTag::Storage v{};
    if (InnerTag::try_unpack(obj, v)) {
      out = std::move(v);
      return true;
    }
    return false;
  }
};

using OptionalInt64Arg = OptionalArg<Int64Arg>;
using OptionalSymIntArg = OptionalArg<SymIntArg>;
using OptionalDoubleArg = OptionalArg<DoubleArg>;
using OptionalBoolArg = OptionalArg<BoolArg>;
using OptionalScalarArg = OptionalArg<ScalarArg>;
using OptionalDtypeArg = OptionalArg<DtypeArg>;
using OptionalMemoryFormatArg = OptionalArg<MemoryFormatArg>;
using OptionalLayoutArg = OptionalArg<LayoutArg>;

template <typename Elem>
inline bool unpack_exact_int_slice(
    PyObject* const* items,
    Py_ssize_t len,
    c10::SmallVectorImpl<Elem>& out) {
  out.resize(len);
  for (Py_ssize_t i = 0; i < len; ++i) {
    int64_t v = 0;
    if (C10_UNLIKELY(!try_unpack_exact_int64(items[i], v))) {
      return false;
    }
    out[i] = Elem(v);
  }
  return true;
}

template <typename Elem>
inline bool unpack_exact_int_sequence(
    PyObject* obj,
    c10::SmallVectorImpl<Elem>& out) {
  if (PyTuple_CheckExact(obj) || THPSize_Check(obj)) {
    return unpack_exact_int_slice(
        PySequence_Fast_ITEMS(obj), PyTuple_GET_SIZE(obj), out);
  }
  if (PyList_CheckExact(obj)) {
#ifdef Py_GIL_DISABLED
    const Py_ssize_t len = PyList_Size(obj);
    if (C10_UNLIKELY(len < 0)) {
      PyErr_Clear();
      return false;
    }
    out.resize(len);
    for (Py_ssize_t i = 0; i < len; ++i) {
      py::object owned;
      PyObject* item = torch::detail::try_get_list_item(obj, i, owned);
      int64_t v = 0;
      if (C10_UNLIKELY(!item || !try_unpack_exact_int64(item, v))) {
        out.clear();
        return false;
      }
      out[i] = Elem(v);
    }
    return true;
#else
    // Safe under the GIL because unpack_exact_int_slice executes no Python
    // callbacks.
    return unpack_exact_int_slice(
        PySequence_Fast_ITEMS(obj), PyList_GET_SIZE(obj), out);
#endif
  }
  return false;
}

template <typename Elem>
struct ExactIntListArg {
  using Storage = c10::SmallVector<Elem, 8>;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    return unpack_exact_int_sequence(obj, out);
  }
};

using IntListArg = ExactIntListArg<int64_t>;
using SymIntListArg = ExactIntListArg<c10::SymInt>;

// Unsized int[] / SymInt[] varargs only: a single bare int becomes {v}, whereas
// fixed-size int[N] parameters broadcast a bare int to N copies in
// PythonArgParser and must not use this helper.
template <typename Elem>
inline bool try_parse_varargs_ints(
    PyObject* const* args,
    Py_ssize_t nargs,
    c10::SmallVectorImpl<Elem>& out) {
  if (C10_UNLIKELY(nargs <= 0)) {
    return false;
  }
  if (nargs == 1 && unpack_exact_int_sequence(args[0], out)) {
    return true;
  }
  return unpack_exact_int_slice(args, nargs, out);
}

struct TensorListArg {
  using Storage = c10::SmallVector<at::Tensor, 8>;
  static inline bool try_unpack(PyObject* obj, Storage& out) {
    PyObject* const* items = nullptr;
    Py_ssize_t len = 0;
    if (PyTuple_CheckExact(obj)) {
      items = PySequence_Fast_ITEMS(obj);
      len = PyTuple_GET_SIZE(obj);
    } else if (PyList_CheckExact(obj)) {
#ifdef Py_GIL_DISABLED
      len = PyList_Size(obj);
      if (C10_UNLIKELY(len < 0)) {
        PyErr_Clear();
        return false;
      }
      out.clear();
      out.reserve(len);
      for (Py_ssize_t i = 0; i < len; ++i) {
        py::object owned;
        PyObject* item = torch::detail::try_get_list_item(obj, i, owned);
        if (C10_UNLIKELY(!item || !THPVariable_CheckExact(item))) {
          out.clear();
          return false;
        }
        out.emplace_back(THPVariable_Unpack(item));
      }
      return true;
#else
      items = PySequence_Fast_ITEMS(obj);
      len = PyList_GET_SIZE(obj);
#endif
    } else {
      return false;
    }
    out.clear();
    out.reserve(len);
    for (Py_ssize_t i = 0; i < len; ++i) {
      if (C10_UNLIKELY(!THPVariable_CheckExact(items[i]))) {
        out.clear();
        return false;
      }
      out.emplace_back(THPVariable_Unpack(items[i]));
    }
    return true;
  }
};

template <typename... Tags, size_t... Is>
inline bool unpack_pos_exact_impl(
    PyObject* const* args,
    std::index_sequence<Is...> /*unused*/,
    typename Tags::Storage&... outs) {
  return (Tags::try_unpack(args[Is], outs) && ...);
}

template <typename... Tags>
inline bool try_parse_pos(
    PyObject* const* args,
    Py_ssize_t nargs,
    typename Tags::Storage&... outs) {
  if (C10_UNLIKELY(nargs != static_cast<Py_ssize_t>(sizeof...(Tags)))) {
    return false;
  }
  if constexpr (sizeof...(Tags) == 0) {
    return true;
  } else {
    return unpack_pos_exact_impl<Tags...>(
        args, std::make_index_sequence<sizeof...(Tags)>{}, outs...);
  }
}

template <typename... Tags, size_t... Is>
inline bool unpack_pos_range_impl(
    PyObject* const* args,
    Py_ssize_t nargs,
    std::index_sequence<Is...> /*unused*/,
    typename Tags::Storage&... outs) {
  return (
      (static_cast<Py_ssize_t>(Is) >= nargs ||
       Tags::try_unpack(args[Is], outs)) &&
      ...);
}

// Caller contract for try_parse_pos* and try_parse_kwargs:
// 1. Positional tags must stop at max_pos_args; keyword-only parameters (after
//    `*`, including `out`) must be parsed only via try_parse_kwargs.
// 2. Every optional output must be pre-initialized to its default value before
//    calling (unmatched trailing positionals and kwargs are left untouched).
// 3. Callers must skip deprecated signatures, only use
//    OptionalBoolWithDefaultArg when None is allowed, enforce fixed-size
//    TensorList lengths if required, and pre-set `seen` bits for parameters
//    already bound positionally.
// 4. On any false return (including from can_use_fast_path), earlier outputs
//    may be partially written; callers must discard those locals and fall back
//    to PythonArgParser.
template <Py_ssize_t MinPos, typename... Tags>
inline bool try_parse_pos_range(
    PyObject* const* args,
    Py_ssize_t nargs,
    typename Tags::Storage&... outs) {
  if (C10_UNLIKELY(
          nargs < MinPos || nargs > static_cast<Py_ssize_t>(sizeof...(Tags)))) {
    return false;
  }
  if constexpr (sizeof...(Tags) == 0) {
    return true;
  } else {
    return unpack_pos_range_impl<Tags...>(
        args, nargs, std::make_index_sequence<sizeof...(Tags)>{}, outs...);
  }
}

template <typename Tag, PyObject* (*NameFn)()>
struct KwField {
  typename Tag::Storage* dst;
  static inline PyObject* name() {
    return NameFn();
  }
  inline bool try_set(PyObject* val) const {
    return Tag::try_unpack(val, *dst);
  }
};

template <typename Tag, PyObject* (*NameFn)()>
inline KwField<Tag, NameFn> kw(typename Tag::Storage& dst) {
  return KwField<Tag, NameFn>{&dst};
}

// Bit i of `seen` corresponds to the i-th KwField in `fields...`; caller must
// pre-set bits for any parameter already bound positionally.
template <typename... KwFields>
inline bool try_parse_kwargs(
    PyObject* const* args,
    Py_ssize_t nargs,
    PyObject* kwnames,
    uint32_t seen,
    KwFields... fields) {
  static_assert(
      sizeof...(KwFields) <= 32, "seen bitmask supports <= 32 kwargs");
  if (C10_LIKELY(kwnames == nullptr)) {
    return true;
  }
  if constexpr (sizeof...(KwFields) == 0) {
    return false;
  } else {
    const Py_ssize_t nkw = PyTuple_GET_SIZE(kwnames);
    for (Py_ssize_t k = 0; k < nkw; ++k) {
      PyObject* key = PyTuple_GET_ITEM(kwnames, k);
      PyObject* val = args[nargs + k];
      uint32_t bit = 1;
      bool matched = false;
      const bool found =
          ((key == fields.name()
                ? (matched = !(seen & bit) && fields.try_set(val),
                   seen |= bit,
                   true)
                : (bit <<= 1, false)) ||
           ...);
      if (C10_UNLIKELY(!found || !matched)) {
        return false;
      }
    }
    return true;
  }
}

} // namespace torch::fast_parse
