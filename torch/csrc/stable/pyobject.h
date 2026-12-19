#pragma once

#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/device_struct.h>
#include <torch/csrc/stable/generator_struct.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <torch/csrc/stable/tensor_struct.h>
#include <torch/csrc/stable/version.h>
#include <torch/headeronly/core/Layout.h>
#include <torch/headeronly/core/MemoryFormat.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/macros/Macros.h>
#include <torch/headeronly/util/HeaderOnlyArrayRef.h>
#include <torch/headeronly/util/TypeTraits.h>
#include <torch/headeronly/util/shim_utils.h>

#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

// Header-only helpers converting between Python objects (passed as raw
// PyObject* / void*) and their torch::stable equivalents. These are
// libtorch-only to link against, but require libtorch_python to be loaded at
// runtime (see the Python interop shims section in torch/csrc/stable/c/shim.h).
// The GIL must be held by the caller.

HIDDEN_NAMESPACE_BEGIN(torch, stable)

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_14_0

/**
 * Borrow a non-null Python torch.Tensor or actual subclass; overridden
 * `__class__` attributes do not affect the type check. The returned stable
 * Tensor owns a native handle sharing TensorImpl, without copying tensor data.
 *
 * @param py_obj Borrowed PyObject* passed as void*, kept alive for the call.
 * @return An owning stable Tensor sharing the input tensor state.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.14 or newer.
 */
inline Tensor tensor_from_pyobject(void* py_obj) {
  AtenTensorHandle ath = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_tensor_from_pyobject(py_obj, &ath));
  return Tensor(ath);
}

/**
 * Return an owning Python reference sharing the native tensor state. An
 * existing Python wrapper may be reused; a new reference does not imply a new
 * allocation. A requested type must be a Tensor subclass, and a cached wrapper
 * must be compatible with it. The default route uses the runtime default tensor
 * wrapper type.
 *
 * @param t Borrowed stable Tensor, kept alive for the call.
 * @param py_type Optional borrowed PyTypeObject* passed as void*; nullptr
 * selects the default route.
 * @return A new owning PyObject* reference passed as void*. An undefined native
 * tensor maps to Python None. Release or transfer the reference through Python
 * APIs.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.14 or newer.
 */
inline void* tensor_to_pyobject(const Tensor& t, void* py_type = nullptr) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_tensor_to_pyobject(t.get(), py_type, &raw));
  return raw;
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_14_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_15_0

/**
 * Check the actual Python type against torch.Tensor or its subclasses;
 * overridden `__class__` attributes are ignored. Non-tensors return false, but
 * a null pointer or missing Python backend is an error, not false.
 *
 * @param py_obj Borrowed, non-null PyObject* passed as void*, kept alive for
 * the call.
 * @return Whether the actual object type is a Tensor or subclass.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.15 or newer.
 */
inline bool is_tensor_pyobject(void* py_obj) {
  bool ret = false;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_is_tensor_pyobject(py_obj, &ret));
  return ret;
}

// The dtype/device helpers below translate codes through the stable enum
// mappings (torch::stable::detail::from/to), which cover a subset of all
// ScalarTypes / DeviceTypes; a valid torch.dtype / torch.device outside that
// subset errors even though the C shim itself can represent it.

/**
 * Require an actual torch.dtype. The stable runtime enum mapping covers only
 * supported ScalarTypes, so a valid Python dtype outside that subset fails. The
 * by-value result retains no Python storage.
 *
 * @param py_obj Borrowed, non-null Python dtype object passed as void*.
 * @return A ScalarType value translated through the runtime stable mapping.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.15 or newer.
 */
inline torch::headeronly::ScalarType dtype_from_pyobject(void* py_obj) {
  int32_t dtype = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_dtype_from_pyobject(py_obj, &dtype));
  return torch::stable::detail::to<torch::headeronly::ScalarType>(
      torch::stable::detail::from(dtype));
}

/**
 * Translate a supported ScalarType through the runtime stable enum mapping and
 * acquire a reference to the registered Python dtype singleton; no extension
 * enum encoding is frozen by this conversion.
 *
 * @param dtype ScalarType supported by the stable mapping.
 * @return A new owning reference to the dtype singleton, passed as void*.
 * Release or transfer it through Python APIs.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.15 or newer.
 */
inline void* dtype_to_pyobject(torch::headeronly::ScalarType dtype) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_dtype_to_pyobject(
      torch::stable::detail::to<int32_t>(torch::stable::detail::from(dtype)),
      &raw));
  return raw;
}

/**
 * Require an actual torch.device. DeviceType uses the supported runtime stable
 * mapping; valid devices outside its subset fail. The device index is
 * preserved, including -1 for an unspecified index; no Python input storage is
 * retained.
 *
 * @param py_obj Borrowed, non-null Python device object passed as void*.
 * @return An independent stable Device value with the mapped type and index.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.15 or newer.
 */
inline Device device_from_pyobject(void* py_obj) {
  int32_t device_type = 0;
  int32_t device_index = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_device_from_pyobject(py_obj, &device_type, &device_index));
  DeviceType extension_device_type = torch::stable::detail::to<DeviceType>(
      torch::stable::detail::from(device_type));
  return Device(extension_device_type, static_cast<DeviceIndex>(device_index));
}

/**
 * Translate the DeviceType through the supported runtime stable mapping and
 * construct a Python device with the same index. The result does not borrow the
 * C++ Device or its storage.
 *
 * @param device Borrowed stable Device, kept alive for the call.
 * @return A new owning Python device reference passed as void*. Release or
 * transfer it through Python APIs.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.15 or newer.
 */
inline void* device_to_pyobject(const Device& device) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_device_to_pyobject(
      torch::stable::detail::to<int32_t>(
          torch::stable::detail::from(device.type())),
      static_cast<int32_t>(device.index()),
      &raw));
  return raw;
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_15_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

// Like the dtype/device helpers, the layout and memory format helpers translate
// codes through the stable enum mappings.

/**
 * Require an actual torch.layout and translate its runtime code through the
 * stable Layout mapping. All currently exposed torch.layout values are
 * supported; the result retains no Python storage.
 *
 * @param py_obj Borrowed, non-null Python layout object passed as void*.
 * @return A by-value Layout selected through the runtime mapping.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline torch::headeronly::Layout layout_from_pyobject(void* py_obj) {
  int32_t layout = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_layout_from_pyobject(py_obj, &layout));
  return torch::stable::detail::to<torch::headeronly::Layout>(
      torch::stable::detail::from(layout));
}

/**
 * Translate Layout through the runtime stable mapping and acquire a reference
 * to the registered Python layout singleton; it does not allocate a duplicate
 * singleton.
 *
 * @param layout Layout value supported by the stable mapping.
 * @return A new owning layout reference passed as void*. Release or transfer it
 * through Python APIs.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline void* layout_to_pyobject(torch::headeronly::Layout layout) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_layout_to_pyobject(
      torch::stable::detail::to<int32_t>(torch::stable::detail::from(layout)),
      &raw));
  return raw;
}

/**
 * Require an actual torch.memory_format and translate its runtime code through
 * the stable mapping. The supported formats are contiguous, preserve,
 * channels-last and channels-last-3d; the result retains no Python storage.
 *
 * @param py_obj Borrowed, non-null Python memory-format object passed as void*.
 * @return An independent by-value MemoryFormat selected through the runtime
 * mapping.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline torch::headeronly::MemoryFormat memory_format_from_pyobject(
    void* py_obj) {
  int32_t memory_format = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_memory_format_from_pyobject(py_obj, &memory_format));
  return torch::stable::detail::to<torch::headeronly::MemoryFormat>(
      torch::stable::detail::from(memory_format));
}

/**
 * Translate MemoryFormat through the runtime stable mapping and acquire a
 * reference to the registered singleton; no C++ input storage is retained.
 *
 * @param memory_format Contiguous, preserve, channels-last or channels-last-3d
 * format.
 * @return A new owning memory-format reference passed as void*. Release or
 * transfer it through Python APIs.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline void* memory_format_to_pyobject(
    torch::headeronly::MemoryFormat memory_format) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_memory_format_to_pyobject(
      torch::stable::detail::to<int32_t>(
          torch::stable::detail::from(memory_format)),
      &raw));
  return raw;
}

/**
 * Read a Python bool (PyObject* passed as void*). Only True and False are
 * accepted; NumPy booleans and general truthiness conversions are rejected.
 *
 * @param py_obj Borrowed, non-null PyObject* passed as void*, kept alive for
 * the call.
 * @return The bool value, with no retained Python reference.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline bool bool_from_pyobject(void* py_obj) {
  bool ret = false;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_bool_from_pyobject(py_obj, &ret));
  return ret;
}

/**
 * Return a reference to the Python bool singleton for value; no new bool
 * allocation is implied.
 *
 * @param value Bool value to convert.
 * @return A new owning Python bool reference passed as void*. Release or
 * transfer it through Python APIs.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline void* bool_to_pyobject(bool value) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_bool_to_pyobject(value, &raw));
  return raw;
}

/**
 * Read a Python int or subclass (PyObject* passed as void*) as an int64_t.
 * NumPy integer scalars are also accepted when runtime NumPy support is
 * available and unpacking succeeds. bool and values outside the int64_t range
 * are rejected; an unrelated `__index__` method alone does not pass the type
 * gate.
 *
 * @param py_obj Borrowed, non-null PyObject* passed as void*, kept alive for
 * the call.
 * @return The checked int64_t value, with no retained Python reference.
 * @note Conversion failures throw. CPython failures additionally remain
 * pending, and their diagnostic is available to a handling C++ caller.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline int64_t int64_from_pyobject(void* py_obj) {
  int64_t ret = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_int64_from_pyobject(py_obj, &ret));
  return ret;
}

/**
 * Convert the full int64_t value into a Python integer; the result does not
 * borrow native input storage.
 *
 * @param value Integer value to convert.
 * @return A new owning Python int reference passed as void*. Release or
 * transfer it through Python APIs.
 * @note Allocation/conversion failures throw; a CPython error remains pending.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline void* int64_to_pyobject(int64_t value) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_int64_to_pyobject(value, &raw));
  return raw;
}

/**
 * Read a Python float, int or subclass (PyObject* passed as void*) as a double,
 * including bool (True becomes 1.0). With runtime NumPy support, NumPy boolean,
 * integer, floating and complex scalars are accepted if float conversion
 * succeeds. NumPy complex conversion discards the imaginary part and can emit
 * ComplexWarning; promoting that warning to an exception makes conversion fail.
 * This uses PythonArgParser's builtin/NumPy scalar check-and-unpack policy, not
 * its Tensor or symbolic-number conveniences. Builtin complex and unrelated
 * objects with only `__float__` or `__index__` methods are rejected.
 *
 * @param py_obj Borrowed, non-null PyObject* passed as void*, kept alive for
 * the call.
 * @return A double value, preserving signed zero, infinities and NaN without
 * retaining the input.
 * @note Conversion failures throw. CPython failures additionally remain
 * pending, and their diagnostic is available to a handling C++ caller.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline double double_from_pyobject(void* py_obj) {
  double ret = 0;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_double_from_pyobject(py_obj, &ret));
  return ret;
}

/**
 * Convert the double value into a Python float; the result does not borrow
 * native input storage.
 *
 * @param value Double value to convert.
 * @return A new owning Python float reference passed as void*. Release or
 * transfer it through Python APIs.
 * @note Allocation/conversion failures throw; a CPython error remains pending.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline void* double_to_pyobject(double value) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_double_to_pyobject(value, &raw));
  return raw;
}

/**
 * Copy a Python string or bytes object into an owned std::string.
 *
 * Python str and bytes objects, including subclasses, are accepted without
 * coercing other objects with str(). A str is encoded as strict UTF-8; bytes
 * are copied as-is, including invalid UTF-8. Explicit lengths preserve embedded
 * NUL bytes. A str containing a lone surrogate, such as the Python literal
 * @code{.py}
 * "\ud800"
 * @endcode
 * cannot be encoded as UTF-8 and fails with UnicodeEncodeError pending.
 *
 * The runtime copies the bytes into an owning StringHandle. This wrapper copies
 * the handle's bytes into std::string and releases the handle on success or
 * exceptional exit; neither the result nor the handle borrows Python storage.
 * Conversion failures throw a C++ exception; CPython errors remain pending.
 *
 * @param py_obj Borrowed, non-null PyObject* passed as void*. The caller keeps
 * it alive for the call.
 * @return An owning std::string, independent of the input object's lifetime.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline std::string string_from_pyobject(void* py_obj) {
  StringHandle raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_string_from_pyobject(py_obj, &raw));
  return torch::stable::detail::to<std::string>(
      torch::stable::detail::from(raw));
}

/**
 * Decode a borrowed UTF-8 byte range into an owned Python str.
 *
 * The view's pointer and length are borrowed only for this call. CPython copies
 * and decodes the bytes into Python-owned Unicode storage; the result does not
 * retain the view or its buffer. Embedded NUL bytes are preserved. Invalid
 * UTF-8 fails with UnicodeDecodeError pending, and conversion failures throw a
 * C++ exception. No temporary std::string is needed for this output conversion.
 *
 * @param str Borrowed UTF-8 bytes. The caller keeps the buffer alive for the
 * call. A null data pointer is allowed only when the size is zero, as with a
 * default-constructed empty std::string_view; nonempty views must be non-null.
 * @return A new owning reference to Python str, passed as void*. The caller
 * releases or transfers it through the appropriate Python reference API.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 * @note Requires a TORCH_TARGET_VERSION and runtime of PyTorch 2.16 or newer.
 */
inline void* string_to_pyobject(std::string_view str) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_string_to_pyobject(str.data(), str.size(), &raw));
  return raw;
}

/**
 * Convert a Python torch.Generator (or subclass) to an owning stable Generator.
 *
 * Minimum compatible version: PyTorch 2.16.
 * Build time minimum version: PyTorch 2.16.
 *
 * @param py_obj Borrowed, non-null PyObject* passed as void*. The caller keeps
 * it alive for the call.
 * @return An owning Generator that shares the input's RNG state and keeps its
 * Python wrapper alive; the RNG state is not cloned.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 */
inline Generator generator_from_pyobject(void* py_obj) {
  AtenGeneratorHandle handle = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(torch_generator_from_pyobject(py_obj, &handle));
  return Generator(handle);
}

/**
 * Convert a defined stable Generator to a new-reference Python torch.Generator.
 *
 * The result shares the RNG state and reuses the GeneratorImpl's existing
 * Python wrapper, including its subclass, when one exists.
 *
 * Minimum compatible version: PyTorch 2.16.
 * Build time minimum version: PyTorch 2.16.
 *
 * @param generator Borrowed for the call. Its underlying handle must be
 * non-null and represent a defined Generator; it remains usable after
 * conversion.
 * @return A new owning Python reference, passed as void*. The caller releases
 * or transfers it through the appropriate Python reference API.
 * @pre The caller holds the GIL and libtorch_python is loaded at runtime.
 */
inline void* generator_to_pyobject(const Generator& generator) {
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_generator_to_pyobject(generator.get(), &raw));
  return raw;
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_14_0

// Generic conversions, composing the helpers above. See from_pyobject /
// to_pyobject below.

namespace detail {

// PyObjectConverter<T>::from(void*) reads a T out of a borrowed PyObject* and
// PyObjectConverter<T>::to(const T&) returns a new reference. Only the types
// specialized here are supported; any other T fails to compile.
template <typename T>
struct PyObjectConverter {
  template <typename U = T>
  static U from(void*) {
    static_assert(
        !std::is_same_v<U, U>,
        "from_pyobject<T>: unsupported T or target version; use an exact "
        "supported type and its minimum TORCH_TARGET_VERSION");
  }

  template <typename U = T>
  static void* to(const U&) {
    static_assert(
        !std::is_same_v<U, U>,
        "to_pyobject<T>: unsupported T or target version; use an exact "
        "supported type and its minimum TORCH_TARGET_VERSION");
    return nullptr;
  }
};

template <>
struct PyObjectConverter<Tensor> {
  static Tensor from(void* py_obj) {
    return tensor_from_pyobject(py_obj);
  }
  static void* to(const Tensor& value) {
    return tensor_to_pyobject(value);
  }
};

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_15_0

template <>
struct PyObjectConverter<torch::headeronly::ScalarType> {
  static torch::headeronly::ScalarType from(void* py_obj) {
    return dtype_from_pyobject(py_obj);
  }
  static void* to(torch::headeronly::ScalarType value) {
    return dtype_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<Device> {
  static Device from(void* py_obj) {
    return device_from_pyobject(py_obj);
  }
  static void* to(const Device& value) {
    return device_to_pyobject(value);
  }
};

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_15_0

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

template <>
struct PyObjectConverter<torch::headeronly::Layout> {
  static torch::headeronly::Layout from(void* py_obj) {
    return layout_from_pyobject(py_obj);
  }
  static void* to(torch::headeronly::Layout value) {
    return layout_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<torch::headeronly::MemoryFormat> {
  static torch::headeronly::MemoryFormat from(void* py_obj) {
    return memory_format_from_pyobject(py_obj);
  }
  static void* to(torch::headeronly::MemoryFormat value) {
    return memory_format_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<bool> {
  static bool from(void* py_obj) {
    return bool_from_pyobject(py_obj);
  }
  static void* to(bool value) {
    return bool_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<int64_t> {
  static int64_t from(void* py_obj) {
    return int64_from_pyobject(py_obj);
  }
  static void* to(int64_t value) {
    return int64_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<double> {
  static double from(void* py_obj) {
    return double_from_pyobject(py_obj);
  }
  static void* to(double value) {
    return double_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<std::string> {
  static std::string from(void* py_obj) {
    return string_from_pyobject(py_obj);
  }
  static void* to(const std::string& value) {
    return string_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<Generator> {
  static Generator from(void* py_obj) {
    return generator_from_pyobject(py_obj);
  }
  static void* to(const Generator& value) {
    return generator_to_pyobject(value);
  }
};

// C++ -> Python only: a view cannot own what it reads from Python.
template <>
struct PyObjectConverter<std::string_view> {
  template <typename T = std::string_view>
  static std::string_view from(void*) {
    static_assert(
        !std::is_same_v<T, T>,
        "from_pyobject<std::string_view> is unsupported: use std::string "
        "to own the Python string contents");
    return {};
  }

  static void* to(std::string_view value) {
    return string_to_pyobject(value);
  }
};

template <>
struct PyObjectConverter<std::nullopt_t> {
  template <typename T = std::nullopt_t>
  static std::nullopt_t from(void*) {
    static_assert(
        !std::is_same_v<T, T>,
        "from_pyobject<std::nullopt_t> is unsupported: use std::optional<T>");
    return std::nullopt;
  }

  static void* to(std::nullopt_t) {
    void* raw = nullptr;
    STABLE_TORCH_ERROR_CODE_CHECK(torch_new_none_pyobject(&raw));
    return raw;
  }
};

/**
 * Convert std::optional<T> through Python None and the exact leaf converter.
 * An empty optional maps to an owned None reference; an engaged value uses T's
 * output conversion. Python None becomes an empty optional, not an engaged T.
 * An engaged undefined Tensor also wraps as None, so its engagement is lost on
 * a round trip. This is the Tensor wrapping contract, not a null raw handle:
 * moved-from/null-handle Tensors remain invalid inputs.
 *
 * Minimum compatible version: PyTorch 2.16, even when T's leaf conversion
 * supports an older runtime.
 * Build time minimum version: PyTorch 2.16.
 *
 * @note Nested optionals are rejected because Python None cannot distinguish an
 * empty outer optional (None) from an engaged outer optional containing an
 * empty inner optional (Optional(None)).
 */
template <typename T>
struct PyObjectConverter<std::optional<T>> {
  static_assert(
      !torch::headeronly::guts::is_instantiation_of<std::optional, T>::value,
      "Nested std::optional is not supported: Python None cannot tell an "
      "empty outer optional (None) from an empty inner one (Optional(None))");

  static std::optional<T> from(void* py_obj) {
    bool is_none = false;
    STABLE_TORCH_ERROR_CODE_CHECK(torch_is_none_pyobject(py_obj, &is_none));
    if (is_none) {
      return std::nullopt;
    }
    return PyObjectConverter<T>::from(py_obj);
  }

  static void* to(const std::optional<T>& value) {
    if (value.has_value()) {
      return PyObjectConverter<T>::to(*value);
    }
    return PyObjectConverter<std::nullopt_t>::to(std::nullopt);
  }
};

// Owns one reference to a PyObject* (passed as void*) and releases it on
// destruction, which must happen with the GIL held.
class PyObjectRef {
 public:
  explicit PyObjectRef(void* py_obj) : py_obj_(py_obj) {}
  PyObjectRef(PyObjectRef&& other) noexcept
      : py_obj_(std::exchange(other.py_obj_, nullptr)) {}
  PyObjectRef(const PyObjectRef&) = delete;
  PyObjectRef& operator=(const PyObjectRef&) = delete;
  PyObjectRef& operator=(PyObjectRef&&) = delete;
  ~PyObjectRef() {
    if (py_obj_ != nullptr) {
      // Destructors must not throw; a failure here can only leak the reference.
      torch_decref_pyobject(py_obj_);
    }
  }
  void* get() const {
    return py_obj_;
  }

 private:
  void* py_obj_;
};

// Converts each element of values as T into a new-reference Python list. If an
// element fails, the elements converted so far are released.
template <typename T, typename Values>
void* sequence_to_pyobject(const Values& values) {
  std::vector<PyObjectRef> items;
  items.reserve(values.size());
  for (const auto& value : values) {
    PyObjectRef item(PyObjectConverter<T>::to(value));
    items.push_back(std::move(item));
  }
  std::vector<void*> raw_items;
  raw_items.reserve(items.size());
  for (const auto& item : items) {
    raw_items.push_back(item.get());
  }
  void* raw = nullptr;
  STABLE_TORCH_ERROR_CODE_CHECK(
      torch_new_list_pyobject(raw_items.data(), raw_items.size(), &raw));
  return raw;
}

/**
 * Convert a Python list or tuple to an owning std::vector<T>; output is always
 * a new-reference Python list. Elements use T's conversion contracts.
 * HeaderOnlyArrayRef<T> supports only C++ -> Python conversion.
 *
 * Minimum compatible version: PyTorch 2.16, even when T's leaf conversion
 * supports an older runtime.
 * Build time minimum version: PyTorch 2.16.
 */
template <typename T>
struct PyObjectConverter<std::vector<T>> {
  static std::vector<T> from(void* py_obj) {
    size_t size = 0;
    STABLE_TORCH_ERROR_CODE_CHECK(torch_sequence_size_pyobject(py_obj, &size));
    std::vector<T> values;
    values.reserve(size);
    for (size_t i = 0; i < size; ++i) {
      void* raw = nullptr;
      STABLE_TORCH_ERROR_CODE_CHECK(
          torch_sequence_get_item_pyobject(py_obj, i, &raw));
      // Own the item while converting it: the conversion may run Python code
      // (e.g. __float__) that removes it from the sequence.
      PyObjectRef item(raw);
      values.push_back(PyObjectConverter<T>::from(item.get()));
    }
    return values;
  }

  static void* to(const std::vector<T>& values) {
    return sequence_to_pyobject<T>(values);
  }
};

// C++ -> Python only: HeaderOnlyArrayRef is a view and cannot own what it reads
// from Python.
template <typename T>
struct PyObjectConverter<torch::headeronly::HeaderOnlyArrayRef<T>> {
  static void* to(torch::headeronly::HeaderOnlyArrayRef<T> values) {
    return sequence_to_pyobject<T>(values);
  }
};

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

} // namespace detail

// clang-format off
/**
 * Convert a Python object (borrowed PyObject* passed as void*) to T.
 * See https://docs.pytorch.org/cppdocs/api/stable/python-interop.html for <!-- @lint-ignore: added in #205955; awaiting the next nightly docs publication -->
 * specific details.
 */
// clang-format on
template <typename T>
T from_pyobject(void* py_obj) {
  return detail::PyObjectConverter<T>::from(py_obj);
}

// clang-format off
/**
 * Convert value to a new-reference Python object (PyObject* passed as void*).
 * See https://docs.pytorch.org/cppdocs/api/stable/python-interop.html for <!-- @lint-ignore: added in #205955; awaiting the next nightly docs publication -->
 * specific details.
 */
// clang-format on
template <typename T>
void* to_pyobject(const T& value) {
  return detail::PyObjectConverter<T>::to(value);
}

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_14_0

HIDDEN_NAMESPACE_END(torch, stable)
