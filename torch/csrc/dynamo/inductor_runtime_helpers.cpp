#define PY_SSIZE_T_CLEAN
#include <torch/csrc/dynamo/inductor_runtime_helpers.h>

#include <ATen/EmptyTensor.h>
#include <c10/util/SmallVector.h>
#include <c10/util/irange.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/inductor/inductor_ops.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/pythoncapi_compat.h>
#include <torch/csrc/utils/tensor_memoryformats.h>

#ifndef AT_PER_OPERATOR_HEADERS
#include <ATen/Functions.h>
#else
#include <ATen/ops/as_strided.h>
#endif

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

#include <array>
#include <cstdint>
#include <optional>
#include <sstream>
#include <utility>

namespace torch::dynamo {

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

  if (msg) {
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

// These helpers are exported to Python as raw function pointers on the
// torch._C._dynamo.guards module; see add_inductor_runtime_helpers below for
// the rationale.
static void* _torchinductor_pyobject_tensor_data_ptr(PyObject* obj) {
  TORCH_CHECK(
      obj != nullptr && (THPVariable_CheckExact(obj) || THPVariable_Check(obj)),
      "_torchinductor_pyobject_tensor_data_ptr: non-tensor input");
  return THPVariable_Unpack(obj).data_ptr();
}

static PyObject* _torchinductor_thp_device_new(
    int device_type,
    int device_index) {
  return THPDevice_New(c10::Device(
      static_cast<c10::DeviceType>(device_type),
      static_cast<c10::DeviceIndex>(device_index)));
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

bool add_inductor_runtime_helpers(PyObject* module) {
  static std::array<PyMethodDef, 13> _methods{
      {{.ml_name = "assert_size_stride",
        .ml_meth = castPyCFunctionFast(assert_size_stride),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "assert_size_stride_grouped",
        .ml_meth = castPyCFunctionFast(assert_size_stride_grouped),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "assert_alignment",
        .ml_meth = castPyCFunctionFast(assert_alignment),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "copy_if_misaligned",
        .ml_meth = copy_if_misaligned,
        .ml_flags = METH_O,
        .ml_doc = nullptr},
       {.ml_name = "_empty_strided_cpu",
        .ml_meth = castPyCFunctionFast(_empty_strided_cpu),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_empty_strided_cpu_pinned",
        .ml_meth = castPyCFunctionFast(_empty_strided_cpu_pinned),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_empty_strided_cuda",
        .ml_meth = castPyCFunctionFast(_empty_strided_cuda),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_empty_strided_xpu",
        .ml_meth = castPyCFunctionFast(_empty_strided_xpu),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_empty_strided_mtia",
        .ml_meth = castPyCFunctionFast(_empty_strided_mtia),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_empty_strided_mps",
        .ml_meth = castPyCFunctionFast(_empty_strided_mps),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_alloc_from_pool",
        .ml_meth = castPyCFunctionFast(_alloc_from_pool),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = "_reinterpret_tensor",
        .ml_meth = castPyCFunctionFast(_reinterpret_tensor),
        .ml_flags = METH_FASTCALL,
        .ml_doc = nullptr},
       {.ml_name = nullptr,
        .ml_meth = nullptr,
        .ml_flags = 0,
        .ml_doc = nullptr}}};
  if (PyModule_AddFunctions(module, _methods.data()) < 0) {
    return false;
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
               module, name, PyLong_FromVoidPtr(reinterpret_cast<void*>(fn))) >=
        0;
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
    return false;
  }
  return true;
}

} // namespace torch::dynamo
