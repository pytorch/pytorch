#include <ATen/ATen.h>
#include <ATen/DeviceIPC.h>
#include <ATen/core/TensorBody.h>
#include <ATen/cuda/CUDAConfig.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <ATen/native/ConvUtils.h>
#include <ATen/native/RNN.h>
#include <c10/core/Device.h>
#include <c10/core/SafePyObject.h>
#include <c10/core/TensorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/UniqueVoidPtr.h>
#include <pybind11/pytypes.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <unordered_set>

#if AT_CUDNN_ENABLED()

#endif
#include <ATen/TunableOpExecution.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <ATen/cuda/EmptyTensor.h>
#include <ATen/cuda/Sleep.h>
#include <ATen/cuda/detail/CUDAHooks.h>
#include <ATen/cuda/jiterator.h>
#include <ATen/cuda/tunable/Tunable.h>
#include <c10/core/AllocatorConfig.h>
#include <c10/core/StorageImpl.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>

#ifdef USE_NCCL
#include <torch/csrc/cuda/python_nccl.h>
#endif
#include <c10/util/irange.h>

#include <torch/csrc/Generator.h>
#include <torch/csrc/PyInterpreter.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>
#include <torch/csrc/cuda/GdsFile.h>
#include <torch/csrc/cuda/THCP.h>
#include <torch/csrc/cuda/memory_snapshot.h>
#include <torch/csrc/cuda/python_comm.h>
#include <torch/csrc/profiler/python/combined_traceback.h>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/device_lazy_init.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/pythoncapi_compat.h>
#include <array>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace at::native {
void* getCurrentCUDASolverDnHandleLazy();
}

using namespace torch;

////////////////////////////////////////////////////////////////////////////////
// CUDA management methods
////////////////////////////////////////////////////////////////////////////////

PyObject* THCPModule_setDevice_wrap(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to setDevice");
  auto device = THPUtils_unpackLong(arg);

  torch::utils::device_lazy_init(at::kCUDA);
  c10::cuda::set_device(static_cast<c10::DeviceIndex>(device), /*force*/ true);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_exchangeDevice(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to exchangeDevice");
  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (device_index < 0) {
    return THPUtils_packInt32(-1);
  }

  torch::utils::device_lazy_init(at::kCUDA);
  auto current_device = c10::cuda::ExchangeDevice(device_index);

  return THPUtils_packDeviceIndex(current_device);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_maybeExchangeDevice(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to exchangeDevice");
  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (device_index < 0) {
    return THPUtils_packInt32(-1);
  }

  torch::utils::device_lazy_init(at::kCUDA);
  auto current_device = c10::cuda::MaybeExchangeDevice(device_index);

  return THPUtils_packDeviceIndex(current_device);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getDevice_wrap(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  torch::utils::device_lazy_init(at::kCUDA);
  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  auto device = static_cast<int32_t>(c10::cuda::current_device());
  return THPUtils_packInt32(device);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_canDeviceAccessPeer_wrap(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* arg1 = nullptr;
  PyObject* arg2 = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &arg1, &arg2)) {
    THPUtils_invalidArguments(
        args,
        nullptr,
        "can_device_peer_access",
        1,
        "(int device, int peer_device);");
    return nullptr;
  }
  TORCH_CHECK(
      THPUtils_checkLong(arg1), "invalid argument to canDeviceAccessPeer");
  TORCH_CHECK(
      THPUtils_checkLong(arg2), "invalid argument to canDeviceAccessPeer");
  auto device = THPUtils_unpackDeviceIndex(arg1);
  auto peer_device = THPUtils_unpackDeviceIndex(arg2);

  torch::utils::device_lazy_init(at::kCUDA);
  auto can_access = at::cuda::canDeviceAccessPeer(device, peer_device);
  return PyBool_FromLong(can_access);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getDeviceCount_wrap(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  // Note: This is distinct from initExtension because a stub cuda
  // implementation has some working functions (e.g. device_count) but cannot
  // fully initialize.
  torch::utils::register_fork_handler_for_device_init(at::kCUDA);
  return THPUtils_packUInt64(at::cuda::device_count());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getArchFlags(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  torch::utils::register_fork_handler_for_device_init(at::kCUDA);
#ifdef CUDA_ARCH_FLAGS
  static const char* flags = C10_STRINGIZE(CUDA_ARCH_FLAGS);
  return THPUtils_packString(flags);
#else
  Py_RETURN_NONE;
#endif
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_isInBadFork(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(torch::utils::is_device_in_bad_fork(at::kCUDA));
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getCurrentStream_wrap(
    PyObject* /* unused */,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to getCurrentStream");
  auto c10_device_index = THPUtils_unpackDeviceIndex(device_index);
  auto stream = at::cuda::getCurrentCUDAStream(c10_device_index);
  PyObject* output_tuple = PyTuple_New(3);
  PyTuple_SetItem(
      output_tuple, 0, THPUtils_packInt64(static_cast<int64_t>(stream.id())));
  PyTuple_SetItem(
      output_tuple, 1, THPUtils_packDeviceIndex(stream.device_index()));
  PyTuple_SetItem(
      output_tuple,
      2,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_type())));
  return output_tuple;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getCurrentStream_raw(
    PyObject* /* unused */,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to getCurrentStream");
  auto c10_device_index = THPUtils_unpackDeviceIndex(device_index);
  return PyLong_FromVoidPtr(
      at::cuda::getCurrentCUDAStream(c10_device_index).stream());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getDefaultStream_wrap(
    PyObject* /* unused */,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to getDefaultStream");
  auto c10_device_index = THPUtils_unpackDeviceIndex(device_index);
  auto stream = at::cuda::getDefaultCUDAStream(c10_device_index);
  PyObject* output_tuple = PyTuple_New(3);
  PyTuple_SetItem(
      output_tuple, 0, THPUtils_packInt64(static_cast<int64_t>(stream.id())));
  PyTuple_SetItem(
      output_tuple, 1, THPUtils_packDeviceIndex(stream.device_index()));
  PyTuple_SetItem(
      output_tuple,
      2,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_type())));
  return output_tuple;
  END_HANDLE_TH_ERRORS
}

namespace {
// While this thread is inside a borrow scope (_cuda_borrowBegin), its
// allocations on the tree's stream made with borrowing on (borrow_depth > 0)
// are routed to the tree's pool without growing it. Everything else allocates
// normally.
thread_local int borrow_depth = 0;

struct BorrowOn {
  BorrowOn() {
    ++borrow_depth;
  }
  ~BorrowOn() {
    --borrow_depth;
  }
};

c10::SmallVector<int64_t, 8> unwrap_int_tuple(PyObject* obj) {
  TORCH_CHECK(PyTuple_CheckExact(obj), "expected a tuple");
  const auto len = PyTuple_GET_SIZE(obj);
  c10::SmallVector<int64_t, 8> ret;
  ret.reserve(len);
  for (Py_ssize_t i = 0; i < len; ++i) {
    const auto value = PyLong_AsLongLong(PyTuple_GET_ITEM(obj, i));
    TORCH_CHECK(value != -1 || !PyErr_Occurred(), "expected ints");
    ret.push_back(value);
  }
  return ret;
}
} // namespace

// empty_strided_cuda(size, stride, dtype) for an intermediate buffer of an
// Inductor graph that borrows.
PyObject* THCPModule_borrowEmptyStrided(
    PyObject* self,
    PyObject* const* args,
    Py_ssize_t nargs) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(nargs == 3, "expected (size, stride, dtype)");
  const auto size = unwrap_int_tuple(args[0]);
  const auto stride = unwrap_int_tuple(args[1]);
  TORCH_CHECK(THPDtype_Check(args[2]), "expected a dtype");
  const auto dtype = reinterpret_cast<THPDtype*>(args[2])->scalar_type;
  const BorrowOn on;
  return THPVariable_Wrap(at::Tensor(at::detail::empty_strided_cuda(
      size, stride, dtype, c10::DeviceType::CUDA)));
  END_HANDLE_TH_ERRORS
}

// __enter__ and __exit__ of the context manager Inductor-generated code enters
// around an op call whose outputs are intermediates, so everything the op
// allocates borrows. They take and ignore any arguments.
PyObject* THCPModule_borrowEnter(PyObject* self, PyObject* args) {
  ++borrow_depth;
  Py_RETURN_NONE;
}

PyObject* THCPModule_borrowExit(PyObject* self, PyObject* args) {
  --borrow_depth;
  Py_RETURN_NONE;
}

PyObject* THCPModule_setStream_wrap(
    PyObject* self,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  int64_t stream_id = 0;
  int64_t device_index = 0;
  int64_t device_type = 0;

  // NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
  constexpr const char* kwlist[] = {
      "stream_id", "device_index", "device_type", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|LLL",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &stream_id,
          &device_index,
          &device_type)) {
  }

  auto stream = at::cuda::CUDAStream::unpack3(
      stream_id,
      static_cast<c10::DeviceIndex>(device_index),
      static_cast<c10::DeviceType>(device_type));

  auto device = c10::cuda::current_device();
  if (device != stream.device_index()) {
    c10::cuda::set_device(stream.device_index());
  }
  at::cuda::setCurrentCUDAStream(stream);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getCompiledVersion(PyObject* self, PyObject* noargs) {
#if defined(USE_ROCM)
  return THPUtils_packInt64((int64_t)ROCM_VERSION);
#else
  return THPUtils_packInt64((int64_t)CUDA_VERSION);
#endif
}

PyObject* THCPModule_getHipblasltVersion(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
#if defined(USE_ROCM)
  return THPUtils_packInt64(
      (int64_t)at::detail::getCUDAHooks().versionHipBLASLt());
#else
  Py_RETURN_NONE;
#endif
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaHostAllocator(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS
  c10::Allocator* allocator = at::getHostAllocator(at::kCUDA);
  return PyLong_FromVoidPtr(allocator);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaCachingAllocator_raw_alloc(
    PyObject* _unused,
    PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* size_o = nullptr;
  PyObject* stream_o = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &size_o, &stream_o)) {
    THPUtils_invalidArguments(
        args,
        nullptr,
        "caching_allocator_alloc",
        1,
        "(ssize_t size, intptr_t stream);");
    return nullptr;
  }
  auto size = PyLong_AsSsize_t(size_o);
  TORCH_CHECK_VALUE(
      size >= 0,
      "Invalid memory size: ",
      size,
      ". caching_allocator_alloc requires a non-negative size.");
  cudaStream_t stream = static_cast<cudaStream_t>(PyLong_AsVoidPtr(stream_o));
  void* mem = nullptr;
  {
    pybind11::gil_scoped_release no_gil;
    mem = c10::cuda::CUDACachingAllocator::raw_alloc_with_stream(size, stream);
  }
  return PyLong_FromVoidPtr(mem);
  END_HANDLE_TH_ERRORS
}

// Unpack a PyObject to at::Scalar, throw an exception if it fails
at::Scalar as_scalar(PyObject* arg) {
  // Zero-dim tensors are converted to Scalars as-is. Note this doesn't
  // currently handle most NumPy scalar types except np.float64.
  if (THPVariable_Check(arg)) {
    return THPVariable_Unpack(arg).item();
  }

  if (THPUtils_checkLong(arg)) {
    return at::Scalar(THPUtils_unpackLong(arg));
  }

  if (PyBool_Check(arg)) {
    return at::Scalar(THPUtils_unpackBool(arg));
  }

  if (PyComplex_Check(arg)) {
    return at::Scalar(THPUtils_unpackComplexDouble(arg));
  }
  return at::Scalar(THPUtils_unpackDouble(arg));
}

// Entrypoint for the callable created by torch.cuda.jiterator
// See jiterator.py for more details
PyObject* THCPModule_cudaJiteratorCompileAndLaunchKernel(
    PyObject* _unused,
    PyObject* args) {
  HANDLE_TH_ERRORS

  PyObject* code_string_o = nullptr;
  PyObject* kernel_name_o = nullptr;
  PyObject* return_by_ref_o = nullptr;
  PyObject* num_outputs_o = nullptr;
  PyObject* tensors_o = nullptr;
  PyObject* kwargs_o = nullptr;
  if (!PyArg_ParseTuple(
          args,
          "OOOOO|O",
          &code_string_o,
          &kernel_name_o,
          &return_by_ref_o,
          &num_outputs_o,
          &tensors_o,
          &kwargs_o)) {
    return nullptr;
  }

  const std::string code_string = THPUtils_unpackString(code_string_o);
  const std::string kernel_name = THPUtils_unpackString(kernel_name_o);
  const bool return_by_ref = THPUtils_unpackBool(return_by_ref_o);
  const int num_outputs = static_cast<int>(THPUtils_unpackLong(num_outputs_o));

  TORCH_CHECK(
      PyTuple_Check(tensors_o),
      "tensors argument is expected to "
      "be a tuple, but got ",
      THPUtils_typename(tensors_o));
  Py_ssize_t num_tensors = PyTuple_GET_SIZE(tensors_o);

  c10::SmallVector<at::Tensor> tensors;
  if (num_tensors > 0) {
    tensors.reserve(static_cast<size_t>(num_tensors));
  }
  for (const auto i : c10::irange(num_tensors)) {
    PyObject* _tensor = PyTuple_GET_ITEM(tensors_o, i);
    TORCH_CHECK(
        THPVariable_Check(_tensor),
        i,
        " of input tensors tuple is not a Tensor");

    tensors.emplace_back(THPVariable_Unpack(_tensor));
  }

  c10::SmallVector<at::Scalar> extra_args;
  const Py_ssize_t num_extra_args = kwargs_o ? PyDict_Size(kwargs_o) : 0;
  if (num_extra_args > 0) {
    extra_args.reserve(static_cast<size_t>(num_extra_args));
  }
  PyObject* key = nullptr;
  PyObject* value = nullptr;
  Py_ssize_t pos = 0;
  Py_BEGIN_CRITICAL_SECTION(kwargs_o);
  while (PyDict_Next(kwargs_o, &pos, &key, &value)) {
    extra_args.emplace_back(as_scalar(value));
  }
  Py_END_CRITICAL_SECTION();

  c10::SmallVector<at::Tensor> outputs = at::cuda::CompileAndLaunchKernel(
      code_string,
      kernel_name,
      num_outputs,
      tensors,
      extra_args,
      return_by_ref);

  if (num_outputs == 1) {
    return THPVariable_Wrap(outputs[0]);
  } else {
    PyObject* output_tuple = PyTuple_New(num_outputs);
    for (const auto i : c10::irange(num_outputs)) {
      PyTuple_SetItem(output_tuple, i, THPVariable_Wrap(outputs[i]));
    }
    return output_tuple;
  }

  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_allocationTraceback(PyObject* _unused, PyObject* obj) {
  HANDLE_TH_ERRORS
  void* ptr = PyLong_AsVoidPtr(obj);
  if (!ptr && PyErr_Occurred()) {
    return nullptr;
  }
  auto ctx = c10::cuda::CUDACachingAllocator::getContextForPointer(ptr);
  if (!ctx) {
    Py_RETURN_NONE;
  }
  auto* tb = getCapturedTracebackFromContext(ctx);
  std::vector<CapturedTraceback*> tbs = {tb};
  auto frames = py_symbolize(tbs);
  return frames.at(0).release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaCachingAllocator_raw_delete(
    PyObject* _unused,
    PyObject* obj) {
  HANDLE_TH_ERRORS
  void* mem_ptr = PyLong_AsVoidPtr(obj);
  {
    pybind11::gil_scoped_release no_gil;
    c10::cuda::CUDACachingAllocator::raw_delete(mem_ptr);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaCachingAllocator_enable(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cudaCachingAllocator_enable expects a bool, but got ",
      THPUtils_typename(arg));
  c10::cuda::CUDACachingAllocator::enable(THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaCachingAllocator_is_enabled(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(c10::cuda::CUDACachingAllocator::isEnabled());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getAllocatorBackend(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packString(c10::cuda::CUDACachingAllocator::name());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaSynchronize(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    c10::cuda::device_synchronize();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaIPCCollect(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::detail::IPCCollect();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaSleep(PyObject* _unused, PyObject* cycles) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(cycles), "torch.cuda._sleep(): expected 'int'");
  int64_t unpacked_cycles = THPUtils_unpackLong(cycles);
  {
    pybind11::gil_scoped_release no_gil;
    at::cuda::sleep(unpacked_cycles);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_hasPrimaryContext(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to has_primary_context");
  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (c10::cuda::hasPrimaryContext(device_index)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getMemoryFraction(PyObject* _unused, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* device_o = nullptr;
  if (!PyArg_ParseTuple(args, "O", &device_o)) {
    THPUtils_invalidArguments(
        args, nullptr, "get_memory_fraction", 1, "(int device);");
    return nullptr;
  }
  auto device_index = THPUtils_unpackDeviceIndex(device_o);
  return PyFloat_FromDouble(
      c10::cuda::CUDACachingAllocator::getMemoryFraction(device_index));
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_setMemoryFraction(PyObject* _unused, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* fraction_o = nullptr;
  PyObject* device_o = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &fraction_o, &device_o)) {
    THPUtils_invalidArguments(
        args,
        nullptr,
        "set_memory_fraction",
        1,
        "(double fraction, int device);");
    return nullptr;
  }
  double fraction = PyFloat_AsDouble(fraction_o);
  auto device_index = THPUtils_unpackDeviceIndex(device_o);

  c10::cuda::CUDACachingAllocator::setMemoryFraction(fraction, device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_hostEmptyCache(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    at::getHostAllocator(at::kCUDA)->empty_cache();
  }
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_emptyCache(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    c10::cuda::CUDACachingAllocator::emptyCache();
  }
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_memoryStats(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to memory_allocated");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);

  using c10::CachingAllocator::Stat;
  using c10::CachingAllocator::StatArray;
  using c10::CachingAllocator::StatType;
  using c10::CachingDeviceAllocator::DeviceStats;

  const auto statToDict = [](const Stat& stat) {
    py::dict dict;

    dict["current"] = stat.current;
    dict["peak"] = stat.peak;
    dict["allocated"] = stat.allocated;
    dict["freed"] = stat.freed;
    return dict;
  };

  const auto statArrayToDict = [=](const StatArray& statArray) {
    const std::array<const char*, static_cast<size_t>(StatType::NUM_TYPES)>
        statTypeNames = {"all", "small_pool", "large_pool"};
    py::dict dict;
    for (const auto i : c10::irange(statTypeNames.size())) {
      dict[statTypeNames[i]] = statToDict(statArray[i]);
    }
    return dict;
  };
  const auto statArrayMapToDict = [&](const auto& stat_array_map) {
    py::dict dict;
    for (const auto& [mempool_id, stat_array] : stat_array_map) {
      dict[py::make_tuple(mempool_id.first, mempool_id.second)] =
          statArrayToDict(stat_array);
    }
    return dict;
  };

  const DeviceStats stats =
      c10::cuda::CUDACachingAllocator::getDeviceStats(device_index);

  py::dict result;
  result["num_alloc_retries"] = stats.num_alloc_retries;
  result["num_ooms"] = stats.num_ooms;
  result["max_split_size"] = stats.max_split_size;
  result["num_sync_all_streams"] = stats.num_sync_all_streams;
  result["num_device_alloc"] = stats.num_device_alloc;
  result["num_device_free"] = stats.num_device_free;
  result["num_oom_rejections"] = stats.num_oom_rejections;
  result["allocation"] = statArrayToDict(stats.allocation);
  result["segment"] = statArrayToDict(stats.segment);
  result["active"] = statArrayToDict(stats.active);
  result["inactive_split"] = statArrayToDict(stats.inactive_split);
  result["allocated_bytes"] = statArrayToDict(stats.allocated_bytes);
  result["reserved_bytes"] = statArrayToDict(stats.reserved_bytes);
  result["reserved_bytes_by_private_pools"] =
      statArrayMapToDict(stats.reserved_bytes_by_private_pools);
  result["active_bytes"] = statArrayToDict(stats.active_bytes);
  result["inactive_split_bytes"] = statArrayToDict(stats.inactive_split_bytes);
  result["requested_bytes"] = statArrayToDict(stats.requested_bytes);
  result["oversize_allocations"] = statToDict(stats.oversize_allocations);
  result["oversize_segments"] = statToDict(stats.oversize_segments);

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_resetAccumulatedMemoryStats(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "invalid argument to reset_accumulated_memory_stats");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::cuda::CUDACachingAllocator::resetAccumulatedStats(device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_resetPeakMemoryStats(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to reset_peak_memory_stats");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::cuda::CUDACachingAllocator::resetPeakStats(device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_hostMemoryStats(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS

  using at::HostStats;
  using c10::CachingAllocator::DurationStat;
  using c10::CachingAllocator::Stat;
  using c10::CachingAllocator::StatArray;
  using c10::CachingAllocator::StatType;

  const auto statToDict = [](const Stat& stat) {
    py::dict dict;

    dict["current"] = stat.current;
    dict["peak"] = stat.peak;
    dict["allocated"] = stat.allocated;
    dict["freed"] = stat.freed;
    return dict;
  };

  const auto durationStatToDict = [](const DurationStat& stat) {
    py::dict dict;

    dict["total"] = stat.total;
    dict["max"] = stat.max;
    dict["min"] = stat.min;
    dict["count"] = stat.count;
    dict["avg"] = stat.count == 0 ? 0 : stat.total / stat.count;
    return dict;
  };

  const HostStats stats = at::getHostAllocator(at::kCUDA)->get_stats();

  py::dict result;
  result["num_host_alloc"] = stats.num_host_alloc;
  result["num_host_free"] = stats.num_host_free;
  result["allocations"] = statToDict(stats.allocations);
  result["active_requests"] = statToDict(stats.active_requests);
  result["allocated_bytes"] = statToDict(stats.allocated_bytes);
  result["active_bytes"] = statToDict(stats.active_bytes);
  result["host_alloc_time"] = durationStatToDict(stats.host_alloc_time);
  result["host_free_time"] = durationStatToDict(stats.host_free_time);

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_resetAccumulatedHostMemoryStats(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::getHostAllocator(at::kCUDA)->reset_accumulated_stats();
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_resetPeakHostMemoryStats(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::getHostAllocator(at::kCUDA)->reset_peak_stats();
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* THCPModule_memorySnapshot(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  c10::cuda::MempoolId_t mempool_id = {0, 0};
  bool include_traces = true;

  if (arg && !Py_IsNone(arg)) {
    TORCH_CHECK(PyTuple_Check(arg), "Expected tuple or None");
    Py_ssize_t size = PyTuple_Size(arg);

    if (size == 2) {
      // (int, int) - mempool_id only
      PyObject* id1 = PyTuple_GET_ITEM(arg, 0);
      PyObject* id2 = PyTuple_GET_ITEM(arg, 1);
      TORCH_CHECK(
          THPUtils_checkLong(id1) && THPUtils_checkLong(id2),
          "mempool_id elements must be integers");
      mempool_id = c10::cuda::MempoolId_t(
          THPUtils_unpackLong(id1), THPUtils_unpackLong(id2));
    } else if (size == 3) {
      // (int, int, bool) - mempool_id + include_traces
      PyObject* id1 = PyTuple_GET_ITEM(arg, 0);
      PyObject* id2 = PyTuple_GET_ITEM(arg, 1);
      PyObject* traces = PyTuple_GET_ITEM(arg, 2);
      TORCH_CHECK(
          THPUtils_checkLong(id1) && THPUtils_checkLong(id2),
          "mempool_id elements must be integers");
      TORCH_CHECK(PyBool_Check(traces), "include_traces must be a boolean");
      mempool_id = c10::cuda::MempoolId_t(
          THPUtils_unpackLong(id1), THPUtils_unpackLong(id2));
      include_traces = Py_IsTrue(traces);
    } else {
      TORCH_CHECK(false, "Expected tuple of size 2 or 3");
    }
  }

  using c10::CachingDeviceAllocator::BlockInfo;
  using c10::CachingDeviceAllocator::SegmentInfo;

  py::str device_s = "device";
  py::str address_s = "address";
  py::str total_size_s = "total_size";
  py::str allocated_size_s = "allocated_size";
  py::str active_size_s = "active_size";
  py::str requested_size_s = "requested_size";
  py::str stream_s = "stream";
  py::str segment_type_s = "segment_type";
  py::str segment_pool_id = "segment_pool_id";
  py::str large_s = "large";
  py::str small_s = "small";
  py::str size_s = "size";
  py::str state_s = "state";
  py::str active_allocated_s = "active_allocated";
  py::str active_pending_free_s = "active_pending_free";
  py::str inactive_s = "inactive";
  py::str addr_s = "addr";
  py::str blocks_s = "blocks";
  py::str is_expandable_s = "is_expandable";
  py::str expandable_segment_base_s = "expandable_segment_base";
  py::str expandable_reservation_size_s = "expandable_reservation_size";
  py::str expandable_segment_size_s = "expandable_segment_size";
  py::str expandable_segment_handle_type_s = "expandable_segment_handle_type";
  py::str frames_s = "frames";
  py::str forward_frames_s = "forward_frames";
  py::str time_us_s = "time_us";
  py::str compile_context_s = "compile_context";
  py::str user_metadata_s = "user_metadata";
  py::str internal_metadata_s = "internal_metadata";
  py::str pool_id_s = "pool_id";

  py::list empty_frames;
  std::vector<CapturedTraceback*> to_gather_frames;
  std::vector<py::dict> to_gather_dest;

  auto add_frame_key = [&](const py::dict& d,
                           const std::shared_ptr<c10::GatheredContext>& ctx) {
    if (ctx) {
      auto sc = getCapturedTracebackFromContext(ctx);
      to_gather_frames.emplace_back(sc);
      to_gather_dest.emplace_back(d);
    } else {
      d[frames_s] = empty_frames;
    }
  };

  const auto segmentInfoToDict = [&](const SegmentInfo& segmentInfo) {
    py::dict segmentDict;
    segmentDict[device_s] = segmentInfo.device;
    segmentDict[address_s] = segmentInfo.address;
    segmentDict[total_size_s] = segmentInfo.total_size;
    segmentDict[allocated_size_s] = segmentInfo.allocated_size;
    segmentDict[active_size_s] = segmentInfo.active_size;
    segmentDict[requested_size_s] = segmentInfo.requested_size;
    // we want the python objects to pickle easily so use an int to
    // represent the stream rather than a torch.cuda.stream object
    segmentDict[stream_s] = int64_t(segmentInfo.stream);
    segmentDict[segment_type_s] = (segmentInfo.is_large ? large_s : small_s);
    segmentDict[segment_pool_id] = segmentInfo.owner_private_pool_id;
    segmentDict[is_expandable_s] = segmentInfo.is_expandable;
    segmentDict[expandable_segment_base_s] =
        segmentInfo.expandable_segment_base;
    segmentDict[expandable_reservation_size_s] =
        segmentInfo.expandable_reservation_size;
    segmentDict[expandable_segment_size_s] =
        segmentInfo.expandable_segment_size;
    segmentDict[expandable_segment_handle_type_s] =
        segmentInfo.expandable_segment_handle_type;
    add_frame_key(segmentDict, segmentInfo.context_when_allocated);

    auto address = segmentInfo.address;
    py::list blocks;
    for (const auto& blockInfo : segmentInfo.blocks) {
      py::dict blockDict;
      blockDict[address_s] = address;
      blockDict[size_s] = blockInfo.size;
      blockDict[requested_size_s] = blockInfo.requested_size;
      blockDict[state_s] =
          (blockInfo.allocated
               ? active_allocated_s
               : (blockInfo.active ? active_pending_free_s : inactive_s));
      add_frame_key(blockDict, blockInfo.context_when_allocated);
      blocks.append(blockDict);
      address += blockInfo.size;
    }
    segmentDict[blocks_s] = blocks;

    return segmentDict;
  };

  auto snapshot =
      c10::cuda::CUDACachingAllocator::snapshot(mempool_id, include_traces);

  py::list segments;

  for (const auto& segmentInfo : snapshot.segments) {
    segments.append(segmentInfoToDict(segmentInfo));
  }

  py::list traces;
  py::str action_s = "action";
  py::str alloc_s = "alloc";
  py::str free_requested_s = "free_requested";
  py::str free_completed_s = "free_completed";
  py::str segment_alloc_s = "segment_alloc";
  py::str segment_free_s = "segment_free";
  py::str segment_map_s = "segment_map";
  py::str segment_unmap_s = "segment_unmap";

  py::str snapshot_s = "snapshot";
  py::str oom_s = "oom";
  py::str annotate_s = "annotate";
  py::str device_free_s = "device_free";

  using c10::CachingDeviceAllocator::TraceEntry;

  auto action_to_str = [&](TraceEntry::Action action) {
    switch (action) {
      case TraceEntry::ALLOC:
        return alloc_s;
      case TraceEntry::FREE_REQUESTED:
        return free_requested_s;
      case TraceEntry::FREE_COMPLETED:
        return free_completed_s;
      case TraceEntry::SEGMENT_ALLOC:
        return segment_alloc_s;
      case TraceEntry::SEGMENT_FREE:
        return segment_free_s;
      case TraceEntry::OOM:
        return oom_s;
      case TraceEntry::SNAPSHOT:
        return snapshot_s;
      case TraceEntry::SEGMENT_UNMAP:
        return segment_unmap_s;
      case TraceEntry::SEGMENT_MAP:
        return segment_map_s;
      case TraceEntry::ANNOTATE:
        return annotate_s;
    }
    TORCH_CHECK(false, "unreachable");
  };

  auto traceEntryToDict = [&](const TraceEntry& te) {
    py::dict trace_entry;
    if (te.context_) {
      auto sc = getCapturedTracebackFromContext(te.context_);
      to_gather_frames.emplace_back(sc);
      to_gather_dest.emplace_back(trace_entry);
    }
    trace_entry[action_s] = action_to_str(te.action_);
    trace_entry[TraceEntry::OOM == te.action_ ? device_free_s : addr_s] =
        te.addr_;
    trace_entry[size_s] = te.size_;
    trace_entry[stream_s] = int64_t(te.stream_);
    trace_entry[time_us_s] = te.time_.t_;
    trace_entry[compile_context_s] = te.compile_context_;
    trace_entry[user_metadata_s] = te.user_metadata_;
    if (!te.internal_metadata_.empty()) {
      trace_entry[internal_metadata_s] = te.internal_metadata_;
    }
    trace_entry[pool_id_s] = te.mempool_;
    return trace_entry;
  };

  for (const auto& traceInfo : snapshot.device_traces) {
    py::list trace;
    for (const auto& te : traceInfo) {
      trace.append(traceEntryToDict(te));
    }
    traces.append(trace);
  }

  py::list external_annotations;
  for (const auto& ae : snapshot.external_annotations) {
    py::dict annotation_entry;
    for (const auto& md : ae.metadata_) {
      annotation_entry[(py::str)md.first] = md.second;
    }
    annotation_entry[device_s] = ae.device_;
    annotation_entry[time_us_s] = ae.time_.t_;
    external_annotations.append(annotation_entry);
  }

  py::dict allocator_settings;
  py::str last_allocator_settings_s = "PYTORCH_CUDA_ALLOC_CONF";
  py::str max_split_size_s = "max_split_size";
  py::str garbage_collection_threshold_s = "garbage_collection_threshold";
  py::str expandable_segments_s = "expandable_segments";
  py::str pinned_num_register_threads_s = "pinned_num_register_threads";
  py::str release_lock_on_malloc_s = "release_lock_on_cudamalloc";
  py::str pinned_use_host_register_s = "pinned_use_cuda_host_register";
  py::str roundup_power2_divisions_s = "roundup_power2_divisions";
  py::str graph_capture_record_stream_reuse_s =
      "graph_capture_record_stream_reuse";
  py::str max_round_threshold_s = "max_round_threshold";
  py::str max_cached_size_s = "max_cached_size";

  allocator_settings[last_allocator_settings_s] =
      snapshot.config_metadata.last_allocator_settings;
  allocator_settings[max_split_size_s] =
      int64_t(snapshot.config_metadata.max_split_size);
  allocator_settings[garbage_collection_threshold_s] =
      snapshot.config_metadata.garbage_collection_threshold;
  allocator_settings[expandable_segments_s] =
      snapshot.config_metadata.expandable_segments;
  allocator_settings[pinned_num_register_threads_s] =
      int64_t(snapshot.config_metadata.pinned_num_register_threads);
  allocator_settings[release_lock_on_malloc_s] =
      snapshot.config_metadata.release_lock_on_malloc;
  allocator_settings[pinned_use_host_register_s] =
      snapshot.config_metadata.pinned_use_host_register;
  allocator_settings[graph_capture_record_stream_reuse_s] =
      snapshot.config_metadata.graph_capture_record_stream_reuse;
  allocator_settings[max_round_threshold_s] =
      int64_t(snapshot.config_metadata.max_round_threshold);
  allocator_settings[max_cached_size_s] =
      int64_t(snapshot.config_metadata.max_cached_size);
  unsigned int roundup_key = 1;
  py::dict roundup_settings;
  for (const auto& v : snapshot.config_metadata.roundup_power2_divisions) {
    py::str roundup_key_s = std::to_string(roundup_key);
    roundup_settings[roundup_key_s] = int64_t(v);
    roundup_key *= 2;
  }
  allocator_settings[roundup_power2_divisions_s] = roundup_settings;

  // Collect host allocator data
  auto* host_alloc = at::getHostAllocator(at::kCUDA);
  py::list host_segments_list;
  py::list host_traces_list;
  if (host_alloc && host_alloc->is_history_enabled()) {
    auto host_segs = host_alloc->get_segments();
    for (const auto& seg : host_segs) {
      py::dict segmentDict;
      segmentDict[device_s] = -1;
      segmentDict[address_s] = seg.address;
      segmentDict[total_size_s] = seg.size;
      segmentDict[allocated_size_s] = seg.allocated ? seg.size : 0;
      segmentDict[active_size_s] = seg.active ? seg.size : 0;
      segmentDict[requested_size_s] = seg.active ? seg.requested_size : 0;
      segmentDict[stream_s] = int64_t(0);
      segmentDict[segment_type_s] = small_s;
      segmentDict[segment_pool_id] = seg.owner_private_pool_id;
      segmentDict[is_expandable_s] = false;
      segmentDict[expandable_segment_base_s] = size_t(0);
      segmentDict[expandable_reservation_size_s] = size_t(0);
      segmentDict[expandable_segment_size_s] = size_t(0);
      segmentDict[expandable_segment_handle_type_s] = 0;
      add_frame_key(segmentDict, seg.context_when_allocated);

      py::dict blockDict;
      blockDict[address_s] = seg.address;
      blockDict[size_s] = seg.size;
      blockDict[requested_size_s] = seg.requested_size;
      blockDict[state_s] =
          (seg.allocated ? active_allocated_s
                         : (seg.active ? active_pending_free_s : inactive_s));
      add_frame_key(blockDict, seg.context_when_allocated);

      py::list blocks;
      blocks.append(blockDict);
      segmentDict[blocks_s] = blocks;
      host_segments_list.append(segmentDict);
    }

    if (include_traces) {
      auto host_trace_entries = host_alloc->get_traces();
      for (const auto& te : host_trace_entries) {
        host_traces_list.append(traceEntryToDict(te));
      }
    }
  }

  py::dict result;
  result["segments"] = segments;
  result["device_traces"] = traces;
  result["allocator_settings"] = allocator_settings;
  result["external_annotations"] = external_annotations;
  result["host_segments"] = host_segments_list;
  result["host_traces"] = host_traces_list;

  auto frames = py_symbolize(to_gather_frames);
  for (auto i : c10::irange(frames.size())) {
    to_gather_dest.at(i)[frames_s] = frames.at(i);

    // Add forward frames if available
    auto* tb = to_gather_frames.at(i);
    const auto& forward_tb = tb->forward_traceback();
    if (forward_tb.has_value() && !forward_tb->empty()) {
      py::list forward_list;
      for (const auto& frame_str : *forward_tb) {
        forward_list.append(py::str(frame_str));
      }
      to_gather_dest.at(i)[forward_frames_s] = forward_list;
    }
  }

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_attachOutOfMemoryObserver(
    PyObject* _unused,
    PyObject* observer) {
  HANDLE_TH_ERRORS
  Py_XINCREF(observer);
  auto obs = [observer](
                 int64_t device,
                 int64_t alloc,
                 int64_t device_allocated,
                 int64_t device_free) {
    py::gil_scoped_acquire g;
    PyObject* result = PyObject_CallFunction(
        observer, "LLLL", device, alloc, device_allocated, device_free);
    if (!result) {
      throw py::error_already_set();
    }
    Py_XDECREF(result);
  };
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
  c10::cuda::CUDACachingAllocator::attachOutOfMemoryObserver(std::move(obs));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaSetSyncDebugMode(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_ONCE(
      "Synchronization debug mode is a prototype feature and does not yet detect all "
      "synchronizing operations");
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to set_sync_debug_mode");
  int64_t debug_mode = THPUtils_unpackLong(arg);
  TORCH_CHECK(
      debug_mode >= 0 && debug_mode <= 2,
      "invalid value of debug_mode, expected one of 0,1,2");
  c10::cuda::SyncDebugMode l = c10::cuda::SyncDebugMode::L_DISABLED;
  switch (debug_mode) {
    case 0:
      l = c10::cuda::SyncDebugMode::L_DISABLED;
      break;
    case 1:
      l = c10::cuda::SyncDebugMode::L_WARN;
      break;
    case 2:
      l = c10::cuda::SyncDebugMode::L_ERROR;
      break;
    default:
      break; // can't happen
  }
  c10::cuda::warning_state().set_sync_debug_mode(l);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cudaGetSyncDebugMode(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto debug_mode = c10::cuda::warning_state().get_sync_debug_mode();
  switch (debug_mode) {
    case c10::cuda::SyncDebugMode::L_DISABLED:
      return THPUtils_packInt32(0);
    case c10::cuda::SyncDebugMode::L_WARN:
      return THPUtils_packInt32(1);
    case c10::cuda::SyncDebugMode::L_ERROR:
      return THPUtils_packInt32(2);
    default:
      return THPUtils_packInt32(-1); // can't happen
  }
  END_HANDLE_TH_ERRORS
}

////////////////////////////////////////////////////////////////////////////////
// Cuda module initialization
////////////////////////////////////////////////////////////////////////////////

// Only _get_device_properties hands these objects to Python, as references into
// the per-device cache behind at::cuda::getDeviceProperties.
static int devicePropertiesIndex(const cudaDeviceProp& prop) {
  auto count = c10::cuda::device_count();
  c10::DeviceIndex index = 0;
  while (index < count && at::cuda::getDeviceProperties(index) != &prop) {
    index++;
  }
  TORCH_CHECK(
      index < count,
      "_CudaDeviceProperties was not returned by get_device_properties");
  return index;
}

static std::optional<int> deviceXccCount(const cudaDeviceProp& prop) {
#if defined(USE_ROCM) && ROCM_VERSION >= 70000
  int xcc_count = 0;
  AT_CUDA_CHECK(hipDeviceGetAttribute(
      &xcc_count, hipDeviceAttributeNumberOfXccs, devicePropertiesIndex(prop)));
  return xcc_count;
#else
  return std::nullopt;
#endif // defined(USE_ROCM) && ROCM_VERSION >= 70000
}

static void registerCudaDeviceProperties(PyObject* module) {
  // Add _cudaDeviceProperties class to torch._C
  auto m = py::handle(module).cast<py::module>();
  // CUuuid is defined in either cuda.h or driver_types.h
  // hipified to hipUUID which is defined in hip_runtime_api.h
  py::class_<CUuuid>(m, "_CUuuid")
      .def_property_readonly(
          "bytes",
          [](const CUuuid& uuid) {
            return std::vector<uint8_t>(uuid.bytes, uuid.bytes + 16);
          })
      .def("__str__", [](const CUuuid& uuid) {
        return uuid_to_string(uuid.bytes);
      });
  py::class_<cudaDeviceProp>(m, "_CudaDeviceProperties")
      .def_readonly("name", &cudaDeviceProp::name)
      .def_readonly("major", &cudaDeviceProp::major)
      .def_readonly("minor", &cudaDeviceProp::minor)
      .def_readonly("is_multi_gpu_board", &cudaDeviceProp::isMultiGpuBoard)
      .def_readonly("is_integrated", &cudaDeviceProp::integrated)
      .def_readonly(
          "multi_processor_count", &cudaDeviceProp::multiProcessorCount)
      .def_readonly("total_memory", &cudaDeviceProp::totalGlobalMem)
      .def_readonly(
          "max_threads_per_multi_processor",
          &cudaDeviceProp::maxThreadsPerMultiProcessor)
      .def_readonly(
          "max_threads_per_block", &cudaDeviceProp::maxThreadsPerBlock)
      .def_readonly("warp_size", &cudaDeviceProp::warpSize)
      .def_readonly(
          "shared_memory_per_block", &cudaDeviceProp::sharedMemPerBlock)
      .def_property_readonly(
          "clock_rate",
          [](const cudaDeviceProp& prop) {
            int clk = 0;
            AT_CUDA_CHECK(cudaDeviceGetAttribute(
                &clk, cudaDevAttrClockRate, devicePropertiesIndex(prop)));
            return clk;
          })
      .def_property_readonly(
          "memory_clock_rate",
          [](const cudaDeviceProp& prop) {
            int mem_clk = 0;
            AT_CUDA_CHECK(cudaDeviceGetAttribute(
                &mem_clk,
                cudaDevAttrMemoryClockRate,
                devicePropertiesIndex(prop)));
            return mem_clk;
          })
      .def_readonly("memory_bus_width", &cudaDeviceProp::memoryBusWidth)
      .def_readonly(
          "shared_memory_per_multiprocessor",
          &cudaDeviceProp::sharedMemPerMultiprocessor)

// HIP carries this limit as hipDeviceProp_t::sharedMemPerBlockOptin, part of
// the R0600 struct layout since ROCm 6.0.
#if !defined(USE_ROCM) || ROCM_VERSION >= 60000
      .def_readonly(
          "shared_memory_per_block_optin",
          &cudaDeviceProp::sharedMemPerBlockOptin)
#endif // !defined(USE_ROCM) || ROCM_VERSION >= 60000

      .def_readonly(
          "regs_per_multiprocessor", &cudaDeviceProp::regsPerMultiprocessor)
      // HIP-only property; reuse name attribute for CUDA builds
      .def_readonly(
          "gcnArchName",
#if USE_ROCM
          &cudaDeviceProp::gcnArchName
#else
          &cudaDeviceProp::name
#endif // USE_ROCM
          )
      .def_readonly("uuid", &cudaDeviceProp::uuid)
      .def_readonly("pci_bus_id", &cudaDeviceProp::pciBusID)
      .def_readonly("pci_device_id", &cudaDeviceProp::pciDeviceID)
      .def_readonly("pci_domain_id", &cudaDeviceProp::pciDomainID)
      .def_readonly("L2_cache_size", &cudaDeviceProp::l2CacheSize)
      // Number of XCCs (accelerator complex dies), from HIP's
      // hipDeviceAttributeNumberOfXccs. Recent HIP reports it for the current
      // compute partition; the ROCm 7.0 header documents it as the device's
      // XCC count. None on CUDA builds and on ROCm before 7.0.
      .def_property_readonly("xcc_count", &deviceXccCount)
      .def("__repr__", [](const cudaDeviceProp& prop) {
        std::ostringstream stream;
#if USE_ROCM
        auto xcc_count = deviceXccCount(prop);
#endif // USE_ROCM
        stream << "_CudaDeviceProperties(name='" << prop.name
               << "', major=" << prop.major << ", minor=" << prop.minor
#if USE_ROCM
               << ", gcnArchName='" << prop.gcnArchName << '\''
               << ", xcc_count="
               << (xcc_count ? std::to_string(*xcc_count) : "None")
#endif // USE_ROCM
               << ", total_memory=" << prop.totalGlobalMem / (1024ull * 1024)
               << "MB, multi_processor_count=" << prop.multiProcessorCount
               << ", uuid=" << uuid_to_string(prop.uuid.bytes)
               << ", pci_bus_id=" << prop.pciBusID
               << ", pci_device_id=" << prop.pciDeviceID
               << ", pci_domain_id=" << prop.pciDomainID
               << ", L2_cache_size=" << prop.l2CacheSize / (1024ull * 1024)
               << "MB)";
        return std::move(stream).str();
      });

  m.def(
      "_cuda_record_memory_history_legacy",
      static_cast<void (*)(
          bool,
          bool,
          int64_t,
          bool,
          bool,
          bool,
          bool,
          bool,
          const std::vector<std::string>&,
          bool,
          bool)>(torch::cuda::_record_memory_history));

  m.def(
      "_cuda_record_memory_history",
      static_cast<void (*)(
          std::optional<std::string>,
          std::optional<std::string>,
          const std::string&,
          size_t,
          bool,
          bool,
          bool,
          const std::vector<std::string>&,
          bool,
          bool)>(torch::cuda::_record_memory_history));

  m.def("_cuda_isHistoryEnabled", []() {
    return c10::cuda::CUDACachingAllocator::isHistoryEnabled();
  });

  m.def("_cuda_memoryMetadataSupported", []() {
    return c10::cuda::CUDACachingAllocator::supportsUserMetadata();
  });

  m.def("_cuda_setMemoryMetadata", [](const std::string& metadata) {
    c10::cuda::CUDACachingAllocator::setUserMetadata(metadata);
  });

  m.def("_cuda_getMemoryMetadata", []() {
    return c10::cuda::CUDACachingAllocator::getUserMetadata();
  });

  m.def("_cuda_annotateMemory", [](size_t ptr, const std::string& metadata) {
    c10::cuda::CUDACachingAllocator::annotateMemory(
        reinterpret_cast<void*>(ptr), metadata);
  });

  m.def("_cuda_get_conv_benchmark_empty_cache", []() {
    return at::native::_cudnn_get_conv_benchmark_empty_cache();
  });

  m.def("_cudnn_set_conv_benchmark_empty_cache", [](bool enable) {
    at::native::_cudnn_set_conv_benchmark_empty_cache(enable);
  });
}

// We choose to ignore certain blocks that are currently allocated
// when we set the pool to its checkpoint. For those blocks, we need
// to swap out the deleter function of their corresponding blocks
// so that a deallocation is not triggered when they die.
void removeStorageDeleterFns(
    const std::vector<c10::StorageImpl*>& stale_live_storages,
    std::unordered_set<void*> definitely_stale_pointers) {
  for (c10::StorageImpl* stale_storage : stale_live_storages) {
    auto ptr = stale_storage->data_ptr().get();
    auto allocated_pointer = definitely_stale_pointers.find(ptr);
    TORCH_CHECK(allocated_pointer != definitely_stale_pointers.end());
    auto t = c10::cuda::CUDACachingAllocator::get();
    bool succeeded = stale_storage->mutable_data_ptr().compare_exchange_deleter(
        t->raw_deleter(), &c10::detail::deleteNothing);

    TORCH_CHECK(
        succeeded,
        "Unexpected deleter function on storage, could not swap function");
  }
}

void addStorageDeleterFns(
    std::vector<c10::StorageImpl*>& storages_to_add_deleters_to,
    c10::cuda::CUDACachingAllocator::CheckpointDelta& delta) {
  std::unordered_map<void*, c10::StorageImpl*> storages;
  for (auto& storage : storages_to_add_deleters_to) {
    storages[storage->data_ptr().get()] = storage;
  }

  for (auto& data_ptr : delta.dataptrs_allocd) {
    auto storage_pair = storages.find(data_ptr.get());
    if (storage_pair != storages.end()) {
      auto ctx = storage_pair->second->data_ptr().get_context();
      TORCH_CHECK(ctx == nullptr, " Not expecting deleter function");
      storage_pair->second->set_data_ptr_noswap(std::move(data_ptr));
    } else {
      data_ptr.release_context();
    }
  }
}

namespace {

PyObject* getPythonAllocatorCallback(
    const std::shared_ptr<c10::SafePyObject>& state,
    Py_ssize_t index) {
  auto* callbacks = state->ptr(getPyInterpreter());
  TORCH_INTERNAL_ASSERT(PyTuple_CheckExact(callbacks));
  return PyTuple_GET_ITEM(callbacks, index);
}

void* callPythonAllocator(
    const std::shared_ptr<c10::SafePyObject>& state,
    size_t size,
    int device,
    cudaStream_t stream) {
  if (!Py_IsInitialized() || Py_IsFinalizing()) {
    return nullptr;
  }
  py::gil_scoped_acquire gil;
  py::object result =
      py::reinterpret_borrow<py::object>(getPythonAllocatorCallback(state, 0))(
          size, device, reinterpret_cast<uintptr_t>(stream));
  if (result.is_none()) {
    return nullptr;
  }
  auto address = result.cast<uintptr_t>();
  return reinterpret_cast<void*>(address);
}

void callPythonDeallocator(
    const std::shared_ptr<c10::SafePyObject>& state,
    void* ptr,
    size_t size,
    int device,
    cudaStream_t stream) noexcept {
  if (!Py_IsInitialized() || Py_IsFinalizing()) {
    // The allocation is intentionally leaked. It is unsafe to enter Python
    // once interpreter finalization has begun.
    return;
  }
  const auto warn_failure = [&](const char* message) {
    TORCH_WARN(
        "Python MemPool free callback failed for pointer ",
        ptr,
        " (size ",
        size,
        ", device ",
        device,
        "): ",
        message);
  };
  try {
    py::gil_scoped_acquire gil;
    try {
      py::reinterpret_borrow<py::object>(getPythonAllocatorCallback(state, 1))(
          reinterpret_cast<uintptr_t>(ptr),
          size,
          device,
          reinterpret_cast<uintptr_t>(stream));
    } catch (const std::exception& e) {
      // Report the Python error while the GIL is still held, but do not let a
      // cleanup callback throw through allocator teardown.
      warn_failure(e.what());
    } catch (...) {
      warn_failure("unknown exception");
    }
  } catch (const std::exception& e) {
    warn_failure(e.what());
  } catch (...) {
    warn_failure("unknown exception");
  }
}

} // namespace

static void registerCudaPluggableAllocator(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();

  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      c10::cuda::CUDACachingAllocator::CUDAAllocator,
      std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>>(
      m, "_cuda_CUDAAllocator");
  m.def("_cuda_getAllocator", []() {
    return py::cast(torch::cuda::CUDAPluggableAllocator::getCurrentAllocator());
  });

  m.def(
      "_cuda_changeCurrentAllocator",
      [](const std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>&
             allocator) {
        torch::cuda::CUDAPluggableAllocator::changeCurrentAllocator(allocator);
      });
  py::class_<
      torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator,
      c10::cuda::CUDACachingAllocator::CUDAAllocator,
      std::shared_ptr<
          torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator>>(
      m, "_CUDAPluggableAllocator")
      .def(
          "set_init_fn",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(int);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_init_fn(func);
          })
      .def(
          "set_reset_fn",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void();
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_reset_fn(func);
          })
      .def(
          "set_memory_fraction_fn",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(double, int);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_memory_fraction_fn(func);
          })
      .def(
          "set_base_alloc_fn",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void*(void*, size_t*);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_base_alloc_fn(func);
          })
      .def(
          "set_record_stream_fn",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(void*, cudaStream_t);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_record_stream_fn(func);
          })
      .def(
          "set_begin_allocate_to_pool",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(
                int, c10::cuda::MempoolId_t, std::function<bool(cudaStream_t)>);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_begin_allocate_to_pool(func);
          })
      .def(
          "set_end_allocate_to_pool_fn",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(int, c10::cuda::MempoolId_t);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_end_allocate_to_pool_fn(func);
          })
      .def(
          "set_release_pool",
          [](torch::cuda::CUDAPluggableAllocator::CUDAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(int, c10::cuda::MempoolId_t);
            std::function<FuncType> func =
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_release_pool(func);
          });
  m.def("_cuda_customAllocator", [](uint64_t malloc_ptr, uint64_t free_ptr) {
    using MallocFuncType = void*(size_t, int, cudaStream_t);
    using FreeFuncType = void(void*, size_t, int, cudaStream_t);
    std::function<MallocFuncType> malloc_fn =
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        reinterpret_cast<MallocFuncType*>(malloc_ptr);
    std::function<FreeFuncType> free_fn =
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        reinterpret_cast<FreeFuncType*>(free_ptr);
    return torch::cuda::CUDAPluggableAllocator::createCustomAllocator(
        malloc_fn, free_fn);
  });
  m.def(
      "_cuda_createPythonAllocator",
      [](py::object alloc_fn, py::object free_fn) {
        TORCH_CHECK(
            PyCallable_Check(alloc_fn.ptr()),
            "alloc_fn must be a Python callable");
        TORCH_CHECK(
            PyCallable_Check(free_fn.ptr()),
            "free_fn must be a Python callable");
        auto callbacks = py::make_tuple(alloc_fn, free_fn);
        auto state = std::make_shared<c10::SafePyObject>(
            callbacks.release().ptr(), getPyInterpreter());
        return torch::cuda::CUDAPluggableAllocator::createCustomAllocator(
            [state](size_t size, int device, cudaStream_t stream) {
              return callPythonAllocator(state, size, device, stream);
            },
            [state](void* ptr, size_t size, int device, cudaStream_t stream) {
              callPythonDeallocator(state, ptr, size, device, stream);
            });
      });

  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      c10::cuda::CUDACachingAllocator::AllocatorState,
      std::shared_ptr<c10::cuda::CUDACachingAllocator::AllocatorState>>(
      m, "_cuda_CUDAAllocator_AllocatorState");

  m.def(
      "_cuda_getCheckpointState",
      [](c10::DeviceIndex device, c10::cuda::MempoolId_t id) {
        return c10::cuda::CUDACachingAllocator::getCheckpointState(device, id);
      });

  m.def("_free_And_Remove_DeleterFn", [](size_t storage_impl_ptr) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    c10::StorageImpl* storage_impl = (c10::StorageImpl*)storage_impl_ptr;
    auto alloc = c10::cuda::CUDACachingAllocator::get();
    auto data_ptr = storage_impl->data_ptr().get();
    bool succeeded = storage_impl->mutable_data_ptr().compare_exchange_deleter(
        alloc->raw_deleter(), c10::detail::deleteNothing);
    TORCH_CHECK(succeeded, "Expected standard deleter");
    c10::cuda::CUDACachingAllocator::raw_delete(data_ptr);
  });

  m.def("_has_Standard_Deleter", [](size_t storage_impl_ptr) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    c10::StorageImpl* storage_impl = (c10::StorageImpl*)storage_impl_ptr;
    auto alloc = c10::cuda::CUDACachingAllocator::get();
    return (storage_impl->data_ptr().get_deleter() == alloc->raw_deleter());
  });

  m.def(
      "_construct_CUDA_Tensor_From_Storage_And_Metadata",
      [](py::dict& metadata, c10::Storage s) {
        auto dtype_arg = metadata["dtype"].ptr();
        auto meta = scalarTypeToTypeMeta(toScalarType(dtype_arg));

        constexpr c10::DispatchKeySet cuda_dks(c10::DispatchKey::CUDA);
        at::Tensor tensor = at::detail::make_tensor_base<c10::TensorImpl>(
            std::move(s), cuda_dks, meta);

        tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
            metadata["size"].cast<std::vector<int64_t>>(),
            metadata["stride"].cast<std::vector<int64_t>>());
        tensor.unsafeGetTensorImpl()->set_storage_offset(
            metadata["storage_offset"].cast<int64_t>());
        return tensor;
      });

  m.def(
      "_cuda_beginAllocateCurrentStreamToPool",
      [](c10::DeviceIndex device, at::cuda::MempoolId_t mempool_id) {
        auto stream = at::cuda::getCurrentCUDAStream(device);
        TORCH_CHECK(stream, "Expected stream capture to be under way");
        c10::cuda::CUDACachingAllocator::beginAllocateToPool(
            device, mempool_id, [stream](cudaStream_t target) {
              return target == stream;
            });
      });

  m.def(
      "_cuda_beginAllocateToPool",
      [](c10::DeviceIndex device, at::cuda::MempoolId_t mempool_id) {
        c10::cuda::CUDACachingAllocator::beginAllocateToPool(
            device, mempool_id, [](cudaStream_t) { return true; });
      });

  m.def(
      "_cuda_restoreExpandableSegment",
      [](c10::DeviceIndex device,
         at::cuda::MempoolId_t mempool_id,
         bool is_small,
         size_t address,
         size_t reserve_size,
         size_t segment_size,
         int handle_type,
         const std::vector<std::pair<size_t, size_t>>& mapped_ranges) {
        auto stream = at::cuda::getCurrentCUDAStream(device);
        c10::cuda::CUDACachingAllocator::restoreExpandableSegment(
            device,
            stream,
            mempool_id,
            is_small,
            address,
            reserve_size,
            segment_size,
            static_cast<c10::cuda::CUDACachingAllocator::
                            Expandable_Segments_Handle_Type>(handle_type),
            mapped_ranges);
      },
      py::arg("device"),
      py::arg("mempool_id"),
      py::arg("is_small"),
      py::arg("address"),
      py::arg("reserve_size"),
      py::arg("segment_size"),
      py::arg("handle_type"),
      py::arg("mapped_ranges"));

  m.def(
      "_cuda_beginAllocateCurrentThreadToPool",
      [](c10::DeviceIndex device,
         at::cuda::MempoolId_t mempool_id,
         bool no_grow) {
        auto tid = std::this_thread::get_id();

        c10::cuda::CUDACachingAllocator::beginAllocateToPool(
            device,
            mempool_id,
            [=](cudaStream_t) {
              auto current_tid = std::this_thread::get_id();
              return current_tid == tid;
            },
            no_grow);
      },
      py::arg("device"),
      py::arg("mempool_id"),
      py::arg("no_grow") = false);

  m.def(
      "_cuda_endAllocateToPool",
      [](c10::DeviceIndex device, at::cuda::MempoolId_t mempool_id) {
        c10::cuda::CUDACachingAllocator::endAllocateToPool(device, mempool_id);
      });

  m.def(
      "_cuda_releasePool",
      [](c10::DeviceIndex device, at::cuda::MempoolId_t mempool_id) {
        c10::cuda::CUDACachingAllocator::releasePool(device, mempool_id);
      });

  m.def(
      "_host_beginAllocateCurrentThreadToPool",
      [](at::cuda::MempoolId_t mempool_id) {
        at::getHostAllocator(at::kCUDA)->begin_allocate_current_thread_to_pool(
            mempool_id);
      },
      py::call_guard<py::gil_scoped_release>());

  m.def(
      "_host_endAllocateCurrentThreadToPool",
      [](at::cuda::MempoolId_t mempool_id) {
        at::getHostAllocator(at::kCUDA)->end_allocate_current_thread_to_pool(
            mempool_id);
      },
      py::call_guard<py::gil_scoped_release>());

  m.def(
      "_cuda_checkPoolLiveAllocations",
      [](c10::DeviceIndex device,
         at::cuda::MempoolId_t mempool_id,
         const py::set& expected_live_allocations,
         bool include_in_flight) {
        std::unordered_set<void*> allocations;
        allocations.reserve(expected_live_allocations.size());
        for (auto& elem : expected_live_allocations) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          allocations.insert(reinterpret_cast<void*>(py::cast<size_t>(elem)));
        }
        return c10::cuda::CUDACachingAllocator::checkPoolLiveAllocations(
            device, mempool_id, allocations, include_in_flight);
      },
      py::arg("device"),
      py::arg("mempool_id"),
      py::arg("expected_live_allocations"),
      py::arg("include_in_flight") = false);

  m.def(
      "_cuda_setCheckpointPoolState",
      [](c10::DeviceIndex device,
         std::shared_ptr<c10::cuda::CUDACachingAllocator::AllocatorState> pps,
         const std::vector<size_t>& stale_storages_ptr,
         const std::vector<size_t>& storages_to_add_deleters_to_ptr = {}) {
        std::unordered_set<c10::StorageImpl*> ptr_set;
        // iterate on std::vector for determinism
        std::vector<c10::StorageImpl*> ptrs;
        for (size_t ptr_int : stale_storages_ptr) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          c10::StorageImpl* ptr = (c10::StorageImpl*)ptr_int;
          if (!ptr_set.contains(ptr)) {
            ptrs.push_back(ptr);
            ptr_set.insert(ptr);
          }
        }
        auto delta = c10::cuda::CUDACachingAllocator::setCheckpointPoolState(
            device, std::move(pps));
        auto& freed_pointers = delta.ptrs_freed;

        std::unordered_set<void*> allocd_set;
        for (auto& data_ptr : delta.dataptrs_allocd) {
          allocd_set.insert(data_ptr.get());
        }
        std::unordered_set<void*> freed_pointer_set;
        size_t definite_freed_count = 0;
        for (void* ptr : freed_pointers) {
          if (!allocd_set.contains(ptr)) {
            definite_freed_count += 1;
          }
          freed_pointer_set.insert(ptr);
        }
        // that block has already been freed,
        // so even those this will error, so too will the allocator
        // when the corresponding tensor dies because there is no
        // live tensor corresponding to it
        TORCH_CHECK(
            ptr_set.size() >= definite_freed_count,
            "Any stale tensors which are being manually freed"
            " must be passed to set checkpoint");

        removeStorageDeleterFns(ptrs, freed_pointer_set);
        std::vector<c10::StorageImpl*> storages_to_add_deleters_to;
        storages_to_add_deleters_to.reserve(
            storages_to_add_deleters_to_ptr.size());
        for (size_t ptr_int : storages_to_add_deleters_to_ptr) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          storages_to_add_deleters_to.push_back((c10::StorageImpl*)ptr_int);
        }

        addStorageDeleterFns(storages_to_add_deleters_to, delta);
      });

  // Batched liveness for torch._inductor.cudagraph_trees._sync_pool_view.
  // `entries` is a list of (outputs_weakrefs, index, data_ptr, cached_outputs,
  // liveness_check_state) tuples. Applies StorageWeakRefWrapper.expired(),
  // including the cached-output check_refcount and its stale-grad_fn detach,
  // to each outputs_weakrefs[index]. A detach can free outputs checked earlier
  // in the pass, so like the tree's own sweeps this rescans while one happened.
  // Returns (dead, slow): indices of dead entries, and of entries in an
  // unexpected state, which the caller checks in Python.
  m.def("_cuda_cudagraphDeadOutputs", [](const py::list& entries) {
    static PyObject* extra_ref_check_s =
        PyUnicode_InternFromString("extra_ref_check");
    static PyObject* ref_s = PyUnicode_InternFromString("ref");
    static PyObject* cdata_s = PyUnicode_InternFromString("cdata");
    static PyObject* detached_s = PyUnicode_InternFromString("detached");
    const Py_ssize_t n = PyList_GET_SIZE(entries.ptr());
    std::vector<char> verdict(n, 0); // 0 live, 1 dead, 2 slow
    for (Py_ssize_t pass = 0; pass <= n; ++pass) {
      bool detached = false;
      for (Py_ssize_t k = 0; k < n; ++k) {
        if (verdict[k] != 0) {
          continue; // dead stays dead; slow is decided by the caller
        }
        PyObject* entry = PyList_GET_ITEM(entries.ptr(), k);
        PyObject* weakrefs = PyTuple_GET_ITEM(entry, 0);
        const Py_ssize_t i = PyLong_AsSsize_t(PyTuple_GET_ITEM(entry, 1));
        if (i < 0 || i >= PyList_GET_SIZE(weakrefs)) {
          verdict[k] = 2;
          continue;
        }
        PyObject* wrapper = PyList_GET_ITEM(weakrefs, i);
        if (wrapper == Py_None) {
          verdict[k] = 1;
          continue;
        }
        auto extra = py::reinterpret_steal<py::object>(
            PyObject_GetAttr(wrapper, extra_ref_check_s));
        auto ref =
            py::reinterpret_steal<py::object>(PyObject_GetAttr(wrapper, ref_s));
        if (!extra || !ref) {
          throw py::error_already_set();
        }
        auto cdata = py::reinterpret_steal<py::object>(
            PyObject_GetAttr(ref.ptr(), cdata_s));
        if (!cdata) {
          throw py::error_already_set();
        }
        auto* storage =
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            static_cast<c10::StorageImpl*>(PyLong_AsVoidPtr(cdata.ptr()));
        if (extra.ptr() == Py_None) {
          if (c10::raw::intrusive_ptr::use_count(storage) == 0) {
            verdict[k] = 1;
          }
          continue;
        }
        PyObject* cached_outputs = PyTuple_GET_ITEM(entry, 3);
        if (i >= PyList_GET_SIZE(cached_outputs)) {
          verdict[k] = 2;
          continue;
        }
        PyObject* cached = PyList_GET_ITEM(cached_outputs, i);
        if (!THPVariable_Check(cached)) {
          verdict[k] = 2;
          continue;
        }
        const at::Tensor& tensor = THPVariable_Unpack(cached);
        // Held only by cached_outputs: sys.getrefcount() == 2 in
        // check_refcount.
        const bool cache_only = Py_REFCNT(cached) == 1;
        if (cache_only && tensor.use_count() == 1 && tensor.grad_fn()) {
          // check_refcount: no one else holds the tensor, so drop the stale
          // grad_fn, which may pin other outputs through its SavedVariables.
          tensor.detach_();
          PyObject* state = PyTuple_GET_ITEM(entry, 4);
          if (PyObject_SetAttr(state, detached_s, Py_True) != 0) {
            throw py::error_already_set();
          }
          detached = true;
        }
        if (tensor.use_count() > 1 || !cache_only) {
          continue; // live
        }
        const size_t storage_uses = c10::raw::intrusive_ptr::use_count(storage);
        if (storage_uses < 2) {
          verdict[k] = 2;
        } else if (storage_uses == 2) {
          verdict[k] = 1;
        }
      }
      if (!detached) {
        break;
      }
    }
    py::list dead;
    py::list slow;
    for (Py_ssize_t k = 0; k < n; ++k) {
      if (verdict[k] == 1) {
        dead.append(k);
      } else if (verdict[k] == 2) {
        slow.append(k);
      }
    }
    return py::make_tuple(dead, slow);
  });

  // Starts a borrow scope on this thread: while borrowing is on, its
  // allocations on the tree's stream take the tree's pool's free blocks, and
  // one that finds none is allocated normally (beginAllocateToPool with
  // no_grow). The pool's blocks were allocated on the tree's stream, so only
  // regions running on it can borrow. Returns false, doing nothing, if the
  // current stream isn't the tree's or allocations are already routed to the
  // pool.
  m.def(
      "_cuda_borrowBegin",
      [](c10::DeviceIndex device,
         at::cuda::MempoolId_t pool,
         uintptr_t tree_stream_ptr) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        const auto stream = reinterpret_cast<cudaStream_t>(tree_stream_ptr);
        if (at::cuda::getCurrentCUDAStream(device).stream() != stream) {
          return false;
        }
        // With TORCH_CUBLAS_WORKSPACE_CACHE, cuBLAS keeps its workspaces per
        // (handle, stream) for good; create them outside the borrow so a
        // borrowed op can't be their first user.
        if (at::cuda::isCUDABlasWorkspaceCachingEnabled()) {
          at::cuda::getCurrentCUDABlasHandle();
          at::cuda::getCUDABlasLtWorkspace();
        }
        const auto tid = std::this_thread::get_id();
        try {
          c10::cuda::CUDACachingAllocator::beginAllocateToPool(
              device,
              pool,
              [stream, tid](cudaStream_t target) {
                return target == stream && borrow_depth > 0 &&
                    std::this_thread::get_id() == tid;
              },
              /*no_grow=*/true);
        } catch (const c10::Error&) {
          // Allocations are already routed to the pool: don't borrow.
          return false;
        }
        return true;
      });

  // Ends the borrow scope _cuda_borrowBegin started. Given the data ptrs of
  // the blocks the pool should hold, also returns whether its allocated blocks
  // are exactly those, i.e. nothing allocated inside outlived the scope.
  m.def(
      "_cuda_borrowEnd",
      [](c10::DeviceIndex device,
         at::cuda::MempoolId_t pool,
         uintptr_t tree_stream_ptr,
         const py::object& expected_live) {
        auto release = c10::make_scope_exit([&]() {
          c10::cuda::CUDACachingAllocator::releasePool(device, pool);
        });
        c10::cuda::CUDACachingAllocator::endAllocateToPool(device, pool);
        if (expected_live.is_none()) {
          return true;
        }
        std::unordered_set<void*> expected;
        for (auto& ptr : expected_live.cast<py::set>()) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          expected.insert(reinterpret_cast<void*>(py::cast<size_t>(ptr)));
        }
        if (c10::cuda::CUDACachingAllocator::checkPoolLiveAllocations(
                device, pool, expected, /*include_in_flight=*/true)) {
          return true;
        }
        // A cuBLAS workspace an op first cached inside the scope is borrowed.
        at::cuda::clearCublasWorkspacesForStream(
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            reinterpret_cast<cudaStream_t>(tree_stream_ptr));
        return c10::cuda::CUDACachingAllocator::checkPoolLiveAllocations(
            device, pool, expected, /*include_in_flight=*/true);
      });
}

static void bindGetDeviceProperties(PyObject* module) {
  // Add method to torch.cuda
  auto m = py::handle(module).cast<py::module>();
  m.def(
      "_get_device_properties",
      [](c10::DeviceIndex device) -> cudaDeviceProp* {
        return at::cuda::getDeviceProperties(device);
      },
      py::return_value_policy::reference);
}

// Callback for python part. Used for additional initialization of python
// classes
static PyObject* THCPModule_initExtension(PyObject* self, PyObject* noargs) {
#if C10_ASAN_ENABLED
  TORCH_WARN(
      "torch.cuda: your pytorch binary has address sanitizer (asan) built in, "
      "asan is currently not compatible with torch.cuda module, "
      "you might get unexpected behavior (eg. out of memory, crash, etc.), "
      "please rebuild pytorch without asan if you need to use this module");
#endif
  HANDLE_TH_ERRORS
  TORCH_INTERNAL_ASSERT(!torch::utils::is_device_in_bad_fork(at::kCUDA));
  torch::utils::register_fork_handler_for_device_init(at::kCUDA);
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);

  auto m = THPObjectPtr(PyImport_ImportModule("torch.cuda"));
  TORCH_CHECK_PYTHON(m);

  auto set_module_attr = [&](const char* name, PyObject* v) {
    // PyObject_SetAttrString doesn't steal reference. So no need to incref.
    TORCH_CHECK_PYTHON(PyObject_SetAttrString(m, name, v) >= 0);
  };

  auto num_gpus = c10::cuda::device_count();
  auto default_cuda_generators = PyTuple_New(static_cast<Py_ssize_t>(num_gpus));
  for (const auto i : c10::irange(num_gpus)) {
    auto cast_gen = THPGenerator_initDefaultGenerator(
        at::cuda::detail::getDefaultCUDAGenerator(i));
    // This reference is meant to be given away, so no need to incref here.
    PyTuple_SetItem(default_cuda_generators, i, cast_gen);
  }
  set_module_attr("default_generators", default_cuda_generators);
  bindGetDeviceProperties(m);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getCurrentBlasHandle_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  // On CUDA, internal ATen operations restore this public handle to cuBLAS's
  // default workspace before releasing their eager workspace allocations. On
  // ROCm they use separate handles. Creating a ROCm public handle allocates
  // from the caching allocator, whose OOM observers may need the GIL.
  cublasHandle_t handle = nullptr;
  {
    pybind11::gil_scoped_release no_gil;
    handle = at::cuda::getCurrentCUDABlasHandle();
  }
  return PyLong_FromVoidPtr(handle);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_getCurrentSolverHandle_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  void* handle = at::native::getCurrentCUDASolverDnHandleLazy();
  return PyLong_FromVoidPtr(handle);
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_clearBlasWorkspaces_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::cuda::clearCublasWorkspaces();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_getCublasWorkspaceSize(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packUInt64(at::cuda::getChosenWorkspaceSize());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_setCublasWorkspaceSize(
    PyObject* self,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "set cublas workspace size expects an int, but got ",
      THPUtils_typename(arg));
  int64_t size = THPUtils_unpackLong(arg);
  TORCH_CHECK(
      size >= 0, "cublas workspace size must be non-negative, got ", size);
  at::cuda::setChosenWorkspaceSize(static_cast<size_t>(size));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_getCublasLtWorkspaceSize(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packUInt64(at::cuda::getCUDABlasLtWorkspaceSize());
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_setCublasLtWorkspaceSize(
    PyObject* self,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "set cublaslt workspace size expects an int, but got ",
      THPUtils_typename(arg));
  int64_t size = THPUtils_unpackLong(arg);
  TORCH_CHECK(
      size >= 0, "cublaslt workspace size must be non-negative, got ", size);
  at::cuda::setCUDABlasLtWorkspaceSize(static_cast<size_t>(size));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_resetCublasWorkspaceSize(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::cuda::resetChosenWorkspaceSize();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_resetCublasLtWorkspaceSize(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::cuda::resetCUDABlasLtWorkspaceSize();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_cudnnClearDropoutState_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
#if defined(USE_ROCM)
  // On ROCm, RNNs dispatch to MIOpen, which caches per-device dropout state
  // buffers separate from the cuDNN path.
  at::native::_miopen_clear_dropout_state();
#endif
  at::native::_cudnn_clear_dropout_state();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_rocm_is_backward_pass(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
#if USE_ROCM
  if (at::ROCmBackwardPassGuard::is_backward_pass()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
#else
  Py_RETURN_FALSE;
#endif
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_enable(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cuda_tunableop_enable expects a bool, but got ",
      THPUtils_typename(arg));
  at::cuda::tunable::getTuningContext()->EnableTunableOp(
      THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_cuda_tunableop_is_managed(
    PyObject* /* self */,
    PyObject* /* noarg */) {
  HANDLE_TH_ERRORS
  if (at::IsManagedTunableOp()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_is_enabled(
    PyObject* _unused,
    PyObject* noarg) {
  HANDLE_TH_ERRORS
  if (at::cuda::tunable::getTuningContext()->IsTunableOpEnabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_tuning_enable(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cuda_tunableop_tuning_enable expects a bool, but got ",
      THPUtils_typename(arg));
  at::cuda::tunable::getTuningContext()->EnableTuning(THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_tuning_is_enabled(
    PyObject* _unused,
    PyObject* noarg) {
  HANDLE_TH_ERRORS
  if (at::cuda::tunable::getTuningContext()->IsTuningEnabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_record_untuned_enable(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cuda_record_untuned_enable expects a bool, but got ",
      THPUtils_typename(arg));
  at::cuda::tunable::getTuningContext()->EnableRecordUntuned(
      THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_record_untuned_is_enabled(
    PyObject* _unused,
    PyObject* noarg) {
  HANDLE_TH_ERRORS
  if (at::cuda::tunable::getTuningContext()->IsRecordUntunedEnabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_wildcard_fallback_enable(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cuda_tunableop_wildcard_fallback_enable expects a bool, but got ",
      THPUtils_typename(arg));
  at::cuda::tunable::getTuningContext()->EnableWildcardFallback(
      THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_wildcard_fallback_is_enabled(
    PyObject* _unused,
    PyObject* noarg) {
  HANDLE_TH_ERRORS
  if (at::cuda::tunable::getTuningContext()->IsWildcardFallbackEnabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_cuda_tunableop_nearest_match_enable(
    PyObject* /* unused */,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cuda_tunableop_nearest_match_enable expects a bool, but got ",
      THPUtils_typename(arg));
  at::cuda::tunable::getTuningContext()->EnableNearestMatch(
      THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_cuda_tunableop_nearest_match_is_enabled(
    PyObject* /* unused */,
    PyObject* /* noarg */) {
  HANDLE_TH_ERRORS
  if (at::cuda::tunable::getTuningContext()->IsNearestMatchEnabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_cuda_tunableop_record_borrowed_enable(
    PyObject* /* unused */,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "cuda_tunableop_record_borrowed_enable expects a bool, but got ",
      THPUtils_typename(arg));
  at::cuda::tunable::getTuningContext()->EnableRecordBorrowed(
      THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_cuda_tunableop_record_borrowed_is_enabled(
    PyObject* /* unused */,
    PyObject* /* noarg */) {
  HANDLE_TH_ERRORS
  if (at::cuda::tunable::getTuningContext()->IsRecordBorrowedEnabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_set_max_tuning_duration(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "cuda_tunableop_set_max_tuning_duration expects an int, but got ",
      THPUtils_typename(arg));
  auto duration = static_cast<int>(THPUtils_unpackLong(arg));
  at::cuda::tunable::getTuningContext()->SetMaxTuningDurationMs(duration);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_max_tuning_duration(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt32(
      at::cuda::tunable::getTuningContext()->GetMaxTuningDurationMs());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_set_max_tuning_iterations(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "cuda_tunableop_set_max_tuning_iterations expects an int, but got ",
      THPUtils_typename(arg));
  auto iterations = static_cast<int>(THPUtils_unpackLong(arg));
  at::cuda::tunable::getTuningContext()->SetMaxTuningIterations(iterations);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_max_tuning_iterations(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt32(
      at::cuda::tunable::getTuningContext()->GetMaxTuningIterations());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_set_cublaslt_requested_algo_count(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "cuda_tunableop_set_cublaslt_requested_algo_count expects an int, but got ",
      THPUtils_typename(arg));
  auto count = static_cast<int>(THPUtils_unpackLong(arg));
  at::cuda::tunable::getTuningContext()->SetCublasLtRequestedAlgoCount(count);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_cublaslt_requested_algo_count(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt32(
      at::cuda::tunable::getTuningContext()->GetCublasLtRequestedAlgoCount());
  END_HANDLE_TH_ERRORS
}

namespace {

constexpr const char* kTunableDynamicDimsGuardCapsuleName =
    "at::cuda::tunable::TunableDynamicDimsGuard";

// Renaming a capsule to this is what marks it consumed: both a second pop and
// the GC destructor test PyCapsule_IsValid against the name above, so neither
// can reach the pointer afterwards. PyCapsule_SetName does not copy, so this
// must outlive every capsule -- hence a literal with static storage duration.
constexpr const char* kConsumedTunableDynamicDimsGuardCapsuleName =
    "at::cuda::tunable::TunableDynamicDimsGuard[popped]";

void THCPModule_cuda_tunableop_dynamic_dims_mask_capsule_destructor(
    PyObject* capsule) {
  if (!PyCapsule_IsValid(capsule, kTunableDynamicDimsGuardCapsuleName)) {
    return;
  }
  auto* guard = static_cast<at::cuda::tunable::TunableDynamicDimsGuard*>(
      PyCapsule_GetPointer(capsule, kTunableDynamicDimsGuardCapsuleName));
  delete guard;
}

} // namespace

PyObject* THCPModule_cuda_tunableop_push_dynamic_dims_mask(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "cuda_tunableop_push_dynamic_dims_mask expects an int, but got ",
      THPUtils_typename(arg));
  // Pack the four dim flags (M/N/K/BATCH) into the low 4 bits on the Python
  // side, push as a single mask value here. See torch.cuda.tunable
  // .dynamic_dims_mask context manager for the high-level wrapper.
  const auto raw_bits = THPUtils_unpackLong(arg);
  TORCH_CHECK(
      raw_bits >= 0 && raw_bits <= 0xF,
      "cuda_tunableop_push_dynamic_dims_mask expects a mask in [0, 0xF] "
      "(low 4 bits = M|N|K|BATCH), but got ",
      raw_bits);
  auto bits = static_cast<uint8_t>(raw_bits);
  at::cuda::tunable::TunableDynamicDimsGuard* guard =
      new at::cuda::tunable::TunableDynamicDimsGuard(
          at::cuda::tunable::DynamicDimsMask{bits});
  // Returning the heap-owned guard pointer as a PyCapsule so the Python side
  // owns its lifetime; pop_dynamic_dims_mask takes the same capsule and
  // deletes it, which runs the dtor and pops the TLS stack.
  PyObject* capsule = PyCapsule_New(
      static_cast<void*>(guard),
      kTunableDynamicDimsGuardCapsuleName,
      THCPModule_cuda_tunableop_dynamic_dims_mask_capsule_destructor);
  if (capsule == nullptr) {
    delete guard;
    if (!PyErr_Occurred()) {
      PyErr_SetString(
          PyExc_RuntimeError,
          "Failed to create TunableDynamicDimsGuard capsule.");
    }
  }
  return capsule;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_pop_dynamic_dims_mask(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      PyCapsule_IsValid(arg, kTunableDynamicDimsGuardCapsuleName),
      "cuda_tunableop_pop_dynamic_dims_mask expects a valid, unconsumed "
      "TunableDynamicDimsGuard capsule");
  auto* guard = static_cast<at::cuda::tunable::TunableDynamicDimsGuard*>(
      PyCapsule_GetPointer(arg, kTunableDynamicDimsGuardCapsuleName));
  // Consume the capsule before freeing what it points at, so there is no
  // window in which the original name still resolves to a dangling pointer.
  // PyCapsule_SetPointer rejects nullptr, so renaming is how the capsule is
  // invalidated. On failure, leave the capsule intact and let its destructor
  // free the guard rather than risk a double free.
  TORCH_CHECK(
      PyCapsule_SetName(arg, kConsumedTunableDynamicDimsGuardCapsuleName) == 0,
      "failed to mark TunableDynamicDimsGuard capsule as consumed");
  // Belt and braces: the rename alone already makes the destructor a no-op,
  // so a failure here cannot resurrect the freed pointer.
  PyCapsule_SetDestructor(arg, nullptr);
  delete guard;
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_clear_all(
    PyObject* _unused,
    PyObject* noarg) {
  HANDLE_TH_ERRORS
  at::cuda::tunable::getTuningContext()->GetTuningResultsManager().ClearAll();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_set_filename(
    PyObject* _unused,
    PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* obj_str = nullptr;
  PyObject* obj_ord = nullptr;
  if (!PyArg_ParseTuple(args, "O|O", &obj_str, &obj_ord)) {
  }
  TORCH_CHECK(
      THPUtils_checkString(obj_str),
      "cuda_tunableop_set_filename expects a string, but got ",
      THPUtils_typename(obj_str));
  auto filename = THPUtils_unpackString(obj_str);
  bool dev = false;
  if (obj_ord) {
    TORCH_CHECK(
        THPUtils_checkBool(obj_ord),
        "cuda_tunableop_set_filename expects a bool, but got ",
        THPUtils_typename(obj_ord));
    dev = THPUtils_unpackBool(obj_ord);
  }
  at::cuda::tunable::getTuningContext()->SetFilename(filename, dev);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_filename(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packString(
      at::cuda::tunable::getTuningContext()->GetFilename());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_read_file(
    PyObject* _unused,
    PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* str = nullptr;
  bool success = false;
  if (!PyArg_ParseTuple(args, "|O", &str)) {
  }
  if (at::IsManagedTunableOp()) {
    TORCH_WARN_ONCE(
        "torch.cuda.tunable.read_file has no effect on managed calls; "
        "they use the table bound to each call.");
  }
  if (str) {
    TORCH_CHECK(
        THPUtils_checkString(str),
        "cuda_tunableop_read_file expects a string, but got ",
        THPUtils_typename(str));
    auto filename = THPUtils_unpackString(str);
    success = at::cuda::tunable::getTuningContext()->ReadFile(filename);
  } else {
    success = at::cuda::tunable::getTuningContext()->ReadFile();
  }
  if (success) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_results(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto results =
      at::cuda::tunable::getTuningContext()->GetTuningResultsManager().Dump();
  size_t result_size = 0;
  for (const auto& [op_sig, kernelmap] : results) {
    result_size += kernelmap.size();
  }
  THPObjectPtr outer_tuple(PyTuple_New(static_cast<Py_ssize_t>(result_size)));
  TORCH_CHECK_PYTHON(outer_tuple);
  size_t result_index = 0;
  for (const auto& [op_sig, kernelmap] : results) {
    for (const auto& [param_sig, result] : kernelmap) {
      THPObjectPtr inner_tuple(PyTuple_New(4));
      TORCH_CHECK_PYTHON(inner_tuple);
      PyObject* obj_op_sig = THPUtils_packString(op_sig);
      TORCH_CHECK_PYTHON(obj_op_sig);
      PyObject* obj_param_sig = THPUtils_packString(param_sig);
      TORCH_CHECK_PYTHON(obj_param_sig);
      PyObject* obj_result_key = THPUtils_packString(result.GetKey());
      TORCH_CHECK_PYTHON(obj_result_key);
      PyObject* obj_result_time = PyFloat_FromDouble(result.GetTime());
      TORCH_CHECK_PYTHON(obj_result_time);
      PyTuple_SET_ITEM(inner_tuple.get(), 0, obj_op_sig);
      PyTuple_SET_ITEM(inner_tuple.get(), 1, obj_param_sig);
      PyTuple_SET_ITEM(inner_tuple.get(), 2, obj_result_key);
      PyTuple_SET_ITEM(inner_tuple.get(), 3, obj_result_time);
      PyTuple_SET_ITEM(
          outer_tuple.get(), result_index++, inner_tuple.release());
    }
  }
  return outer_tuple.release();
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_validators(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  auto validators = at::cuda::tunable::getTuningContext()
                        ->GetTuningResultsValidator()
                        .GetAllValidators();
  THPObjectPtr outer_tuple(
      PyTuple_New(static_cast<Py_ssize_t>(validators.size())));
  TORCH_CHECK_PYTHON(outer_tuple);
  size_t validator_index = 0;
  for (const auto& [key, val] : validators) {
    THPObjectPtr inner_tuple(PyTuple_New(2));
    TORCH_CHECK_PYTHON(inner_tuple);
    PyObject* obj_key = THPUtils_packString(key);
    TORCH_CHECK_PYTHON(obj_key);
    PyObject* obj_val = THPUtils_packString(val);
    TORCH_CHECK_PYTHON(obj_val);
    PyTuple_SET_ITEM(inner_tuple.get(), 0, obj_key);
    PyTuple_SET_ITEM(inner_tuple.get(), 1, obj_val);
    PyTuple_SET_ITEM(
        outer_tuple.get(), validator_index++, inner_tuple.release());
  }
  return outer_tuple.release();
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_set_rotating_buffer_size(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "cuda_tunableop_set_rotating_buffer_size expects an int, but got ",
      THPUtils_typename(arg));
  auto buffer_size = static_cast<int>(THPUtils_unpackLong(arg));
  at::cuda::tunable::getTuningContext()->SetRotatingBufferSize(buffer_size);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_get_rotating_buffer_size(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt32(
      at::cuda::tunable::getTuningContext()->GetRotatingBufferSize());
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_cuda_tunableop_set_numerical_check_tolerances(
    PyObject* unused,
    PyObject* args) {
  HANDLE_TH_ERRORS

  PyObject* enabled_obj;
  PyObject* atol_obj = NULL;
  PyObject* rtol_obj = NULL;

  // Parse: required bool, optional float, optional float
  if (!PyArg_ParseTuple(args, "O|OO", &enabled_obj, &atol_obj, &rtol_obj)) {
    TORCH_CHECK(
        false,
        "cuda_tunableop_set_numerical_check_tolerances expects (bool[, float[, float]])");
  }

  TORCH_CHECK(
      PyBool_Check(enabled_obj),
      "First argument must be a boolean, got ",
      THPUtils_typename(enabled_obj));

  bool enabled = THPUtils_unpackBool(enabled_obj);

  double atol = 1e-5;
  double rtol = 1e-5;

  if (atol_obj != NULL) {
    TORCH_CHECK(
        PyFloat_Check(atol_obj),
        "Second argument (atol) must be a float, got ",
        THPUtils_typename(atol_obj));

    atol = PyFloat_AsDouble(atol_obj);
  }

  if (rtol_obj != NULL) {
    TORCH_CHECK(
        PyFloat_Check(rtol_obj),
        "Third argument (rtol) must be a float, got ",
        THPUtils_typename(rtol_obj));

    rtol = PyFloat_AsDouble(rtol_obj);
  }

  TORCH_CHECK(
      atol > 0.0 && rtol > 0.0,
      "Numerical check tolerances must be positive. Got atol=",
      atol,
      ", rtol=",
      rtol);

  at::cuda::tunable::getTuningContext()->SetNumericalCheckConfig(
      enabled, atol, rtol);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_isCurrentStreamCapturing_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  // If there's no cuda context, at::cuda::currentStreamCaptureStatus returns
  // CaptureStatus::None without initializing a context.
  if (at::cuda::currentStreamCaptureStatus() == at::cuda::CaptureStatus::None) {
    Py_RETURN_FALSE;
  } else {
    Py_RETURN_TRUE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_setBenchmarkLimitCuDNN(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "set_benchmark_limit_cudnn expects an int, "
      "but got ",
      THPUtils_typename(arg));
#if defined(USE_ROCM)
  TORCH_WARN_ONCE(
      "cuDNN Benchmark limit is not supported in MIOpen and will have no effect.");
#endif
  auto benchmark_limit = static_cast<int>(THPUtils_unpackLong(arg));
  at::globalContext().setBenchmarkLimitCuDNN(benchmark_limit);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_benchmarkLimitCuDNN(PyObject* _unused, PyObject* noargs) {
  return THPUtils_packInt32(at::globalContext().benchmarkLimitCuDNN());
}

static void initCudaMethodBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();
  m.def(
      "_cuda_getStreamFromExternal",
      [](uintptr_t data_ptr, c10::DeviceIndex device_index) {
        cudaStream_t ext_stream =
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            reinterpret_cast<cudaStream_t>(reinterpret_cast<void*>(data_ptr));
        at::cuda::CUDAStream stream =
            c10::cuda::getStreamFromExternal(ext_stream, device_index);
        return std::make_tuple(
            stream.id(), stream.device_index(), stream.device_type());
      });
}

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static struct PyMethodDef _THCPModule_methods[] = {
    {.ml_name = "_cuda_init",
     .ml_meth = THCPModule_initExtension,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_setDevice",
     .ml_meth = THCPModule_setDevice_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_exchangeDevice",
     .ml_meth = THCPModule_exchangeDevice,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_maybeExchangeDevice",
     .ml_meth = THCPModule_maybeExchangeDevice,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getDevice",
     .ml_meth = THCPModule_getDevice_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getDeviceCount",
     .ml_meth = THCPModule_getDeviceCount_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_canDeviceAccessPeer",
     .ml_meth = THCPModule_canDeviceAccessPeer_wrap,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getArchFlags",
     .ml_meth = THCPModule_getArchFlags,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_isInBadFork",
     .ml_meth = THCPModule_isInBadFork,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCurrentStream",
     .ml_meth = THCPModule_getCurrentStream_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCurrentRawStream",
     .ml_meth = THCPModule_getCurrentStream_raw,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getDefaultStream",
     .ml_meth = THCPModule_getDefaultStream_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCurrentBlasHandle",
     .ml_meth = THCPModule_getCurrentBlasHandle_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCurrentSolverHandle",
     .ml_meth = THCPModule_getCurrentSolverHandle_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_clearCublasWorkspaces",
     .ml_meth = THCPModule_clearBlasWorkspaces_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCublasWorkspaceSize",
     .ml_meth = THCPModule_getCublasWorkspaceSize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_setCublasWorkspaceSize",
     .ml_meth = THCPModule_setCublasWorkspaceSize,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCublasLtWorkspaceSize",
     .ml_meth = THCPModule_getCublasLtWorkspaceSize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_setCublasLtWorkspaceSize",
     .ml_meth = THCPModule_setCublasLtWorkspaceSize,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_resetCublasWorkspaceSize",
     .ml_meth = THCPModule_resetCublasWorkspaceSize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_resetCublasLtWorkspaceSize",
     .ml_meth = THCPModule_resetCublasLtWorkspaceSize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cudnn_clear_dropout_state",
     .ml_meth = THCPModule_cudnnClearDropoutState_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_isCurrentStreamCapturing",
     .ml_meth = THCPModule_isCurrentStreamCapturing_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_setStream",
     .ml_meth = castPyCFunctionWithKeywords(THCPModule_setStream_wrap),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_borrowEmptyStrided",
     .ml_meth = castPyCFunctionFast(THCPModule_borrowEmptyStrided),
     .ml_flags = METH_FASTCALL,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_borrowEnter",
     .ml_meth = THCPModule_borrowEnter,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_borrowExit",
     .ml_meth = THCPModule_borrowExit,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getCompiledVersion",
     .ml_meth = THCPModule_getCompiledVersion,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getHipblasltVersion",
     .ml_meth = THCPModule_getHipblasltVersion,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_hasPrimaryContext",
     .ml_meth = THCPModule_hasPrimaryContext,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getMemoryFraction",
     .ml_meth = THCPModule_getMemoryFraction,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_setMemoryFraction",
     .ml_meth = THCPModule_setMemoryFraction,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_emptyCache",
     .ml_meth = THCPModule_emptyCache,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_memoryStats",
     .ml_meth = THCPModule_memoryStats,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_resetAccumulatedMemoryStats",
     .ml_meth = THCPModule_resetAccumulatedMemoryStats,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_resetPeakMemoryStats",
     .ml_meth = THCPModule_resetPeakMemoryStats,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_memorySnapshot",
     .ml_meth = THCPModule_memorySnapshot,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_allocationTraceback",
     .ml_meth = THCPModule_allocationTraceback,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_attach_out_of_memory_observer",
     .ml_meth = THCPModule_attachOutOfMemoryObserver,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_hostMemoryStats",
     .ml_meth = THCPModule_hostMemoryStats,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_resetAccumulatedHostMemoryStats",
     .ml_meth = THCPModule_resetAccumulatedHostMemoryStats,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_resetPeakHostMemoryStats",
     .ml_meth = THCPModule_resetPeakHostMemoryStats,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_cudaHostAllocator",
     .ml_meth = THCPModule_cudaHostAllocator,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_host_emptyCache",
     .ml_meth = THCPModule_hostEmptyCache,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_cudaCachingAllocator_raw_alloc",
     .ml_meth = THCPModule_cudaCachingAllocator_raw_alloc,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_cudaCachingAllocator_raw_delete",
     .ml_meth = THCPModule_cudaCachingAllocator_raw_delete,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_cudaCachingAllocator_enable",
     .ml_meth = THCPModule_cudaCachingAllocator_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_cudaCachingAllocator_is_enabled",
     .ml_meth = THCPModule_cudaCachingAllocator_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_getAllocatorBackend",
     .ml_meth = THCPModule_getAllocatorBackend,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_synchronize",
     .ml_meth = THCPModule_cudaSynchronize,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_ipc_collect",
     .ml_meth = THCPModule_cudaIPCCollect,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_sleep",
     .ml_meth = THCPModule_cudaSleep,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_set_sync_debug_mode",
     .ml_meth = THCPModule_cudaSetSyncDebugMode,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_get_sync_debug_mode",
     .ml_meth = THCPModule_cudaGetSyncDebugMode,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_jiterator_compile_and_launch_kernel",
     .ml_meth = THCPModule_cudaJiteratorCompileAndLaunchKernel,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_get_cudnn_benchmark_limit",
     .ml_meth = THCPModule_benchmarkLimitCuDNN,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_set_cudnn_benchmark_limit",
     .ml_meth = THCPModule_setBenchmarkLimitCuDNN,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
#ifdef USE_NCCL
    {.ml_name = "_nccl_version",
     .ml_meth = THCPModule_nccl_version,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_version_suffix",
     .ml_meth = THCPModule_nccl_version_suffix,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_unique_id",
     .ml_meth = THCPModule_nccl_unique_id,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_init_rank",
     .ml_meth = THCPModule_nccl_init_rank,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_reduce",
     .ml_meth = THCPModule_nccl_reduce,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_all_reduce",
     .ml_meth = THCPModule_nccl_all_reduce,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_broadcast",
     .ml_meth = THCPModule_nccl_broadcast,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_all_gather",
     .ml_meth = THCPModule_nccl_all_gather,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_nccl_reduce_scatter",
     .ml_meth = THCPModule_nccl_reduce_scatter,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
#endif
    {.ml_name = "_rocm_is_backward_pass",
     .ml_meth = THCPModule_rocm_is_backward_pass,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_enable",
     .ml_meth = THCPModule_cuda_tunableop_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_is_enabled",
     .ml_meth = THCPModule_cuda_tunableop_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_is_managed",
     .ml_meth = THCPModule_cuda_tunableop_is_managed,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_tuning_enable",
     .ml_meth = THCPModule_cuda_tunableop_tuning_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_tuning_is_enabled",
     .ml_meth = THCPModule_cuda_tunableop_tuning_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_record_untuned_enable",
     .ml_meth = THCPModule_cuda_record_untuned_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_record_untuned_is_enabled",
     .ml_meth = THCPModule_cuda_record_untuned_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_wildcard_fallback_enable",
     .ml_meth = THCPModule_cuda_tunableop_wildcard_fallback_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_wildcard_fallback_is_enabled",
     .ml_meth = THCPModule_cuda_tunableop_wildcard_fallback_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_nearest_match_enable",
     .ml_meth = THCPModule_cuda_tunableop_nearest_match_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_nearest_match_is_enabled",
     .ml_meth = THCPModule_cuda_tunableop_nearest_match_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_record_borrowed_enable",
     .ml_meth = THCPModule_cuda_tunableop_record_borrowed_enable,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_record_borrowed_is_enabled",
     .ml_meth = THCPModule_cuda_tunableop_record_borrowed_is_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_set_max_tuning_duration",
     .ml_meth = THCPModule_cuda_tunableop_set_max_tuning_duration,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_max_tuning_duration",
     .ml_meth = THCPModule_cuda_tunableop_get_max_tuning_duration,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_set_max_tuning_iterations",
     .ml_meth = THCPModule_cuda_tunableop_set_max_tuning_iterations,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_max_tuning_iterations",
     .ml_meth = THCPModule_cuda_tunableop_get_max_tuning_iterations,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_set_cublaslt_requested_algo_count",
     .ml_meth = THCPModule_cuda_tunableop_set_cublaslt_requested_algo_count,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_cublaslt_requested_algo_count",
     .ml_meth = THCPModule_cuda_tunableop_get_cublaslt_requested_algo_count,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_set_filename",
     .ml_meth = THCPModule_cuda_tunableop_set_filename,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_push_dynamic_dims_mask",
     .ml_meth = THCPModule_cuda_tunableop_push_dynamic_dims_mask,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_pop_dynamic_dims_mask",
     .ml_meth = THCPModule_cuda_tunableop_pop_dynamic_dims_mask,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_filename",
     .ml_meth = THCPModule_cuda_tunableop_get_filename,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_read_file",
     .ml_meth = THCPModule_cuda_tunableop_read_file,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_results",
     .ml_meth = THCPModule_cuda_tunableop_get_results,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_validators",
     .ml_meth = THCPModule_cuda_tunableop_get_validators,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_set_rotating_buffer_size",
     .ml_meth = THCPModule_cuda_tunableop_set_rotating_buffer_size,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_get_rotating_buffer_size",
     .ml_meth = THCPModule_cuda_tunableop_get_rotating_buffer_size,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_set_numerical_check_tolerances",
     .ml_meth = THCPModule_cuda_tunableop_set_numerical_check_tolerances,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_cuda_tunableop_clear_all",
     .ml_meth = THCPModule_cuda_tunableop_clear_all,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

PyMethodDef* THCPModule_methods() {
  return _THCPModule_methods;
}

namespace torch::cuda {
namespace shared {

void initCudartBindings(PyObject* module);
void initNvtxBindings(PyObject* module);
#if defined(USE_CUDNN) || defined(USE_ROCM)
void initCudnnBindings(PyObject* module);
#endif
#if defined(USE_CUSPARSELT) || defined(USE_HIPSPARSELT)
void initCusparseltBindings(PyObject* module);
#endif

} // namespace shared

void initModule(PyObject* module) {
  python::initCommMethods(module);
  // As weird as it seems, this file is also compiled for ROCm,
  // so this condition might not always be true...
  shared::initCudartBindings(module);
  shared::initNvtxBindings(module);
#if defined(USE_CUDNN) || defined(USE_ROCM)
  shared::initCudnnBindings(module);
#endif
#if defined(USE_CUSPARSELT) || defined(USE_HIPSPARSELT)
  shared::initCusparseltBindings(module);
#endif
  shared::initGdsBindings(module);
  registerCudaDeviceProperties(module);
  registerCudaPluggableAllocator(module);
  initCudaMethodBindings(module);
}

} // namespace torch::cuda
