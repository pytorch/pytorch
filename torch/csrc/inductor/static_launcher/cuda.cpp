#if defined(USE_CUDA)

#include <ATen/Context.h>
#include <ATen/cuda/Exceptions.h>
#include <ATen/cuda/nvrtc_stub/ATenNVRTC.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/inductor/static_launcher/common.h>
#include <torch/csrc/inductor/static_launcher/cuda.h>
#include <cstdint>

#include <c10/util/irange.h>
#include <torch/csrc/utils/disable_torch_function.h>
#include <torch/csrc/utils/python_numbers.h>
#include <cstring>
#include <filesystem>
#include <optional>
#include <utility>

#if defined(USE_ROCM)
#include <hip/hip_runtime_api.h>
#include <fstream>
#include <iterator>
#include <vector>
#endif

/**
  Implements a static launcher for triton compiled CUDA kernels.
  Given a path to a cubin file, a function name, and some metadata,
  this class loads and launches the cubin.

  Doing this avoids C++ codegen and compilation during compile, since we can
  use a statically compiled library to launch the kernel. To avoid mallocing
  for the arguments, we have a launcher for different numbers of arguments up
  to a max. StaticCudaLauncher only supports # of arguments up until 10 for
  now.

  Note that we allocate 8 bytes per argument, no matter the types of each
  argument, since we don't know ahead of time what the types of each argument
  passed to the triton kernel are. This may take slightly more memory on the
  stack, and will require some benchmarking. However, since the vast majority
  of triton kernels have less than 10 args, this seems unlikely to be
  expensive.

  This launcher is paired with StaticallyLaunchedCudaKernel in
  triton_heuristics.py.

  TODO:
  - Handle CutensorMap, NvtmDesc
  - Handle launch_enter and launch_exit hooks (in python maybe?)
 */

// Use ATen/NVRTC.h to gain access to the CUDA driver API.
// This function is only called when CUDA is enabled, and only called to load
// and launch triton compiled CUDA kernels, so CUDA should always be
// initialized.
namespace {
const at::cuda::NVRTC& nvrtc() {
  return at::globalContext().getNVRTC();
}

// 120 max args + 1 for global scratch size
#define MAX_ARGS 121

CUdeviceptr getPointer(PyObject* obj) {
  CUdeviceptr data_ptr = 0;

  if (THPUtils_checkLong(obj)) {
#if defined(USE_ROCM)
    data_ptr = reinterpret_cast<hipDeviceptr_t>(THPUtils_unpackUInt64(obj));
#else
    data_ptr = THPUtils_unpackUInt64(obj);
#endif

    return data_ptr;
  }
  if (Py_IsNone(obj)) {
    // valid nullptr
    return data_ptr;
  }
  if (THPVariable_CheckExact(obj) && !torch::has_torch_function(obj)) {
    data_ptr =
        reinterpret_cast<CUdeviceptr>(THPVariable_Unpack(obj).data_ptr());
  } else {
    auto ptr = THPObjectPtr{
        PyObject_GetAttr(obj, THPVariable_interned_strings.data_ptr)};
    TORCH_CHECK(
        ptr != nullptr,
        "Pointer argument must be either uint64 or have data_ptr method")
    auto empty_tuple = THPObjectPtr{PyTuple_New(0)};
    TORCH_CHECK_PYTHON(empty_tuple);
    auto ret = THPObjectPtr{PyObject_Call(ptr, empty_tuple, nullptr)};
    TORCH_CHECK_PYTHON(ret);
    TORCH_CHECK(
        THPUtils_checkLong(ret),
        "data_ptr method of Pointer object must return 64-bit int");

#if defined(USE_ROCM)
    data_ptr = reinterpret_cast<hipDeviceptr_t>(THPUtils_unpackUInt64(ret));
#else
    data_ptr = THPUtils_unpackUInt64(ret);
#endif
  }

  if (!data_ptr)
    return data_ptr;

  CUdeviceptr dev_ptr = 0;
#if defined(USE_ROCM)
  AT_CUDA_DRIVER_CHECK(hipPointerGetAttribute(
      &dev_ptr, HIP_POINTER_ATTRIBUTE_DEVICE_POINTER, data_ptr));
#else
  AT_CUDA_DRIVER_CHECK(nvrtc().cuPointerGetAttribute(
      &dev_ptr, CU_POINTER_ATTRIBUTE_DEVICE_POINTER, data_ptr));
#endif

  return dev_ptr;
}

#if !defined(USE_ROCM)
// CUtensorMap is a fixed 128-byte CUDA driver ABI type passed to the kernel by
// value; catch a header change to its size at compile time.
static_assert(
    sizeof(CUtensorMap) == 128,
    "CUtensorMap is expected to be 128 bytes (CUDA ABI change?)");

// Pointer to the CUtensorMap in a host-side TMA descriptor arg (triton's
// PyCUtensorMap, or a duck-typed tma_desc_cpu_ptr()). Owned by `obj`, which
// must stay alive across the launch.
void* getTmaDescPtr(PyObject* obj) {
  if (std::strcmp(
          Py_TYPE(obj)->tp_name, "triton.backends.nvidia.PyCUtensorMap") == 0) {
    // triton stores the CUtensorMap as the trailing field of a PyObject_HEAD
    // struct, so derive its offset from tp_basicsize instead of mirroring the
    // struct: triton may be built against a different CUDA major than we are,
    // and alignof(CUtensorMap) is 64 on 12.x vs 128 on 13.x. 64 is the weaker
    // of the two, so checking against it accepts either build.
    constexpr Py_ssize_t kMinTensorMapAlign = 64;
    const Py_ssize_t basicsize = Py_TYPE(obj)->tp_basicsize;
    const Py_ssize_t offset =
        basicsize - static_cast<Py_ssize_t>(sizeof(CUtensorMap));
    TORCH_CHECK(
        offset >= static_cast<Py_ssize_t>(sizeof(PyObject)) &&
            offset % kMinTensorMapAlign == 0,
        "triton PyCUtensorMap layout changed (tp_basicsize=",
        basicsize,
        "); the static launcher cannot locate its CUtensorMap");
    return reinterpret_cast<char*>(obj) + offset;
  }
  // Duck-typed fallback: tma_desc_cpu_ptr() -> host pointer to a CUtensorMap.
  THPObjectPtr method{PyObject_GetAttrString(obj, "tma_desc_cpu_ptr")};
  TORCH_CHECK(
      method,
      "tensordesc argument must be a triton PyCUtensorMap or expose "
      "tma_desc_cpu_ptr()");
  THPObjectPtr ret{PyObject_CallNoArgs(method)};
  TORCH_CHECK(ret, "tma_desc_cpu_ptr() call failed");
  auto host_ptr = static_cast<uintptr_t>(THPUtils_unpackUInt64(ret));
  TORCH_CHECK(host_ptr != 0, "tma_desc_cpu_ptr() returned NULL");
  return reinterpret_cast<void*>(host_ptr); // NOLINT(performance-no-int-to-ptr)
}
#endif

#define SHARED_MEM_STATIC_MAX 49152 // 48 KB

#if defined(USE_ROCM)
std::vector<char> readKernelImage(const std::string& filePath) {
  std::ifstream file(filePath, std::ios::binary);
  TORCH_CHECK(file, "Failed to open kernel image: ", filePath);

  auto begin = std::istreambuf_iterator<char>(file);
  auto end = std::istreambuf_iterator<char>();
  std::vector<char> image(begin, end);
  TORCH_CHECK(!image.empty(), "Kernel image is empty: ", filePath);
  return image;
}
#endif

std::pair<CUmodule, CUfunction> loadKernel(
    std::string filePath,
    const std::string& funcName,
    uint32_t sharedMemBytes,
    CUdevice device,
    const std::optional<std::string>& cubinDir = std::nullopt) {
  if (cubinDir) {
    std::filesystem::path p1{*cubinDir};
    std::filesystem::path p2{filePath};
    filePath = (p1 / p2.filename()).string();
  }
  CUmodule mod = nullptr;
  CUfunction func = nullptr;
  uint32_t shared_needed = sharedMemBytes;

#if defined(USE_ROCM)
  // Unlike cuModuleLoad, hipModuleLoad keeps a file descriptor for the loaded
  // HSACO. Load from memory to avoid retaining one FD per static launcher.
  auto image = readKernelImage(filePath);
  AT_CUDA_DRIVER_CHECK(hipModuleLoadData(&mod, image.data()));
  AT_CUDA_DRIVER_CHECK(hipModuleGetFunction(&func, mod, funcName.c_str()));
  int shared_optin = 0;
  AT_CUDA_DRIVER_CHECK(hipDeviceGetAttribute(
      &shared_optin, hipDeviceAttributeMaxSharedMemoryPerBlock, device));

#else
  AT_CUDA_DRIVER_CHECK(nvrtc().cuModuleLoad(&mod, filePath.c_str()));
  AT_CUDA_DRIVER_CHECK(
      nvrtc().cuModuleGetFunction(&func, mod, funcName.c_str()));
  int shared_optin = 0;
  AT_CUDA_DRIVER_CHECK(nvrtc().cuDeviceGetAttribute(
      &shared_optin,
      CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
      device));

  int shared_static = 0;
  AT_CUDA_DRIVER_CHECK(nvrtc().cuFuncGetAttribute(
      &shared_static, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func));
  shared_needed += static_cast<uint32_t>(shared_static);
  int shared_limit = torch::aot_inductor::sharedMemoryLimit(
      shared_needed, shared_optin, device, nvrtc().cuDeviceGetAttribute);

#endif

  // Shared memory logic from triton/third-party/nvidia/backend/driver.c
  // If we're using more than 48 KB of shared memory, and we have
  // access to more than 48 KB of shared memory on the device,
  // we set maximum dynamic shared memory to the difference between
  // the static shared memory and total max shared memory allowed on the device.
  // This prevents us from setting shared memory above the maximum

#if defined(USE_ROCM)
  const auto sharedOptinLimit = static_cast<uint32_t>(shared_optin);
  if (sharedMemBytes > sharedOptinLimit) {
    torch::inductor::static_launcher::throwOutOfResourceError(
        funcName.c_str(), sharedMemBytes, sharedOptinLimit);
  }
#else
  if (shared_needed > static_cast<uint32_t>(shared_limit)) {
    torch::inductor::static_launcher::throwOutOfResourceError(
        funcName.c_str(), shared_needed, shared_limit);
  }

  if (shared_limit > shared_optin) {
    AT_CUDA_DRIVER_CHECK(nvrtc().cuFuncSetAttribute(
        func,
        static_cast<CUfunction_attribute>(
            torch::aot_inductor::kFuncAttrSharedMemoryMode),
        torch::aot_inductor::kSharedMemoryModeAllowOversized));
    return {mod, func};
  }
#endif

  if (shared_needed > SHARED_MEM_STATIC_MAX &&
      shared_optin > SHARED_MEM_STATIC_MAX) {
#if defined(USE_ROCM)
    AT_CUDA_DRIVER_CHECK(hipFuncSetCacheConfig(func, hipFuncCachePreferShared));
    int shared_total = 0, shared_static = 0;
    AT_CUDA_DRIVER_CHECK(hipDeviceGetAttribute(
        &shared_total,
        hipDeviceAttributeMaxSharedMemoryPerMultiprocessor,
        device));
    AT_CUDA_DRIVER_CHECK(hipFuncGetAttribute(
        &shared_static, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func));
    AT_CUDA_DRIVER_CHECK(hipFuncSetAttribute(
        func,
        hipFuncAttributeMaxDynamicSharedMemorySize,
        shared_optin - shared_static));

#else
    AT_CUDA_DRIVER_CHECK(
        nvrtc().cuFuncSetCacheConfig(func, CU_FUNC_CACHE_PREFER_SHARED));
    AT_CUDA_DRIVER_CHECK(nvrtc().cuFuncSetAttribute(
        func,
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        shared_optin - shared_static));
#endif
  }
  return {mod, func};
}

inline void launchKernel(
    CUfunction func,
    uint32_t gridX,
    uint32_t gridY,
    uint32_t gridZ,
    uint32_t numWarps,
    uint32_t sharedMemBytes,
    void** args,
    cudaStream_t stream,
    bool launchPdl) {
  // cta_args is always 1 for inductor generated triton kernels,
  // so we don't need to figure out grid dimension here
#if defined(USE_ROCM)
  TORCH_CHECK(!launchPdl, "PDL launches are not supported on ROCm");
  int device = 0;
  AT_CUDA_DRIVER_CHECK(hipGetDevice(&device));
  int warp_size = 0;
  AT_CUDA_DRIVER_CHECK(
      hipDeviceGetAttribute(&warp_size, hipDeviceAttributeWarpSize, device));

  AT_CUDA_DRIVER_CHECK(hipModuleLaunchKernel(
      func,
      gridX,
      gridY,
      gridZ,
      warp_size * numWarps, // blockDim.x
      1, // blockDim.y
      1, // blockDim.z
      sharedMemBytes,
      stream,
      args,
      nullptr));

#else
  if (launchPdl) {
    CUlaunchAttribute attr{};
    attr.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    attr.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config{};
    config.gridDimX = gridX;
    config.gridDimY = gridY;
    config.gridDimZ = gridZ;
    config.blockDimX = 32 * numWarps;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.sharedMemBytes = sharedMemBytes;
    config.hStream = stream;
    config.attrs = &attr;
    config.numAttrs = 1;
    AT_CUDA_DRIVER_CHECK(
        nvrtc().cuLaunchKernelEx(&config, func, args, nullptr));
    return;
  }
  AT_CUDA_DRIVER_CHECK(nvrtc().cuLaunchKernel(
      func,
      gridX,
      gridY,
      gridZ,
      32 * numWarps, // blockDim.x
      1, // blockDim.y
      1, // blockDim.z
      sharedMemBytes,
      stream,
      args,
      nullptr));
#endif
}

template <typename FINAL, typename F>
void convertType(F converter, const char* name, void* slot, PyObject* item) {
  auto temp = converter(item);
  if (PyErr_Occurred()) {
    std::string msg = "Failed to convert argument to ";
    msg += name;
    TORCH_CHECK(false, msg);
  }
  *reinterpret_cast<FINAL*>(slot) = static_cast<FINAL>(temp);
}

/**
  Given a list of args and their types (in a string), along with two stack
  allocated arrays, puts each argument arg_{i} into argStorage[i], and a
  pointer to the argument in kernelArgs[i]. We then can pass `kernelArgs`
  directly to launchKernel. Note that some args can be less than 8 bytes, but
  we'll still allocate 8 bytes on the stack for them.

  * TODO: Need to handle NvtmDesc here.
*/
void parseKernelArgs(
    PyObject* varArgs,
    const char* argTypes,
    uint64_t* argStorage,
    void** kernelArgs) {
  int numKernelArgs = static_cast<int>(std::strlen(argTypes));
  TORCH_CHECK(
      PyTuple_Check(varArgs), "Kernel arguments must be provided as a tuple");
  TORCH_CHECK(
      PyTuple_Size(varArgs) == static_cast<Py_ssize_t>(numKernelArgs),
      "Mismatch between number of argument types and provided arguments");

  for (const auto i : c10::irange(numKernelArgs)) {
    // Get pointer to the ith 8-byte slot.
    void* slot = static_cast<void*>(&argStorage[i]);
    PyObject* item = PyTuple_GetItem(varArgs, i);
    char typeChar = argTypes[i];
    switch (typeChar) {
      case 'b':
        convertType<int8_t>(THPUtils_unpackInt, "int8", slot, item);
        break;
      case 'h':
        convertType<int16_t>(THPUtils_unpackInt, "int16", slot, item);
        break;
      case 'i':
        convertType<int32_t>(THPUtils_unpackLong, "int32", slot, item);
        break;
      case 'l':
        convertType<int64_t>(THPUtils_unpackLong, "int64", slot, item);
        break;
      case 'B':
        convertType<uint8_t>(THPUtils_unpackUInt32, "uint8", slot, item);
        break;
      case 'H':
        convertType<uint16_t>(THPUtils_unpackUInt32, "uint16", slot, item);
        break;
      case 'I':
        convertType<uint32_t>(THPUtils_unpackUInt32, "uint32", slot, item);
        break;
      case 'K':
        convertType<uint64_t>(THPUtils_unpackUInt64, "uint64", slot, item);
        break;
      case 'e':
        convertType<uint16_t>(
            torch::inductor::static_launcher::unpackTritonFp16,
            "float16",
            slot,
            item);
        break;
      case 'y':
        convertType<uint16_t>(
            torch::inductor::static_launcher::unpackTritonBf16,
            "bfloat16",
            slot,
            item);
        break;
      case 'f':
        convertType<float>(THPUtils_unpackDouble, "float", slot, item);
        break;
      case 'd':
        convertType<double>(THPUtils_unpackDouble, "double", slot, item);
        break;
      case 'O': { // pointer; using helper getPointer() (which may call
                  // data_ptr() if needed)
        CUdeviceptr ptr = getPointer(item);
        *reinterpret_cast<CUdeviceptr*>(slot) = ptr;
        break;
      }
      case 'M': { // host-side TMA descriptor (CUtensorMap, 128-byte by-value)
#if defined(USE_ROCM)
        TORCH_CHECK(false, "tensordesc kernel args are not supported on ROCm");
#else
        // Point the kernel arg at the descriptor's 128 bytes; no 8-byte slot,
        // so skip the slot write.
        kernelArgs[i] = getTmaDescPtr(item);
        continue;
#endif
      }
      default:
        TORCH_CHECK(false, "Unknown type passed in: ", typeChar);
    }
    // Save the pointer to this slot.
    kernelArgs[i] = slot;
  }
}

/* Load the CUDA kernel into memory (called during torch.compile), and
  return pointers to its owning module and function (along with nregs
  and nspills).  The module must remain loaded while the function may
  be launched.
  Called in python as:
  (module, function, n_regs, n_spills) = load_kernel(
      cubin_path, func_name, sharedMemBytes)
*/
PyObject* load_kernel(PyObject* /*self*/, PyObject* args) {
  HANDLE_TH_ERRORS
  const char* filePath = nullptr;
  const char* funcName = nullptr;
  int sharedMemBytes = 0;
  int n_regs = 0;
  int n_spills = 0;
  int device_ptr = 0;
  if (!PyArg_ParseTuple(
          args, "ssii", &filePath, &funcName, &sharedMemBytes, &device_ptr)) {
    return nullptr;
  }
  CUdevice device = static_cast<CUdevice>(device_ptr); // NOLINT

  // Ensure CUDA context is initialized before loading kernel
  CUcontext pctx = nullptr;

#if defined(USE_ROCM)
  AT_CUDA_DRIVER_CHECK(hipCtxGetCurrent(&pctx));
  if (!pctx) {
    AT_CUDA_DRIVER_CHECK(hipDevicePrimaryCtxRetain(&pctx, device));
    AT_CUDA_DRIVER_CHECK(hipCtxSetCurrent(pctx));
  }
#else
  AT_CUDA_DRIVER_CHECK(nvrtc().cuCtxGetCurrent(&pctx));
  if (!pctx) {
    AT_CUDA_DRIVER_CHECK(nvrtc().cuDevicePrimaryCtxRetain(&pctx, device));
    AT_CUDA_DRIVER_CHECK(nvrtc().cuCtxSetCurrent(pctx));
  }
#endif

  auto [mod, func] = loadKernel(filePath, funcName, sharedMemBytes, device);

#if defined(USE_ROCM)
  AT_CUDA_DRIVER_CHECK(
      hipFuncGetAttribute(&n_regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, func));
  AT_CUDA_DRIVER_CHECK(hipFuncGetAttribute(
      &n_spills, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func));

#else
  AT_CUDA_DRIVER_CHECK(
      nvrtc().cuFuncGetAttribute(&n_regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func));
  AT_CUDA_DRIVER_CHECK(nvrtc().cuFuncGetAttribute(
      &n_spills, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func));

#endif
  n_spills /= 4;
  // Return a tuple of CUmodule, CUfunction, n_regs, n_spills.
  return Py_BuildValue(
      "(KKii)",
      reinterpret_cast<uint64_t>(mod),
      reinterpret_cast<uint64_t>(func),
      n_regs,
      n_spills);
  END_HANDLE_TH_ERRORS
}

PyObject* launch_kernel_inner(
    CUfunction func,
    int gridX,
    int gridY,
    int gridZ,
    int numWarps,
    int sharedMemBytes,
    const char* argTypes,
    PyObject* varArgs,
    cudaStream_t cudaStream,
    bool launchPdl) {
  // Launch the kernel
  // Prepare the arguments for the kernel
  // We allocate 8 bytes per argument on the stack. We then allocate 8 more
  // bytes to point to each 8 byte slot in argStorage, and pass that array of
  // pointers to launchKernel.
  std::array<uint64_t, MAX_ARGS> argStorage = {};
  std::array<void*, MAX_ARGS> kernelArgs = {};
  parseKernelArgs(varArgs, argTypes, argStorage.data(), kernelArgs.data());
  launchKernel(
      func,
      gridX,
      gridY,
      gridZ,
      numWarps,
      sharedMemBytes,
      kernelArgs.data(),
      cudaStream,
      launchPdl);
  Py_RETURN_NONE;
}

PyObject* launch_kernel_slow(
    CUfunction func,
    int gridX,
    int gridY,
    int gridZ,
    int numWarps,
    int sharedMemBytes,
    const char* argTypes,
    PyObject* varArgs,
    cudaStream_t cudaStream,
    bool launchPdl) {
  /* For the slow case, allocate memory on the stack instead of the heap */
  size_t numArgs = std::strlen(argTypes);
  std::vector<uint64_t> argStorage(numArgs);
  std::vector<void*> kernelArgs(numArgs);

  parseKernelArgs(varArgs, argTypes, argStorage.data(), kernelArgs.data());

  launchKernel(
      func,
      gridX,
      gridY,
      gridZ,
      numWarps,
      sharedMemBytes,
      kernelArgs.data(),
      cudaStream,
      launchPdl);
  Py_RETURN_NONE;
}

/**
*  Main entrypoint function called at runtime; called like this in python land:
    launcher(
      function, # CUfunction returned by load_kernel()
      grid_x,
      grid_y,
      grid_z,
      num_warps,
      shared,
      arg_tys, # e.g. "bO" for (int8_t, uint64_t)
      args, # tuple of arguments passed to the kernel
      stream,
      launch_pdl, # optional, launch with programmatic stream serialization
  )
*
*/
PyObject* launch_kernel(PyObject* /*self*/, PyObject* args) {
  HANDLE_TH_ERRORS
  // Pointer to CUfunction generated by load_kernel()
  uint64_t func_ptr = 0;
  int gridX = 0, gridY = 0, gridZ = 0, numWarps = 0, sharedMemBytes = 0;
  // stream here should be the raw stream gotten from
  // device_interface.get_raw_stream()
  uint64_t stream = 0;
  const char* argTypes = nullptr;
  PyObject* varArgs = nullptr;
  int launchPdl = 0;
  // Parse the fixed arguments and the format string
  if (!PyArg_ParseTuple(
          args,
          "KiiiiisOK|p",
          &func_ptr,
          &gridX,
          &gridY,
          &gridZ,
          &numWarps,
          &sharedMemBytes,
          &argTypes,
          &varArgs,
          &stream,
          &launchPdl)) {
    return nullptr;
  }
  if (gridX * gridY * gridZ <= 0) {
    // No need to do any work if we're outside of grid bounds
    Py_RETURN_NONE;
  }
  CUcontext pctx = nullptr;
#if defined(USE_ROCM)
  AT_CUDA_DRIVER_CHECK(hipCtxGetCurrent(&pctx));
#else
  AT_CUDA_DRIVER_CHECK(nvrtc().cuCtxGetCurrent(&pctx));
#endif

  if (!pctx) {
    // Ensure device context exists
    CUdevice device = 0;
#if defined(USE_ROCM)
    AT_CUDA_DRIVER_CHECK(hipDeviceGet(&device, 0));
    AT_CUDA_DRIVER_CHECK(hipDevicePrimaryCtxRetain(&pctx, device));
    AT_CUDA_DRIVER_CHECK(hipCtxSetCurrent(pctx));
#else
    AT_CUDA_DRIVER_CHECK(nvrtc().cuDeviceGet(&device, 0));
    AT_CUDA_DRIVER_CHECK(nvrtc().cuDevicePrimaryCtxRetain(&pctx, device));
    AT_CUDA_DRIVER_CHECK(nvrtc().cuCtxSetCurrent(pctx));

#endif
  }
  CUfunction func = reinterpret_cast<CUfunction>(func_ptr); // NOLINT
  cudaStream_t cudaStream = reinterpret_cast<cudaStream_t>(stream); // NOLINT
  auto num_args = std::strlen(argTypes);
  // Kernels with no arguments should just pass nullptr to cuLaunchKernel
  if (num_args == 0) {
    launchKernel(
        func,
        gridX,
        gridY,
        gridZ,
        numWarps,
        sharedMemBytes,
        nullptr,
        cudaStream,
        launchPdl);
    Py_RETURN_NONE;
  } else if (num_args <= MAX_ARGS) {
    return launch_kernel_inner(
        func,
        gridX,
        gridY,
        gridZ,
        numWarps,
        sharedMemBytes,
        argTypes,
        varArgs,
        cudaStream,
        launchPdl);
  } else {
    return launch_kernel_slow(
        func,
        gridX,
        gridY,
        gridZ,
        numWarps,
        sharedMemBytes,
        argTypes,
        varArgs,
        cudaStream,
        launchPdl);
  }
  END_HANDLE_TH_ERRORS
}

PyObject* unload_kernel(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  uint64_t mod_ptr = 0;
  if (!PyArg_ParseTuple(args, "K", &mod_ptr)) {
    return nullptr;
  }
  CUmodule mod =
      reinterpret_cast<CUmodule>(mod_ptr); // NOLINT(performance-no-int-to-ptr)
  if (mod) {
#if defined(USE_ROCM)
    AT_CUDA_DRIVER_CHECK(hipModuleUnload(mod));
#else
    AT_CUDA_DRIVER_CHECK(nvrtc().cuModuleUnload(mod));
#endif
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

std::array<PyMethodDef, 3> StaticCudaLauncherMethods = {
    PyMethodDef{
        .ml_name = "_launch_kernel",
        .ml_meth = launch_kernel,
        .ml_flags = METH_VARARGS,
        .ml_doc = "Statically launch triton compiled CUDA kernels"},
    PyMethodDef{
        .ml_name = "_load_kernel",
        .ml_meth = load_kernel,
        .ml_flags = METH_VARARGS,
        .ml_doc = "Load CUDA kernel from cubin file"},
    PyMethodDef{
        .ml_name = "_unload_kernel",
        .ml_meth = unload_kernel,
        .ml_flags = METH_VARARGS,
        .ml_doc = "Unload CUDA/HIP module loaded by _load_kernel"}};

// Define a minimal type for StaticCudaLauncher.
// We don't implement __new__ or __init__ because we're using it only as a
// container for static methods.
PyTypeObject StaticCudaLauncherType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch._C._StaticCudaLauncher", // tp_name
    .tp_basicsize = sizeof(PyObject), // tp_basicsize
    .tp_itemsize = 0, // tp_itemsize
    .tp_dealloc = nullptr, // tp_dealloc
    .tp_vectorcall_offset = 0, // tp_print (deprecated)
    .tp_getattr = nullptr, // tp_getattr
    .tp_setattr = nullptr, // tp_setattr
    .tp_as_async = nullptr, // tp_reserved
    .tp_repr = nullptr, // tp_repr
    .tp_as_number = nullptr, // tp_as_number
    .tp_as_sequence = nullptr, // tp_as_sequence
    .tp_as_mapping = nullptr, // tp_as_mapping
    .tp_hash = nullptr, // tp_hash
    .tp_call = nullptr, // tp_call
    .tp_str = nullptr, // tp_str
    .tp_getattro = nullptr, // tp_getattro
    .tp_setattro = nullptr, // tp_setattro
    .tp_as_buffer = nullptr, // tp_as_buffer
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc =
        "Statically defined launchers for triton compiled CUDA kernels", // tp_doc
    .tp_traverse = nullptr, // tp_traverse
    .tp_clear = nullptr, // tp_clear
    .tp_richcompare = nullptr, // tp_richcompare
    .tp_weaklistoffset = 0, // tp_weaklistoffset
    .tp_iter = nullptr, // tp_iter
    .tp_iternext = nullptr, // tp_iternext
    .tp_methods = nullptr, // tp_methods
    .tp_members = nullptr, // tp_members
    .tp_getset = nullptr, // tp_getset
    .tp_base = nullptr, // tp_base
    .tp_dict = nullptr, // tp_dict (automatically allocated)
    .tp_descr_get = nullptr, // tp_descr_get
    .tp_descr_set = nullptr, // tp_descr_set
    .tp_dictoffset = 0, // tp_dictoffset
    .tp_init = nullptr, // tp_init
    .tp_alloc = nullptr, // tp_alloc
    .tp_new = nullptr, // tp_new
};
// ---------------------------------------------------------------------------
// getPointerFast: extract device pointer WITHOUT cuPointerGetAttribute.
// Uses THPVariable_Unpack (direct C++ field access) + at::Tensor::data_ptr()
// instead of going through Python data_ptr() method.
// No THPVariable_Check or tensor.defined() guard: in the _FastCudaLauncher
// path all 'O'-typed args are guaranteed to be tensors by inductor codegen.
// ---------------------------------------------------------------------------
inline CUdeviceptr getPointerFast(PyObject* obj) {
  if (THPUtils_checkLong(obj)) {
#if defined(USE_ROCM)
    return reinterpret_cast<hipDeviceptr_t>(THPUtils_unpackUInt64(obj));
#else
    return THPUtils_unpackUInt64(obj);
#endif
  }
  if (Py_IsNone(obj)) {
    return 0;
  }
  // Fast type check: inductor-generated tensors are always exact THPVariable
  // (or Parameter). Use CheckExact — a single Py_TYPE pointer comparison —
  // instead of THPVariable_Check which also calls PyObject_IsInstance.
  if (THPVariable_CheckExact(obj)) [[likely]] {
    const auto& tensor = THPVariable_Unpack(obj);
    TORCH_CHECK(
        tensor.defined(),
        "_FastCudaLauncher: received undefined tensor argument");
    return reinterpret_cast<CUdeviceptr>(tensor.data_ptr());
  }
  // Slow fallback for non-tensor objects with a data_ptr() method
  // (e.g. tensor-like wrappers / proxy objects).
  PyObject* data_ptr_method =
      PyObject_GetAttr(obj, THPVariable_interned_strings.data_ptr);
  TORCH_CHECK(
      data_ptr_method,
      "_FastCudaLauncher: expected tensor or object with data_ptr() method");
  PyObject* ret = PyObject_CallNoArgs(data_ptr_method);
  Py_DECREF(data_ptr_method);
  TORCH_CHECK(ret, "_FastCudaLauncher: data_ptr() call failed");
  auto raw = THPUtils_unpackUInt64(ret);
  Py_DECREF(ret);
  // C-style cast: static_cast on CUDA (uint64→unsigned long long),
  // reinterpret_cast on HIP (uint64→void*).
  return (CUdeviceptr)raw;
}

// ---------------------------------------------------------------------------
// _FastCudaLauncher: pre-bound callable that uses vectorcall (PEP 590)
// to launch a triton kernel with minimal overhead.
//
// Pre-binds: CUfunction, numWarps, sharedMemBytes, argTypes, scratch slots,
//            launchPdl.
// Per-call:  only grid, stream, and kernel args are passed.
// Skips:     cuCtxGetCurrent, cuPointerGetAttribute, PyArg_ParseTuple for
//            kernel metadata.
//
// A kernel that is loaded once per device (compile-on-one-rank) passes
// `fallback`. The launcher then binds the context that is current when it is
// built, checks it on every launch, and forwards the call to `fallback` under
// any other context, where the pre-bound CUfunction is not valid.
// ---------------------------------------------------------------------------
struct FastCudaLauncherObject {
  PyObject_HEAD
  vectorcallfunc vectorcall;
  CUfunction func;
  CUcontext boundCtx; // only checked when fallback is set
  PyObject* fallback; // owned, may be nullptr
  uint32_t numWarps;
  uint32_t sharedMemBytes;
  bool launchPdl;
  int numKernelArgs; // args passed from Python
  int numTotalArgs; // numKernelArgs + nScratch
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  char argTypes[MAX_ARGS + 1]; // null-terminated
};

bool getCurrentContext(CUcontext* ctx) {
#if defined(USE_ROCM)
  return hipCtxGetCurrent(ctx) == hipSuccess;
#else
  return nvrtc().cuCtxGetCurrent(ctx) == CUDA_SUCCESS;
#endif
}

PyObject* fast_launcher_vectorcall(
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames);

PyObject* FastCudaLauncher_new(
    PyTypeObject* type,
    PyObject* args,
    PyObject* kwds) {
  HANDLE_TH_ERRORS
  // Owns the object until it is returned, also when a call below throws.
  THPObjectPtr owner{type->tp_alloc(type, 0)};
  if (!owner)
    return nullptr;
  auto* self = reinterpret_cast<FastCudaLauncherObject*>(owner.get());

  uint64_t func_ptr = 0;
  int numWarps = 0, shared = 0, nScratch = 0, launchPdl = 0;
  const char* argTypes = nullptr;
  PyObject* fallback = nullptr;
  // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
  static const char* kwlist[] = {"", "", "", "", "", "", "fallback", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwds,
          "Kiisi|p$O",
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          const_cast<char**>(kwlist),
          &func_ptr,
          &numWarps,
          &shared,
          &argTypes,
          &nScratch,
          &launchPdl,
          &fallback)) {
    return nullptr;
  }

  if (fallback != nullptr && !Py_IsNone(fallback)) {
    CUcontext ctx = nullptr;
    if (!PyCallable_Check(fallback) || !getCurrentContext(&ctx) || !ctx) {
      PyErr_SetString(
          PyExc_ValueError,
          "_FastCudaLauncher: fallback needs a callable and a current context");
      return nullptr;
    }
    self->boundCtx = ctx;
    self->fallback = Py_NewRef(fallback);
  }

  self->func = reinterpret_cast<CUfunction>(func_ptr); // NOLINT
  self->numWarps = static_cast<uint32_t>(numWarps);
  self->sharedMemBytes = static_cast<uint32_t>(shared);
  self->launchPdl = launchPdl;

  int nKernel = static_cast<int>(std::strlen(argTypes));
  // A negative count would index argTypes and the per-launch arrays out of
  // bounds.
  if (nScratch < 0) {
    PyErr_Format(
        PyExc_ValueError,
        "_FastCudaLauncher: the scratch argument count must be non-negative, "
        "got %d",
        nScratch);
    return nullptr;
  }
  if (nKernel > MAX_ARGS || nScratch > MAX_ARGS - nKernel) {
    PyErr_Format(
        PyExc_ValueError,
        "_FastCudaLauncher: too many arguments (%d kernel + %d scratch > %d)",
        nKernel,
        nScratch,
        MAX_ARGS);
    return nullptr;
  }
  int nTotal = nKernel + nScratch;

  self->numKernelArgs = nKernel;
  self->numTotalArgs = nTotal;
  std::memcpy(self->argTypes, argTypes, nKernel);
  // Scratch slots are pointer type ('O')
  for (const auto i : c10::irange(nKernel, nTotal)) {
    self->argTypes[i] = 'O';
  }
  self->argTypes[nTotal] = '\0';

  // Set vectorcall function pointer.
  self->vectorcall = fast_launcher_vectorcall;

  return owner.release();
  END_HANDLE_TH_ERRORS
}

int FastCudaLauncher_traverse(PyObject* self, visitproc visit, void* arg) {
  Py_VISIT(reinterpret_cast<FastCudaLauncherObject*>(self)->fallback);
  return 0;
}

void FastCudaLauncher_dealloc(PyObject* self) {
  PyObject_GC_UnTrack(self);
  Py_XDECREF(reinterpret_cast<FastCudaLauncherObject*>(self)->fallback);
  Py_TYPE(self)->tp_free(self);
}

// The hot path — called every kernel launch via vectorcall.
// args layout: [grid_x, grid_y, grid_z, stream, kernel_arg0, ...]
PyObject* fast_launcher_vectorcall(
    PyObject* callable,
    PyObject* const* args,
    size_t nargsf,
    PyObject* kwnames) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      kwnames == nullptr,
      "_FastCudaLauncher: keyword arguments are not supported");
  auto* self = reinterpret_cast<FastCudaLauncherObject*>(callable);
  if (self->fallback != nullptr) {
    CUcontext ctx = nullptr;
    TORCH_CHECK(
        getCurrentContext(&ctx),
        "_FastCudaLauncher: failed to get the current context");
    if (ctx != self->boundCtx) [[unlikely]] {
      return PyObject_Vectorcall(self->fallback, args, nargsf, nullptr);
    }
  }
  Py_ssize_t nargs = PyVectorcall_NARGS(nargsf);

  // We expect at least 4 fixed args (grid_x, grid_y, grid_z, stream)
  // plus numKernelArgs kernel arguments.
  TORCH_CHECK(
      nargs >= 4 + self->numKernelArgs,
      "_FastCudaLauncher: expected ",
      4 + self->numKernelArgs,
      " args, got ",
      nargs);

  // Grid and stream are always integers from inductor codegen.
  // Debug-only guard; zero cost in release/opt builds.
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      PyLong_Check(args[0]) && PyLong_Check(args[1]) && PyLong_Check(args[2]),
      "_FastCudaLauncher: grid dimensions must be integers");
  TORCH_INTERNAL_ASSERT_DEBUG_ONLY(
      PyLong_Check(args[3]), "_FastCudaLauncher: stream must be an integer");

  int gridX = static_cast<int>(THPUtils_unpackLong(args[0]));
  int gridY = static_cast<int>(THPUtils_unpackLong(args[1]));
  int gridZ = static_cast<int>(THPUtils_unpackLong(args[2]));

  if (gridX <= 0 || gridY <= 0 || gridZ <= 0) {
    Py_RETURN_NONE;
  }

  uint64_t stream = THPUtils_unpackUInt64(args[3]);

  // On the stack, as threads of a free-threaded build can launch through one
  // launcher at once. Scratch slots stay null: inductor passes None for them.
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<uint64_t, MAX_ARGS> argStorage;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init)
  std::array<void*, MAX_ARGS> kernelArgs;
  for (const auto i : c10::irange(self->numTotalArgs)) {
    argStorage[i] = 0;
    kernelArgs[i] = &argStorage[i];
  }

  for (const auto i : c10::irange(self->numKernelArgs)) {
    PyObject* item = args[4 + i];
    void* slot = static_cast<void*>(&argStorage[i]);
    char typeChar = self->argTypes[i];
    switch (typeChar) {
      case 'O': {
        *reinterpret_cast<CUdeviceptr*>(slot) = getPointerFast(item);
        break;
      }
      case 'M': {
#if defined(USE_ROCM)
        TORCH_CHECK(false, "tensordesc kernel args are not supported on ROCm");
#else
        // Point the slot at the descriptor's 128 bytes.
        kernelArgs[i] = getTmaDescPtr(item);
        continue;
#endif
      }
      case 'b':
        convertType<int8_t>(THPUtils_unpackInt, "int8", slot, item);
        break;
      case 'h':
        convertType<int16_t>(THPUtils_unpackInt, "int16", slot, item);
        break;
      case 'i':
        convertType<int32_t>(THPUtils_unpackLong, "int32", slot, item);
        break;
      case 'l':
        convertType<int64_t>(THPUtils_unpackLong, "int64", slot, item);
        break;
      case 'B':
        convertType<uint8_t>(THPUtils_unpackUInt32, "uint8", slot, item);
        break;
      case 'H':
        convertType<uint16_t>(THPUtils_unpackUInt32, "uint16", slot, item);
        break;
      case 'I':
        convertType<uint32_t>(THPUtils_unpackUInt32, "uint32", slot, item);
        break;
      case 'K':
        convertType<uint64_t>(THPUtils_unpackUInt64, "uint64", slot, item);
        break;
      case 'e':
        convertType<uint16_t>(
            torch::inductor::static_launcher::unpackTritonFp16,
            "float16",
            slot,
            item);
        break;
      case 'y':
        convertType<uint16_t>(
            torch::inductor::static_launcher::unpackTritonBf16,
            "bfloat16",
            slot,
            item);
        break;
      case 'f':
        convertType<float>(THPUtils_unpackDouble, "float", slot, item);
        break;
      case 'd':
        convertType<double>(THPUtils_unpackDouble, "double", slot, item);
        break;
      default:
        TORCH_CHECK(
            false, "_FastCudaLauncher: unknown arg type '", typeChar, "'");
    }
  }

  launchKernel(
      self->func,
      static_cast<uint32_t>(gridX),
      static_cast<uint32_t>(gridY),
      static_cast<uint32_t>(gridZ),
      self->numWarps,
      self->sharedMemBytes,
      kernelArgs.data(),
      reinterpret_cast<cudaStream_t>(stream), // NOLINT
      self->launchPdl);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyTypeObject FastCudaLauncherType = {
    .ob_base =PyVarObject_HEAD_INIT(nullptr, 0)
    .tp_name = "torch._C._FastCudaLauncher", // tp_name
    .tp_basicsize = sizeof(FastCudaLauncherObject), // tp_basicsize
    .tp_itemsize = 0, // tp_itemsize
    .tp_dealloc = FastCudaLauncher_dealloc, // tp_dealloc
    .tp_vectorcall_offset =
        offsetof(FastCudaLauncherObject, vectorcall), // tp_vectorcall_offset
    .tp_getattr = nullptr, // tp_getattr
    .tp_setattr = nullptr, // tp_setattr
    .tp_as_async = nullptr, // tp_reserved
    .tp_repr = nullptr, // tp_repr
    .tp_as_number = nullptr, // tp_as_number
    .tp_as_sequence = nullptr, // tp_as_sequence
    .tp_as_mapping = nullptr, // tp_as_mapping
    .tp_hash = nullptr, // tp_hash
    .tp_call =
        PyVectorcall_Call, // tp_call — fallback for non-vectorcall callers
    .tp_str = nullptr, // tp_str
    .tp_getattro = nullptr, // tp_getattro
    .tp_setattro = nullptr, // tp_setattro
    .tp_as_buffer = nullptr, // tp_as_buffer
    .tp_flags =
        Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_VECTORCALL | Py_TPFLAGS_HAVE_GC,
    .tp_doc =
        "Pre-bound fast launcher for triton CUDA kernels (vectorcall)", // tp_doc
    .tp_traverse = FastCudaLauncher_traverse, // tp_traverse
    .tp_clear = nullptr, // tp_clear
    .tp_richcompare = nullptr, // tp_richcompare
    .tp_weaklistoffset = 0, // tp_weaklistoffset
    .tp_iter = nullptr, // tp_iter
    .tp_iternext = nullptr, // tp_iternext
    .tp_methods = nullptr, // tp_methods
    .tp_members = nullptr, // tp_members
    .tp_getset = nullptr, // tp_getset
    .tp_base = nullptr, // tp_base
    .tp_dict = nullptr, // tp_dict
    .tp_descr_get = nullptr, // tp_descr_get
    .tp_descr_set = nullptr, // tp_descr_set
    .tp_dictoffset = 0, // tp_dictoffset
    .tp_init = nullptr, // tp_init
    .tp_alloc = nullptr, // tp_alloc
    .tp_new = FastCudaLauncher_new, // tp_new
};

} // anonymous namespace
// Module initialization: add StaticCudaLauncher to the module with our static
// methods.
bool StaticCudaLauncher_init(PyObject* module) {
  if (PyType_Ready(&StaticCudaLauncherType) < 0) {
    return false;
  }
  // Add our static methods to the type's dictionary.
  PyObject* dict = StaticCudaLauncherType.tp_dict;
  for (auto& def : StaticCudaLauncherMethods) {
    PyObject* func = PyCFunction_New(&def, nullptr);
    if (!func) {
      return false;
    }
    PyObject* static_method = PyStaticMethod_New(func);
    Py_DECREF(func);
    if (PyDict_SetItemString(dict, def.ml_name, static_method) < 0) {
      Py_DECREF(static_method);
      return false;
    }
    Py_DECREF(static_method);
  }
  if (PyModule_AddType(module, &StaticCudaLauncherType) < 0) {
    return false;
  }
  return true;
}

bool FastCudaLauncher_init(PyObject* module) {
  if (PyModule_AddType(module, &FastCudaLauncherType) < 0) {
    return false;
  }
  return true;
}
#endif
