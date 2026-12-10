from __future__ import annotations

import torch

from ...runtime.hints import get_warp_size
from ..common import (
    DeviceIdx,
    DeviceOpOverrides,
    register_device_op_overrides,
    TritonScratchWorkspace,
)


class CUDADeviceOpOverrides(DeviceOpOverrides):
    """
    CUDA-specific codegen functions, see DeviceOpOverrides for details
    """

    def uses_gpu_cpp_wrapper(self) -> bool:
        return True

    def import_get_raw_stream_as(self, name: str) -> str:
        return f"from torch._C import _cuda_getCurrentRawStream as {name}"

    def set_device(self, device_idx: DeviceIdx) -> str:
        return f"torch._C._cuda_setDevice({device_idx})"

    def synchronize(self) -> str:
        return "torch.cuda.synchronize()"

    def device_guard(self, device_idx: DeviceIdx) -> str:
        return f"torch.cuda._DeviceGuard({device_idx})"

    def device_exchange_functions(self) -> tuple[str, str] | None:
        return ("torch._C._cuda_exchangeDevice", "torch._C._cuda_maybeExchangeDevice")

    def current_device_idx_expr(self) -> str:
        return "torch.cuda.current_device()"

    def current_stream(self) -> str:
        return "torch.cuda.current_stream()"

    def cpp_device_guard(self) -> str:
        return "at::cuda::CUDAGuard"

    def cpp_aoti_device_guard(self) -> str:
        return "AOTICudaGuard"

    def cpp_stream_guard(self) -> str:
        return "at::cuda::CUDAStreamGuard"

    def cpp_aoti_stream_guard(self) -> str:
        return "AOTICudaStreamGuard"

    def cpp_getStreamFromExternal(self) -> str:
        return "at::cuda::getStreamFromExternal"

    def kernel_header(self) -> str:
        source_codes = """
        #include <c10/cuda/CUDAGuard.h>
        #include <c10/cuda/CUDAStream.h>
        #include <ATen/cuda/EmptyTensor.h>
        """
        return source_codes

    def cpp_kernel_launch_supports_pdl(self) -> bool:
        return torch.version.hip is None

    def kernel_driver(self) -> str:
        """Return C++ host-side helpers (loadKernel, launchKernel, CUDA_DRIVER_CHECK)
        embedded in AOTI-generated wrapper code."""
        # Like Inductor's static launcher, loadKernel prefers shared memory to
        # L1 for kernels that use more than 48 KB of it; otherwise the driver
        # may pick a carveout that fits fewer of their blocks per SM.
        #
        # NVIDIA devices have a warp size of 32, while AMD devices can have a
        # warp size of 32 or 64 depending on the architecture.
        source_codes = """
            #if defined(USE_ROCM) && defined(_WIN32)
            #include <fstream>
            #endif

            #define CUDA_DRIVER_CHECK(EXPR)                    \\
            do {                                               \\
                CUresult code = EXPR;                          \\
                const char *msg;                               \\
                CUresult code_get_error = cuGetErrorString(code, &msg); \\
                if (code_get_error != CUDA_SUCCESS) {          \\
                    throw std::runtime_error(                  \\
                        std::string("CUDA driver error: ") +   \\
                        std::string("invalid error code!"));   \\
                }                                              \\
                if (code != CUDA_SUCCESS) {                    \\
                    throw std::runtime_error(                  \\
                        std::string("CUDA driver error: ") +   \\
                        std::string(msg));                     \\
                }                                              \\
            } while (0);

            static inline void setKernelSharedMemory(
                    CUfunction func,
                    uint32_t sharedMemBytes) {
                if (sharedMemBytes == 0) {
                    return;
                }
            #if !defined(USE_ROCM)
                CUdevice device;
                CUDA_DRIVER_CHECK(cuCtxGetDevice(&device));
                int sharedOptin = 0;
                CUDA_DRIVER_CHECK(cuDeviceGetAttribute(
                    &sharedOptin,
                    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                    device
                ));
                int sharedStatic = 0;
                CUDA_DRIVER_CHECK(cuFuncGetAttribute(
                    &sharedStatic, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func
                ));
                if (torch::aot_inductor::sharedMemoryLimit(
                        sharedMemBytes + static_cast<uint32_t>(sharedStatic),
                        sharedOptin,
                        device,
                        cuDeviceGetAttribute) > sharedOptin) {
                    CUDA_DRIVER_CHECK(cuFuncSetAttribute(
                        func,
                        static_cast<CUfunction_attribute>(
                            torch::aot_inductor::kFuncAttrSharedMemoryMode),
                        torch::aot_inductor::kSharedMemoryModeAllowOversized
                    ));
                    return;
                }
            #endif
                CUDA_DRIVER_CHECK(cuFuncSetAttribute(
                    func,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    sharedMemBytes
                ))
                if (sharedMemBytes > 49152) {
                    CUDA_DRIVER_CHECK(cuFuncSetCacheConfig(func, CU_FUNC_CACHE_PREFER_SHARED))
                }
            }

            static inline CUfunction loadKernel(
                    std::string filePath,
                    const std::string &funcName,
                    uint32_t sharedMemBytes,
                    const std::optional<std::string> &cubinDir = std::nullopt,
                    std::vector<CUmodule>* loaded_modules = nullptr) {
                if (cubinDir) {
                    std::filesystem::path p1{*cubinDir};
                    std::filesystem::path p2{filePath};
                    filePath = (p1 / p2.filename()).string();
                }

                CUmodule mod;
                CUfunction func;
            #if defined(USE_ROCM) && defined(_WIN32)
                // hipModuleLoad keeps the file locked after hipModuleUnload, so read it into
                // memory and load it with hipModuleLoadData; the file is then never held open.
                std::ifstream file(filePath, std::ios::binary);
                if (!file) {
                    throw std::runtime_error("Failed to open " + filePath);
                }
                std::vector<char> image(
                    (std::istreambuf_iterator<char>(file)),
                    std::istreambuf_iterator<char>());
                CUDA_DRIVER_CHECK(cuModuleLoadData(&mod, image.data()));
            #else
                CUDA_DRIVER_CHECK(cuModuleLoad(&mod, filePath.c_str()));
            #endif
                if (loaded_modules) {
                    loaded_modules->push_back(mod);
                }
                CUDA_DRIVER_CHECK(cuModuleGetFunction(&func, mod, funcName.c_str()));
                setKernelSharedMemory(func, sharedMemBytes);
                return func;
            }

            static inline CUfunction loadKernel(
                    const void* start,
                    const std::string &funcName,
                    uint32_t sharedMemBytes,
                    std::vector<CUmodule>* loaded_modules = nullptr) {
                CUmodule mod;
                CUfunction func;
                CUDA_DRIVER_CHECK(cuModuleLoadData(&mod, start));
                if (loaded_modules) {
                    loaded_modules->push_back(mod);
                }
                CUDA_DRIVER_CHECK(cuModuleGetFunction(&func, mod, funcName.c_str()));
                setKernelSharedMemory(func, sharedMemBytes);
                return func;
            }

            __LAUNCH_KERNEL__
        """
        if self.cpp_kernel_launch_supports_pdl():
            launch_kernel = """
            static inline void launchKernel(
                    CUfunction func,
                    uint32_t gridX,
                    uint32_t gridY,
                    uint32_t gridZ,
                    uint32_t numWarps,
                    uint32_t sharedMemBytes,
                    void* args[],
                    cudaStream_t stream,
                    bool launchPdl,
                    uint32_t numCtas = 1) {
                if (!launchPdl && numCtas == 1) {
                    CUDA_DRIVER_CHECK(cuLaunchKernel(
                        func, gridX, gridY, gridZ, __WARP_SIZE__*numWarps, 1, 1, sharedMemBytes, stream, args, nullptr
                    ));
                    return;
                }

                CUlaunchAttribute launchAttr[3]{};
                unsigned int numAttrs = 0;
                if (launchPdl) {
                    launchAttr[numAttrs].id =
                        CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
                    launchAttr[numAttrs++].value.programmaticStreamSerializationAllowed = 1;
                }
                // Same cluster launch as Triton's own launcher.
                if (numCtas > 1) {
                    launchAttr[numAttrs].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
                    launchAttr[numAttrs].value.clusterDim.x = numCtas;
                    launchAttr[numAttrs].value.clusterDim.y = 1;
                    launchAttr[numAttrs++].value.clusterDim.z = 1;
                    launchAttr[numAttrs].id =
                        CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE;
                    launchAttr[numAttrs++].value.clusterSchedulingPolicyPreference =
                        CU_CLUSTER_SCHEDULING_POLICY_SPREAD;
                }

                CUlaunchConfig launchConfig{};
                launchConfig.gridDimX = gridX * numCtas;
                launchConfig.gridDimY = gridY;
                launchConfig.gridDimZ = gridZ;
                launchConfig.blockDimX = __WARP_SIZE__ * numWarps;
                launchConfig.blockDimY = 1;
                launchConfig.blockDimZ = 1;
                launchConfig.sharedMemBytes = sharedMemBytes;
                launchConfig.hStream = stream;
                launchConfig.attrs = launchAttr;
                launchConfig.numAttrs = numAttrs;
                CUDA_DRIVER_CHECK(
                    cuLaunchKernelEx(&launchConfig, func, args, nullptr));
            }
            """
        else:
            launch_kernel = """
            static inline void launchKernel(
                    CUfunction func,
                    uint32_t gridX,
                    uint32_t gridY,
                    uint32_t gridZ,
                    uint32_t numWarps,
                    uint32_t sharedMemBytes,
                    void* args[],
                    cudaStream_t stream) {
                CUDA_DRIVER_CHECK(cuLaunchKernel(
                    func, gridX, gridY, gridZ, __WARP_SIZE__*numWarps, 1, 1, sharedMemBytes, stream, args, nullptr
                ));
            }
            """

        if torch.version.hip is not None and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            warp_size = get_warp_size(device)
        else:
            warp_size = 32
        return source_codes.replace("__LAUNCH_KERNEL__", launch_kernel.strip()).replace(
            "__WARP_SIZE__", str(warp_size)
        )

    def tma_descriptor_helpers(self) -> str:
        """
        CUDA helper functions for initializing TMA Descriptors on host side
        """
        if torch.version.hip is not None:
            raise RuntimeError("Host-side TMA descriptors not supported on HIP.")

        # helper functions for initializing 1D and 2D TMA descriptors in C++. borrowed from the Triton code here:
        # Old APIs (fill(1|2)DTMADescriptor):
        # https://github.com/triton-lang/triton/blob/6af4f88591c85de079d8a36a4d7dba67918e2b39/third_party/nvidia/backend/driver.c#L283
        # New APIs (fillTMADescriptor):
        # https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.c#L283
        # Guarded: the constant-folding graph's code is spliced into the main
        # graph's file, and each graph's wrapper emits these once.
        return """
            #if !defined(USE_ROCM) && defined(CUDA_VERSION) && CUDA_VERSION >= 12000 \\
                && !defined(AOTI_TORCH_TMA_DESCRIPTOR_HELPERS)
            #define AOTI_TORCH_TMA_DESCRIPTOR_HELPERS
            [[maybe_unused]] static void init1DTMADescriptor(
                    CUtensorMap* m,
                    void* globalAddress,
                    uint64_t dim,
                    uint32_t blockDim,
                    uint32_t elementSize) {
                uint64_t dims[1] = {dim};
                uint64_t globalStrides[1] = {dim * elementSize};
                uint32_t tensorDims[1] = {blockDim};
                uint32_t elementStrides[1] = {1};

                CUtensorMapDataType type;
                switch (elementSize) {
                case 1:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
                    break;
                case 2:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT16;
                    break;
                case 4:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT32;
                    break;
                default:
                    throw std::runtime_error("elementSize must be 1, 2, or 4");
                }

                if (elementSize * blockDim < 32) {
                    throw std::runtime_error("block size too small");
                }

                int rank = 1;

                CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(
                    m, type, rank, globalAddress, dims,
                    globalStrides, tensorDims, elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            }

            [[maybe_unused]] static void init2DTMADescriptor(
                    CUtensorMap* m,
                    void* globalAddress,
                    uint64_t dim1,
                    uint64_t dim0,
                    uint32_t blockDim1,
                    uint32_t blockDim0,
                    uint32_t elementSize) {
                uint64_t dims[2] = {dim0, dim1};
                uint32_t tensorDims[2] = {blockDim0, blockDim1};
                uint64_t globalStrides[2] = {dims[0] * elementSize,
                                             dims[0] * dims[1] * elementSize};
                uint32_t elementStrides[2] = {1, 1};

                CUtensorMapDataType type;
                switch (elementSize) {
                case 1:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
                    break;
                case 2:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT16;
                    break;
                case 4:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT32;
                    break;
                default:
                    throw std::runtime_error("elementSize must be 1, 2, or 4");
                }

                int rank = 2;

                CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
                uint32_t contigDimSizeInByte = elementSize * tensorDims[0];
                if (contigDimSizeInByte >= 128) {
                    swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
                } else if (contigDimSizeInByte >= 64) {
                    swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
                } else if (contigDimSizeInByte >= 32) {
                    swizzle = CU_TENSOR_MAP_SWIZZLE_32B;
                } else {
                    throw std::runtime_error("block size too small");
                }

                if (contigDimSizeInByte > 128) {
                    tensorDims[0] = 128 / elementSize;
                }

                CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(
                    m, type, rank, globalAddress, dims,
                    globalStrides, tensorDims, elementStrides, CU_TENSOR_MAP_INTERLEAVE_NONE,
                    swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            }

            [[maybe_unused]] static void initTMADescriptor(
                CUtensorMap* m,
                void* globalAddress,
                int elemSize,
                int rank,
                uint32_t* blockSize,
                uint64_t* shape,
                int64_t* stride
            ) {
                uint32_t elementStrides[5] = {1, 1, 1, 1, 1};
                uint32_t blockSizeInt[5];
                uint64_t shapeInt[5];
                uint64_t stridesLL[5];

                // Reorder blockSize (reverse the order)
                for (int i = 0; i < rank; ++i) {
                    blockSizeInt[rank - i - 1] = blockSize[i];
                }

                // Reorder shape (reverse the order)
                for (int i = 0; i < rank; ++i) {
                    shapeInt[rank - i - 1] = shape[i];
                }

                // Reorder and calculate strides
                for (int i = 0; i + 1 < rank; ++i) {
                    stridesLL[rank - i - 2] =
                        elemSize * static_cast<uint64_t>(stride[i]);
                }
                stridesLL[rank - 1] =
                    shapeInt[rank - 1] * (rank == 1 ? elemSize : stridesLL[rank - 2]);

                CUtensorMapDataType type;
                // In Triton this is computed ahead of time; but for simplicity
                // in the PyTorch version we copied this code from the old
                // TMA API handling (i.e. init2DTMADescriptor)
                switch (elemSize) {
                case 1:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT8;
                    break;
                case 2:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT16;
                    break;
                case 4:
                    type = CU_TENSOR_MAP_DATA_TYPE_UINT32;
                    break;
                default:
                    throw std::runtime_error("elemSize must be 1, 2, or 4");
                }

                // Calculate the size of the most contiguous dimension in bytes
                CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
                uint32_t contigDimSizeInByte = elemSize * blockSizeInt[0];
                if (rank == 1) {
                    // rank 1 should not be swizzled
                    swizzle = CU_TENSOR_MAP_SWIZZLE_NONE;
                } else if (contigDimSizeInByte >= 128) {
                    swizzle = CU_TENSOR_MAP_SWIZZLE_128B;
                } else if (contigDimSizeInByte >= 64) {
                    swizzle = CU_TENSOR_MAP_SWIZZLE_64B;
                } else if (contigDimSizeInByte >= 32) {
                    swizzle = CU_TENSOR_MAP_SWIZZLE_32B;
                } else {
                    throw std::runtime_error("block size too small");
                }

                CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(
                    m, type, rank, globalAddress,
                    shapeInt, stridesLL, blockSizeInt, elementStrides,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, (CUtensorMapSwizzle)swizzle,
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            }

            [[maybe_unused]] static void initTMADescriptorWithMetadata(
                CUtensorMap* m,
                void* globalAddress,
                int elemSize,
                int elemType,
                int rank,
                uint32_t* blockSize,
                uint64_t* shape,
                int64_t* stride,
                int swizzle,
                int fp4Padded
            ) {
                if (rank < 1 || rank > 5) {
                    throw std::runtime_error("TMA descriptor rank must be between 1 and 5");
                }

                uint32_t elementStrides[5] = {1, 1, 1, 1, 1};
                uint32_t blockSizeInt[5] = {0, 0, 0, 0, 0};
                uint64_t shapeInt[5] = {0, 0, 0, 0, 0};
                uint64_t stridesLL[5] = {0, 0, 0, 0, 0};

                for (int i = 0; i < rank; ++i) {
                    blockSizeInt[rank - i - 1] = blockSize[i];
                    uint64_t dim = shape[i];
                    if (fp4Padded && i == rank - 1) {
                        dim *= 2;
                    }
                    shapeInt[rank - i - 1] = dim;
                }

                for (int i = 0; i + 1 < rank; ++i) {
                    stridesLL[rank - i - 2] =
                        elemSize * static_cast<uint64_t>(stride[i]);
                }
                stridesLL[rank - 1] =
                    shapeInt[rank - 1] * (rank == 1 ? elemSize : stridesLL[rank - 2]);

                CUDA_DRIVER_CHECK(cuTensorMapEncodeTiled(
                    m, static_cast<CUtensorMapDataType>(elemType), rank, globalAddress,
                    shapeInt, stridesLL, blockSizeInt, elementStrides,
                    CU_TENSOR_MAP_INTERLEAVE_NONE,
                    static_cast<CUtensorMapSwizzle>(swizzle),
                    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));

                int driverVersion = -1;
                cuDriverGetVersion(&driverVersion);
                if (driverVersion <= 13010) {
                    int64_t maxByteIndex = 0;
                    for (int i = 0; i < rank; ++i) {
                        int64_t bytesStride =
                            i == 0 ? elemSize : static_cast<int64_t>(stridesLL[i - 1]);
                        maxByteIndex +=
                            (static_cast<int64_t>(shapeInt[i]) - 1) * bytesStride;
                    }
                    if (maxByteIndex + 1 < 128 * 1024) {
                        reinterpret_cast<uint64_t*>(m)[1] &= ~(1ULL << 21);
                    }
                }
            }

            struct StableTMADescriptor {
                CUtensorMap m;
                void* global_address;
                uint32_t block_shape[5];
                int32_t kernel_shape[5];
                uint64_t global_shape[5];
                int64_t strides[5];
            };
            #endif
        """

    def cpp_stream_type(self) -> str:
        return "cudaStream_t"

    def aoti_get_stream(self) -> str:
        return "aoti_torch_get_current_cuda_stream"

    def cpp_kernel_type(self) -> str:
        return "CUfunction"

    def cpp_device_ptr(self) -> str:
        return "CUdeviceptr"

    def aten_device_type(self) -> str:
        return "at::kCUDA"

    def cpp_scratch(
        self, idx: int, workspace: TritonScratchWorkspace, prefix: str | None = None
    ) -> tuple[list[str], str] | None:
        prefix = f"{prefix}_" if prefix else ""
        var_name = f"{prefix}scratch_{idx}"
        if workspace.size > 0:
            size_expr = (
                f"static_cast<int64_t>({workspace.size}) * grid_0 * grid_1 * grid_2"
            )
            size_array = f"int64_t {var_name}_size[] = {{{size_expr}}};"
            stride_array = f"int64_t {var_name}_stride[] = {{1}};"
            device_type = workspace.generate_device_type_str()
            device_idx = "device_idx_"

            return (
                [
                    f"{size_array}",
                    f"{stride_array}",
                    f"AtenTensorHandle {var_name}_handle;",
                    (
                        f"AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(1, {var_name}_size, {var_name}_stride, "
                        f"{workspace.generate_dtype_str()}, {device_type}, {device_idx}, &{var_name}_handle));"
                    ),
                    f"RAIIAtenTensorHandle {var_name}_tensor({var_name}_handle);",
                    f"CUdeviceptr {var_name} = reinterpret_cast<CUdeviceptr>({var_name}_tensor.data_ptr());",
                ],
                var_name,
            )
        else:
            return [f"CUdeviceptr {var_name} = 0;"], var_name


register_device_op_overrides("cuda", CUDADeviceOpOverrides())
