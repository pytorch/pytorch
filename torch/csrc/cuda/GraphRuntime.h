#pragma once

#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/bit_cast.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/cuda/CUDAPluggableAllocator.h>
#include <torch/csrc/cuda/graph_runtime/TensorInput.h>
#include <torch/csrc/utils/pybind.h>

#if !defined(USE_ROCM) && !defined(_WIN32)
#include <c10/cuda/driver_api.h>
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::cuda::param_graph {

inline std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>
make_dynamic_cudagraph_allocator() {
#if !defined(USE_ROCM) && !defined(_WIN32)
  struct DynamicCUDAGraphMemoryAllocator {
    DynamicCUDAGraphMemoryAllocator() = default;
    DynamicCUDAGraphMemoryAllocator(const DynamicCUDAGraphMemoryAllocator&) =
        delete;
    DynamicCUDAGraphMemoryAllocator& operator=(
        const DynamicCUDAGraphMemoryAllocator&) = delete;
    DynamicCUDAGraphMemoryAllocator(DynamicCUDAGraphMemoryAllocator&&) = delete;
    DynamicCUDAGraphMemoryAllocator& operator=(
        DynamicCUDAGraphMemoryAllocator&&) = delete;
    ~DynamicCUDAGraphMemoryAllocator() {
      for (const auto& [device, handle] : handles_) {
        CUresult err = c10::cuda::DriverAPI::get()->cuMemRelease_(handle);
        if (err != CUDA_SUCCESS) {
          const char* err_str = nullptr;
          if (c10::cuda::DriverAPI::get()->cuGetErrorString_(err, &err_str) ==
              CUDA_SUCCESS) {
            TORCH_WARN(
                "CUDA driver error releasing dynamic CUDAGraph allocator "
                "handle for device ",
                device,
                ": ",
                err_str);
          }
        }
      }
    }

    static constexpr size_t page_size() {
      return size_t{2} * 1024 * 1024;
    }

    static size_t round_up_to_page(size_t size) {
      size = std::max<size_t>(size, 1);
      return page_size() * ((size + page_size() - 1) / page_size());
    }

    CUmemGenericAllocationHandle handle_for_device(int device) {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = handles_.find(device);
      if (it != handles_.end()) {
        return it->second;
      }

      CUmemAllocationProp prop{};
      prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      prop.location.id = device;

      CUmemGenericAllocationHandle handle{};
      C10_CUDA_DRIVER_CHECK(c10::cuda::DriverAPI::get()->cuMemCreate_(
          &handle, page_size(), &prop, 0ULL));
      handles_.emplace(device, handle);
      return handle;
    }

    void* malloc(size_t size, int device, cudaStream_t /*stream*/) {
      c10::cuda::OptionalCUDAGuard device_guard(device);
      size_t rounded_size = round_up_to_page(size);
      CUmemGenericAllocationHandle handle = handle_for_device(device);

      CUdeviceptr ptr = 0;
      C10_CUDA_DRIVER_CHECK(c10::cuda::DriverAPI::get()->cuMemAddressReserve_(
          &ptr, rounded_size, 0ULL, 0, 0ULL));

      size_t mapped_size = 0;
      try {
        for (; mapped_size < rounded_size; mapped_size += page_size()) {
          C10_CUDA_DRIVER_CHECK(c10::cuda::DriverAPI::get()->cuMemMap_(
              ptr + mapped_size, page_size(), 0ULL, handle, 0ULL));
        }

        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = device;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        C10_CUDA_DRIVER_CHECK(c10::cuda::DriverAPI::get()->cuMemSetAccess_(
            ptr, rounded_size, &desc, 1));
      } catch (...) {
        if (mapped_size > 0) {
          c10::cuda::DriverAPI::get()->cuMemUnmap_(ptr, mapped_size);
        }
        c10::cuda::DriverAPI::get()->cuMemAddressFree_(ptr, rounded_size);
        throw;
      }

      // CUDA VMM returns device addresses as integers.
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      return reinterpret_cast<void*>(ptr);
    }

    void free(void* ptr, size_t size, int device, cudaStream_t stream) {
      if (ptr == nullptr) {
        return;
      }

      c10::cuda::OptionalCUDAGuard device_guard(device);
      cudaStreamCaptureStatus status{};
      c10::CaptureId_t capture_id{};
      C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &capture_id));
      TORCH_INTERNAL_ASSERT(
          status != cudaStreamCaptureStatusActive,
          "Dynamic CUDAGraph allocator memory must not be freed during CUDA "
          "graph capture");

      size_t rounded_size = round_up_to_page(size);
      CUdeviceptr base = reinterpret_cast<CUdeviceptr>(ptr);
      C10_CUDA_DRIVER_CHECK(
          c10::cuda::DriverAPI::get()->cuMemUnmap_(base, rounded_size));
      C10_CUDA_DRIVER_CHECK(
          c10::cuda::DriverAPI::get()->cuMemAddressFree_(base, rounded_size));
    }

    std::mutex mutex_;
    std::unordered_map<int, CUmemGenericAllocationHandle> handles_;
  };

  auto allocator_state = std::make_shared<DynamicCUDAGraphMemoryAllocator>();
  return torch::cuda::CUDAPluggableAllocator::createCustomAllocator(
      [allocator_state](size_t size, int device, cudaStream_t stream) {
        return allocator_state->malloc(size, device, stream);
      },
      [allocator_state](
          void* ptr, size_t size, int device, cudaStream_t stream) {
        allocator_state->free(ptr, size, device, stream);
      });
#else
  TORCH_CHECK(
      false,
      "Dynamic CUDAGraph memory allocator requires CUDA driver API support");
  return nullptr;
#endif
}

// Both captures share reservations. The second exposes each reservation 256
// bytes later, without launching either graph on the aliased physical pages.
inline py::tuple capture_allocators(
    const std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator>&
        backing) {
  struct Reservations {
    Reservations() = default;
    Reservations(const Reservations&) = delete;
    Reservations& operator=(const Reservations&) = delete;
    Reservations(Reservations&&) = delete;
    Reservations& operator=(Reservations&&) = delete;
    struct Allocation {
      void* ptr;
      size_t size;
      int device;
      cudaStream_t stream;
    };
    std::shared_ptr<c10::cuda::CUDACachingAllocator::CUDAAllocator> backing;
    std::vector<Allocation> allocations;
    size_t next = 0;
    std::mutex mutex;

    ~Reservations() {
      for (const auto& a : allocations) {
        try {
          backing->raw_delete(a.ptr);
        } catch (const c10::Error& error) {
          TORCH_WARN(
              "Unable to release graph capture memory: ",
              error.what_without_backtrace());
        }
      }
    }
  };
  auto state = std::make_shared<Reservations>();
  state->backing = backing;
  auto first = torch::cuda::CUDAPluggableAllocator::createCustomAllocator(
      [state](size_t size, int device, cudaStream_t stream) {
        TORCH_CHECK(size <= std::numeric_limits<size_t>::max() - 256);
        c10::cuda::OptionalCUDAGuard guard(device);
        std::lock_guard<std::mutex> lock(state->mutex);
        void* ptr = state->backing->raw_alloc_with_stream(size + 256, stream);
        state->allocations.push_back({ptr, size, device, stream});
        return ptr;
      },
      [state](void*, size_t, int, cudaStream_t) {});
  auto second = torch::cuda::CUDAPluggableAllocator::createCustomAllocator(
      [state](size_t size, int device, cudaStream_t stream) -> void* {
        std::lock_guard<std::mutex> lock(state->mutex);
        TORCH_CHECK(
            state->next < state->allocations.size(),
            "Shifted capture made additional allocations");
        const auto& a = state->allocations[state->next++];
        TORCH_CHECK(
            size == a.size && device == a.device && stream == a.stream,
            "Shifted capture allocation sequence changed");
        return static_cast<char*>(a.ptr) + 256;
      },
      [state](void*, size_t, int, cudaStream_t) {});
  return py::make_tuple(first, second);
}

inline py::list graph_nodes(
    at::cuda::CUDAGraph& graph,
    bool host_copies = false) {
#if !defined(USE_ROCM) && !defined(_WIN32) && CUDA_VERSION >= 12040
  auto* driver = c10::cuda::DriverAPI::get();
  auto raw = reinterpret_cast<CUgraph>(graph.raw_cuda_graph());
  size_t count = 0;
  C10_CUDA_DRIVER_CHECK(driver->cuGraphGetNodes_(raw, nullptr, &count));
  std::vector<CUgraphNode> nodes(count);
  C10_CUDA_DRIVER_CHECK(driver->cuGraphGetNodes_(raw, nodes.data(), &count));
#if CUDA_VERSION < 13000
  // The version-12030 entry point uses the edge-data ABI, unlike this header's
  // unversioned declaration on CUDA 12.
  auto get_edges =
      c10::bit_cast<decltype(&cuGraphGetEdges_v2)>(driver->cuGraphGetEdges_);
#else
  auto get_edges = driver->cuGraphGetEdges_;
#endif
  size_t edges = 0;
  C10_CUDA_DRIVER_CHECK(get_edges(raw, nullptr, nullptr, nullptr, &edges));
  std::vector<CUgraphNode> from(edges), to(edges);
  std::vector<CUgraphEdgeData> data(edges);
  C10_CUDA_DRIVER_CHECK(
      get_edges(raw, from.data(), to.data(), data.data(), &edges));
  std::unordered_map<CUgraphNode, size_t> indices;
  for (size_t i = 0; i < count; ++i) {
    indices.emplace(nodes[i], i);
  }
  std::vector<std::vector<size_t>> dependencies(count);
  for (size_t i = 0; i < edges; ++i) {
    TORCH_CHECK(
        data[i].type == 0 && data[i].from_port == 0 && data[i].to_port == 0,
        "Parameterized replay requires completion dependencies");
    dependencies[indices.at(to[i])].push_back(indices.at(from[i]));
  }
  py::list result;
  for (size_t i = 0; i < count; ++i) {
    py::dict row;
    row["node"] = reinterpret_cast<uintptr_t>(nodes[i]);
    row["dependencies"] = dependencies[i];
    CUgraphNodeType kind{};
    C10_CUDA_DRIVER_CHECK(driver->cuGraphNodeGetType_(nodes[i], &kind));
    if (kind == CU_GRAPH_NODE_TYPE_KERNEL) {
      row["kind"] = "kernel";
      CUDA_KERNEL_NODE_PARAMS p{};
      C10_CUDA_DRIVER_CHECK(driver->cuGraphKernelNodeGetParams_(nodes[i], &p));
      row["function"] = reinterpret_cast<uintptr_t>(p.func);
      row["grid"] = py::make_tuple(p.gridDimX, p.gridDimY, p.gridDimZ);
      row["block"] = py::make_tuple(p.blockDimX, p.blockDimY, p.blockDimZ);
      row["smem"] = p.sharedMemBytes;
      const char* packed = nullptr;
      const size_t* packed_size = nullptr;
      if (!p.kernelParams) {
        for (void** field = p.extra; field && *field != CU_LAUNCH_PARAM_END;
             field += 2) {
          if (*field == CU_LAUNCH_PARAM_BUFFER_POINTER) {
            packed = static_cast<const char*>(field[1]);
          } else if (*field == CU_LAUNCH_PARAM_BUFFER_SIZE) {
            packed_size = static_cast<const size_t*>(field[1]);
          }
        }
      }
      py::list images;
      row["packed"] = p.extra != nullptr;
      if (p.extra) {
        // Packed launches can contain only a struct's used prefix.
        TORCH_CHECK(
            !p.kernelParams && packed_size && (packed || *packed_size == 0),
            "Invalid packed CUDA kernel arguments");
        images.append(py::bytes(packed, *packed_size));
      } else {
        size_t offset = 0, size = 0;
        TORCH_CHECK(
            driver->cuFuncGetParamInfo_,
            "CUDA parameter reflection unavailable");
        for (size_t j = 0;; ++j) {
          const auto status =
              driver->cuFuncGetParamInfo_(p.func, j, &offset, &size);
          if (status == CUDA_ERROR_INVALID_VALUE) {
            break;
          }
          C10_CUDA_DRIVER_CHECK(status);
          TORCH_CHECK(p.kernelParams, "Missing CUDA kernel arguments");
          images.append(
              py::bytes(static_cast<const char*>(p.kernelParams[j]), size));
        }
      }
      row["images"] = images;
    } else if (kind == CU_GRAPH_NODE_TYPE_MEMSET) {
      row["kind"] = "memset";
      CUDA_MEMSET_NODE_PARAMS p{};
      C10_CUDA_DRIVER_CHECK(driver->cuGraphMemsetNodeGetParams_(nodes[i], &p));
      row["dst"] = static_cast<uintptr_t>(p.dst);
      row["value"] = p.value;
      row["element_size"] = p.elementSize;
      row["width"] = p.width;
      row["height"] = p.height;
      row["pitch"] = p.pitch;
    } else if (kind == CU_GRAPH_NODE_TYPE_MEMCPY) {
      row["kind"] = "memcpy";
      cudaMemcpy3DParms p{};
      C10_CUDA_CHECK(cudaGraphMemcpyNodeGetParams(
          reinterpret_cast<cudaGraphNode_t>(nodes[i]), &p));
      bool device_copy = p.kind == cudaMemcpyDeviceToDevice;
      bool host_copy = p.kind == cudaMemcpyHostToDevice;
      if (p.kind == cudaMemcpyDefault && !p.srcArray && !p.dstArray) {
        cudaPointerAttributes src{}, dst{};
        C10_CUDA_CHECK(cudaPointerGetAttributes(&src, p.srcPtr.ptr));
        C10_CUDA_CHECK(cudaPointerGetAttributes(&dst, p.dstPtr.ptr));
        device_copy = src.type == cudaMemoryTypeDevice &&
            dst.type == cudaMemoryTypeDevice;
        host_copy = (src.type == cudaMemoryTypeHost ||
                     src.type == cudaMemoryTypeUnregistered) &&
            dst.type == cudaMemoryTypeDevice;
      }
      TORCH_CHECK(
          (device_copy || (host_copies && host_copy)) && !p.srcArray &&
              !p.dstArray && p.extent.depth == 1 && p.srcPos.z == 0 &&
              p.dstPos.z == 0,
          "Parameterized replay supports only linear and pitched device copies");
      TORCH_CHECK(
          !host_copy || p.extent.height == 1,
          "Parameterized replay requires linear host copies");
      row["copy_kind"] = static_cast<int>(
          host_copy ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice);
      row["src"] = reinterpret_cast<uintptr_t>(p.srcPtr.ptr) + p.srcPos.x +
          p.srcPos.y * p.srcPtr.pitch;
      row["dst"] = reinterpret_cast<uintptr_t>(p.dstPtr.ptr) + p.dstPos.x +
          p.dstPos.y * p.dstPtr.pitch;
      row["bytes"] = p.extent.width * p.extent.height;
      row["width"] = p.extent.width;
      row["height"] = p.extent.height;
      row["src_pitch"] = p.srcPtr.pitch;
      row["dst_pitch"] = p.dstPtr.pitch;
    } else if (kind == CU_GRAPH_NODE_TYPE_EMPTY) {
      row["kind"] = "empty";
    } else if (kind == CU_GRAPH_NODE_TYPE_WAIT_EVENT) {
      row["kind"] = "event_wait";
    } else if (kind == CU_GRAPH_NODE_TYPE_EVENT_RECORD) {
      row["kind"] = "event_record";
    } else {
      TORCH_CHECK(false, "Unsupported parameterized graph node type ", kind);
    }
    result.append(std::move(row));
  }
  return result;
#else
  TORCH_CHECK(
      false, "Parameterized replay requires Linux and CUDA 12.4 or newer");
#endif
}

[[noreturn]] inline void invalid_input_key(const std::string& message) {
  // @allow-raw-throw: ValueError signals a capture decline.
  throw py::value_error(message);
}

inline py::tuple input_key(const py::sequence& inputs) {
  const size_t count = py::len(inputs);
  py::tuple values(count);
  py::tuple aliases(count);
  std::unordered_map<c10::StorageImpl*, size_t> owners;
  std::vector<std::pair<uintptr_t, uintptr_t>> spans;
  graph_runtime::TensorInputGuard input_types;
  py::object constant_type_check;
  std::unordered_map<PyTypeObject*, bool> constant_types;
  owners.reserve(count);
  spans.reserve(count);
  auto dimensions = [](c10::IntArrayRef shape) {
    py::tuple result(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      result[i] = shape[i];
    }
    return result;
  };
  for (size_t i = 0; i < count; ++i) {
    py::object value = inputs[i];
    aliases[i] = -1;
    if (input_types.check(value.ptr())) {
      const auto& tensor = THPVariable_Unpack(value.ptr());
      const bool host_scalar =
          tensor.device().is_cpu() && tensor.dim() == 0 && !tensor.is_pinned();
      if ((!tensor.is_cuda() && !host_scalar) ||
          tensor.layout() != at::kStrided) {
        invalid_input_key(
            py::str("input {} requires a strided CUDA tensor; got device={}, "
                    "layout={}, dtype={}, shape={}")
                .format(
                    i,
                    py::cast(tensor.device()),
                    py::handle(reinterpret_cast<PyObject*>(
                        torch::getTHPLayout(tensor.layout()))),
                    py::cast(tensor.scalar_type()),
                    dimensions(tensor.sizes()))
                .cast<std::string>());
      }
      const auto& storage = tensor.storage();
      const auto pointer =
          reinterpret_cast<uintptr_t>(storage.data_ptr().get());
      const auto nbytes = storage.nbytes();
      if (tensor.is_cuda() && nbytes && pointer % 256) {
        invalid_input_key("input storage is not 256-byte aligned");
      }
      py::object scalar = py::none();
      if (host_scalar) {
        auto bytes =
            tensor.detach().resolve_conj().resolve_neg().reshape({1}).view(
                at::kByte);
        scalar = py::bytes(
            static_cast<const char*>(bytes.const_data_ptr()), bytes.numel());
      }
      values[i] = py::make_tuple(
          py::make_tuple(
              tensor.scalar_type(),
              tensor.device(),
              dimensions(tensor.sizes()),
              dimensions(tensor.strides()),
              tensor.storage_offset(),
              tensor.requires_grad(),
              tensor.is_conj(),
              tensor.is_neg()),
          nbytes,
          scalar);
      auto [owner, inserted] =
          owners.emplace(storage.unsafeGetStorageImpl(), i);
      aliases[i] = owner->second;
      if (inserted && nbytes) {
        spans.emplace_back(pointer, pointer + nbytes);
      }
    } else if (PyFloat_CheckExact(value.ptr())) {
      const double number = PyFloat_AS_DOUBLE(value.ptr());
      uint64_t bits = 0;
      static_assert(sizeof(bits) == sizeof(number));
      std::memcpy(&bits, &number, sizeof(bits));
      std::array<char, sizeof(bits)> bytes{};
      for (size_t j = 0; j < bytes.size(); ++j) {
        bytes[j] = static_cast<char>(bits >> (8 * j));
      }
      values[i] = py::make_tuple(
          py::type::of(value), py::bytes(bytes.data(), bytes.size()));
    } else if (
        PyLong_CheckExact(value.ptr()) || PyBool_Check(value.ptr()) ||
        value.is_none()) {
      values[i] = py::make_tuple(py::type::of(value), value);
    } else {
      bool constant = false;
      if (!THPVariable_Check(value.ptr())) {
        auto [type, inserted] =
            constant_types.try_emplace(Py_TYPE(value.ptr()), false);
        if (inserted) {
          if (!constant_type_check) {
            constant_type_check =
                py::module_::import("torch._library.opaque_object")
                    .attr("is_opaque_constant_type");
          }
          type->second = constant_type_check(py::type::of(value)).cast<bool>();
        }
        constant = type->second;
      }
      if (!constant) {
        invalid_input_key(
            "unsupported input type " +
            py::str(py::type::of(value)).cast<std::string>());
      }
      // Registered constants supply the same equality/hash contract as Dynamo.
      values[i] = py::make_tuple(py::type::of(value), value);
    }
  }
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1; i < spans.size(); ++i) {
    if (spans[i - 1].second > spans[i].first) {
      invalid_input_key("overlapping independent input storages");
    }
  }
  return py::make_tuple(
      values,
      aliases,
      at::GradMode::is_enabled(),
      c10::InferenceMode::is_enabled());
}

inline void init_bindings(py::module& m) {
  m.def(
      "_cuda_hostTracePoolLog",
      [](int64_t device,
         std::tuple<int64_t, int64_t> pool,
         bool on,
         bool exact_size) {
        py::list result;
        for (const auto& [ptr, bytes] :
             c10::cuda::CUDACachingAllocator::takePoolLog(
                 static_cast<c10::DeviceIndex>(device),
                 {std::get<0>(pool), std::get<1>(pool)},
                 on,
                 exact_size)) {
          result.append(
              py::make_tuple(reinterpret_cast<uintptr_t>(ptr), bytes));
        }
        return result;
      },
      py::arg("device"),
      py::arg("pool"),
      py::arg("on"),
      py::arg("exact_size") = false);

  m.def("_cuda_graph_input_key", &input_key);
  m.def("_cuda_graph_storage_info", [](const at::Tensor& tensor) {
    const auto& storage = tensor.storage();
    return py::make_tuple(
        reinterpret_cast<uintptr_t>(storage.unsafeGetStorageImpl()),
        reinterpret_cast<uintptr_t>(storage.data_ptr().get()),
        storage.nbytes());
  });
  m.def("_cuda_graph_clear_workspaces", [](uintptr_t stream) {
    // Python exposes the opaque CUDA stream handle as an integer.
    at::cuda::clearCublasWorkspacesForStream(
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        reinterpret_cast<cudaStream_t>(stream));
  });
  m.def("_cuda_graph_capture_allocators", &capture_allocators);
  m.def(
      "_cuda_graph_runtime_nodes",
      &graph_nodes,
      py::arg("graph"),
      py::arg("host_copies") = false);
}

} // namespace torch::cuda::param_graph
