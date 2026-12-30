#include <ATen/ATen.h>
#include <ATen/xpu/Sleep.h>
#include <ATen/xpu/XPUContext.h>
#include <ATen/xpu/XPUGeneratorImpl.h>
#include <ATen/xpu/XPUGraphsUtils.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <c10/xpu/XPUFunctions.h>
#include <torch/csrc/Module.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/profiler/python/combined_traceback.h>
#include <torch/csrc/utils/device_lazy_init.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/xpu/Module.h>
#include <torch/csrc/xpu/XPUPluggableAllocator.h>
#include <torch/csrc/xpu/memory_snapshot.h>

using namespace torch;

// XPU management methods

static PyObject* THXPModule_getArchFlags(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
#ifdef XPU_ARCH_FLAGS
  static const std::string flags = std::string(C10_STRINGIZE(XPU_ARCH_FLAGS));
  return THPUtils_packString(flags);
#else
  Py_RETURN_NONE;
#endif
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_isInBadFork_wrap(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(torch::utils::is_device_in_bad_fork(at::kXPU));
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_setDevice_wrap(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to set_device");

  auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::xpu::set_device(device_index);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_exchangeDevice_wrap(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to exchange_device");

  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (device_index < 0) {
    return THPUtils_packInt32(-1);
  }

  torch::utils::device_lazy_init(at::kXPU);
  auto current_device = c10::xpu::exchange_device(device_index);

  return THPUtils_packDeviceIndex(current_device);
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_maybeExchangeDevice_wrap(
    PyObject* self,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to maybe_exchange_device");

  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (device_index < 0) {
    return THPUtils_packInt32(-1);
  }

  torch::utils::device_lazy_init(at::kXPU);
  auto current_device = c10::xpu::maybe_exchange_device(device_index);

  return THPUtils_packDeviceIndex(current_device);
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_getDevice_wrap(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS

  auto device_index = c10::xpu::current_device();

  return THPUtils_packDeviceIndex(device_index);
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_getDeviceCount_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  // Note: This is distinct from initExtension because a stub xpu implementation
  // has some working functions (e.g. device_count) but cannot fully initialize.
  torch::utils::register_fork_handler_for_device_init(at::kXPU);
  return THPUtils_packUInt64(at::xpu::device_count());
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_getCurrentStream_wrap(
    PyObject* self,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to current_stream");
  auto c10_device_index = THPUtils_unpackDeviceIndex(device_index);
  auto stream = at::xpu::getCurrentXPUStream(c10_device_index);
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

static PyObject* THXPModule_getCurrentStream_raw(
    PyObject* self,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index),
      "invalid argument to getCurrentRawStream");
  auto c10_device_index = THPUtils_unpackDeviceIndex(device_index);
  return PyLong_FromVoidPtr(
      &at::xpu::getCurrentXPUStream(c10_device_index).queue());
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_setStream_wrap(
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

  auto stream = at::xpu::XPUStream::unpack3(
      stream_id,
      static_cast<c10::DeviceIndex>(device_index),
      static_cast<c10::DeviceType>(device_type));

  auto device = c10::xpu::current_device();
  if (device != stream.device_index()) {
    c10::xpu::set_device(stream.device_index());
  }
  at::xpu::setCurrentXPUStream(stream);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_xpuSynchronize(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to synchronize");
  auto device_index = THPUtils_unpackDeviceIndex(arg);
  {
    pybind11::gil_scoped_release no_gil;
    c10::xpu::syncStreamsOnDevice(device_index);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_emptyCache(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    c10::xpu::XPUCachingAllocator::emptyCache();
  }
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

static PyObject* THXPModule_memoryStats(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to memory_stats");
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

  const DeviceStats stats =
      c10::xpu::XPUCachingAllocator::getDeviceStats(device_index);

  py::dict result;
  result["num_ooms"] = stats.num_ooms;
  result["allocation"] = statArrayToDict(stats.allocation);
  result["segment"] = statArrayToDict(stats.segment);
  result["active"] = statArrayToDict(stats.active);
  result["inactive_split"] = statArrayToDict(stats.inactive_split);
  result["allocated_bytes"] = statArrayToDict(stats.allocated_bytes);
  result["reserved_bytes"] = statArrayToDict(stats.reserved_bytes);
  result["active_bytes"] = statArrayToDict(stats.active_bytes);
  result["inactive_split_bytes"] = statArrayToDict(stats.inactive_split_bytes);
  result["requested_bytes"] = statArrayToDict(stats.requested_bytes);

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_resetPeakMemoryStats(
    PyObject* self,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to reset_peak_memory_stats");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::xpu::XPUCachingAllocator::resetPeakStats(device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

static PyObject* THXPModule_resetAccumulatedMemoryStats(
    PyObject* self,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "invalid argument to reset_accumulated_memory_stats");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::xpu::XPUCachingAllocator::resetAccumulatedStats(device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

namespace {

void removeStorageDeleterFns(
    const std::vector<c10::StorageImpl*>& stale_live_storages,
    std::unordered_set<void*> definitely_stale_pointers) {
  for (c10::StorageImpl* stale_storage : stale_live_storages) {
    auto ptr = stale_storage->data_ptr().get();
    auto allocated_pointer = definitely_stale_pointers.find(ptr);
    TORCH_CHECK(allocated_pointer != definitely_stale_pointers.end());
    auto t = c10::xpu::XPUCachingAllocator::get();
    bool succeeded = stale_storage->mutable_data_ptr().compare_exchange_deleter(
        t->raw_deleter(), &c10::detail::deleteNothing);

    TORCH_CHECK(
        succeeded,
        "Unexpected deleter function on storage, could not swap function");
  }
}

void addStorageDeleterFns(
    std::vector<c10::StorageImpl*>& storages_to_add_deleters_to,
    c10::xpu::XPUCachingAllocator::CheckpointDelta& delta) {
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

} // namespace

// XPU module initialization

static void registerXpuDeviceProperties(PyObject* module) {
  // Add _xpuDeviceProperties class to torch._C
  using namespace c10::xpu;
  auto get_device_type = [](const DeviceProp& prop) {
    std::ostringstream stream;
    using namespace sycl::info;
    switch (prop.device_type) {
      case device_type::cpu:
        stream << "cpu";
        break;
      case device_type::gpu:
        stream << "gpu";
        break;
      case device_type::accelerator:
        stream << "accelerator";
        break;
      case device_type::host:
        stream << "host";
        break;
      default:
        stream << "unknown device type:"
               << static_cast<typename std::underlying_type_t<device_type>>(
                      prop.device_type);
        break;
    }
    return std::move(stream).str();
  };
  auto xe_core_count = [](const DeviceProp& prop) {
    return (prop.gpu_eu_count / prop.gpu_eu_count_per_subslice);
  };
  auto get_device_architecture = [](const DeviceProp& prop) {
    return static_cast<int64_t>(prop.architecture);
  };
  // Wrapper class for XPU UUID
  struct XPUuuid {
    XPUuuid(const std::array<unsigned char, 16>& uuid) : bytes(uuid) {}
    const std::array<unsigned char, 16>& bytes{};
  };
  auto m = py::handle(module).cast<py::module>();

  py::class_<XPUuuid>(m, "_XPUuuid")
      .def_property_readonly(
          "bytes",
          [](const XPUuuid& uuid) {
            return std::vector<uint8_t>(uuid.bytes.begin(), uuid.bytes.end());
          })
      .def("__str__", [](const XPUuuid& uuid) {
        return uuid_to_string(reinterpret_cast<const char*>(uuid.bytes.data()));
      });

#define DEFINE_READONLY_MEMBER(member) \
  def_readonly(#member, &DeviceProp::member)

#define THXP_FORALL_DEVICE_PROPERTIES(_)               \
  py::class_<DeviceProp>(m, "_XpuDeviceProperties")    \
      ._(name)                                         \
      ._(platform_name)                                \
      ._(vendor)                                       \
      ._(device_id)                                    \
      ._(driver_version)                               \
      ._(version)                                      \
      ._(max_compute_units)                            \
      ._(gpu_eu_count)                                 \
      ._(max_work_group_size)                          \
      ._(max_num_sub_groups)                           \
      ._(memory_clock_rate)                            \
      ._(memory_bus_width)                             \
      ._(sub_group_sizes)                              \
      ._(local_mem_size)                               \
      ._(has_fp16)                                     \
      ._(has_fp64)                                     \
      ._(has_atomic64)                                 \
      ._(has_bfloat16_conversions)                     \
      ._(has_subgroup_matrix_multiply_accumulate)      \
      ._(has_subgroup_matrix_multiply_accumulate_tf32) \
      ._(has_subgroup_2d_block_io)

  THXP_FORALL_DEVICE_PROPERTIES(DEFINE_READONLY_MEMBER)
      .def_readonly("is_integrated_gpu", &DeviceProp::is_integrated_gpu)
      .def_readonly("total_memory", &DeviceProp::global_mem_size)
      // TODO: Expose cache size by level when available from SYCL
      .def_readonly("last_level_cache_size", &DeviceProp::global_mem_cache_size)
      .def_property_readonly("gpu_subslice_count", xe_core_count)
      .def_property_readonly("xe_core_count", xe_core_count)
      .def_property_readonly("architecture", get_device_architecture)
      .def_property_readonly("type", get_device_type)
      .def_property_readonly(
          "uuid",
          [](const DeviceProp& prop) -> XPUuuid { return XPUuuid(prop.uuid); })
      .def(
          "__repr__",
          [&get_device_type, &xe_core_count](const DeviceProp& prop) {
            std::ostringstream stream;
            stream << "_XpuDeviceProperties(name='" << prop.name
                   << "', platform_name='" << prop.platform_name << "', type='"
                   << get_device_type(prop) << "', device_id=0x" << std::hex
                   << std::uppercase << prop.device_id << std::dec << ", uuid="
                   << uuid_to_string(
                          reinterpret_cast<const char*>(prop.uuid.data()))
                   << ", driver_version='" << prop.driver_version
                   << "', total_memory="
                   << prop.global_mem_size / (1024ull * 1024)
                   << "MB, local_mem_size=" << prop.local_mem_size / 1024ull
                   << "KB, last_level_cache_size="
                   << prop.global_mem_cache_size / 1024ull
                   << "KB, max_compute_units=" << prop.max_compute_units
                   << ", memory_clock_rate=" << prop.memory_clock_rate
                   << "MHz, memory_bus_width=" << prop.memory_bus_width
                   << "-bit, gpu_eu_count=" << prop.gpu_eu_count
                   << ", xe_core_count=" << xe_core_count(prop)
                   << ", max_work_group_size=" << prop.max_work_group_size
                   << ", max_num_sub_groups=" << prop.max_num_sub_groups
                   << ", sub_group_sizes=[" << prop.sub_group_sizes
                   << "], has_fp16=" << prop.has_fp16
                   << ", has_fp64=" << prop.has_fp64
                   << ", has_atomic64=" << prop.has_atomic64
                   << ", is_integrated_gpu=" << prop.is_integrated_gpu << ")";
            return std::move(stream).str();
          });
}

static void registerXpuPluggableAllocator(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();

  py::class_<
      c10::xpu::XPUCachingAllocator::XPUAllocator,
      std::shared_ptr<c10::xpu::XPUCachingAllocator::XPUAllocator>>(
      m, "_xpu_XPUAllocator");

  // Register concrete XPUPluggableAllocator type with inheritance
  py::class_<
      torch::xpu::XPUPluggableAllocator::XPUPluggableAllocator,
      c10::xpu::XPUCachingAllocator::XPUAllocator,
      std::shared_ptr<
          torch::xpu::XPUPluggableAllocator::XPUPluggableAllocator>>(
      m, "_XPUPluggableAllocator");

  py::class_<
      c10::xpu::XPUCachingAllocator::AllocatorState,
      std::shared_ptr<c10::xpu::XPUCachingAllocator::AllocatorState>>(
      m, "_xpu_XPUAllocator_AllocatorState");

  m.def("_xpu_getAllocator", []() {
    return py::cast(torch::xpu::XPUPluggableAllocator::getCurrentAllocator());
  });
  m.def(
      "_xpu_changeCurrentAllocator",
      [](std::shared_ptr<c10::xpu::XPUCachingAllocator::XPUAllocator>
             allocator) {
        torch::xpu::XPUPluggableAllocator::changeCurrentAllocator(allocator);
      });
  m.def("_xpu_customAllocator", [](uint64_t malloc_ptr, uint64_t free_ptr) {
    using MallocFuncType = void*(size_t, int, sycl::queue*);
    using FreeFuncType = void(void*, size_t, int, sycl::queue*);
    std::function<MallocFuncType> malloc_fn =
        reinterpret_cast<MallocFuncType*>(malloc_ptr);
    std::function<FreeFuncType> free_fn =
        reinterpret_cast<FreeFuncType*>(free_ptr);
    return torch::xpu::XPUPluggableAllocator::createCustomAllocator(
        malloc_fn, free_fn);
  });
  m.def(
      "_xpu_getCheckpointState",
      [](c10::DeviceIndex device, c10::xpu::MempoolId_t id) {
        return c10::xpu::XPUCachingAllocator::getCheckpointState(device, id);
      });
  m.def(
      "_construct_XPU_Tensor_From_Storage_And_Metadata",
      [](py::dict& metadata, c10::Storage storage) {
        TORCH_CHECK(
            storage.device_type() == c10::DeviceType::XPU,
            "Expected XPU storage");
        auto dtype =
            scalarTypeToTypeMeta(toScalarType(metadata["dtype"].ptr()));
        constexpr c10::DispatchKeySet xpu_dispatch_keys(c10::DispatchKey::XPU);
        at::Tensor tensor = at::detail::make_tensor_base<c10::TensorImpl>(
            std::move(storage), xpu_dispatch_keys, dtype);
        tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
            metadata["size"].cast<std::vector<int64_t>>(),
            metadata["stride"].cast<std::vector<int64_t>>());
        tensor.unsafeGetTensorImpl()->set_storage_offset(
            metadata["storage_offset"].cast<int64_t>());
        return tensor;
      });
  m.def("_xpu_has_standard_deleter", [](size_t storage_impl_ptr) {
    auto* storage_impl = reinterpret_cast<c10::StorageImpl*>(storage_impl_ptr);
    if (storage_impl->device_type() != c10::DeviceType::XPU) {
      return false;
    }
    auto* allocator = c10::xpu::XPUCachingAllocator::get();
    return storage_impl->data_ptr().get_deleter() == allocator->raw_deleter();
  });
  m.def("_xpu_free_and_remove_deleter", [](size_t storage_impl_ptr) {
    auto* storage_impl = reinterpret_cast<c10::StorageImpl*>(storage_impl_ptr);
    TORCH_CHECK(
        storage_impl->device_type() == c10::DeviceType::XPU,
        "Expected XPU storage");
    auto* allocator = c10::xpu::XPUCachingAllocator::get();
    auto* data_ptr = storage_impl->data_ptr().get();
    bool succeeded = storage_impl->mutable_data_ptr().compare_exchange_deleter(
        allocator->raw_deleter(), c10::detail::deleteNothing);
    TORCH_CHECK(succeeded, "Expected standard deleter");
    allocator->raw_delete(data_ptr);
  });
  m.def(
      "_xpu_checkPoolLiveAllocations",
      [](c10::DeviceIndex device,
         at::xpu::MempoolId_t mempool_id,
         const py::set& expected_live_allocations) {
        std::unordered_set<void*> allocations;
        allocations.reserve(expected_live_allocations.size());
        for (auto& elem : expected_live_allocations) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          allocations.insert(reinterpret_cast<void*>(py::cast<size_t>(elem)));
        }
        return c10::xpu::XPUCachingAllocator::checkPoolLiveAllocations(
            device, mempool_id, allocations);
      });

  m.def(
      "_xpu_setCheckpointPoolState",
      [](c10::DeviceIndex device,
         std::shared_ptr<c10::xpu::XPUCachingAllocator::AllocatorState> pps,
         const std::vector<size_t>& stale_storages_ptr,
         const std::vector<size_t>& storages_to_add_deleters_to_ptr = {}) {
        std::unordered_set<c10::StorageImpl*> ptr_set;
        // iterate on std::vector for determinism
        std::vector<c10::StorageImpl*> ptrs;
        for (size_t ptr_int : stale_storages_ptr) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          c10::StorageImpl* ptr = (c10::StorageImpl*)ptr_int;
          if (!ptr_set.count(ptr)) {
            ptrs.push_back(ptr);
            ptr_set.insert(ptr);
          }
        }
        auto delta = c10::xpu::XPUCachingAllocator::setCheckpointPoolState(
            device, std::move(pps));
        auto& freed_pointers = delta.ptrs_freed;

        std::unordered_set<void*> allocd_set;
        for (auto& data_ptr : delta.dataptrs_allocd) {
          allocd_set.insert(data_ptr.get());
        }
        std::unordered_set<void*> freed_pointer_set;
        size_t definite_freed_count = 0;
        for (void* ptr : freed_pointers) {
          if (!allocd_set.count(ptr)) {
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
}

static void bindGetDeviceProperties(PyObject* module) {
  // Add method to torch.xpu
  auto m = py::handle(module).cast<py::module>();
  m.def(
      "_get_device_properties",
      [](c10::DeviceIndex device) -> c10::xpu::DeviceProp* {
        return at::xpu::getDeviceProperties(device);
      },
      py::return_value_policy::reference);
}

static void initXpuMethodBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();
  m.def(
      "_xpu_xpuCachingAllocator_raw_alloc",
      [](int64_t size, uintptr_t queue_ptr) {
        TORCH_CHECK_VALUE(
            size >= 0,
            "Invalid memory size: ",
            size,
            ". caching_allocator_alloc requires a non-negative size.");
        py::gil_scoped_release no_gil;
        return reinterpret_cast<uintptr_t>(
            c10::xpu::XPUCachingAllocator::raw_alloc_with_stream(
                static_cast<size_t>(size),
                // NOLINTNEXTLINE(performance-no-int-to-ptr)
                reinterpret_cast<sycl::queue*>(queue_ptr)));
      });
  m.def("_xpu_xpuCachingAllocator_raw_delete", [](uintptr_t mem_ptr) {
    py::gil_scoped_release no_gil;
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    c10::xpu::XPUCachingAllocator::raw_delete(reinterpret_cast<void*>(mem_ptr));
  });
  m.def("_xpu_getMemoryInfo", [](c10::DeviceIndex device_index) {
    py::gil_scoped_release no_gil;
    return at::getDeviceAllocator(at::kXPU)->getMemoryInfo(device_index);
  });
  m.def(
      "_xpu_getStreamFromExternal",
      [](uintptr_t data_ptr, c10::DeviceIndex device_index) {
        sycl::queue* ext_queue =
            // NOLINTNEXTLINE(performance-no-int-to-ptr)
            reinterpret_cast<sycl::queue*>(reinterpret_cast<void*>(data_ptr));
        at::xpu::XPUStream stream =
            c10::xpu::getStreamFromExternal(ext_queue, device_index);
        return std::make_tuple(
            stream.id(), stream.device_index(), stream.device_type());
      });
  // Like cuLaunchHostFunc: when an in-order queue reaches it, fn(arg) runs on
  // a host thread, and later work on the queue waits until fn returns. fn must
  // not call SYCL functions; fn and arg must stay valid until it has run.
  m.def(
      "_xpu_launchHostFunc",
      [](uintptr_t queue_ptr, uintptr_t fn, uintptr_t arg) {
        TORCH_CHECK(queue_ptr && fn, "_xpu_launchHostFunc: null queue or fn");
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        auto& queue = *reinterpret_cast<sycl::queue*>(queue_ptr);
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        auto callback = reinterpret_cast<void (*)(void*)>(fn);
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        auto data = reinterpret_cast<void*>(arg);
        sycl::ext::oneapi::experimental::host_task(
            queue, [=]() { callback(data); });
      });
  m.def(
      "_xpu_canDeviceAccessPeer",
      [](c10::DeviceIndex device, c10::DeviceIndex peer) {
        return at::xpu::canDeviceAccessPeer(device, peer);
      });
  m.def("_xpu_sleep", [](uint64_t cycles) { at::xpu::sleep(cycles); });
  m.def("_xpu_getMemoryFraction", [](c10::DeviceIndex device) {
    return c10::xpu::XPUCachingAllocator::getMemoryFraction(device);
  });
  m.def("_xpu_setMemoryFraction", [](double fraction, c10::DeviceIndex device) {
    c10::xpu::XPUCachingAllocator::setMemoryFraction(fraction, device);
  });
  m.def("_xpu_memorySnapshot", [](std::optional<c10::MempoolId_t> mempool_id) {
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
    py::str frames_s = "frames";
    py::str time_us_s = "time_us";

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
      // To ensure Python objects can be easily pickled, we represent the stream
      // as an integer rather than as a Stream object.
      segmentDict[stream_s] = reinterpret_cast<uint64_t>(segmentInfo.stream);
      segmentDict[segment_type_s] = (segmentInfo.is_large ? large_s : small_s);
      segmentDict[segment_pool_id] = segmentInfo.owner_private_pool_id;
      segmentDict[is_expandable_s] = segmentInfo.is_expandable;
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

    auto snapshot = c10::xpu::XPUCachingAllocator::snapshot(
        mempool_id.value_or(std::make_pair(0, 0)));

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

    const std::unordered_map<TraceEntry::Action, py::str> action_str_map = {
        {TraceEntry::ALLOC, alloc_s},
        {TraceEntry::FREE_REQUESTED, free_requested_s},
        {TraceEntry::FREE_COMPLETED, free_completed_s},
        {TraceEntry::SEGMENT_ALLOC, segment_alloc_s},
        {TraceEntry::SEGMENT_FREE, segment_free_s},
        {TraceEntry::SEGMENT_MAP, segment_map_s},
        {TraceEntry::SEGMENT_UNMAP, segment_unmap_s},
        {TraceEntry::SNAPSHOT, snapshot_s},
        {TraceEntry::OOM, oom_s},
        {TraceEntry::ANNOTATE, annotate_s},
    };

    auto action_to_str = [&](TraceEntry::Action action) {
      auto it = action_str_map.find(action);
      TORCH_INTERNAL_ASSERT(
          it != action_str_map.end(), "Unknown action type in TraceEntry");
      return it->second;
    };

    for (const auto& traceInfo : snapshot.device_traces) {
      py::list trace;
      for (const auto& te : traceInfo) {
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
        trace_entry[stream_s] = reinterpret_cast<uint64_t>(te.stream_);
        trace_entry[time_us_s] = te.time_.t_;
        trace.append(trace_entry);
      }
      traces.append(trace);
    }

    py::dict allocator_settings;
    py::str last_allocator_settings_s = "PYTORCH_ALLOC_CONF";
    py::str expandable_segments_s = "expandable_segments";

    allocator_settings[last_allocator_settings_s] =
        snapshot.config_metadata.last_allocator_settings;
    allocator_settings[expandable_segments_s] =
        snapshot.config_metadata.expandable_segments;

    py::dict result;
    result["segments"] = segments;
    result["device_traces"] = traces;
    result["allocator_settings"] = allocator_settings;

    auto frames = py_symbolize(to_gather_frames);
    for (const auto i : c10::irange(frames.size())) {
      to_gather_dest.at(i)[frames_s] = frames.at(i);
    }

    return result;
  });
  m.def("_xpu_recordMemoryHistory", &torch::xpu::_record_memory_history);
  m.def("_xpu_isHistoryEnabled", []() {
    return c10::xpu::XPUCachingAllocator::isHistoryEnabled();
  });
  m.def(
      "_xpu_beginAllocateCurrentThreadToPool",
      [](c10::DeviceIndex device, at::xpu::MempoolId_t mempool_id) {
        auto tid = std::this_thread::get_id();

        c10::xpu::XPUCachingAllocator::beginAllocateToPool(
            device, mempool_id, [=](sycl::queue*) {
              auto current_tid = std::this_thread::get_id();
              return current_tid == tid;
            });
      });
  m.def(
      "_xpu_endAllocateToPool",
      [](c10::DeviceIndex device, at::xpu::MempoolId_t mempool_id) {
        c10::xpu::XPUCachingAllocator::endAllocateToPool(device, mempool_id);
      });
  m.def(
      "_xpu_releasePool",
      [](c10::DeviceIndex device, at::xpu::MempoolId_t mempool_id) {
        c10::xpu::XPUCachingAllocator::releasePool(device, mempool_id);
      });
  m.def("_xpu_pinMemory", [](uintptr_t data_ptr, size_t size) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    c10::xpu::register_host_memory(reinterpret_cast<void*>(data_ptr), size);
  });
  m.def("_xpu_unpinMemory", [](uintptr_t data_ptr) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    c10::xpu::unregister_host_memory(reinterpret_cast<void*>(data_ptr));
  });
}

// Callback for python part. Used for additional initialization of python
// classes
static PyObject* THXPModule_initExtension(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  TORCH_INTERNAL_ASSERT(!torch::utils::is_device_in_bad_fork(at::kXPU));
  torch::utils::register_fork_handler_for_device_init(at::kXPU);
  at::globalContext().lazyInitDevice(c10::DeviceType::XPU);

  auto m = THPObjectPtr(PyImport_ImportModule("torch.xpu"));
  TORCH_CHECK_PYTHON(m);

  auto set_module_attr = [&](const char* name, PyObject* v) {
    TORCH_CHECK_PYTHON(PyObject_SetAttrString(m, name, v) >= 0);
  };

  auto num_gpus = c10::xpu::device_count();
  THPObjectPtr default_xpu_generators(
      PyTuple_New(static_cast<Py_ssize_t>(num_gpus)));
  for (const auto i : c10::irange(num_gpus)) {
    const auto& gen = at::xpu::detail::getDefaultXPUGenerator(i);
    auto* cast_gen = THPGenerator_initDefaultGenerator(gen);
    PyTuple_SetItem(default_xpu_generators.get(), i, cast_gen);
  }
  set_module_attr("default_generators", default_xpu_generators.get());
  bindGetDeviceProperties(m);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THXPModule_isCurrentStreamCapturing_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  if (at::xpu::currentStreamCaptureStatus() ==
      at::xpu::CaptureStatus::Executing) {
    Py_RETURN_FALSE;
  } else {
    Py_RETURN_TRUE;
  }
  END_HANDLE_TH_ERRORS
}

// NOLINTNEXTLINE(*-c-arrays*, *-global-variables)
static struct PyMethodDef _THXPModule_methods[] = {
    {.ml_name = "_xpu_init",
     .ml_meth = THXPModule_initExtension,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_setDevice",
     .ml_meth = THXPModule_setDevice_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_exchangeDevice",
     .ml_meth = THXPModule_exchangeDevice_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_maybeExchangeDevice",
     .ml_meth = THXPModule_maybeExchangeDevice_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_getDevice",
     .ml_meth = THXPModule_getDevice_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_getDeviceCount",
     .ml_meth = THXPModule_getDeviceCount_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_getArchFlags",
     .ml_meth = THXPModule_getArchFlags,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_isInBadFork",
     .ml_meth = THXPModule_isInBadFork_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_getCurrentStream",
     .ml_meth = THXPModule_getCurrentStream_wrap,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_getCurrentRawStream",
     .ml_meth = THXPModule_getCurrentStream_raw,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_isCurrentStreamCapturing",
     .ml_meth = THXPModule_isCurrentStreamCapturing_wrap,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_setStream",
     .ml_meth = castPyCFunctionWithKeywords(THXPModule_setStream_wrap),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_synchronize",
     .ml_meth = THXPModule_xpuSynchronize,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_emptyCache",
     .ml_meth = THXPModule_emptyCache,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_memoryStats",
     .ml_meth = THXPModule_memoryStats,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_resetAccumulatedMemoryStats",
     .ml_meth = THXPModule_resetAccumulatedMemoryStats,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_xpu_resetPeakMemoryStats",
     .ml_meth = THXPModule_resetPeakMemoryStats,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = nullptr}};

PyMethodDef* THXPModule_methods() {
  return _THXPModule_methods;
}

namespace torch::xpu {

void initModule(PyObject* module) {
  registerXpuDeviceProperties(module);
  registerXpuPluggableAllocator(module);
  initXpuMethodBindings(module);
}

} // namespace torch::xpu
