#include <ATen/Context.h>
#include <ATen/DeviceIPC.h>
#include <c10/core/AllocatorConfig.h>
#include <torch/csrc/DeviceAccelerator.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils.h>
#include <torch/csrc/utils/device_lazy_init.h>

namespace torch::accelerator {

namespace {

// The (key, value) pairs of `dict` as a new list, so that, on free-threaded
// Python, another thread cannot drop an item while it is converted.
std::vector<std::pair<py::object, py::object>> dictItems(py::handle dict) {
  PyObject* items = PyDict_Items(dict.ptr());
  if (!items) {
    throw py::error_already_set();
  }
  return py::reinterpret_steal<py::list>(items)
      .cast<std::vector<std::pair<py::object, py::object>>>();
}

// A SettingValue or SettingScalar from None, bool, int, float or str.
template <typename Value>
Value settingScalar(const std::string& key, py::handle value) {
  if (value.is_none()) {
    return std::monostate{};
  }
  if (py::isinstance<py::bool_>(value)) {
    return value.cast<bool>();
  }
  if (py::isinstance<py::int_>(value)) {
    const auto result = PyLong_AsUnsignedLongLong(value.ptr());
    if (result != static_cast<unsigned long long>(-1) || !PyErr_Occurred()) {
      return uint64_t{result};
    }
    PyErr_Clear();
    // A negative int stays an integer, so that an integer option rejects it
    // as a bad value (ValueError) and not as a bad type.
    const auto negative = PyLong_AsLongLong(value.ptr());
    if (negative == -1 && PyErr_Occurred()) {
      PyErr_Clear();
      TORCH_CHECK_VALUE(false, "Allocator option '", key, "' is out of range");
    }
    return int64_t{negative};
  }
  if (py::isinstance<py::float_>(value)) {
    return value.cast<double>();
  }
  TORCH_CHECK_TYPE(
      py::isinstance<py::str>(value),
      "Allocator option '",
      key,
      "' must be None, bool, int, float, str or a dict of those, got ",
      THPUtils_typename(value.ptr()));
  return value.cast<std::string>();
}

c10::CachingAllocator::SettingKey settingKey(
    const std::string& key,
    py::handle name) {
  if (py::isinstance<py::str>(name)) {
    return name.cast<std::string>();
  }
  TORCH_CHECK_TYPE(
      py::isinstance<py::int_>(name) && !py::isinstance<py::bool_>(name),
      "Allocator option '",
      key,
      "' dict keys must be int or str, got ",
      THPUtils_typename(name.ptr()));
  const auto result = PyLong_AsUnsignedLongLong(name.ptr());
  if (result == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
    PyErr_Clear();
    TORCH_CHECK_VALUE(
        false,
        "Allocator option '",
        key,
        "' dict keys must be non-negative integers below 2**64");
  }
  return result;
}

// Check whether the accelerator runtime is initialized without modifying
// torch::utils::is_device_initialized (so Python _lazy_init() is never skipped
// or prematurely marked complete while draining _queued_calls) and without
// triggering initialization or importing missing PrivateUse1/HPU modules.
bool isAcceleratorInitialized(c10::DeviceType device_type) {
  if (!torch::utils::is_device_lazy_init_supported(device_type)) {
    return true;
  }
  if (torch::utils::is_device_in_bad_fork(device_type)) {
    return false;
  }
  if (torch::utils::is_device_initialized(device_type) ||
      at::globalContext().isDeviceInitialized(device_type)) {
    return true;
  }
  if (device_type == at::kPrivateUse1 || device_type == at::kHPU) {
    std::string module_name =
        "torch." + at::DeviceTypeName(device_type, /*lower_case=*/true);
    PyObject* raw_module = PyImport_GetModule(py::str(module_name).ptr());
    if (!raw_module) {
      if (PyErr_Occurred()) {
        throw py::error_already_set();
      }
      return false;
    }
    auto module = py::reinterpret_steal<py::object>(raw_module);
    if (module.is_none()) {
      return false;
    }
    PyObject* raw_is_initialized = nullptr;
    int has_is_initialized = PyObject_GetOptionalAttrString(
        module.ptr(), "is_initialized", &raw_is_initialized);
    if (has_is_initialized < 0) {
      throw py::error_already_set();
    }
    if (has_is_initialized == 1) {
      auto is_initialized_fn =
          py::reinterpret_steal<py::object>(raw_is_initialized);
      PyObject* raw_res = PyObject_CallNoArgs(is_initialized_fn.ptr());
      if (!raw_res) {
        throw py::error_already_set();
      }
      auto res = py::reinterpret_steal<py::object>(raw_res);
      int truth = PyObject_IsTrue(res.ptr());
      if (truth < 0) {
        throw py::error_already_set();
      }
      return truth == 1;
    }
    if (device_type == at::kPrivateUse1) {
      // Match device_lazy_init(): a registered PrivateUse1 module without
      // _lazy_init (and without is_initialized) does not use lazy init.
      int has_lazy_init =
          PyObject_HasAttrStringWithError(module.ptr(), "_lazy_init");
      if (has_lazy_init < 0) {
        throw py::error_already_set();
      }
      return has_lazy_init == 0;
    }
  }
  return false;
}

} // namespace

void initModule(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();

  m.def("_accelerator_getAccelerator", []() -> std::optional<c10::Device> {
    // If no accelerator was available at compile time, return None.
    auto acc = at::getAccelerator(false);
    if (acc.has_value()) {
      return acc.value();
    } else {
      return std::nullopt;
    }
  });

  m.def("_accelerator_setDeviceIndex", [](c10::DeviceIndex device_index) {
    // If device index is negative, no-op
    if (device_index < 0) {
      return;
    }
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    at::accelerator::setDeviceIndex(device_index);
  });

  m.def("_accelerator_getDeviceIndex", []() {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    return at::accelerator::getDeviceIndex();
  });

  m.def("_accelerator_getDeviceCapability", [](c10::DeviceIndex device_index) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    auto caps = at::accelerator::getDeviceCapability(device_index);

    py::dict dict;

    py::set dtype_set;
    caps.forEachSupportedScalarType([&](c10::ScalarType dtype) {
      THPDtype* thp_dtype = torch::getTHPDtype(dtype);
      py::object dtype_obj =
          py::reinterpret_borrow<py::object>((PyObject*)thp_dtype);
      dtype_set.add(dtype_obj);
    });

    dict["supported_dtypes"] = dtype_set;
    return dict;
  });

  m.def("_accelerator_setStream", [](c10::Stream stream) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    // Set the current device to the device of stream
    if (at::accelerator::getDeviceIndex() != stream.device_index()) {
      at::accelerator::setDeviceIndex(stream.device_index());
    }
    at::accelerator::setCurrentStream(stream);
  });

  m.def("_accelerator_getStream", [](c10::DeviceIndex device_index) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    return at::accelerator::getCurrentStream(device_index);
  });

  m.def(
      "_accelerator_synchronizeDevice",
      [](std::optional<c10::DeviceIndex> device_index) {
        const auto device_type = at::accelerator::getAccelerator(true).value();
        if (!isAcceleratorInitialized(device_type)) {
          return;
        }
        const c10::DeviceIndex idx = device_index.has_value()
            ? *device_index
            : at::accelerator::getDeviceIndex();
        {
          py::gil_scoped_release no_gil;
          at::accelerator::synchronizeDevice(idx);
        }
      },
      py::arg("device_index") = std::nullopt,
      py::pos_only());

  m.def("_accelerator_exchangeDevice", [](c10::DeviceIndex device_index) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    return at::accelerator::exchangeDevice(device_index);
  });

  m.def("_accelerator_maybeExchangeDevice", [](c10::DeviceIndex device_index) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    return at::accelerator::maybeExchangeDevice(device_index);
  });

  m.def("_accelerator_init", []() {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
  });

  m.def("_accelerator_isAllocatorInitialized", []() {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    return at::getDeviceAllocator(device_type)->initialized();
  });

  m.def(
      "_accelerator_emptyCache",
      []() { at::accelerator::emptyCache(); },
      py::call_guard<py::gil_scoped_release>());

  m.def("_accelerator_emptyHostCache", []() {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    if (torch::utils::is_device_lazy_init_supported(device_type) &&
        !torch::utils::is_device_initialized(device_type)) {
      return;
    }
    at::accelerator::emptyHostCache();
  });

  m.def("_accelerator_getDeviceStats", [](c10::DeviceIndex device_index) {
    using c10::CachingAllocator::Stat;
    using c10::CachingAllocator::StatArray;
    using c10::CachingAllocator::StatType;
    using c10::CachingDeviceAllocator::DeviceStats;

    const auto stats = at::accelerator::getDeviceStats(device_index);
    const auto stat_to_dict = [](const Stat& stat) -> py::dict {
      py::dict dict;
      dict["current"] = stat.current;
      dict["peak"] = stat.peak;
      dict["allocated"] = stat.allocated;
      dict["freed"] = stat.freed;
      return dict;
    };

    const auto stat_array_to_dict = [=](const StatArray& stats) -> py::dict {
      const std::array<const char*, static_cast<size_t>(StatType::NUM_TYPES)>
          kStatTypeNames = {"all", "small_pool", "large_pool"};
      py::dict dict;
      for (const auto i : c10::irange(kStatTypeNames.size())) {
        dict[kStatTypeNames[i]] = stat_to_dict(stats[i]);
      }
      return dict;
    };

    py::dict result;
    result["num_alloc_retries"] = stats.num_alloc_retries;
    result["num_ooms"] = stats.num_ooms;
    result["max_split_size"] = stats.max_split_size;
    result["num_sync_all_streams"] = stats.num_sync_all_streams;
    result["num_device_alloc"] = stats.num_device_alloc;
    result["num_device_free"] = stats.num_device_free;
    result["allocated_bytes"] = stat_array_to_dict(stats.allocated_bytes);
    result["reserved_bytes"] = stat_array_to_dict(stats.reserved_bytes);
    result["active_bytes"] = stat_array_to_dict(stats.active_bytes);
    result["requested_bytes"] = stat_array_to_dict(stats.requested_bytes);
    result["allocation"] = stat_array_to_dict(stats.allocation);
    result["segment"] = stat_array_to_dict(stats.segment);
    result["active"] = stat_array_to_dict(stats.active);
    result["inactive_split"] = stat_array_to_dict(stats.inactive_split);
    result["inactive_split_bytes"] =
        stat_array_to_dict(stats.inactive_split_bytes);
    result["oversize_allocations"] = stat_to_dict(stats.oversize_allocations);
    result["oversize_segments"] = stat_to_dict(stats.oversize_segments);
    return result;
  });

  m.def(
      "_accelerator_resetAccumulatedStats", [](c10::DeviceIndex device_index) {
        at::accelerator::resetAccumulatedStats(device_index);
      });

  m.def("_accelerator_resetPeakStats", [](c10::DeviceIndex device_index) {
    at::accelerator::resetPeakStats(device_index);
  });

  m.def("_accelerator_getMemoryInfo", [](c10::DeviceIndex device_index) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    py::gil_scoped_release no_gil;
    return at::accelerator::getMemoryInfo(device_index);
  });

  m.def("_accelerator_ipcCollect", []() {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    at::detail::IPCCollect();
  });

  m.def("_accelerator_getAllocatorSettings", []() {
    return c10::CachingAllocator::getAllocatorSettings();
  });

  m.def("_accelerator_setAllocatorSettings", [](std::string env) {
    c10::CachingAllocator::setAllocatorSettings(env);
  });

  m.def("_accelerator_getAllocatorSettingsDict", []() {
    return c10::CachingAllocator::getAllocatorSettingsDict();
  });

  m.def("_accelerator_setAllocatorSettingsDict", [](const py::dict& settings) {
    using c10::CachingAllocator::SettingDict;
    using c10::CachingAllocator::SettingScalar;
    using c10::CachingAllocator::SettingValue;
    c10::CachingAllocator::Settings converted;
    for (const auto& [key, value] : dictItems(settings)) {
      TORCH_CHECK_TYPE(
          py::isinstance<py::str>(key),
          "Allocator option names must be str, got ",
          THPUtils_typename(key.ptr()));
      const auto name = key.cast<std::string>();
      if (!py::isinstance<py::dict>(value)) {
        converted.emplace(name, settingScalar<SettingValue>(name, value));
        continue;
      }
      SettingDict dict;
      for (const auto& [k, v] : dictItems(value)) {
        dict.emplace(
            settingKey(name, k), settingScalar<SettingScalar>(name, v));
      }
      converted.emplace(name, std::move(dict));
    }
    c10::CachingAllocator::setAllocatorSettingsDict(std::move(converted));
  });

  m.def("_accelerator_getDefaultGenerator", [](c10::DeviceIndex device_index) {
    const auto device_type = at::accelerator::getAccelerator(true).value();
    torch::utils::maybe_initialize_device(device_type);
    return at::accelerator::getDefaultGenerator(device_index);
  });

  // Accelerator Graph class binding
  py::class_<at::accelerator::Graph, std::shared_ptr<at::accelerator::Graph>>(
      m, "_acceleratorGraph")
      .def(py::init<bool>(), py::arg("keep_graph") = false)
      .def(
          "capture_begin",
          [](at::accelerator::Graph& self,
             std::optional<c10::MempoolId_t> pool_opt,
             const std::string& capture_error_mode) {
            c10::MempoolId_t pool = pool_opt.has_value()
                ? pool_opt.value()
                : c10::MempoolId_t{0, 0};
            at::GraphCaptureMode capture_mode = at::GraphCaptureMode::Default;
            if (capture_error_mode == "default") {
              capture_mode = at::GraphCaptureMode::Default;
            } else if (capture_error_mode == "global") {
              capture_mode = at::GraphCaptureMode::Global;
            } else if (capture_error_mode == "thread_local") {
              capture_mode = at::GraphCaptureMode::ThreadLocal;
            } else if (capture_error_mode == "relaxed") {
              capture_mode = at::GraphCaptureMode::Relaxed;
            } else {
              TORCH_CHECK(
                  false,
                  "Unknown capture error mode. Expected `default`, `global`, `thread_local`, or `relaxed`, got ",
                  capture_error_mode);
            }
            return self.capture_begin(pool, capture_mode);
          },
          py::arg("pool") = std::nullopt,
          py::arg("capture_error_mode") = "default",
          py::call_guard<py::gil_scoped_release>())
      .def(
          "capture_end",
          torch::wrap_pybind_function_no_gil(
              &at::accelerator::Graph::capture_end))
      .def(
          "instantiate",
          torch::wrap_pybind_function_no_gil(
              &at::accelerator::Graph::instantiate))
      .def(
          "replay",
          torch::wrap_pybind_function_no_gil(&at::accelerator::Graph::replay))
      .def(
          "reset",
          torch::wrap_pybind_function_no_gil(&at::accelerator::Graph::reset))
      .def(
          "pool",
          torch::wrap_pybind_function_no_gil(&at::accelerator::Graph::pool))
      .def(
          "enable_debug_mode",
          torch::wrap_pybind_function_no_gil(
              &::at::accelerator::Graph::enable_debug_mode))
      .def(
          "debug_dump",
          torch::wrap_pybind_function_no_gil(
              &::at::accelerator::Graph::debug_dump),
          py::arg("path"));
}

} // namespace torch::accelerator
