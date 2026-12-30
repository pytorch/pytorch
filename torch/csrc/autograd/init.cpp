#include <ATen/core/functional.h>
#include <torch/csrc/python_headers.h>

#include <ATen/NodeCreationHooks.h>
#include <ATen/PythonTorchFunctionTLS.h>
#include <ATen/SavedTensorHooks.h>
#include <ATen/SequenceNumber.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/PythonFallbackKernel.h>
#include <ATen/record_function.h>
#include <c10/core/DeviceType.h>
#include <c10/core/GraphExecGroupState.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/SafePyObject.h>
#include <c10/core/impl/FakeTensorModeTLS.h>
#include <c10/core/impl/PythonDispatcherTLS.h>
#include <c10/util/SmallVector.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/FakeTensorMode.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/autograd_not_implemented_fallback.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/grad_mode.h>
#include <torch/csrc/autograd/input_metadata.h>
#include <torch/csrc/autograd/profiler.h>
#include <torch/csrc/autograd/profiler_python.h>
#include <torch/csrc/autograd/python_autograd.h>
#include <torch/csrc/autograd/python_function.h>
#include <torch/csrc/autograd/python_saved_variable_hooks.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/autograd/record_function_ops.h>
#include <torch/csrc/autograd/saved_variable.h>
#include <torch/csrc/autograd/utils/wrap_outputs.h>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/profiler/collection.h>
#include <torch/csrc/profiler/kineto_shim.h>
#ifdef USE_KINETO
#include <ActivityType.h>
#include <ITraceActivity.h>
#endif
#include <torch/csrc/utils/disable_torch_function.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_raii.h>
#include <torch/csrc/utils/python_torch_function_mode.h>

#include <algorithm>
#include <functional>
#include <optional>
#include <set>
#include <unordered_set>
#include <utility>

using torch::impl::py_context_manager;
using torch::impl::py_context_manager_DEPRECATED;

namespace {

struct DisableFuncTorch {
  DisableFuncTorch()
      : front_guard_(c10::DispatchKey::FuncTorchDynamicLayerFrontMode),
        back_guard_(c10::DispatchKey::FuncTorchDynamicLayerBackMode) {}
  c10::impl::ExcludeDispatchKeyGuard front_guard_;
  c10::impl::ExcludeDispatchKeyGuard back_guard_;
};

struct DisableAutocast {
  c10::impl::ExcludeDispatchKeyGuard guard_{c10::autocast_dispatch_keyset};
};

struct EnableTorchFunction {
  EnableTorchFunction()
      : old_(at::impl::PythonTorchFunctionTLS::get_disabled_state()) {
    at::impl::PythonTorchFunctionTLS::set_disabled_state(
        at::impl::TorchFunctionDisabledState::ENABLED);
  }

  EnableTorchFunction(const EnableTorchFunction& other) = delete;
  EnableTorchFunction(EnableTorchFunction&& other) = delete;
  EnableTorchFunction& operator=(const EnableTorchFunction& other) = delete;
  EnableTorchFunction& operator=(EnableTorchFunction&& other) = delete;

  ~EnableTorchFunction() {
    at::impl::PythonTorchFunctionTLS::set_disabled_state(old_);
  }
  at::impl::TorchFunctionDisabledState old_;
};

struct EnablePythonDispatcher {
  EnablePythonDispatcher() : old_(c10::impl::PythonDispatcherTLS::get_state()) {
    c10::impl::PythonDispatcherTLS::set_state(getPyInterpreter());
  }
  EnablePythonDispatcher(const EnablePythonDispatcher& other) = delete;
  EnablePythonDispatcher(EnablePythonDispatcher&& other) = delete;
  EnablePythonDispatcher& operator=(const EnablePythonDispatcher& other) =
      delete;
  EnablePythonDispatcher& operator=(EnablePythonDispatcher&& other) = delete;

  ~EnablePythonDispatcher() {
    c10::impl::PythonDispatcherTLS::set_state(old_);
  }
  c10::impl::PyInterpreter* old_;
};

struct EnablePreDispatch {
  EnablePreDispatch() : guard_(c10::DispatchKey::PreDispatch) {}
  c10::impl::IncludeDispatchKeyGuard guard_;
};

} // namespace

PyObject* THPAutograd_initExtension(PyObject* _unused, PyObject* unused) {
  using namespace torch::autograd::profiler;
  using namespace torch::profiler::impl;
  auto tensor_module = THPObjectPtr(PyImport_ImportModule("torch._tensor"));
  if (!tensor_module)
    return nullptr;

  // NOTE: "leaks" THPVariableClass
  THPVariableClass = PyObject_GetAttrString(tensor_module, "Tensor");
  if (!THPVariableClass)
    return nullptr;

  auto autograd_module = THPObjectPtr(PyImport_ImportModule("torch.autograd"));
  if (!autograd_module)
    return nullptr;

  // NOTE: "leaks" Function
  THPFunctionClass = PyObject_GetAttrString(autograd_module, "Function");
  if (!THPFunctionClass)
    return nullptr;

  // NOTE: "leaks" GradientEdge
  auto autograd_graph_mod =
      THPObjectPtr(PyImport_ImportModule("torch.autograd.graph"));
  THPGradientEdgeClass =
      PyObject_GetAttrString(autograd_graph_mod, "GradientEdge");
  if (!THPGradientEdgeClass)
    return nullptr;

  auto torch_C_module = THPObjectPtr(PyImport_ImportModule("torch._C"));
  if (!torch_C_module)
    return nullptr;
  auto _C_m = py::handle(torch_C_module).cast<py::module>();
  auto m = _C_m.def_submodule("_autograd", "autograd bindings");

  auto parameter_module =
      THPObjectPtr(PyImport_ImportModule("torch.nn.parameter"));
  if (!parameter_module)
    return nullptr;

  // NOTE: "leaks" ParameterClass
  ParameterClass = PyObject_GetAttrString(parameter_module, "Parameter");
  if (!ParameterClass)
    return nullptr;

  py::class_<at::TensorGeometry>(m, "TensorGeometry")
      .def("sizes", &at::TensorGeometry::sizes)
      .def("strides", &at::TensorGeometry::strides)
      .def("storage_offset", &at::TensorGeometry::storage_offset);

  py::class_<LegacyEvent>(m, "ProfilerEvent")
      .def("kind", &LegacyEvent::kindStr)
      .def("name", [](const LegacyEvent& e) { return e.name(); })
      .def("thread_id", &LegacyEvent::threadId)
      .def("fwd_thread_id", &LegacyEvent::fwdThreadId)
      .def("device", &LegacyEvent::device)
      .def("cpu_elapsed_us", &LegacyEvent::cpuElapsedUs)
      .def("cuda_elapsed_us", &LegacyEvent::cudaElapsedUs)
      .def("has_cuda", &LegacyEvent::hasCuda)
      .def("shapes", &LegacyEvent::shapes)
      .def("cpu_memory_usage", &LegacyEvent::cpuMemoryUsage)
      .def("cuda_memory_usage", &LegacyEvent::cudaMemoryUsage)
      .def("handle", &LegacyEvent::handle)
      .def("node_id", &LegacyEvent::nodeId)
      .def("is_remote", &LegacyEvent::isRemote)
      .def("sequence_nr", &LegacyEvent::sequenceNr)
      .def("stack", &LegacyEvent::stack)
      .def("scope", &LegacyEvent::scope)
      .def("correlation_id", &LegacyEvent::correlationId)
      .def("start_us", &LegacyEvent::cpuUs)
      .def("flops", &LegacyEvent::flops)
      .def("is_async", &LegacyEvent::isAsync);

  py::enum_<c10::DeviceType>(m, "DeviceType")
      .value("CPU", c10::DeviceType::CPU)
      .value("CUDA", c10::DeviceType::CUDA)
      .value("MKLDNN", c10::DeviceType::MKLDNN)
      .value("OPENGL", c10::DeviceType::OPENGL)
      .value("OPENCL", c10::DeviceType::OPENCL)
      .value("IDEEP", c10::DeviceType::IDEEP)
      .value("HIP", c10::DeviceType::HIP)
      .value("FPGA", c10::DeviceType::FPGA)
      .value("MAIA", c10::DeviceType::MAIA)
      .value("XLA", c10::DeviceType::XLA)
      .value("Vulkan", c10::DeviceType::Vulkan)
      .value("Metal", c10::DeviceType::Metal)
      .value("XPU", c10::DeviceType::XPU)
      .value("MPS", c10::DeviceType::MPS)
      .value("MTIA", c10::DeviceType::MTIA)
      .value("Meta", c10::DeviceType::Meta)
      .value("HPU", c10::DeviceType::HPU)
      .value("VE", c10::DeviceType::VE)
      .value("Lazy", c10::DeviceType::Lazy)
      .value("IPU", c10::DeviceType::IPU)
      .value("PrivateUse1", c10::DeviceType::PrivateUse1);

  using torch::autograd::CreationMeta;
  py::enum_<CreationMeta>(m, "CreationMeta")
      .value("DEFAULT", CreationMeta::DEFAULT)
      .value("IN_CUSTOM_FUNCTION", CreationMeta::IN_CUSTOM_FUNCTION)
      .value("MULTI_OUTPUT_NODE", CreationMeta::MULTI_OUTPUT_NODE)
      .value("NO_GRAD_MODE", CreationMeta::NO_GRAD_MODE)
      .value("INFERENCE_MODE", CreationMeta::INFERENCE_MODE);

  py::class_<torch::autograd::InputMetadata>(m, "_InputMetadata")
      .def_property_readonly(
          "dtype",
          [](const torch::autograd::InputMetadata& m) {
            PyObject* raw_obj =
                (PyObject*)torch::getTHPDtype(m.dtype().toScalarType());
            return py::reinterpret_borrow<py::object>(raw_obj);
          })
      .def_property_readonly("device", &torch::autograd::InputMetadata::device)
      .def_property_readonly(
          "shape", &torch::autograd::InputMetadata::shape_as_dim_vector)
      .def_property_readonly(
          "is_nested_tensor", &torch::autograd::InputMetadata::is_nested_tensor)
      .def_property_readonly(
          "is_cpp_nested_tensor",
          &torch::autograd::InputMetadata::is_cpp_nested_tensor);

  py::class_<KinetoEvent>(m, "_KinetoEvent")
      // name of the event
      .def("name", [](const KinetoEvent& e) { return e.name(); })
      .def(
          "overload_name",
          [](const KinetoEvent& e) { return e.overload_name(); })
      // PyTorch thread id of the start callback
      .def(
          "start_thread_id",
          [](const KinetoEvent& e) { return e.startThreadId(); })
      // PyTorch thread id of the end callback
      .def(
          "end_thread_id", [](const KinetoEvent& e) { return e.endThreadId(); })
      // for events of scope BACKWARD_FUNCTION - PyTorch thread id
      // of the corresponding forward op
      .def(
          "fwd_thread_id", [](const KinetoEvent& e) { return e.fwdThreadId(); })
      // together with fwd_thread_id, used to uniquely identify
      // the forward op
      .def("sequence_nr", [](const KinetoEvent& e) { return e.sequenceNr(); })
      // absolute start time (since unix epoch) in ns
      .def("start_ns", [](const KinetoEvent& e) { return e.startNs(); })
      // absolute end time (since unix epoch) in ns
      .def("end_ns", [](const KinetoEvent& e) { return e.endNs(); })
      // duration in ns
      .def("duration_ns", [](const KinetoEvent& e) { return e.durationNs(); })
      // used for correlation between high-level PyTorch events
      // and low-level device events
      .def(
          "correlation_id",
          [](const KinetoEvent& e) { return e.correlationId(); })
      // shapes of input tensors
      .def("shapes", [](const KinetoEvent& e) { return e.shapes().vec(); })
      .def("dtypes", [](const KinetoEvent& e) { return e.dtypes().vec(); })
      .def(
          "concrete_inputs",
          [](const KinetoEvent& e) {
            return c10::fmap(e.concreteInputs(), [](const c10::IValue& val) {
              return torch::jit::toPyObject(val);
            });
          })
      .def(
          "kwinputs",
          [](const KinetoEvent& e) {
            std::unordered_map<std::string, py::object> inputs;
            for (const auto& [key, value] : e.kwinputs()) {
              inputs[key] = torch::jit::toPyObject(value);
            }
            return inputs;
          })
      // stack traces of the PyTorch CPU events
      .def("stack", [](const KinetoEvent& e) { return e.stack().vec(); })
      // type of the RecordFunction that generated a PyTorch CPU event
      // (op, torchscript function, user label, etc)
      .def("scope", [](const KinetoEvent& e) { return e.scope(); })
      // device number, for CPU - process id
      .def("device_index", [](const KinetoEvent& e) { return e.deviceIndex(); })
      // for CUDA - stream id, for CPU - start thread id
      .def(
          "device_resource_id",
          [](const KinetoEvent& e) { return e.deviceResourceId(); })
      // device type
      .def("device_type", [](const KinetoEvent& e) { return e.deviceType(); })
      // correlation id of a linked event
      .def(
          "linked_correlation_id",
          [](const KinetoEvent& e) { return e.linkedCorrelationId(); })
      .def("flow_id", [](const KinetoEvent& e) { return e.flowId(); })
      .def("flow_type", [](const KinetoEvent& e) { return e.flowType(); })
      .def("flow_start", [](const KinetoEvent& e) { return e.flowStart(); })
      .def("external_id", [](const KinetoEvent& e) { return e.externalId(); })
      // compute flops
      .def("flops", [](const KinetoEvent& e) { return e.flops(); })
      // Whether this is async event or not
      .def("is_async", [](const KinetoEvent& e) { return e.isAsync(); })
      .def("cuda_elapsed_us", &KinetoEvent::cudaElapsedUs)
      .def("privateuse1_elapsed_us", &KinetoEvent::privateuse1ElapsedUs)
      .def(
          "is_user_annotation",
          [](const KinetoEvent& e) {
            return e.activityType() ==
                (uint8_t)libkineto::ActivityType::USER_ANNOTATION ||
                e.activityType() ==
                (uint8_t)libkineto::ActivityType::GPU_USER_ANNOTATION;
          })
      .def(
          "is_python_function",
          [](const KinetoEvent& e) { return e.isPythonFunction(); })
      .def("nbytes", [](const KinetoEvent& e) { return e.nBytes(); })
      // whether the event is hidden
      .def(
          "is_hidden_event",
          [](const KinetoEvent& e) { return e.isHiddenEvent(); })
      // KinetoEvent metadata
      .def(
          "metadata_json",
          [](const KinetoEvent& e) { return e.metadataJson(); })
      .def(
          "activity_type",
          [](const KinetoEvent& e) {
            return libkineto::toString(
                static_cast<libkineto::ActivityType>(e.activityType()));
          })
      .def("extra_meta", [](const KinetoEvent& e) { return e.extraMeta(); })
      .def(
          "typed_metadata",
          [](const KinetoEvent& e) {
            py::dict metadata;
            for (const auto& [key, value] : e.typedMetadata()) {
              metadata[py::str(key)] = torch::jit::toPyObject(value);
            }
            return metadata;
          })
      // Like shapes/strides, but also contains TensorList input shapes.
      .def(
          "structured_input_shapes",
          [](const KinetoEvent& e) {
            py::list result;
            for (const auto& s : e.structuredInputShapes()) {
              if (std::holds_alternative<std::vector<int64_t>>(s)) {
                result.append(std::get<std::vector<int64_t>>(s));
              } else {
                result.append(std::get<std::vector<std::vector<int64_t>>>(s));
              }
            }
            return result;
          })
      .def(
          "structured_input_strides",
          [](const KinetoEvent& e) {
            py::list result;
            for (const auto& s : e.structuredInputStrides()) {
              if (std::holds_alternative<std::vector<int64_t>>(s)) {
                result.append(std::get<std::vector<int64_t>>(s));
              } else {
                result.append(std::get<std::vector<std::vector<int64_t>>>(s));
              }
            }
            return result;
          })
      .def("python_id", [](const KinetoEvent& e) { return e.pythonId(); })
      .def(
          "python_parent_id",
          [](const KinetoEvent& e) { return e.pythonParentId(); })
      .def("python_module_id", [](const KinetoEvent& e) {
        return e.pythonModuleId();
      });

  m.def("_soft_assert_raises", &setSoftAssertRaises);
  m.def("_get_sequence_nr", &at::sequence_number::peek);

#ifdef USE_KINETO
  py::class_<libkineto::ITraceActivity>(m, "_ITraceActivity")
      .def("name", &libkineto::ITraceActivity::name)
      .def("timestamp", &libkineto::ITraceActivity::timestamp)
      .def("duration", &libkineto::ITraceActivity::duration)
      .def("device_id", &libkineto::ITraceActivity::deviceId)
      .def("resource_id", &libkineto::ITraceActivity::resourceId)
      .def("correlation_id", &libkineto::ITraceActivity::correlationId)
      .def("flow_id", &libkineto::ITraceActivity::flowId)
      .def("flow_type", &libkineto::ITraceActivity::flowType)
      .def("flow_start", &libkineto::ITraceActivity::flowStart)
      .def(
          "type",
          [](const libkineto::ITraceActivity& a) {
            return libkineto::toString(a.type());
          })
      .def("metadata_json", &libkineto::ITraceActivity::metadataJson)
      .def(
          "linked_correlation_id",
          [](const libkineto::ITraceActivity& a) -> int64_t {
            auto* linked = a.linkedActivity();
            return linked ? linked->correlationId() : 0;
          })
      .def(
          "linked_activity",
          [](const libkineto::ITraceActivity& a)
              -> const libkineto::ITraceActivity* {
            return a.linkedActivity();
          },
          py::return_value_policy::reference);
#endif

  py::class_<ProfilerResult>(m, "_ProfilerResult")
      .def("trace_start_ns", &ProfilerResult::trace_start_ns)
      .def("events", &ProfilerResult::events)
      .def("experimental_event_tree", &ProfilerResult::event_tree)
#ifdef USE_KINETO
      .def("save", &ProfilerResult::save)
      .def("save_perfetto", &ProfilerResult::savePerfetto)
      .def(
          "trace_activities",
          [](py::object self) {
            auto& r = self.cast<ProfilerResult&>();
            auto* activities = r.traceActivities();
            if (!activities) {
              return py::list();
            }
            py::list result(activities->size());
            for (size_t i = 0; i < activities->size(); i++) {
              // reference_internal ties each element's lifetime to self,
              // preventing use-after-free if the list outlives the
              // ProfilerResult.
              result[i] = py::cast(
                  (*activities)[i],
                  py::return_value_policy::reference_internal,
                  self);
            }
            return result;
          })
#endif // USE_KINETO
      ;

  m.def(
      "_enable_profiler",
      &enableProfiler,
      py::arg("config"),
      py::arg("activities"),
      py::arg("scopes") = std::unordered_set<at::RecordScope>());
  m.def(
      "_disable_profiler",
      disableProfiler,
      py::call_guard<py::gil_scoped_release>());
  // Wrapped so that TORCH_WARN from preparing the trace reaches Python.
  m.def(
      "_prepare_profiler",
      torch::wrap_pybind_function_no_gil(
          [](const ProfilerConfig& config,
             const std::set<ActivityType>& activities,
             const ActivityFilter& activity_filter,
             const ProfilerExtensionMap& profiler_extensions) {
            prepareProfiler(
                config, activities, activity_filter, profiler_extensions);
          }),
      py::arg("config"),
      py::arg("activities"),
      py::arg("activity_filter") = ActivityFilter{},
      py::arg("profiler_extensions") = ProfilerExtensionMap{});
  m.def(
      "_toggle_collection_dynamic",
      toggleCollectionDynamic,
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "_toggle_python_collection_dynamic",
      togglePythonCollectionDynamic,
      py::call_guard<py::gil_scoped_release>());
  m.def(
      "_stop_profiler_collection",
      stopProfilerCollection,
      py::call_guard<py::gil_scoped_release>());
  m.def("_is_kineto_stopped", isKinetoStopped);
  m.def("_add_metadata_json", addMetadataJson); // Only if `USE_KINETO` is set
  m.def("_kineto_step", profilerStep); // Only if `USE_KINETO` is set
  m.def("kineto_available", []() { return torch::profiler::kKinetoAvailable; });
  m.def(
      "_kineto_perfetto_available",
      torch::profiler::impl::kineto::isKinetoPerfettoAvailable);

  // NOTICE: These record functions are not torch operators and may not show up
  // in TorchScript tracing, FX transforms, or operator serialization. For these
  // use cases, please use `torch.profiler.record_function`.
  // Creates a new profiling scope using RecordFunction and invokes its starting
  // callbacks.
  m.def(
      "_record_function_with_args_enter",
      [](const std::string& name, const py::args& args) {
        using torch::autograd::profiler::PythonRecordFunction;
        auto python_rec = c10::make_intrusive<PythonRecordFunction>(
            at::RecordScope::USER_SCOPE);
        auto* rec = &python_rec->record;
        if (rec->isActive()) {
          if (rec->needsInputs()) {
            auto iv_inputs = std::vector<c10::IValue>();
            for (const auto& arg : args) {
              iv_inputs.push_back(torch::jit::toTypeInferredIValue(arg));
            }
            rec->before(
                name,
                c10::ArrayRef<const c10::IValue>(
                    iv_inputs.data(), iv_inputs.size()));
          } else {
            rec->before(name);
          }
        }
        return torch::jit::toPyObject(std::move(python_rec));
      });

  // Ends the profiling scope created with record_function_with_param_enter.
  m.def("_record_function_with_args_exit", [](const py::object& obj) {
    using torch::autograd::profiler::PythonRecordFunction;
    auto python_record = torch::jit::toCustomClass<PythonRecordFunction>(obj);

    // We don't actually need to do anything with handle just need to persist
    // the lifetime until now.
    python_record->record.end();
  });

  m.def("_supported_activities", []() {
    auto activities =
        torch::profiler::impl::kineto::supportedDeviceActivities();
    activities.insert(torch::profiler::impl::ActivityType::CPU);
    return activities;
  });

  m.def(
      "_unsafe_set_version_counter",
      [](const std::vector<at::Tensor>& tensors,
         const std::vector<int64_t>& versions) {
        auto tensors_len = tensors.size();
        auto versions_len = versions.size();
        TORCH_CHECK(
            tensors_len == versions_len,
            "tensors_len=",
            tensors_len,
            ", versions_len=",
            versions_len);
        for (const auto i : c10::irange(tensors_len)) {
          auto vc = torch::autograd::impl::version_counter(tensors[i]);
          vc.set_version(versions[i]);
        }
      });

  m.def("_enable_profiler_legacy", enableProfilerLegacy);
  py::class_<ProfilerDisableOptions>(m, "_ProfilerDisableOptions")
      .def(py::init<bool, bool>());
  m.def(
      "_disable_profiler_legacy",
      disableProfilerLegacy,
      py::arg("profiler_disable_options") = ProfilerDisableOptions());
  m.def("_profiler_enabled", profilerEnabled);
  m.def("_profiler_type", torch::profiler::impl::profilerType);
  m.def("_enable_record_function", [](bool enable) {
    at::enableRecordFunction(enable);
  });
  m.def("_set_empty_test_observer", [](bool is_global, double sampling_prob) {
    auto cb =
        at::RecordFunctionCallback(nullptr).needsInputs(true).samplingProb(
            sampling_prob);
    if (is_global) {
      at::addGlobalCallback(cb);
    } else {
      at::addThreadLocalCallback(cb);
    }
  });
  m.def("_clear_callbacks", []() { at::clearCallbacks(); });
  m.def(
      "_saved_tensors_hooks_is_enabled",
      at::SavedTensorDefaultHooks::is_enabled);
  m.def("_saved_tensors_hooks_enable", at::SavedTensorDefaultHooks::enable);
  m.def(
      "_saved_tensors_hooks_disable",
      at::SavedTensorDefaultHooks::disable,
      py::arg("error_message"),
      py::arg("fail_if_non_empty") = true);
  m.def(
      "_saved_tensors_hooks_set_tracing",
      at::SavedTensorDefaultHooks::set_tracing);
  m.def(
      "_saved_tensors_hooks_get_disabled_error_message",
      at::SavedTensorDefaultHooks::get_disabled_error_message);
  m.def(
      "_push_saved_tensors_default_hooks",
      [](py::function& pack_hook, py::function& unpack_hook) {
        torch::autograd::PyDefaultSavedVariableHooks::push_hooks(
            pack_hook, unpack_hook);
      });
  m.def("_pop_saved_tensors_default_hooks", []() {
    torch::autograd::PyDefaultSavedVariableHooks::pop_hooks();
  });
  m.def(
      "_top_saved_tensors_default_hooks",
      [](bool ignore_is_tracing)
          -> std::optional<std::pair<py::function, py::function>> {
        auto out = at::SavedTensorDefaultHooks::get_hooks(ignore_is_tracing);

        if (!out.has_value()) {
          return std::nullopt;
        }

        auto [pack_hook, unpack_hook] = *out;
        // gil for destructor of pack_hook, unpack_hook that decrements
        // reference
        py::gil_scoped_acquire gil;

        return std::make_pair(
            py::reinterpret_steal<py::function>(pack_hook.release()),
            py::reinterpret_steal<py::function>(unpack_hook.release()));
      }

  );

  m.def("_push_node_creation_hook", [](py::function& hook) {
    at::impl::NodeCreationHooks::push_hook(
        c10::SafePyObject(hook.release().ptr(), getPyInterpreter()));
  });
  m.def("_pop_node_creation_hook", []() {
    at::impl::NodeCreationHooks::pop_hook();
  });

  m.def("_get_creation_meta", [](const at::Tensor& t) {
    auto* meta = torch::autograd::impl::get_view_autograd_meta(t);
    TORCH_CHECK(meta != nullptr);
    return meta->get_creation_meta();
  });

  m.def(
      "_set_creation_meta",
      [](const at::Tensor& t, CreationMeta new_creation_meta) {
        auto* meta = torch::autograd::impl::get_view_autograd_meta(t);
        TORCH_CHECK(meta != nullptr);
        meta->set_creation_meta(new_creation_meta);
      });

  m.def("_get_current_graph_task_keep_graph", []() {
    return torch::autograd::get_current_graph_task_keep_graph();
  });

  m.def(
      "_get_data_attr", [](const at::Tensor& t) { return t.variable_data(); });

  _C_m.def(
      "_register_py_class_for_device",
      [](const std::string& device, py::object python_type_class) {
        auto cls = python_type_class.ptr();
        registerPythonTensorClass(device, cls);
      });
  _C_m.def("_set_autograd_fallback_mode", [](const std::string& mode) {
    if (mode == "nothing") {
      torch::autograd::setAutogradFallbackMode(
          torch::autograd::AutogradFallbackMode::Nothing);
      return;
    }
    if (mode == "warn") {
      torch::autograd::setAutogradFallbackMode(
          torch::autograd::AutogradFallbackMode::Warn);
      return;
    }
    if (mode == "error") {
      torch::autograd::setAutogradFallbackMode(
          torch::autograd::AutogradFallbackMode::Error);
      return;
    }
    TORCH_INTERNAL_ASSERT(false, "Unsupported AutogradFallbackMode: ", mode);
  });
  _C_m.def("_get_autograd_fallback_mode", []() {
    auto mode = torch::autograd::getAutogradFallbackMode();
    switch (mode) {
      case torch::autograd::AutogradFallbackMode::Nothing:
        return "nothing";
      case torch::autograd::AutogradFallbackMode::Warn:
        return "warn";
      case torch::autograd::AutogradFallbackMode::Error:
        return "error";
      default:
        TORCH_INTERNAL_ASSERT(false, "Unsupported AutogradFallbackMode");
    }
  });

  _C_m.def("_activate_gpu_trace", []() { activateGPUTrace(); });

  py_context_manager_DEPRECATED<c10::InferenceMode, bool>(
      _C_m, "_InferenceMode");
  py_context_manager<at::impl::RestorePythonTLSSnapshot>(
      _C_m, "_RestorePythonTLSSnapshot");

  py_context_manager_DEPRECATED<torch::DisableTorchDispatch>(
      _C_m, "_DisableTorchDispatch");
  py_context_manager_DEPRECATED<EnableTorchFunction>(
      _C_m, "_EnableTorchFunction");
  py_context_manager_DEPRECATED<EnablePythonDispatcher>(
      _C_m, "_EnablePythonDispatcher");
  py_context_manager<c10::impl::DisablePythonDispatcher>(
      _C_m, "_DisablePythonDispatcher");
  py_context_manager<EnablePreDispatch>(_C_m, "_EnablePreDispatch");
  py_context_manager_DEPRECATED<DisableFuncTorch>(_C_m, "_DisableFuncTorch");
  py_context_manager<DisableAutocast>(_C_m, "_DisableAutocast");
  py::class_<torch::autograd::SavedVariable>(std::move(m), "SavedTensor")
      .def(py::init([]() -> torch::autograd::SavedVariable {
        TORCH_CHECK(
            false,
            "Trying to create a SavedTensor object from Python is forbidden.");
      }))
      .def(
          "unpack",
          [](const torch::autograd::SavedVariable& s) -> at::Tensor {
            return s.unpack();
          })
      .def(
          "register_hooks",
          [](torch::autograd::SavedVariable& s,
             py::function& pack_hook,
             py::function& unpack_hook) {
            // Because we use a py::object, pybind will increment the refcount
            // of the hook functions for us
            s.register_hooks(
                std::make_unique<torch::autograd::PySavedVariableHooks>(
                    std::move(pack_hook), std::move(unpack_hook)));
          })
      .def_property_readonly(
          "data",
          [](const torch::autograd::SavedVariable& s) -> py::object {
            if (s.has_hooks()) {
              // has_hooks() guarantees a value here (or a throw).
              auto opt = s.retrieve_unpack_hook_data();
              py::gil_scoped_acquire gil;
              const auto& [_unpack_fn, data_obj] = *opt;
              return py::reinterpret_borrow<py::object>(
                  data_obj.ptr(getPyInterpreter()));
            } else {
              return py::cast(s.get_raw_data().value());
            }
          })
      .def_property_readonly(
          "unpack_hook",
          [](const torch::autograd::SavedVariable& s) -> py::object {
            auto opt = s.retrieve_unpack_hook();
            if (!opt.has_value()) {
              return py::none();
            }
            py::gil_scoped_acquire gil;
            return py::reinterpret_borrow<py::function>(
                opt->ptr(getPyInterpreter()));
          });

  m.def(
      "_make_saved_tensor",
      [](const at::Tensor& tensor,
         bool is_output,
         bool is_inplace_on_view) -> torch::autograd::SavedVariable {
        return torch::autograd::SavedVariable(
            tensor, is_output, is_inplace_on_view);
      },
      py::arg("tensor"),
      py::arg("is_output"),
      py::arg("is_inplace_on_view") = false);

  torch::autograd::profiler::python_tracer::init();
  Py_RETURN_TRUE;
}

namespace torch::autograd {

static PyObject* set_autocast_enabled(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser(
      {"set_autocast_enabled(std::string_view device_type, bool enabled)",
       "set_autocast_enabled(bool enabled)"}); // this signature is deprecated.
  ParsedArgs<2> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  // Set at::kCUDA as default value to prevent BC-breaking changes.
  auto device_type = at::accelerator::getAccelerator(false).value_or(at::kCUDA);
  int enabled_id = 0;
  if (r.idx == 0) {
    device_type = at::Device(r.string(0)).type();
    enabled_id = 1;
  }
  auto enabled = r.toBool(enabled_id);
  at::autocast::set_autocast_enabled(device_type, enabled);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_autocast_enabled(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser(
      {"is_autocast_enabled(std::string_view device_type)",
       "is_autocast_enabled()"}); // this signature is deprecated.
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  // Set at::kCUDA as default value to prevent BC-breaking changes.
  auto device_type = at::accelerator::getAccelerator(false).value_or(at::kCUDA);
  if (r.idx == 0) {
    device_type = at::Device(r.string(0)).type();
  }
  if (at::autocast::is_autocast_enabled(device_type)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* get_autocast_dtype(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser(
      {"get_autocast_dtype(std::string_view device_type)"});
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  auto device_type = at::Device(r.string(0)).type();
  at::ScalarType current_dtype = at::autocast::get_autocast_dtype(device_type);
  return utils::wrap(current_dtype);
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_dtype(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser(
      {"set_autocast_dtype(std::string_view device_type, ScalarType dtype)"});
  ParsedArgs<2> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  auto device_type = at::Device(r.string(0)).type();
  auto dtype = r.scalartype(1);
  at::autocast::set_autocast_dtype(device_type, dtype);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_any_autocast_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  for (const auto& device_type : at::autocast::_AUTOCAST_SUPPORTED_DEVICES) {
    if (at::autocast::is_autocast_enabled(device_type)) {
      Py_RETURN_TRUE;
    }
  }
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_autocast_available(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser(
      {"_is_autocast_available(std::string_view device_type)"});
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  auto device_type = at::Device(r.string(0)).type();
  if (at::autocast::is_autocast_available(device_type)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_cpu_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyBool_Check(arg),
      "enabled must be a bool (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_cpu_enabled(enabled) is deprecated. Please use torch.set_autocast_enabled('cpu', enabled) instead.")
  at::autocast::set_autocast_enabled(at::kCPU, Py_IsTrue(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_autocast_cpu_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.is_autocast_cpu_enabled() is deprecated. Please use torch.is_autocast_enabled('cpu') instead.")
  if (at::autocast::is_autocast_enabled(at::kCPU)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_ipu_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyBool_Check(arg),
      "enabled must be a bool (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_ipu_enabled(enabled) is deprecated. Please use torch.set_autocast_enabled('ipu', enabled) instead.")
  at::autocast::set_autocast_enabled(at::kIPU, Py_IsTrue(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_autocast_ipu_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.is_autocast_ipu_enabled() is deprecated. Please use torch.is_autocast_enabled('ipu') instead.")
  if (at::autocast::is_autocast_enabled(at::kIPU)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_xla_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyBool_Check(arg),
      "enabled must be a bool (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_xla_enabled(enabled) is deprecated. Please use torch.set_autocast_enabled('xla', enabled) instead.")
  at::autocast::set_autocast_enabled(at::kXLA, Py_IsTrue(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_autocast_xla_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.is_autocast_xla_enabled() is deprecated. Please use torch.is_autocast_enabled('xla') instead.")
  if (at::autocast::is_autocast_enabled(at::kXLA)) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_gpu_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      THPDtype_Check(arg),
      "dtype must be a torch.dtype (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_gpu_dtype(dtype) is deprecated. Please use torch.set_autocast_dtype('cuda', dtype) instead.")
  at::ScalarType targetType = reinterpret_cast<THPDtype*>(arg)->scalar_type;
  at::autocast::set_autocast_dtype(at::kCUDA, targetType);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_cpu_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      THPDtype_Check(arg),
      "dtype must be a torch.dtype (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_cpu_dtype(dtype) is deprecated. Please use torch.set_autocast_dtype('cpu', dtype) instead.")
  at::ScalarType targetType = reinterpret_cast<THPDtype*>(arg)->scalar_type;
  at::autocast::set_autocast_dtype(at::kCPU, targetType);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_ipu_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      THPDtype_Check(arg),
      "dtype must be a torch.dtype (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_ipu_dtype(dtype) is deprecated. Please use torch.set_autocast_dtype('ipu', dtype) instead.")
  at::ScalarType targetType = reinterpret_cast<THPDtype*>(arg)->scalar_type;
  at::autocast::set_autocast_dtype(at::kIPU, targetType);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_xla_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      THPDtype_Check(arg),
      "dtype must be a torch.dtype (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  TORCH_WARN_DEPRECATION(
      "torch.set_autocast_xla_dtype(dtype) is deprecated. Please use torch.set_autocast_dtype('xla', dtype) instead.")
  at::ScalarType targetType = reinterpret_cast<THPDtype*>(arg)->scalar_type;
  at::autocast::set_autocast_dtype(at::kXLA, targetType);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* get_autocast_gpu_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.get_autocast_gpu_dtype() is deprecated. Please use torch.get_autocast_dtype('cuda') instead.")
  at::ScalarType current_dtype = at::autocast::get_autocast_dtype(at::kCUDA);
  return utils::wrap(current_dtype);
  END_HANDLE_TH_ERRORS
}

static PyObject* get_autocast_cpu_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.get_autocast_cpu_dtype() is deprecated. Please use torch.get_autocast_dtype('cpu') instead.")
  at::ScalarType current_dtype = at::autocast::get_autocast_dtype(at::kCPU);
  return utils::wrap(current_dtype);
  END_HANDLE_TH_ERRORS
}

static PyObject* get_autocast_ipu_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.get_autocast_ipu_dtype() is deprecated. Please use torch.get_autocast_dtype('ipu') instead.")
  at::ScalarType current_dtype = at::autocast::get_autocast_dtype(at::kIPU);
  return utils::wrap(current_dtype);
  END_HANDLE_TH_ERRORS
}

static PyObject* get_autocast_xla_dtype(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_DEPRECATION(
      "torch.get_autocast_xla_dtype() is deprecated. Please use torch.get_autocast_dtype('xla') instead.")
  at::ScalarType current_dtype = at::autocast::get_autocast_dtype(at::kXLA);
  return utils::wrap(current_dtype);
  END_HANDLE_TH_ERRORS
}

static PyObject* clear_autocast_cache(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    at::autocast::clear_cache();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* autocast_increment_nesting(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt64(at::autocast::increment_nesting());
  END_HANDLE_TH_ERRORS
}

static PyObject* autocast_decrement_nesting(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt64(at::autocast::decrement_nesting());
  END_HANDLE_TH_ERRORS
}

static PyObject* is_autocast_cache_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  if (at::autocast::is_autocast_cache_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_autocast_cache_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyBool_Check(arg),
      "enabled must be a bool (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  at::autocast::set_autocast_cache_enabled(Py_IsTrue(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* set_grad_enabled(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
      "set_grad_enabled(bool enabled)",
  });
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if (at::impl::torch_function_mode_enabled()) {
    auto torch_C_module = THPObjectPtr(PyImport_ImportModule("torch._C"));
    return handle_torch_function(
        r, args, kwargs, torch_C_module, "torch._C", "_set_grad_enabled");
  }
  auto grad_enabled = r.toBool(0);
  GradMode::set_enabled(grad_enabled);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_grad_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  if (GradMode::is_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_fwd_grad_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyBool_Check(arg),
      "enabled must be a bool (got ",
      Py_TYPE(arg)->tp_name,
      ")");
  c10::AutogradState::get_tls_state().set_fw_grad_mode(Py_IsTrue(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_fwd_grad_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  if (c10::AutogradState::get_tls_state().get_fw_grad_mode()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

template <bool skip_tensors_in_non_tensorlist, typename VisitTensor>
static bool visit(PyObject* o, const VisitTensor& visit_tensor) {
  if (THPVariable_Check(o)) {
    if (visit_tensor(THPVariable_Unpack(o))) {
      return true;
    }
  } else if (PyList_Check(o)) {
    // Check that this List is TensorList
    if constexpr (skip_tensors_in_non_tensorlist) {
      for (const auto i : c10::irange(PyList_GET_SIZE(o))) {
        if (!THPVariable_Check(PyList_GET_ITEM(o, i))) {
          return false;
        }
      }
    }
    for (const auto i : c10::irange(PyList_GET_SIZE(o))) {
      if (visit<skip_tensors_in_non_tensorlist>(
              PyList_GET_ITEM(o, i), visit_tensor)) {
        return true;
      };
    }
  }
  return false;
}

// Visiting of tensors in args and kwargs,
// only List container is visited.
// skip_tensors_in_non_tensorlist will skip any List with non-Tensor.
// Lambda returning true means short circuit, traversal stops after that.
template <bool skip_tensors_in_non_tensorlist, typename VisitTensor>
static void visit_tensors(
    PyObject* args,
    PyObject* kwargs,
    const VisitTensor& visit_tensor) {
  if (args && PyTuple_Check(args)) {
    for (const auto i : c10::irange(PyTuple_GET_SIZE(args))) {
      if (visit<skip_tensors_in_non_tensorlist>(
              PyTuple_GET_ITEM(args, i), visit_tensor)) {
        return;
      }
    }
  }
  if (kwargs && PyDict_Check(kwargs) && PyDict_GET_SIZE(kwargs) != 0) {
    auto vals = THPObjectPtr{PyDict_Values(kwargs)};
    for (const auto i : c10::irange(PyList_Size(vals))) {
      if (visit<skip_tensors_in_non_tensorlist>(
              PyList_GetItem(vals, i), visit_tensor)) {
        return;
      }
    }
  }
}

// Returns true if any of the args, kwargs tensor leaves have requires_grad.
// Only List[Tensor] container in args is supported.
static PyObject* any_requires_grad(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  bool has_requires_grad = false;
  visit_tensors<true>(args, kwargs, [&has_requires_grad](const at::Tensor& t) {
    if (t.requires_grad()) {
      has_requires_grad = true;
      return true;
    }
    return false;
  });
  if (has_requires_grad) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

// Checks aliasing constraint for custom ops:
// Returns true if any of outputs is alias to any of inputs or another output
// Args:
// args[0] - inputs args
// args[1] - inputs kwargs
// args[2] - outputs: a tuple of them, or a single output
// Only List container is supported.
// Tensors in Lists that has not only Tensor are checked.
static PyObject* any_output_is_alias_to_input_or_output(
    PyObject* _unused,
    PyObject* args) {
  HANDLE_TH_ERRORS
  TORCH_CHECK_TYPE(
      PyTuple_GET_SIZE(args) == 3,
      "_any_output_is_alias_to_input_or_output takes 3 arguments, got ",
      PyTuple_GET_SIZE(args));
  PyObject* inps = PyTuple_GET_ITEM(args, 0);
  PyObject* inps_kwargs = PyTuple_GET_ITEM(args, 1);
  PyObject* outs = PyTuple_GET_ITEM(args, 2);
  c10::SmallVector<const c10::StorageImpl*, 8> out_storages;
  auto collect_out = [&out_storages](const at::Tensor& t) {
    if (t.has_storage()) {
      if (const auto* cp = t.storage().unsafeGetStorageImpl()) {
        out_storages.push_back(cp);
      }
    }
    return false;
  };
  if (PyTuple_Check(outs)) {
    visit_tensors<false>(outs, nullptr, collect_out);
  } else {
    visit<false>(outs, collect_out);
  }
  if (out_storages.empty()) {
    Py_RETURN_FALSE;
  }
  // Sort outputs rather than building a hash set: no allocation for the usual
  // few tensors, and still O((n + m) log m) for long Tensor lists. std::less,
  // as `<` on unrelated pointers has no specified order.
  std::sort(out_storages.begin(), out_storages.end(), std::less<>());
  const auto outs_begin = out_storages.begin();
  const auto outs_end = out_storages.end();
  if (std::adjacent_find(outs_begin, outs_end) != outs_end) {
    Py_RETURN_TRUE;
  }
  bool ret = false;
  visit_tensors<false>(
      inps, inps_kwargs, [outs_begin, outs_end, &ret](const at::Tensor& t) {
        if (t.has_storage()) {
          if (const auto* cp = t.storage().unsafeGetStorageImpl()) {
            if (std::binary_search(outs_begin, outs_end, cp, std::less<>())) {
              ret = true;
              return true;
            }
          }
        }
        return false;
      });
  if (ret) {
    Py_RETURN_TRUE;
  }
  Py_RETURN_FALSE;
  END_HANDLE_TH_ERRORS
}

static PyObject* set_multithreading_enabled(
    PyObject* self,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
      "set_multithreading_enabled(bool enabled)",
  });
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if (at::impl::torch_function_mode_enabled()) {
    auto torch_C_module = THPObjectPtr(PyImport_ImportModule("torch._C"));
    return handle_torch_function(
        r,
        args,
        kwargs,
        torch_C_module,
        "torch._C",
        "_set_multithreading_enabled");
  }
  auto multithreading_enabled = r.toBool(0);
  c10::AutogradState::get_tls_state().set_multithreading_enabled(
      multithreading_enabled);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_multithreading_enabled(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  if (c10::AutogradState::get_tls_state().get_multithreading_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_view_replay_enabled(
    PyObject* self,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
      "set_view_replay_enabled(bool enabled)",
  });
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if (at::impl::torch_function_mode_enabled()) {
    auto torch_C_module = THPObjectPtr(PyImport_ImportModule("torch._C"));
    return handle_torch_function(
        r,
        args,
        kwargs,
        torch_C_module,
        "torch._C",
        "_set_view_replay_enabled");
  }
  auto view_replay_enabled = r.toBool(0);
  c10::AutogradState::get_tls_state().set_view_replay_enabled(
      view_replay_enabled);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_view_replay_enabled(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  if (c10::AutogradState::get_tls_state().get_view_replay_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_grad_layout_enforcement_enabled(
    PyObject* self,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
      "set_grad_layout_enforcement_enabled(bool enabled)",
  });
  ParsedArgs<1> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if (at::impl::torch_function_mode_enabled()) {
    auto torch_C_module = THPObjectPtr(PyImport_ImportModule("torch._C"));
    return handle_torch_function(
        r,
        args,
        kwargs,
        torch_C_module,
        "torch._C",
        "_set_grad_layout_enforcement_enabled");
  }
  auto enabled = r.toBool(0);
  c10::AutogradState::get_tls_state().set_grad_layout_enforcement_enabled(
      enabled);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_grad_layout_enforcement_enabled(
    PyObject* self,
    PyObject* args) {
  HANDLE_TH_ERRORS
  if (c10::AutogradState::get_tls_state()
          .get_grad_layout_enforcement_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_graph_exec_group(PyObject* self, PyObject* obj) {
  HANDLE_TH_ERRORS
  if (Py_IsNone(obj)) {
    c10::GraphExecGroupState::set_tls_state(std::nullopt);
  } else {
    Py_INCREF(obj);
    c10::GraphExecGroupState::set_tls_state(
        c10::SafePyObject(obj, getPyInterpreter()));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* get_graph_exec_group(PyObject* self, PyObject* args) {
  HANDLE_TH_ERRORS
  const auto& group = c10::GraphExecGroupState::get_tls_state();
  if (group.has_value()) {
    PyObject* obj = group->ptr(getPyInterpreter());
    return Py_NewRef(obj);
  } else {
    Py_RETURN_NONE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* is_inference_mode_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  if (c10::InferenceMode::is_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* set_anomaly_mode_enabled(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({
      "set_anomaly_enabled(bool enabled, bool check_nan=True)",
  });
  ParsedArgs<2> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  AnomalyMode::set_enabled(r.toBool(0), r.toBool(1));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_anomaly_mode_enabled(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  if (AnomalyMode::is_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* is_anomaly_check_nan_enabled(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  if (AnomalyMode::should_check_nan()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* python_enter_dual_level(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  // It is unlikely that the depth of forward nesting will overflow int64_t so
  // we just static cast here.
  return utils::wrap(static_cast<int64_t>(forward_ad::enter_dual_level()));
  END_HANDLE_TH_ERRORS
}

static PyObject* python_exit_dual_level(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({"exit_dual_level(int64_t level)"});

  ParsedArgs<1> parsed_args;
  auto _r = parser.parse(args, kwargs, parsed_args);

  auto idx = _r.toInt64(0);
  // Make sure the given index is valid before casting it
  TORCH_CHECK(idx >= 0, "Dual level must be a positive number.");
  forward_ad::exit_dual_level(static_cast<uint64_t>(idx));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* is_torch_function_mode_enabled(
    PyObject* _unused,
    PyObject* _unused2) {
  HANDLE_TH_ERRORS
  if (at::impl::torch_function_mode_enabled()) {
    Py_RETURN_TRUE;
  } else {
    Py_RETURN_FALSE;
  }
  END_HANDLE_TH_ERRORS
}

static PyObject* push_on_torch_function_stack(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  if (!Py_IsNone(arg)) {
    Py_INCREF(arg);
    at::impl::PythonTorchFunctionTLS::push_onto_stack(
        std::make_shared<c10::SafePyObject>(arg, getPyInterpreter()));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* pop_torch_function_stack(
    PyObject* _unused,
    PyObject* _unused2) {
  HANDLE_TH_ERRORS
  const auto& mode = at::impl::PythonTorchFunctionTLS::pop_stack();
  auto* r = mode->ptr(getPyInterpreter());
  return Py_NewRef(r);
  END_HANDLE_TH_ERRORS
}

static PyObject* get_function_stack_at(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({"get_stack_at(int64_t level)"});

  ParsedArgs<1> parsed_args;
  auto _r = parser.parse(args, kwargs, parsed_args);

  auto idx = _r.toInt64(0);
  const auto& mode = at::impl::PythonTorchFunctionTLS::get_stack_at(idx);
  auto* r = mode->ptr(getPyInterpreter());
  return Py_NewRef(r);
  END_HANDLE_TH_ERRORS
}

static PyObject* len_torch_function_stack(
    PyObject* _unused,
    PyObject* _unused2) {
  HANDLE_TH_ERRORS
  const auto len = at::impl::PythonTorchFunctionTLS::stack_len();
  return utils::wrap(static_cast<int64_t>(len));
  END_HANDLE_TH_ERRORS
}

// A Python FakeTensorMode and a C++ one each read as the FAKE mode, so the
// Python APIs that install a mode refuse to install one while the other is set.
// C++ guards that restore a stashed mode (StashTorchDispatchModeGuard,
// StashTorchDispatchStackGuard) bypass these checks.
static void check_no_cpp_fake_mode(c10::impl::TorchDispatchModeKey mode_key) {
  TORCH_CHECK(
      mode_key != c10::impl::TorchDispatchModeKey::FAKE ||
          c10::impl::FakeTensorModeTLS::get_state() == nullptr,
      "trying to set a Python FakeTensorMode while a C++ FakeTensorMode is set");
}

static PyObject* push_on_torch_dispatch_stack(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  if (!Py_IsNone(arg)) {
    using c10::impl::TorchDispatchModeKey;
    // When we push a mode onto the mode stack, we need to
    // check if it's an "infra" mode, by checking its _mode_key attribute.
    std::optional<c10::impl::TorchDispatchModeKey> mode_key;
    py::object maybe_mode_key_obj =
        PyObject_FastGetAttrString(arg, "_mode_key");
    if (maybe_mode_key_obj) {
      mode_key = py::cast<c10::impl::TorchDispatchModeKey>(maybe_mode_key_obj);
      check_no_cpp_fake_mode(mode_key.value());
      c10::impl::TorchDispatchModeTLS::set_mode(
          std::make_shared<c10::impl::PyObject_TorchDispatchMode>(
              arg, getPyInterpreter()),
          mode_key.value());
    } else {
      c10::impl::TorchDispatchModeTLS::push_non_infra_mode_onto_stack(
          std::make_shared<c10::impl::PyObject_TorchDispatchMode>(
              arg, getPyInterpreter()));
    }
    Py_INCREF(arg);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* pop_torch_dispatch_stack(
    PyObject* _unused,
    PyObject* maybe_mode_key) {
  HANDLE_TH_ERRORS
  std::optional<c10::impl::TorchDispatchModeKey> mode_key;
  PyObject* r = nullptr;
  // Keep the mode alive until after Py_INCREF to prevent use-after-free.
  // When the shared_ptr is destroyed, ~SafePyObject will Py_DECREF, so we must
  // Py_INCREF first to give the caller a valid reference.
  std::shared_ptr<c10::impl::PyObject_TorchDispatchMode> mode;
  if (!Py_IsNone(maybe_mode_key)) {
    mode_key = py::cast<c10::impl::TorchDispatchModeKey>(maybe_mode_key);
    auto maybe_mode =
        c10::impl::TorchDispatchModeTLS::unset_mode(mode_key.value());
    TORCH_CHECK(
        maybe_mode.has_value(),
        "Attempted to unset ",
        c10::impl::to_string(mode_key.value()),
        ", but there wasn't one active.");
    mode = maybe_mode.value();
  } else {
    mode = c10::impl::TorchDispatchModeTLS::pop_stack();
  }
  r = mode->ptr(getPyInterpreter());
  // Increment refcount to give Python a reference. The SafePyObject destructor
  // will decref when the shared_ptr is destroyed, so this balances out.
  // Note: We cannot use release() here because the SafePyObject may be shared
  // via ThreadLocalState copies, and release() would null out data_ causing
  // other shared_ptr holders to see nullptr.
  return Py_NewRef(r);
  END_HANDLE_TH_ERRORS
}

static PyObject* get_dispatch_stack_at(
    PyObject* _unused,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  static PythonArgParser parser({"get_stack_at(int64_t level)"});

  ParsedArgs<1> parsed_args;
  auto _r = parser.parse(args, kwargs, parsed_args);

  auto idx = _r.toInt64(0);
  const auto& mode = c10::impl::TorchDispatchModeTLS::get_stack_at(idx);
  auto* r = mode->ptr(getPyInterpreter());
  return Py_NewRef(r);
  END_HANDLE_TH_ERRORS
}

// A C++ FakeTensorMode lives in FakeTensorModeTLS rather than the FAKE infra
// mode slot, but set/get/unset_dispatch_mode treat it as the FAKE mode (through
// its Python object, a CppFakeTensorMode) whenever no Python FakeTensorMode is
// set, so callers that enter, suspend and restore the fake mode through these
// calls handle either kind the same way; they use that object as the fake mode
// (e.g. read its shape_env). The mode stack APIs
// (push/pop_torch_dispatch_stack, _len_torch_dispatch_stack) do not see it, so
// a C++ mode is installed and removed only through set/unset_dispatch_mode.
// The slot owns the C++ mode. Lookups reuse or recreate its Python wrapper;
// see Note [C++ FakeTensorMode Python object lifetime].
static PyObject* set_dispatch_mode(PyObject* _unused, PyObject* mode) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(!Py_IsNone(mode));

  if (PyObject_TypeCheck(mode, &torch::fake_tensor::PyCppFakeTensorModeType)) {
    // Raises for a bare _CppFakeTensorMode or a subclass of CppFakeTensorMode
    auto cpp_mode = torch::fake_tensor::getCppFakeTensorMode(mode);
    TORCH_CHECK(
        !c10::impl::TorchDispatchModeTLS::get_mode(
             c10::impl::TorchDispatchModeKey::FAKE)
             .has_value(),
        "trying to set a C++ FakeTensorMode while a Python FakeTensorMode is set");
    TORCH_CHECK(
        c10::impl::FakeTensorModeTLS::get_state() == nullptr,
        "trying to set the current C++ FakeTensorMode, but one already exists");
    c10::impl::FakeTensorModeTLS::set_state(std::move(cpp_mode));
    Py_RETURN_NONE;
  }

  py::object maybe_mode_key_obj = PyObject_FastGetAttrString(mode, "_mode_key");
  TORCH_CHECK(
      maybe_mode_key_obj,
      "set_dispatch_mode() called with a mode that is not a CppFakeTensorMode and has no _mode_key attribute!");
  auto mode_key = py::cast<c10::impl::TorchDispatchModeKey>(maybe_mode_key_obj);
  check_no_cpp_fake_mode(mode_key);

  Py_INCREF(mode);
  c10::impl::TorchDispatchModeTLS::set_mode(
      std::make_shared<c10::impl::PyObject_TorchDispatchMode>(
          mode, getPyInterpreter()),
      mode_key);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* get_dispatch_mode(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(!Py_IsNone(arg));
  auto mode_key = py::cast<c10::impl::TorchDispatchModeKey>(arg);

  auto maybe_mode = c10::impl::TorchDispatchModeTLS::get_mode(mode_key);
  if (!maybe_mode.has_value()) {
    if (mode_key == c10::impl::TorchDispatchModeKey::FAKE) {
      return torch::fake_tensor::getCppFakeTensorModePyObj(
                 c10::impl::FakeTensorModeTLS::get_state())
          .release()
          .ptr();
    }
    Py_RETURN_NONE;
  }
  auto* r = maybe_mode.value()->ptr(getPyInterpreter());
  return Py_NewRef(r);
  END_HANDLE_TH_ERRORS
}

static PyObject* unset_dispatch_mode(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(!Py_IsNone(arg));
  auto mode_key = py::cast<c10::impl::TorchDispatchModeKey>(arg);

  if (mode_key == c10::impl::TorchDispatchModeKey::FAKE) {
    auto cpp_mode = c10::impl::FakeTensorModeTLS::get_state();
    if (cpp_mode != nullptr) {
      TORCH_CHECK(
          !c10::impl::TorchDispatchModeTLS::get_mode(mode_key).has_value(),
          "both a Python FakeTensorMode and a C++ FakeTensorMode are set");
      // Rebuild before clearing TLS, so a failed reconstruction leaves the
      // installed mode and dispatch keys unchanged.
      auto py_mode = torch::fake_tensor::getCppFakeTensorModePyObj(cpp_mode);
      c10::impl::FakeTensorModeTLS::reset_state();
      return py_mode.release().ptr();
    }
  }
  const auto maybe_mode = c10::impl::TorchDispatchModeTLS::unset_mode(mode_key);
  if (!maybe_mode.has_value()) {
    Py_RETURN_NONE;
  }
  auto* r = maybe_mode.value()->ptr(getPyInterpreter());
  return Py_NewRef(r);
  END_HANDLE_TH_ERRORS
}

static PyObject* len_torch_dispatch_stack(PyObject* _unused, PyObject* args) {
  HANDLE_TH_ERRORS
  const auto len = c10::impl::TorchDispatchModeTLS::stack_len();
  return utils::wrap(static_cast<int64_t>(len));
  END_HANDLE_TH_ERRORS
}

static PyObject* THPModule_increment_version(
    PyObject* _unused,
    PyObject* tensor_list) {
  HANDLE_TH_ERRORS
  auto iterator = THPObjectPtr(PyObject_GetIter(tensor_list));
  TORCH_CHECK(iterator, "increment_version expect a Iterable[Tensor] as input");
  auto item = THPObjectPtr(PyIter_Next(iterator));
  while (item) {
    TORCH_CHECK(
        THPVariable_Check(item),
        "increment_version expects each element of the iterable to be a tensor");
    const auto& t = THPVariable_Unpack(item);
    if (!t.is_inference()) {
      torch::autograd::increment_version(t);
    }
    item = THPObjectPtr(PyIter_Next(iterator));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// autograd methods on torch._C
// NOLINTNEXTLINE(*array*)
static PyMethodDef methods[] = {
    {.ml_name = "_set_grad_enabled",
     .ml_meth = castPyCFunctionWithKeywords(set_grad_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "is_grad_enabled",
     .ml_meth = is_grad_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_set_fwd_grad_enabled",
     .ml_meth = set_fwd_grad_enabled,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_any_requires_grad",
     .ml_meth = castPyCFunctionWithKeywords(any_requires_grad),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_any_output_is_alias_to_input_or_output",
     .ml_meth = any_output_is_alias_to_input_or_output,
     .ml_flags = METH_VARARGS,
     .ml_doc = nullptr},
    {.ml_name = "_is_fwd_grad_enabled",
     .ml_meth = is_fwd_grad_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "is_inference_mode_enabled",
     .ml_meth = is_inference_mode_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_enabled",
     .ml_meth = castPyCFunctionWithKeywords(set_autocast_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "is_autocast_enabled",
     .ml_meth = castPyCFunctionWithKeywords(is_autocast_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_dtype",
     .ml_meth = castPyCFunctionWithKeywords(set_autocast_dtype),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "get_autocast_dtype",
     .ml_meth = castPyCFunctionWithKeywords(get_autocast_dtype),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_is_any_autocast_enabled",
     .ml_meth = is_any_autocast_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_is_autocast_available",
     .ml_meth = castPyCFunctionWithKeywords(is_autocast_available),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "clear_autocast_cache",
     .ml_meth = clear_autocast_cache,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_cpu_enabled",
     .ml_meth = set_autocast_cpu_enabled,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "is_autocast_cpu_enabled",
     .ml_meth = is_autocast_cpu_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_cpu_dtype",
     .ml_meth = set_autocast_cpu_dtype,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "get_autocast_cpu_dtype",
     .ml_meth = get_autocast_cpu_dtype,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_gpu_dtype",
     .ml_meth = set_autocast_gpu_dtype,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "get_autocast_gpu_dtype",
     .ml_meth = get_autocast_gpu_dtype,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_xla_enabled",
     .ml_meth = set_autocast_xla_enabled,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "is_autocast_xla_enabled",
     .ml_meth = is_autocast_xla_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_xla_dtype",
     .ml_meth = set_autocast_xla_dtype,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "get_autocast_xla_dtype",
     .ml_meth = get_autocast_xla_dtype,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_ipu_enabled",
     .ml_meth = set_autocast_ipu_enabled,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "is_autocast_ipu_enabled",
     .ml_meth = is_autocast_ipu_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_ipu_dtype",
     .ml_meth = set_autocast_ipu_dtype,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "get_autocast_ipu_dtype",
     .ml_meth = get_autocast_ipu_dtype,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "autocast_increment_nesting",
     .ml_meth = autocast_increment_nesting,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "autocast_decrement_nesting",
     .ml_meth = autocast_decrement_nesting,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "is_autocast_cache_enabled",
     .ml_meth = is_autocast_cache_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "set_autocast_cache_enabled",
     .ml_meth = set_autocast_cache_enabled,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_increment_version",
     .ml_meth = THPModule_increment_version,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "set_anomaly_enabled",
     .ml_meth = castPyCFunctionWithKeywords(set_anomaly_mode_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "is_anomaly_enabled",
     .ml_meth = is_anomaly_mode_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "is_anomaly_check_nan_enabled",
     .ml_meth = is_anomaly_check_nan_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_is_multithreading_enabled",
     .ml_meth = is_multithreading_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_set_multithreading_enabled",
     .ml_meth = castPyCFunctionWithKeywords(set_multithreading_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_is_view_replay_enabled",
     .ml_meth = is_view_replay_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_set_view_replay_enabled",
     .ml_meth = castPyCFunctionWithKeywords(set_view_replay_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_is_grad_layout_enforcement_enabled",
     .ml_meth = is_grad_layout_enforcement_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_set_grad_layout_enforcement_enabled",
     .ml_meth =
         castPyCFunctionWithKeywords(set_grad_layout_enforcement_enabled),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_set_graph_exec_group",
     .ml_meth = set_graph_exec_group,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_get_graph_exec_group",
     .ml_meth = get_graph_exec_group,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_enter_dual_level",
     .ml_meth = python_enter_dual_level,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_exit_dual_level",
     .ml_meth = castPyCFunctionWithKeywords(python_exit_dual_level),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_is_torch_function_mode_enabled",
     .ml_meth = is_torch_function_mode_enabled,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_push_on_torch_function_stack",
     .ml_meth = push_on_torch_function_stack,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_pop_torch_function_stack",
     .ml_meth = pop_torch_function_stack,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_get_function_stack_at",
     .ml_meth = castPyCFunctionWithKeywords(get_function_stack_at),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_len_torch_function_stack",
     .ml_meth = len_torch_function_stack,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_push_on_torch_dispatch_stack",
     .ml_meth = push_on_torch_dispatch_stack,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_pop_torch_dispatch_stack",
     .ml_meth = pop_torch_dispatch_stack,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_get_dispatch_stack_at",
     .ml_meth = castPyCFunctionWithKeywords(get_dispatch_stack_at),
     .ml_flags = METH_VARARGS | METH_KEYWORDS,
     .ml_doc = nullptr},
    {.ml_name = "_len_torch_dispatch_stack",
     .ml_meth = len_torch_dispatch_stack,
     .ml_flags = METH_NOARGS,
     .ml_doc = nullptr},
    {.ml_name = "_set_dispatch_mode",
     .ml_meth = set_dispatch_mode,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_get_dispatch_mode",
     .ml_meth = get_dispatch_mode,
     .ml_flags = METH_O,
     .ml_doc = nullptr},
    {.ml_name = "_unset_dispatch_mode",
     .ml_meth = unset_dispatch_mode,
     .ml_flags = METH_O,
     .ml_doc = nullptr},

    {.ml_name = nullptr, .ml_meth = nullptr, .ml_flags = 0, .ml_doc = nullptr}};

PyMethodDef* python_functions() {
  return methods;
}

} // namespace torch::autograd
