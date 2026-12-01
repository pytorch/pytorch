#if !defined(C10_MOBILE) && !defined(ANDROID)
#include <ATen/DynamicLibrary.h>
#include <ATen/record_function.h>
#include <c10/util/ScopeExit.h>

#include <torch/csrc/inductor/aoti_runner/model_container_runner.h>
#include <torch/csrc/inductor/aoti_torch/oss_proxy_executor.h>
#include <torch/csrc/inductor/aoti_torch/tensor_converter.h>
#include <torch/csrc/inductor/aoti_torch/utils.h>

#include <c10/util/FileSystem.h>

#include <exception>
#include <utility>

#include <c10/util/irange.h>
#include <fcntl.h>
#ifdef _WIN32
#include <errno.h>
#include <io.h>
#include <sys/stat.h>
#include <torch/headeronly/util/win32-headers.h>
#include <functional> // std::function
#else // !_WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif // _WIN32

namespace torch::inductor {

namespace {
// RAII: fires observer->on_begin on construction and on_end on destruction, so
// the bracketed region is reported even if it throws. No-op when observer is
// null.
class ScopedObserverEvent {
 public:
  ScopedObserverEvent(
      AOTIModelContainerObserver* observer,
      AOTIContainerEvent event,
      AOTIObserverContext ctx)
      : observer_(observer),
        event_(event),
        ctx_(ctx),
        uncaught_on_entry_(std::uncaught_exceptions()) {
    if (observer_ != nullptr) {
      // Observers must not throw. Contain a throwing on_begin here rather than
      // letting it escape: an exception out of the constructor skips the
      // destructor, which would drop the paired on_end and leave the observer
      // seeing unbalanced events.
      try {
        observer_->on_begin(event_, ctx_);
      } catch (...) {
        TORCH_WARN(
            "AOTI observer on_begin threw for event ",
            static_cast<int>(event_),
            "; ignoring");
      }
    }
  }
  ~ScopedObserverEvent() {
    if (observer_ != nullptr) {
      // More exceptions in flight than when we were constructed means the
      // bracketed region threw. Without this an observer would record a failed
      // call as a normal-latency sample and quietly skew its own percentiles.
      const bool succeeded = std::uncaught_exceptions() <= uncaught_on_entry_;
      // A throwing on_end during stack unwinding would call std::terminate;
      // swallow defensively, but say so -- a silently broken observer is
      // exactly the thing this instrumentation exists to avoid.
      try {
        observer_->on_end(event_, ctx_, succeeded);
      } catch (...) {
        TORCH_WARN(
            "AOTI observer on_end threw for event ",
            static_cast<int>(event_),
            "; ignoring");
      }
    }
  }
  ScopedObserverEvent(const ScopedObserverEvent&) = delete;
  ScopedObserverEvent& operator=(const ScopedObserverEvent&) = delete;
  ScopedObserverEvent(ScopedObserverEvent&&) = delete;
  ScopedObserverEvent& operator=(ScopedObserverEvent&&) = delete;

 private:
  AOTIModelContainerObserver* observer_;
  AOTIContainerEvent event_;
  AOTIObserverContext ctx_;
  int uncaught_on_entry_;
};
} // namespace

AOTIModelContainerRunner::AOTIModelContainerRunner() = default;

AOTIModelContainerRunner::AOTIModelContainerRunner(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir,
    const bool run_single_threaded)
    : run_single_threaded_(run_single_threaded) {
  if (run_single_threaded) {
    TORCH_CHECK(
        num_models == 1,
        "num_models must be 1 when run_single_threaded is true");
  } else {
    TORCH_CHECK(
        num_models >= 1,
        "num_models must be >=1 when run_single_threaded is false");
  }
  load_aoti_symbols(model_so_path, device_str, run_single_threaded);

  AOTI_RUNTIME_ERROR_CODE_CHECK(create_func_(
      &container_handle_,
      num_models,
      device_str.c_str(),
      cubin_dir.empty() ? nullptr : cubin_dir.c_str()));
}

AOTIModelContainerRunner::AOTIModelContainerRunner(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir,
    std::unordered_map<std::string, at::Tensor>& constants) {
  TORCH_CHECK(num_models >= 1, "num_models must be >=1");
  load_aoti_symbols(model_so_path, device_str, /*run_single_threaded=*/false);
  TORCH_CHECK(
      create_with_external_constants_func_ != nullptr,
      "AOTInductorModelContainerCreateWithExternalConstants symbol not found "
      "in .so. Rebuild the model with the latest AOTInductor.");

  // Pass constants as C-ABI-safe entries (name + AtenTensorHandle) so no std
  // container crosses the .so boundary. AtenTensorHandle borrows the caller's
  // at::Tensor; the caller retains ownership (tensors must outlive the runner).
  std::vector<AOTInductorConstantMapEntry> entries;
  entries.reserve(constants.size());
  for (auto& [name, tensor] : constants) {
    entries.push_back(
        {name.c_str(),
         torch::aot_inductor::tensor_pointer_to_tensor_handle(&tensor)});
  }
  AOTI_RUNTIME_ERROR_CODE_CHECK(create_with_external_constants_func_(
      &container_handle_,
      num_models,
      device_str.c_str(),
      cubin_dir.empty() ? nullptr : cubin_dir.c_str(),
      entries.data(),
      entries.size()));
}

void AOTIModelContainerRunner::load_aoti_symbols(
    const std::string& model_so_path,
    const std::string& device_str,
    bool run_single_threaded) {
  model_so_ = std::make_unique<at::DynamicLibrary>(model_so_path.c_str());
  TORCH_CHECK(model_so_, "Failed to load model: ", model_so_path);

#define LOAD_SYMBOL(var, name_str) \
  var = reinterpret_cast<decltype(var)>(model_so_->sym(name_str));
  LOAD_SYMBOL(create_func_, "AOTInductorModelContainerCreateWithDevice")
  LOAD_SYMBOL(delete_func_, "AOTInductorModelContainerDelete")
  LOAD_SYMBOL(get_num_outputs_func_, "AOTInductorModelContainerGetNumOutputs")
  LOAD_SYMBOL(
      get_num_constants_func_, "AOTInductorModelContainerGetNumConstants")
  LOAD_SYMBOL(
      get_constant_name_func_, "AOTInductorModelContainerGetConstantName")
  LOAD_SYMBOL(
      get_constant_original_fqn_func_,
      "AOTInductorModelContainerGetConstantOriginalFQN")
  LOAD_SYMBOL(
      get_constant_dtype_func_, "AOTInductorModelContainerGetConstantDtype")
  LOAD_SYMBOL(
      update_constant_buffer_func_,
      "AOTInductorModelContainerUpdateConstantBuffer")
  LOAD_SYMBOL(
      update_inactive_constant_buffer_func_,
      "AOTInductorModelContainerUpdateInactiveConstantBuffer")
  LOAD_SYMBOL(
      run_const_fold_func_, "AOTInductorModelContainerRunConstantFolding")
  LOAD_SYMBOL(
      swap_constant_buffer_func_, "AOTInductorModelContainerSwapConstantBuffer")
  LOAD_SYMBOL(get_call_spec_func_, "AOTInductorModelContainerGetCallSpec")
#undef LOAD_SYMBOL

// NOLINTBEGIN(performance-avoid-endl)
#define TRY_LOAD_SYMBOL(var, name_str)                                               \
  try {                                                                              \
    var = reinterpret_cast<decltype(var)>(model_so_->sym(name_str));                 \
  } catch (const at::DynamicLibraryError&) {                                         \
    std::cerr                                                                        \
        << "[WARNING] Could not dlsym " << name_str                                  \
        << ". This is okay if you don't need functionality from " << name_str        \
        << ". Otherwise consider rebuilding your model with the latest AOTInductor." \
        << std::endl;                                                                \
  }
  // NOLINTEND(performance-avoid-endl)

  const char* run_func_name = run_single_threaded
      ? "AOTInductorModelContainerRunSingleThreaded"
      : "AOTInductorModelContainerRun";
  TRY_LOAD_SYMBOL(run_func_, run_func_name)
  TORCH_CHECK(
      run_func_ != nullptr || !run_single_threaded,
      "No AOTInductorModelContainerRunSingleThreaded function in .so! To use AOTInductor-compiled model in the single-threaded mode,\
consider rebuild your model with the latest AOTInductor.");

  TRY_LOAD_SYMBOL(
      free_inactive_constant_buffer_func_,
      "AOTInductorModelContainerFreeInactiveConstantBuffer")
  TRY_LOAD_SYMBOL(
      extract_constants_map_func_,
      "AOTInductorModelContainerExtractConstantsMap")
  TRY_LOAD_SYMBOL(
      update_user_managed_constant_buffer_func_,
      "AOTInductorModelContainerUpdateUserManagedConstantBuffer")
  TRY_LOAD_SYMBOL(
      update_constant_buffer_from_cpu_func_,
      "AOTInductorModelContainerUpdateConstantBufferFromCpu")
  TRY_LOAD_SYMBOL(
      get_constants_blob_size_func_,
      "AOTInductorModelContainerGetConstantsBlobSize")
  TRY_LOAD_SYMBOL(
      did_call_load_constants_func_,
      "AOTInductorModelContainerDidCallLoadConstants")
  TRY_LOAD_SYMBOL(
      update_constants_from_blob_func_,
      "AOTInductorModelUpdateConstantsFromBlob")
  TRY_LOAD_SYMBOL(get_last_error_func_, "AOTInductorGetLastError")
  TRY_LOAD_SYMBOL(
      create_with_external_constants_func_,
      "AOTInductorModelContainerCreateWithExternalConstants")
#undef TRY_LOAD_SYMBOL
  try {
    run_with_lazy_cuda_graphs_func_ =
        reinterpret_cast<decltype(run_with_lazy_cuda_graphs_func_)>(
            model_so_->sym("AOTInductorModelContainerRunWithLazyCudaGraphs"));
  } catch (const at::DynamicLibraryError&) {
    // Older models can't run as CUDA graphs; run_with_lazy_cuda_graphs() says
    // so.
    run_with_lazy_cuda_graphs_func_ = nullptr;
  }
  // Only models compiled with aot_inductor.cudagraphs export these; the
  // static-inputs methods say so.
  auto optional_symbol = [&](const char* name) -> void* {
    try {
      return model_so_->sym(name);
    } catch (const at::DynamicLibraryError&) {
      return nullptr;
    }
  };
  set_cuda_graph_io_mode_func_ =
      reinterpret_cast<decltype(set_cuda_graph_io_mode_func_)>(
          optional_symbol("AOTInductorModelContainerSetCudaGraphIOMode"));
  capture_cuda_graphs_on_instance_func_ =
      reinterpret_cast<decltype(capture_cuda_graphs_on_instance_func_)>(
          optional_symbol(
              "AOTInductorModelContainerCaptureCudaGraphsOnInstance"));
  run_with_cuda_graphs_on_instance_func_ =
      reinterpret_cast<decltype(run_with_cuda_graphs_on_instance_func_)>(
          optional_symbol(
              "AOTInductorModelContainerRunWithCudaGraphsOnInstance"));

  // Hack to find the json file name from the model so file
  size_t lastindex = model_so_path.find_last_of('.');
  std::string json_filename = model_so_path.substr(0, lastindex) + ".json";

  if (c10::filesystem::exists(json_filename)) {
    proxy_executor_ = std::make_unique<torch::aot_inductor::OSSProxyExecutor>(
        json_filename, device_str);
    proxy_executor_handle_ =
        reinterpret_cast<AOTIProxyExecutorHandle>(proxy_executor_.get());
  } else {
    proxy_executor_handle_ = nullptr;
  }
}

AOTIModelContainerRunner::~AOTIModelContainerRunner() {
  // Custom device implementations don't set delete_func_
  if (delete_func_ != nullptr) {
    AOTIRuntimeError result = delete_func_(container_handle_);
    TORCH_CHECK(
        result == AOTI_RUNTIME_SUCCESS,
        "AOTInductorModelContainerDelete failed");
  }
}

const char* AOTIModelContainerRunner::get_aoti_runtime_error() const {
  const char* error = torch::aot_inductor::get_last_error();
  if (error) {
    return error;
  }
  if (get_last_error_func_ &&
      get_last_error_func_(&error) == AOTI_RUNTIME_SUCCESS && error &&
      error[0]) {
    return error;
  }
  return nullptr;
}

void AOTIModelContainerRunner::set_use_stream_affinity(
    bool use_stream_affinity) {
  TORCH_CHECK(
      !use_stream_affinity || !run_single_threaded_,
      "use_stream_affinity cannot be enabled when run_single_threaded is true");
  TORCH_CHECK(
      model_so_ != nullptr,
      "Stream affinity is unavailable for custom AOTI device runners");
  decltype(&AOTInductorModelContainerSetUseStreamAffinity) set_affinity_func =
      nullptr;
  try {
    set_affinity_func = reinterpret_cast<decltype(set_affinity_func)>(
        model_so_->sym("AOTInductorModelContainerSetUseStreamAffinity"));
  } catch (const at::DynamicLibraryError&) {
    // Report the missing optional symbol below with upgrade guidance.
  }
  TORCH_CHECK(
      set_affinity_func != nullptr,
      "AOTInductorModelContainerSetUseStreamAffinity is unavailable. "
      "Rebuild the model with the latest AOTInductor.");
  call_model("set_affinity_func(...)", [&] {
    return set_affinity_func(container_handle_, use_stream_affinity);
  });
}

int64_t AOTIModelContainerRunner::get_stream_affinity_model_index_for_testing(
    void* stream_handle) {
  TORCH_CHECK(
      model_so_ != nullptr,
      "Stream affinity diagnostics are unavailable for custom AOTI device "
      "runners");
  decltype(&AOTInductorModelContainerGetStreamAffinityModelIndexForTesting)
      get_binding_func = nullptr;
  try {
    get_binding_func =
        reinterpret_cast<decltype(get_binding_func)>(model_so_->sym(
            "AOTInductorModelContainerGetStreamAffinityModelIndexForTesting"));
  } catch (const at::DynamicLibraryError&) {
    // Report the missing optional symbol below with upgrade guidance.
  }
  TORCH_CHECK(
      get_binding_func != nullptr,
      "AOTInductorModelContainerGetStreamAffinityModelIndexForTesting is "
      "unavailable. "
      "Rebuild the model with the latest AOTInductor.");
  int64_t model_index = -1;
  call_model("get_binding_func(...)", [&] {
    return get_binding_func(
        container_handle_,
        reinterpret_cast<AOTInductorStreamHandle>(stream_handle),
        &model_index);
  });
  return model_index;
}

template <typename Call>
void AOTIModelContainerRunner::call_model(const char* name, Call&& call) const {
  torch::aot_inductor::set_last_error(nullptr);
  if (std::forward<Call>(call)() != AOTI_RUNTIME_SUCCESS) {
    if (const char* error = get_aoti_runtime_error()) {
      TORCH_CHECK(false, error);
    }
    torch::headeronly::detail::throw_exception(name, __FILE__, __LINE__);
  }
}

template <typename RunFunc>
std::vector<at::Tensor> AOTIModelContainerRunner::call_run_func(
    std::vector<AtenTensorHandle>& input_handles,
    const char* name,
    RunFunc&& run_func) {
  // The model steals each input handle and nulls its slot (see
  // steal_from_raw_handles_to_raii_handles). If run_func fails or throws
  // before the steal (e.g. a failed input runtime check), the un-stolen
  // handles would leak, keeping their input storage alive. Free whatever the
  // model did not steal on every exit; on success all slots are null so this
  // is a no-op.
  auto free_unstolen_input_handles = c10::make_scope_exit([&input_handles]() {
    torch::aot_inductor::free_unstolen_handles(input_handles);
  });

  // For outputs, we only allocate a vector to hold returned tensor handles,
  // not allocating the actual output tensor storage here
  size_t num_outputs = 0;
  AOTI_RUNTIME_ERROR_CODE_CHECK(
      get_num_outputs_func_(container_handle_, &num_outputs));
  std::vector<AtenTensorHandle> output_handles(num_outputs);

  call_model(name, [&] {
    return std::forward<RunFunc>(run_func)(
        input_handles.data(),
        input_handles.size(),
        output_handles.data(),
        output_handles.size());
  });

  return torch::aot_inductor::alloc_tensors_by_stealing_from_handles(
      output_handles.data(), output_handles.size());
}

std::vector<at::Tensor> AOTIModelContainerRunner::run_impl(
    std::vector<AtenTensorHandle>& input_handles,
    void* stream_handle) {
  return call_run_func(
      input_handles,
      "run_func_(...)",
      [&](AtenTensorHandle* inputs,
          size_t num_inputs,
          AtenTensorHandle* output_handles,
          size_t num_outputs) {
        return run_func_(
            container_handle_,
            inputs,
            num_inputs,
            output_handles,
            num_outputs,
            reinterpret_cast<AOTInductorStreamHandle>(stream_handle),
            proxy_executor_handle_);
      });
}

std::vector<at::Tensor> AOTIModelContainerRunner::
    run_with_lazy_cuda_graphs_impl(
        std::vector<AtenTensorHandle>& input_handles,
        void* stream_handle) {
  return call_run_func(
      input_handles,
      "run_with_lazy_cuda_graphs_func_(...)",
      [&](AtenTensorHandle* inputs,
          size_t num_inputs,
          AtenTensorHandle* output_handles,
          size_t num_outputs) {
        // Checked here, so that call_run_func frees the input handles.
        TORCH_CHECK(
            run_with_lazy_cuda_graphs_func_ != nullptr,
            "AOTInductorModelContainerRunWithLazyCudaGraphs is unavailable. "
            "Rebuild the model with the latest AOTInductor and "
            "aot_inductor.cudagraphs=True.");
        return run_with_lazy_cuda_graphs_func_(
            container_handle_,
            inputs,
            num_inputs,
            output_handles,
            num_outputs,
            reinterpret_cast<AOTInductorStreamHandle>(stream_handle),
            proxy_executor_handle_);
      });
}

std::vector<at::Tensor> AOTIModelContainerRunner::run(
    const std::vector<at::Tensor>& inputs,
    void* stream_handle) {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::run");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kInference, {});
  std::vector<AtenTensorHandle> input_handles =
      torch::aot_inductor::unsafe_alloc_new_handles_from_tensors(inputs);
  return run_impl(input_handles, stream_handle);
}

std::vector<at::Tensor> AOTIModelContainerRunner::boxed_run(
    std::vector<at::Tensor>&& inputs,
    void* stream_handle) {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::boxed_run");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kInference, {});
  std::vector<AtenTensorHandle> input_handles =
      torch::aot_inductor::unsafe_alloc_new_handles_from_tensors(inputs);
  std::move(inputs).clear();
  return run_impl(input_handles, stream_handle);
}

std::vector<at::Tensor> AOTIModelContainerRunner::run_with_lazy_cuda_graphs(
    const std::vector<at::Tensor>& inputs,
    void* stream_handle) {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::run_with_lazy_cuda_graphs");
  TORCH_CHECK(
      model_so_ != nullptr,
      "CUDA graphs are unavailable for custom AOTI device runners");
  // The single-threaded run() path assumes its one instance is never in
  // flight.
  TORCH_CHECK(
      !run_single_threaded_,
      "run_with_lazy_cuda_graphs isn't supported when run_single_threaded is "
      "true");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kInference, {});
  std::vector<AtenTensorHandle> input_handles =
      torch::aot_inductor::unsafe_alloc_new_handles_from_tensors(inputs);
  return run_with_lazy_cuda_graphs_impl(input_handles, stream_handle);
}

namespace {
constexpr const char* kStaticInputsUnavailable =
    "The static-inputs CUDA graph I/O mode is unavailable. Rebuild the model "
    "with the latest AOTInductor and aot_inductor.cudagraphs=True.";
} // namespace

void AOTIModelContainerRunner::set_static_inputs(bool static_inputs) {
  TORCH_CHECK(
      model_so_ != nullptr,
      "CUDA graphs are unavailable for custom AOTI device runners");
  // As for run_with_lazy_cuda_graphs().
  TORCH_CHECK(
      !static_inputs || !run_single_threaded_,
      "static_inputs isn't supported when run_single_threaded is true");
  TORCH_CHECK(
      set_cuda_graph_io_mode_func_ != nullptr, kStaticInputsUnavailable);
  call_model("set_cuda_graph_io_mode_func_(...)", [&] {
    return set_cuda_graph_io_mode_func_(
        container_handle_,
        static_inputs ? AOTI_CUDA_GRAPH_IO_STATIC_INPUTS
                      : AOTI_CUDA_GRAPH_IO_COPY);
  });
}

void AOTIModelContainerRunner::set_update_addresses(bool update_addresses) {
  TORCH_CHECK(
      model_so_ != nullptr,
      "CUDA graphs are unavailable for custom AOTI device runners");
  TORCH_CHECK(
      !update_addresses || !run_single_threaded_,
      "update_addresses isn't supported when run_single_threaded is true");
  TORCH_CHECK(
      set_cuda_graph_io_mode_func_ != nullptr, kStaticInputsUnavailable);
  call_model("set_cuda_graph_io_mode_func_(...)", [&] {
    return set_cuda_graph_io_mode_func_(
        container_handle_,
        update_addresses ? AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES
                         : AOTI_CUDA_GRAPH_IO_COPY);
  });
}

void AOTIModelContainerRunner::capture_cuda_graphs_on_instance(
    size_t instance,
    const std::vector<at::Tensor>& inputs,
    void* stream_handle) {
  RECORD_USER_SCOPE(
      "AOTIModelContainerRunner::capture_cuda_graphs_on_instance");
  TORCH_CHECK(
      model_so_ != nullptr,
      "CUDA graphs are unavailable for custom AOTI device runners");
  std::vector<AtenTensorHandle> input_handles =
      torch::aot_inductor::unsafe_alloc_new_handles_from_tensors(inputs);
  capture_cuda_graphs_on_instance_impl(instance, input_handles, stream_handle);
}

void AOTIModelContainerRunner::capture_cuda_graphs_on_instance_impl(
    size_t instance,
    std::vector<AtenTensorHandle>& input_handles,
    void* stream_handle) {
  auto free_unstolen_input_handles = c10::make_scope_exit([&input_handles]() {
    torch::aot_inductor::free_unstolen_handles(input_handles);
  });
  TORCH_CHECK(
      capture_cuda_graphs_on_instance_func_ != nullptr,
      kStaticInputsUnavailable);
  call_model("capture_cuda_graphs_on_instance_func_(...)", [&] {
    return capture_cuda_graphs_on_instance_func_(
        container_handle_,
        instance,
        input_handles.data(),
        input_handles.size(),
        reinterpret_cast<AOTInductorStreamHandle>(stream_handle),
        proxy_executor_handle_);
  });
}

std::vector<at::Tensor> AOTIModelContainerRunner::
    run_with_cuda_graphs_on_instance(
        size_t instance,
        const std::vector<at::Tensor>& inputs,
        void* stream_handle) {
  RECORD_USER_SCOPE(
      "AOTIModelContainerRunner::run_with_cuda_graphs_on_instance");
  TORCH_CHECK(
      model_so_ != nullptr,
      "CUDA graphs are unavailable for custom AOTI device runners");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kInference, {});
  std::vector<AtenTensorHandle> input_handles =
      torch::aot_inductor::unsafe_alloc_new_handles_from_tensors(inputs);
  return run_with_cuda_graphs_on_instance_impl(
      instance, input_handles, stream_handle);
}

std::vector<at::Tensor> AOTIModelContainerRunner::
    run_with_cuda_graphs_on_instance_impl(
        size_t instance,
        std::vector<AtenTensorHandle>& input_handles,
        void* stream_handle) {
  return call_run_func(
      input_handles,
      "run_with_cuda_graphs_on_instance_func_(...)",
      [&](AtenTensorHandle* inputs,
          size_t num_inputs,
          AtenTensorHandle* output_handles,
          size_t num_outputs) {
        // Checked here, so that call_run_func frees the input handles.
        TORCH_CHECK(
            run_with_cuda_graphs_on_instance_func_ != nullptr,
            kStaticInputsUnavailable);
        return run_with_cuda_graphs_on_instance_func_(
            container_handle_,
            instance,
            inputs,
            num_inputs,
            output_handles,
            num_outputs,
            reinterpret_cast<AOTInductorStreamHandle>(stream_handle),
            proxy_executor_handle_);
      });
}

std::unordered_map<std::string, std::string> AOTIModelContainerRunner::
    getConstantNamesToOriginalFQNs() const {
  std::unordered_map<std::string, std::string> result;
  size_t num_constants{0};
  AOTI_RUNTIME_ERROR_CODE_CHECK(
      get_num_constants_func_(container_handle_, &num_constants));
  for (const auto i : c10::irange(num_constants)) {
    const char* name{nullptr};
    const char* original_fqn{nullptr};
    AOTI_RUNTIME_ERROR_CODE_CHECK(
        get_constant_name_func_(container_handle_, i, &name));
    AOTI_RUNTIME_ERROR_CODE_CHECK(
        get_constant_original_fqn_func_(container_handle_, i, &original_fqn));
    result.emplace(name, original_fqn);
  }
  return result;
}

std::unordered_map<std::string, int32_t> AOTIModelContainerRunner::
    getConstantNamesToDtypes() const {
  std::unordered_map<std::string, int32_t> result;
  size_t num_constants{0};
  AOTI_RUNTIME_ERROR_CODE_CHECK(
      get_num_constants_func_(container_handle_, &num_constants));
  for (const auto i : c10::irange(num_constants)) {
    const char* name{nullptr};
    int32_t dtype{0};
    AOTI_RUNTIME_ERROR_CODE_CHECK(
        get_constant_name_func_(container_handle_, i, &name));
    AOTI_RUNTIME_ERROR_CODE_CHECK(
        get_constant_dtype_func_(container_handle_, i, &dtype));
    result.emplace(name, dtype);
  }
  return result;
}

const std::unordered_map<std::string, at::Tensor> AOTIModelContainerRunner::
    extract_constants_map(bool use_inactive) const {
  TensorConstantMap extracted_map;
  call_model("extract_constants_map_func_", [&] {
    return extract_constants_map_func_(
        container_handle_,
        (AOTInductorConstantMapHandle)&extracted_map,
        use_inactive);
  });

  std::unordered_map<std::string, at::Tensor> result;
  for (const auto& pair : extracted_map) {
    result.emplace(pair.first, *(pair.second));
  }
  return result;
}

void AOTIModelContainerRunner::update_constant_buffer(
    const TensorConstantMap& const_map,
    bool use_inactive,
    bool check_full_update,
    bool user_managed) {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::update_constant_buffer");
  AOTIObserverContext ctx;
  ctx.num_constants = const_map.size();
  ctx.use_inactive = use_inactive;
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kUpdateConstantBuffer, ctx);
  if (user_managed) {
    call_model("update_user_managed_constant_buffer_func_", [&] {
      return update_user_managed_constant_buffer_func_(
          container_handle_,
          (AOTInductorConstantMapHandle)&const_map,
          use_inactive,
          check_full_update);
    });
  } else {
    call_model("update_constant_buffer_func_", [&] {
      return update_constant_buffer_func_(
          container_handle_,
          (AOTInductorConstantMapHandle)&const_map,
          use_inactive,
          check_full_update);
    });
  }
}

void AOTIModelContainerRunner::update_constant_buffer(
    std::unordered_map<std::string, at::Tensor>& tensor_map,
    bool use_inactive,
    bool check_full_update,
    bool user_managed) {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::update_constant_buffer");
  AOTIObserverContext ctx;
  ctx.num_constants = tensor_map.size();
  ctx.use_inactive = use_inactive;
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kUpdateConstantBuffer, ctx);
  TensorConstantMap const_map;
  for (auto& [k, v] : tensor_map) {
    const_map.emplace(k, &v);
  }
  if (user_managed) {
    call_model("update_user_managed_constant_buffer_func_", [&] {
      return update_user_managed_constant_buffer_func_(
          container_handle_,
          (AOTInductorConstantMapHandle)&const_map,
          use_inactive,
          check_full_update);
    });
  } else {
    call_model("update_constant_buffer_func_", [&] {
      return update_constant_buffer_func_(
          container_handle_,
          (AOTInductorConstantMapHandle)&const_map,
          use_inactive,
          check_full_update);
    });
  }
}

void AOTIModelContainerRunner::update_constant_buffer_from_cpu(
    const TensorConstantMap& const_map,
    bool use_inactive,
    bool check_full_update) {
  RECORD_USER_SCOPE(
      "AOTIModelContainerRunner::update_constant_buffer_from_cpu");
  AOTIObserverContext ctx;
  ctx.num_constants = const_map.size();
  ctx.use_inactive = use_inactive;
  // The tensor_map overload delegates here, so instrumenting this one covers
  // both without double-firing.
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kUpdateConstantBufferFromCpu, ctx);
  TORCH_CHECK(
      update_constant_buffer_from_cpu_func_ != nullptr,
      "No update_constant_buffer_from_cpu in .so! Consider rebuild your model with the latest AOTInductor.");
  call_model("update_constant_buffer_from_cpu_func_", [&] {
    return update_constant_buffer_from_cpu_func_(
        container_handle_,
        (AOTInductorConstantMapHandle)&const_map,
        use_inactive,
        check_full_update);
  });
}

void AOTIModelContainerRunner::update_constant_buffer_from_cpu(
    std::unordered_map<std::string, at::Tensor>& tensor_map,
    bool use_inactive,
    bool check_full_update) {
  TensorConstantMap const_map;
  for (auto& [k, v] : tensor_map) {
    const_map.emplace(k, &v);
  }
  update_constant_buffer_from_cpu(const_map, use_inactive, check_full_update);
}

void AOTIModelContainerRunner::update_constant_buffer_from_blob(
    const std::string& weights_path) {
  RECORD_USER_SCOPE(
      "AOTIModelContainerRunner::update_constant_buffer_from_blob");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kLoadConstants, {});
  uint64_t weights_size;
  AOTI_RUNTIME_ERROR_CODE_CHECK(
      get_constants_blob_size_func_(container_handle_, &weights_size));

#ifdef _WIN32
  // Proper Windows file mapping implementation

  HANDLE hFile = CreateFileA(
      weights_path.c_str(),
      GENERIC_READ,
      FILE_SHARE_READ,
      NULL,
      OPEN_EXISTING,
      FILE_ATTRIBUTE_NORMAL,
      NULL);

  if (hFile == INVALID_HANDLE_VALUE) {
    TORCH_CHECK(false, "Failed to open external weights file: ", weights_path);
  }

  // Get actual file size for validation
  LARGE_INTEGER fileSize;
  if (!GetFileSizeEx(hFile, &fileSize)) {
    CloseHandle(hFile);
    TORCH_CHECK(false, "Failed to get file size");
  }

  if (static_cast<uint64_t>(fileSize.QuadPart) < weights_size) {
    CloseHandle(hFile);
    TORCH_CHECK(false, "File size smaller than expected weights size");
  }

  HANDLE hMapping = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
  CloseHandle(hFile); // Close file handle, keep mapping handle

  if (hMapping == NULL) {
    TORCH_CHECK(false, "CreateFileMapping failed");
  }
  auto mapping_guard =
      c10::make_scope_exit([hMapping]() { CloseHandle(hMapping); });

  uint8_t* ptr = static_cast<uint8_t*>(
      MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, weights_size));

  TORCH_CHECK(ptr != NULL, "MapViewOfFile failed");
  auto view_guard = c10::make_scope_exit([ptr]() { UnmapViewOfFile(ptr); });

#else
  // Unix/Linux implementation
  int fd = open(weights_path.c_str(), O_RDONLY);
  TORCH_CHECK(fd >= 0, "Failed to open external weights file: " + weights_path);

  uint8_t* ptr = static_cast<uint8_t*>(
      mmap(NULL, weights_size, PROT_READ, MAP_PRIVATE, fd, 0));

  close(fd);
  TORCH_CHECK(ptr != MAP_FAILED, "mmap() failed");
  auto mmap_guard = c10::make_scope_exit(
      [ptr, weights_size]() { munmap(ptr, weights_size); });
#endif
  call_model("update_constants_from_blob_func_", [&] {
    return update_constants_from_blob_func_(container_handle_, ptr);
  });
}

void AOTIModelContainerRunner::update_inactive_constant_buffer(
    const TensorConstantMap& const_map) {
  RECORD_USER_SCOPE(
      "AOTIModelContainerRunner::update_inactive_constant_buffer");
  AOTIObserverContext ctx;
  ctx.num_constants = const_map.size();
  ctx.use_inactive = true;
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kUpdateConstantBuffer, ctx);
  call_model("update_inactive_constant_buffer_func_", [&] {
    return update_inactive_constant_buffer_func_(
        container_handle_, (AOTInductorConstantMapHandle)&const_map);
  });
}

void AOTIModelContainerRunner::run_const_fold(
    bool use_inactive,
    AOTInductorStreamHandle cuda_stream_handle) {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::run_const_fold");
  AOTIObserverContext ctx;
  ctx.use_inactive = use_inactive;
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kRunConstantFolding, ctx);
  call_model("run_const_fold_func_", [&] {
    return run_const_fold_func_(
        container_handle_,
        use_inactive,
        cuda_stream_handle,
        proxy_executor_handle_);
  });
}

void AOTIModelContainerRunner::swap_constant_buffer() {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::swap_constant_buffer");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kSwapConstantBuffer, {});
  call_model("swap_constant_buffer_func_", [&] {
    return swap_constant_buffer_func_(container_handle_);
  });
}

void AOTIModelContainerRunner::free_inactive_constant_buffer() {
  RECORD_USER_SCOPE("AOTIModelContainerRunner::free_inactive_constant_buffer");
  ScopedObserverEvent observer_event(
      observer(), AOTIContainerEvent::kFreeInactiveBuffer, {});
  TORCH_CHECK(
      free_inactive_constant_buffer_func_ != nullptr,
      "No free_inactive_constant_buffer in .so! Consider rebuild your model with the latest AOTInductor.");
  call_model("free_inactive_constant_buffer_func_", [&] {
    return free_inactive_constant_buffer_func_(container_handle_);
  });
}

bool AOTIModelContainerRunner::did_call_load_constants() const {
  TORCH_CHECK(
      did_call_load_constants_func_ != nullptr,
      "No did_call_load_constants in .so! Consider rebuild your model with the latest AOTInductor.");
  bool did_call_load_constants = false;
  AOTI_RUNTIME_ERROR_CODE_CHECK(did_call_load_constants_func_(
      container_handle_, &did_call_load_constants));
  return did_call_load_constants;
}

std::vector<std::string> AOTIModelContainerRunner::get_call_spec() {
  const char* in_spec = nullptr;
  const char* out_spec = nullptr;
  AOTI_RUNTIME_ERROR_CODE_CHECK(
      get_call_spec_func_(container_handle_, &in_spec, &out_spec));
  return {in_spec, out_spec};
}

std::unordered_map<std::string, CreateAOTIModelRunnerFunc>&
getAOTIModelRunnerRegistry() {
  static std::unordered_map<std::string, CreateAOTIModelRunnerFunc>
      aoti_model_runner_registry_;
  return aoti_model_runner_registry_;
}

} // namespace torch::inductor
#endif
