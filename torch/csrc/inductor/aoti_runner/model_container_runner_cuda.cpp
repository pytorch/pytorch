#if !defined(C10_MOBILE) && !defined(ANDROID)
#include <torch/csrc/inductor/aoti_runner/model_container_runner_cuda.h>

namespace torch::inductor {

namespace {

// A null stream means the current CUDA stream.
void* stream_or_current(void* stream_handle) {
  if (stream_handle != nullptr) {
    return stream_handle;
  }
  return reinterpret_cast<void*>(c10::cuda::getCurrentCUDAStream().stream());
}

} // namespace

AOTIModelContainerRunnerCuda::AOTIModelContainerRunnerCuda(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir,
    const bool run_single_threaded)
    : AOTIModelContainerRunner(
          model_so_path,
          num_models,
          device_str,
          cubin_dir,
          run_single_threaded) {}

AOTIModelContainerRunnerCuda::AOTIModelContainerRunnerCuda(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir,
    std::unordered_map<std::string, at::Tensor>& constants)
    : AOTIModelContainerRunner(
          model_so_path,
          num_models,
          device_str,
          cubin_dir,
          constants) {}

AOTIModelContainerRunnerCuda::~AOTIModelContainerRunnerCuda() = default;

std::vector<at::Tensor> AOTIModelContainerRunnerCuda::run_impl(
    std::vector<AtenTensorHandle>& input_handles,
    void* stream_handle) {
  return AOTIModelContainerRunner::run_impl(
      input_handles, stream_or_current(stream_handle));
}

std::vector<at::Tensor> AOTIModelContainerRunnerCuda::
    run_with_lazy_cuda_graphs_impl(
        std::vector<AtenTensorHandle>& input_handles,
        void* stream_handle) {
  return AOTIModelContainerRunner::run_with_lazy_cuda_graphs_impl(
      input_handles, stream_or_current(stream_handle));
}

void AOTIModelContainerRunnerCuda::capture_cuda_graphs_on_instance_impl(
    size_t instance,
    std::vector<AtenTensorHandle>& input_handles,
    void* stream_handle) {
  AOTIModelContainerRunner::capture_cuda_graphs_on_instance_impl(
      instance, input_handles, stream_or_current(stream_handle));
}

std::vector<at::Tensor> AOTIModelContainerRunnerCuda::
    run_with_cuda_graphs_on_instance_borrowed_outputs_impl(
        size_t instance,
        std::vector<AtenTensorHandle>& input_handles,
        void* stream_handle) {
  return AOTIModelContainerRunner::
      run_with_cuda_graphs_on_instance_borrowed_outputs_impl(
          instance, input_handles, stream_or_current(stream_handle));
}

std::vector<at::Tensor> AOTIModelContainerRunnerCuda::run_with_cuda_stream(
    const std::vector<at::Tensor>& inputs,
    const at::cuda::CUDAStream& cuda_stream) {
  return run(inputs, reinterpret_cast<void*>(cuda_stream.stream()));
}

namespace {
std::unique_ptr<AOTIModelContainerRunner> create_aoti_runner_cuda(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir,
    const bool run_single_threaded) {
  return std::make_unique<AOTIModelContainerRunnerCuda>(
      model_so_path, num_models, device_str, cubin_dir, run_single_threaded);
}
} // namespace

RegisterAOTIModelRunner register_cuda_runner("cuda", &create_aoti_runner_cuda);

} // namespace torch::inductor
#endif
