#if !defined(C10_MOBILE) && !defined(ANDROID)
#pragma once

#include <ATen/Tensor.h>
#include <c10/core/Device.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner.h>

namespace torch::inductor {
class TORCH_API AOTIModelPackageLoader {
 public:
  AOTIModelPackageLoader(
      const std::string& model_package_path,
      const std::string& model_name = "model",
      const bool run_single_threaded = false,
      const size_t num_runners = 1,
      const c10::DeviceIndex device_index = -1,
      const bool use_stream_affinity = false,
      // Runs the model as CUDA graphs on static inputs; see
      // AOTIModelContainerRunner::set_static_inputs().
      const bool static_inputs = false,
      // Or on inputs that keep their layouts but may move; see
      // AOTIModelContainerRunner::set_update_addresses().
      const bool update_addresses = false);
  ~AOTIModelPackageLoader();

  AOTIModelContainerRunner* get_runner();
  std::unordered_map<std::string, std::string> get_metadata();

  std::vector<at::Tensor> run(
      const std::vector<at::Tensor>& inputs,
      void* stream_handle = nullptr);

  // boxed_run will steal the ownership of the input tensors
  std::vector<at::Tensor> boxed_run(
      std::vector<at::Tensor>&& inputs,
      void* stream_handle = nullptr);

  // Runs the model as CUDA graphs; see
  // AOTInductorModelContainerRunWithLazyCudaGraphs.
  std::vector<at::Tensor> run_with_lazy_cuda_graphs(
      const std::vector<at::Tensor>& inputs,
      void* stream_handle = nullptr);

  // Static-inputs CUDA graphs; see
  // AOTIModelContainerRunner::capture_cuda_graphs_on_instance() and
  // run_with_cuda_graphs_on_instance().
  void capture_cuda_graphs_on_instance(
      size_t instance,
      const std::vector<at::Tensor>& inputs,
      void* stream_handle = nullptr);
  std::vector<at::Tensor> run_with_cuda_graphs_on_instance(
      size_t instance,
      const std::vector<at::Tensor>& inputs,
      void* stream_handle = nullptr);

  std::vector<std::string> get_call_spec();
  // When allow_h2d_copy is true, CPU tensors in constants_map are silently
  // copied to the model's device. allow_h2d_copy is incompatible with
  // user_managed.
  void load_constants(
      std::unordered_map<std::string, at::Tensor>& constants_map,
      bool use_inactive,
      bool check_full_update,
      bool user_managed = false,
      bool allow_h2d_copy = false);
  std::vector<std::string> get_constant_fqns();

  // Returns the torchbind custom-class constants embedded in this model
  // package. The IValue payloads alias the live entries inside the runner's
  // proxy executor: downcasting to a CustomClassHolder subclass and mutating
  // its state will affect subsequent run() invocations. Returns empty when
  // the model has no torchbind constants.
  std::unordered_map<std::string, c10::IValue> get_custom_objs() const {
    return runner_ ? runner_->get_custom_objs()
                   : std::unordered_map<std::string, c10::IValue>{};
  }

  void update_constant_buffer(
      std::unordered_map<std::string, at::Tensor>& tensor_map,
      bool use_inactive,
      bool validate_full_updates,
      bool user_managed = false);

  // Static function to load metadata directly from a model package
  static std::unordered_map<std::string, std::string> load_metadata_from_package(
      const std::string& model_package_path,
      const std::string& model_name);

 private:
  std::string temp_dir_;
  std::unique_ptr<AOTIModelContainerRunner> runner_;
  std::unordered_map<std::string, std::string> metadata_;
  // True when loading from a user-provided unpacked package directory. In this
  // mode temp_dir_ points to that directory and must not be removed by the
  // loader. False when temp_dir_ is an owned extraction directory.
  bool is_directory_ = false;

  void load_metadata(const std::string& cpp_filename);
};

} // namespace torch::inductor
#endif
