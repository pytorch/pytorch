#pragma once

#include <ATen/Tensor.h>
#include <ATen/core/GraphImplInterface.h>
#include <ATen/xpu/XPUGeneratorImpl.h>
#include <c10/core/Device.h>
#include <c10/util/flat_hash_map.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <c10/xpu/XPUGraphsC10Utils.h>
#include <c10/xpu/XPUStream.h>
#include <mutex>
#include <vector>

namespace at::xpu {

TORCH_XPU_API MempoolId_t graph_pool_handle();
TORCH_XPU_API XPUGraphImpl* get_graph_from_capture_id(size_t capture_id);

using xpuGraph_t = sycl::ext::oneapi::experimental::command_graph<
    sycl::ext::oneapi::experimental::graph_state::modifiable>;
using xpuGraphExec_t = sycl::ext::oneapi::experimental::command_graph<
    sycl::ext::oneapi::experimental::graph_state::executable>;

struct TORCH_XPU_API XPUGraphImpl : public at::GraphImplInterface {
  XPUGraphImpl(const GraphImplArgs& args = {});
  XPUGraphImpl(const GraphImplArgs& args, int64_t num_rng_states);
  ~XPUGraphImpl() override;

  C10_DISABLE_COPY_AND_ASSIGN(XPUGraphImpl);

  void register_generator_state(
      c10::intrusive_ptr<at::XPUGeneratorState> state);
  void register_generator_state(const at::Generator& generator);

  void capture_begin(
      MempoolId_t pool = {0, 0},
      GraphCaptureMode capture_mode = GraphCaptureMode::Default) override;
  void capture_end() override;
  void instantiate() override;
  void replay() override;
  std::vector<at::Tensor> get_rng_state_buffers() const;
  void reset() override;
  MempoolId_t pool() const override;
  void enable_debug_mode() override;
  void debug_dump(const std::string& debug_path) override;
  xpuGraph_t* raw_xpu_graph();
  xpuGraphExec_t* raw_xpu_graph_exec();

 private:
  friend struct at::XPUGeneratorState;

  at::XPUGeneratorCaptureState* get_generator_capture_state(
      at::XPUGeneratorState& state);

 protected:
  std::unique_ptr<xpuGraph_t> graph_;
  std::unique_ptr<xpuGraphExec_t> graph_exec_;

  bool has_graph_ = false;
  bool capture_ended_ = false;
  bool has_graph_exec_ = false;
  size_t capture_id_ = 0;
  MempoolId_t mempool_id_;
  at::xpu::XPUStream capture_stream_;

  struct CapturedGeneratorState {
    c10::intrusive_ptr<at::XPUGeneratorCaptureState> capture_state;
    c10::intrusive_ptr<at::XPUGeneratorState> generator_state;
    uint64_t wholegraph_increment{0};
  };
  std::vector<CapturedGeneratorState> captured_generator_states_;
  std::mutex captured_generator_states_mutex_;
  int64_t num_rng_states_;
  bool record_rng_replay_stream_ = false;

  static constexpr c10::DeviceIndex UNDEFINED_DEVICE = -1;
  c10::DeviceIndex capture_dev_{UNDEFINED_DEVICE};

  bool keep_graph_;
};

struct TORCH_XPU_API XPUGraph {
  XPUGraph(bool keep_graph = false) : XPUGraph(keep_graph, 8) {}

  XPUGraph(bool keep_graph, int64_t num_rng_states) {
    GraphImplArgs args;
    args.keep_graph = keep_graph;
    impl_ = std::make_unique<XPUGraphImpl>(args, num_rng_states);
  }
  ~XPUGraph() = default;

  C10_DISABLE_COPY_AND_ASSIGN(XPUGraph);
  XPUGraph(XPUGraph&& other) = delete;
  XPUGraph& operator=(XPUGraph&& other) = delete;

  void register_generator_state(
      c10::intrusive_ptr<at::XPUGeneratorState> state) {
    impl_->register_generator_state(state);
  }
  void register_generator_state(const at::Generator& generator) {
    impl_->register_generator_state(generator);
  }
  void capture_begin(MempoolId_t pool = {0, 0}) {
    impl_->capture_begin(pool);
  }
  void capture_end() {
    impl_->capture_end();
  }
  void instantiate() {
    impl_->instantiate();
  }
  void replay() {
    impl_->replay();
  }
  std::vector<at::Tensor> get_rng_state_buffers() const {
    return impl_->get_rng_state_buffers();
  }
  void reset() {
    impl_->reset();
  }
  MempoolId_t pool() const {
    return impl_->pool();
  }
  void enable_debug_mode() {
    impl_->enable_debug_mode();
  }
  void debug_dump(const std::string& debug_path) {
    impl_->debug_dump(debug_path);
  }
  xpuGraph_t* raw_xpu_graph() {
    return impl_->raw_xpu_graph();
  }
  xpuGraphExec_t* raw_xpu_graph_exec() {
    return impl_->raw_xpu_graph_exec();
  }

 private:
  std::unique_ptr<XPUGraphImpl> impl_;
};

} // namespace at::xpu
