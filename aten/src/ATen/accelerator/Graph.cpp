#include <ATen/DeviceAccelerator.h>
#include <ATen/accelerator/Graph.h>

namespace at::accelerator {

Graph::Graph(bool keep_graph)
  : Graph(keep_graph, GraphImplArgs{}.num_rng_states) {}

Graph::Graph(bool keep_graph, int64_t num_rng_states) {
  c10::DeviceType device_type = at::accelerator::getAccelerator(true).value();
  TORCH_CHECK(
      has_graph_impl(device_type),
      "Graph is not supported on device type: ",
      device_type);
  GraphImplArgs args{keep_graph, num_rng_states};
  impl_ = create_graph_impl(device_type, args);
}

} // namespace at::accelerator
