#pragma once

#ifdef USE_CUDA

// WARNING: Be careful when adding new includes here. This header will be used
// in model.so, and should not refer to any aten/c10 headers except the stable
// C ABI defined in torch/csrc/inductor/aoti_torch/c/shim.h. The same rule
// applies to other files under torch/csrc/inductor/aoti_runtime/.
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/inductor/aoti_runtime/utils_cuda.h>

#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <string>
#include <unordered_map>
#include <vector>

namespace torch::aot_inductor {

namespace cuda_graph_update_detail {

inline void fail(const std::string& message) {
  AOTI_RUNTIME_CHECK(
      false, "AOTInductor CUDA graphs (update addresses): " + message);
}

} // namespace cuda_graph_update_detail

// [begin, end) of an input's bytes.
struct CudaGraphAddressRange {
  uintptr_t begin = 0;
  uintptr_t end = 0;

  bool contains(uintptr_t address) const {
    return begin <= address && address < end;
  }
};

#ifdef USE_ROCM
// CUDA graphs aren't captured on ROCm yet (see CudaGraphManager), so neither
// is this mode.
class CudaGraphUpdater {
 public:
  template <typename Update>
  void init(
      Update& /*update*/,
      cudaGraph_t /*graph*/,
      cudaGraphExec_t /*exec*/,
      const std::vector<CudaGraphAddressRange>& /*inputs*/) {
    cuda_graph_update_detail::fail("not supported on ROCm yet");
  }

  template <typename Update>
  int64_t update(Update& /*update*/, const std::vector<uintptr_t>& /*inputs*/) {
    cuda_graph_update_detail::fail("not supported on ROCm yet");
    return 0;
  }
};

class ActiveCudaGraphUpdater {
 public:
  explicit ActiveCudaGraphUpdater(CudaGraphUpdater* /*updater*/) {}
};
#else
namespace cuda_graph_update_detail {

inline void check_runtime(cudaError_t result, const char* call) {
  if (result != cudaSuccess) {
    fail(std::string(call) + " failed: " + cudaGetErrorString(result));
  }
}

inline void check_driver(CUresult result, const char* call) {
  if (result != CUDA_SUCCESS) {
    const char* message = nullptr;
    if (cuGetErrorString(result, &message) != CUDA_SUCCESS) {
      message = "unknown error";
    }
    fail(std::string(call) + " failed: " + message);
  }
}

} // namespace cuda_graph_update_detail

// The update-addresses CUDA graph I/O mode
// (AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES) keeps a captured graph's kernel nodes
// pointing at the inputs it replays with, without copies or rerunning the
// model:
// - While the graph is captured, the code generated with
//   aot_inductor.cudagraphs_update_addresses reports each Triton launch, by
//   call site, to the capturing thread's active updater.
// - After the capture, init() finds the kernel node each launch produced, and
//   checks the generated _update_input_addresses against the capture.
// - Before a replay whose input addresses changed, update() runs that program,
//   which rewrites each kernel argument pointing into a moved input (its
//   address plus a byte offset known at compile time) through set_input_arg,
//   then updates only the nodes whose arguments changed.
// Every other argument keeps its captured value: intermediates and outputs
// stay where capture put them, in the graph's memory pool, and constants
// don't move. The runtime refuses the mode for models in which library work,
// which can't be updated, reads or writes an input.
class CudaGraphUpdater {
 public:
  CudaGraphUpdater() = default;
  CudaGraphUpdater(const CudaGraphUpdater&) = delete;
  CudaGraphUpdater& operator=(const CudaGraphUpdater&) = delete;
  CudaGraphUpdater(CudaGraphUpdater&&) = default;
  CudaGraphUpdater& operator=(CudaGraphUpdater&&) = default;

  // Called by _update_input_addresses.
  bool input_moved(size_t input) const {
    return input < moved_inputs_.size() && moved_inputs_[input];
  }

  void set_input_arg(size_t input, int32_t site, uint32_t arg, int64_t offset) {
    set_arg(site, arg, input, offset);
  }

  // For an argument whose offset depends on a symbol, e.g. a dynamic batch
  // size: fixed within one captured graph, so taken from the capture.
  void set_input_arg_at_captured_offset(
      size_t input,
      int32_t site,
      uint32_t arg) {
    set_arg(site, arg, input, kCapturedOffset);
  }

  // During the capture, for each Triton launch.
  void record_launch(
      int32_t site_id,
      CUfunction function,
      uint32_t grid_x,
      uint32_t grid_y,
      uint32_t grid_z,
      uint32_t num_warps,
      uint32_t shared_mem,
      void** args,
      const size_t* arg_sizes,
      size_t num_args) {
    auto id = static_cast<size_t>(site_id);
    if (site_id < 0 || (id < site_index_.size() && site_index_[id] >= 0)) {
      cuda_graph_update_detail::fail(
          "launch site " + std::to_string(site_id) +
          " ran twice, or has no id");
    }
    if (id >= site_index_.size()) {
      site_index_.resize(id + 1, -1);
    }
    site_index_[id] = static_cast<int32_t>(sites_.size());
    Site& site = sites_.emplace_back();
    site.id = site_id;
    site.params.func = function;
    site.params.gridDimX = grid_x;
    site.params.gridDimY = grid_y;
    site.params.gridDimZ = grid_z;
    site.params.blockDimX = kWarpSize * num_warps;
    site.params.blockDimY = 1;
    site.params.blockDimZ = 1;
    site.params.sharedMemBytes = shared_mem;
    for (size_t i = 0; i < num_args; ++i) {
      site.offsets.push_back(static_cast<uint32_t>(site.applied.size()));
      site.sizes.push_back(static_cast<uint32_t>(arg_sizes[i]));
      auto* bytes = static_cast<const uint8_t*>(args[i]);
      site.applied.insert(site.applied.end(), bytes, bytes + arg_sizes[i]);
    }
  }

  // After the capture: maps each launch to its node in `graph`, whose exec
  // `exec` update() updates, then runs the update program with the addresses
  // the graph was captured with. Each argument the program writes must point
  // into the input it names, at the offset it names, and no argument it leaves
  // alone may point into an input, so a missed write fails here instead of
  // replaying a stale address.
  template <typename Update>
  void init(
      Update& update,
      cudaGraph_t graph,
      cudaGraphExec_t exec,
      const std::vector<CudaGraphAddressRange>& inputs) {
    exec_ = reinterpret_cast<CUgraphExec>(exec);
    map_launch_sites(graph);
    for (Site& site : sites_) {
      site.next = site.applied;
      site.captured_offsets.assign(site.sizes.size(), 0);
      for (uint32_t offset : site.offsets) {
        site.arg_ptrs.push_back(site.next.data() + offset);
      }
      site.params.kernelParams = site.arg_ptrs.data();
    }
    for (const auto& range : inputs) {
      applied_inputs_.push_back(range.begin);
    }
    verify(update, inputs);
  }

  // Before a replay: points the kernel nodes at these input addresses.
  // Returns the number of nodes updated.
  template <typename Update>
  int64_t update(Update& update, const std::vector<uintptr_t>& inputs) {
    bool any_moved = false;
    for (size_t i = 0; i < inputs.size(); ++i) {
      moved_inputs_[i] = inputs[i] != applied_inputs_[i];
      any_moved = any_moved || moved_inputs_[i];
    }
    if (!any_moved) {
      return 0;
    }
    // Shows the update in profiles.
    RAIIAtenRecordFunctionHandle record(
        "aoti_cuda_graph_update_addresses", nullptr);
    inputs_ = inputs.data();
    update(*this);
    int64_t updated = 0;
    for (int32_t s : dirty_) {
      Site& site = sites_[s];
      site.dirty = false;
      if (site.next == site.applied) {
        continue;
      }
      // CUDA copies the argument values; replays already enqueued keep the
      // old ones.
      CUresult result =
          cuGraphExecKernelNodeSetParams(exec_, site.node, &site.params);
      if (result != CUDA_SUCCESS) {
        // The nodes not updated keep their parameters, so their records must.
        for (int32_t pending : dirty_) {
          sites_[pending].next = sites_[pending].applied;
          sites_[pending].dirty = false;
        }
        dirty_.clear();
        cuda_graph_update_detail::check_driver(
            result, "cuGraphExecKernelNodeSetParams");
      }
      site.applied = site.next;
      ++updated;
    }
    dirty_.clear();
    applied_inputs_ = inputs;
    return updated;
  }

 private:
  static constexpr uint32_t kWarpSize = 32;
  // The offset set_arg takes for arguments written at their captured offset.
  static constexpr int64_t kCapturedOffset =
      std::numeric_limits<int64_t>::min();

  struct Site {
    int32_t id = -1;
    cudaGraphNode_t node = nullptr;
    CUDA_KERNEL_NODE_PARAMS params{};
    // The argument values the node holds, and the next ones, packed back to
    // back; arg_ptrs point into next.
    std::vector<uint8_t> applied;
    std::vector<uint8_t> next;
    std::vector<uint32_t> offsets;
    std::vector<uint32_t> sizes;
    std::vector<void*> arg_ptrs;
    // Per argument written at its captured offset, that offset.
    std::vector<int64_t> captured_offsets;
    bool dirty = false;
  };

  // Walks the graph in topological order, matching the launches' kernels in
  // launch order; library kernels in between have other functions. A stream
  // capture is a chain, whose topological order is its launch order.
  void map_launch_sites(cudaGraph_t graph) {
    using cuda_graph_update_detail::check_runtime;
    size_t num_nodes = 0;
    check_runtime(
        cudaGraphGetNodes(graph, nullptr, &num_nodes), "cudaGraphGetNodes");
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    check_runtime(
        cudaGraphGetNodes(graph, nodes.data(), &num_nodes),
        "cudaGraphGetNodes");
    std::unordered_map<cudaGraphNode_t, size_t> index;
    for (size_t i = 0; i < num_nodes; ++i) {
      index.emplace(nodes[i], i);
    }
    // Edge data is queried too: programmatic (PDL) edges carry some, and the
    // query refuses to drop it.
    size_t num_edges = 0;
    check_runtime(
        get_edges(graph, nullptr, nullptr, nullptr, &num_edges),
        "cudaGraphGetEdges");
    std::vector<cudaGraphNode_t> from(num_edges);
    std::vector<cudaGraphNode_t> to(num_edges);
    std::vector<cudaGraphEdgeData> edge_data(num_edges);
    check_runtime(
        get_edges(graph, from.data(), to.data(), edge_data.data(), &num_edges),
        "cudaGraphGetEdges");
    std::vector<size_t> num_dependencies(num_nodes);
    std::vector<std::vector<size_t>> dependents(num_nodes);
    for (size_t e = 0; e < num_edges; ++e) {
      dependents[index.at(from[e])].push_back(index.at(to[e]));
      ++num_dependencies[index.at(to[e])];
    }
    // Kahn's algorithm, ties broken by cudaGraphGetNodes order.
    std::priority_queue<size_t, std::vector<size_t>, std::greater<>> ready;
    for (size_t i = 0; i < num_nodes; ++i) {
      if (num_dependencies[i] == 0) {
        ready.push(i);
      }
    }
    size_t next_site = 0;
    while (!ready.empty() && next_site < sites_.size()) {
      size_t i = ready.top();
      ready.pop();
      for (size_t j : dependents[i]) {
        if (--num_dependencies[j] == 0) {
          ready.push(j);
        }
      }
      cudaGraphNode_t node = nodes[i];
      cudaGraphNodeType type{};
      check_runtime(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType");
      if (type != cudaGraphNodeTypeKernel) {
        continue;
      }
      CUDA_KERNEL_NODE_PARAMS params{};
      cuda_graph_update_detail::check_driver(
          cuGraphKernelNodeGetParams(node, &params),
          "cuGraphKernelNodeGetParams");
      Site& site = sites_[next_site];
      if (params.func != site.params.func) {
        continue;
      }
      if (params.gridDimX != site.params.gridDimX ||
          params.gridDimY != site.params.gridDimY ||
          params.gridDimZ != site.params.gridDimZ ||
          params.blockDimX != site.params.blockDimX ||
          params.sharedMemBytes != site.params.sharedMemBytes) {
        cuda_graph_update_detail::fail(
            "launch site " + std::to_string(site.id) +
            " captured a kernel node with other launch dimensions");
      }
      site.node = node;
      ++next_site;
    }
    if (next_site != sites_.size()) {
      cuda_graph_update_detail::fail(
          "found kernel nodes for " + std::to_string(next_site) + " of " +
          std::to_string(sites_.size()) + " launch sites");
    }
  }

  static cudaError_t get_edges(
      cudaGraph_t graph,
      cudaGraphNode_t* from,
      cudaGraphNode_t* to,
      cudaGraphEdgeData* edge_data,
      size_t* num_edges) {
#if CUDART_VERSION >= 13000
    return cudaGraphGetEdges(graph, from, to, edge_data, num_edges);
#else
    return cudaGraphGetEdges_v2(graph, from, to, edge_data, num_edges);
#endif
  }

  uintptr_t captured_value(const Site& site, uint32_t arg) const {
    uintptr_t value = 0;
    std::memcpy(&value, site.applied.data() + site.offsets[arg], sizeof(value));
    return value;
  }

  template <typename Update>
  void verify(
      Update& update,
      const std::vector<CudaGraphAddressRange>& inputs) {
    verify_inputs_ = &inputs;
    inputs_ = applied_inputs_.data();
    moved_inputs_.assign(applied_inputs_.size(), 1);
    written_.assign(sites_.size(), {});
    update(*this);
    for (size_t s = 0; s < sites_.size(); ++s) {
      Site& site = sites_[s];
      site.dirty = false;
      std::vector<bool> written(site.offsets.size(), false);
      for (uint32_t arg : written_[s]) {
        written[arg] = true;
        if (std::memcmp(
                site.next.data() + site.offsets[arg],
                site.applied.data() + site.offsets[arg],
                site.sizes[arg]) != 0) {
          cuda_graph_update_detail::fail(
              "_update_input_addresses computes argument " +
              std::to_string(arg) + " of launch site " +
              std::to_string(site.id) + " differently from what was captured");
        }
      }
      for (uint32_t arg = 0; arg < site.offsets.size(); ++arg) {
        if (written[arg] || site.sizes[arg] != sizeof(uintptr_t)) {
          continue;
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
          if (inputs[i].contains(captured_value(site, arg))) {
            cuda_graph_update_detail::fail(
                "argument " + std::to_string(arg) + " of launch site " +
                std::to_string(site.id) + " points into input " +
                std::to_string(i) +
                ", which _update_input_addresses doesn't update");
          }
        }
      }
    }
    written_.clear();
    dirty_.clear();
    verify_inputs_ = nullptr;
  }

  void set_arg(int32_t site_id, uint32_t arg, size_t input, int64_t offset) {
    auto id = static_cast<size_t>(site_id);
    // A site without a node launched an empty grid at capture.
    if (id >= site_index_.size() || site_index_[id] < 0) {
      return;
    }
    int32_t s = site_index_[id];
    Site& site = sites_[s];
    uintptr_t base = inputs_[input];
    if (verify_inputs_ != nullptr) {
      // A write the program makes at capture must target a pointer argument
      // that points into the input it names.
      const std::string where = "argument " + std::to_string(arg) +
          " of launch site " + std::to_string(site.id);
      if (arg >= site.offsets.size() || site.sizes[arg] != sizeof(uintptr_t)) {
        cuda_graph_update_detail::fail(
            "_update_input_addresses writes " + where +
            ", which isn't a pointer");
      }
      written_[s].push_back(arg);
      uintptr_t value = captured_value(site, arg);
      if (input >= verify_inputs_->size() ||
          !(*verify_inputs_)[input].contains(value)) {
        cuda_graph_update_detail::fail(
            where + " doesn't point into input " + std::to_string(input) +
            ", as _update_input_addresses says");
      }
      if (offset == kCapturedOffset) {
        site.captured_offsets[arg] = static_cast<int64_t>(value - base);
      }
    }
    if (offset == kCapturedOffset) {
      offset = site.captured_offsets[arg];
    }
    const uintptr_t value = base + offset;
    std::memcpy(site.next.data() + site.offsets[arg], &value, sizeof(value));
    if (!site.dirty) {
      site.dirty = true;
      dirty_.push_back(s);
    }
  }

  CUgraphExec exec_ = nullptr;
  std::vector<Site> sites_;
  // Index into sites_ by launch site id, -1 for sites that didn't launch.
  std::vector<int32_t> site_index_;
  // Sites whose next record was written since the last update.
  std::vector<int32_t> dirty_;
  // The input addresses the nodes hold, and the ones being applied.
  std::vector<uintptr_t> applied_inputs_;
  const uintptr_t* inputs_ = nullptr;
  std::vector<uint8_t> moved_inputs_;
  // While verifying: the arguments written per site, and the inputs' ranges.
  std::vector<std::vector<uint32_t>> written_;
  const std::vector<CudaGraphAddressRange>* verify_inputs_ = nullptr;
};

inline CudaGraphUpdater*& active_cuda_graph_updater() {
  thread_local CudaGraphUpdater* updater = nullptr;
  return updater;
}

// Makes an updater, or none, the calling thread's active one for a scope.
class ActiveCudaGraphUpdater {
 public:
  explicit ActiveCudaGraphUpdater(CudaGraphUpdater* updater)
      : previous_(active_cuda_graph_updater()) {
    active_cuda_graph_updater() = updater;
  }
  ~ActiveCudaGraphUpdater() {
    active_cuda_graph_updater() = previous_;
  }
  ActiveCudaGraphUpdater(const ActiveCudaGraphUpdater&) = delete;
  ActiveCudaGraphUpdater& operator=(const ActiveCudaGraphUpdater&) = delete;

 private:
  CudaGraphUpdater* previous_;
};

// Called by the generated code before each Triton launch; site_id is the
// call site's id.
inline void cuda_graph_record_launch(
    int32_t site_id,
    CUfunction function,
    uint32_t grid_x,
    uint32_t grid_y,
    uint32_t grid_z,
    uint32_t num_warps,
    uint32_t shared_mem,
    void** args,
    const size_t* arg_sizes,
    size_t num_args) {
  if (CudaGraphUpdater* updater = active_cuda_graph_updater()) {
    updater->record_launch(
        site_id,
        function,
        grid_x,
        grid_y,
        grid_z,
        num_warps,
        shared_mem,
        args,
        arg_sizes,
        num_args);
  }
}
#endif // USE_ROCM

} // namespace torch::aot_inductor

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#endif // USE_CUDA
