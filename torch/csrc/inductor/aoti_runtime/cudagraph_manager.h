#pragma once

#ifdef USE_CUDA

// WARNING: Be careful when adding new includes here. This header will be used
// in model.so, and should not refer to any aten/c10 headers except the stable
// C ABI defined in torch/csrc/inductor/aoti_torch/c/shim.h. The same rule
// applies to other files under torch/csrc/inductor/aoti_runtime/.
#include <torch/csrc/inductor/aoti_runtime/cudagraph_update.h>
#include <torch/csrc/inductor/aoti_runtime/device_utils.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>
#include <torch/csrc/inductor/aoti_runtime/utils_cuda.h>
#include <torch/csrc/inductor/aoti_torch/generated/c_shim_cuda.h>

// Built on the CUDA graph shim functions.
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace torch::aot_inductor {

using CudaGraphUpdateFn = std::function<void(CudaGraphUpdater&)>;

struct CudaGraphOptions {
  // Eager calls per new key before capturing it, so lazy initialization,
  // e.g. kernel loading, happens outside the capture. Unless 0, the capturing
  // thread must also have run the key eagerly, since libraries such as cuBLAS
  // set up per thread.
  int64_t warmup_calls = 1;
  // Calls with new keys run eagerly once this many graphs exist; 0 never
  // captures.
  int64_t max_graphs = 8;
  // The static-inputs I/O mode (AOTI_CUDA_GRAPH_IO_STATIC_INPUTS): graphs are
  // captured with capture_static() on the caller's inputs, with no max_graphs
  // cap, and replayed with replay_static(), in place, returning the graphs'
  // own outputs.
  bool static_inputs = false;
  // With static_inputs, the update-addresses I/O mode
  // (AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES): replay_static() also takes inputs
  // at other addresses than at capture, and first runs update_input_addresses
  // to point the graph's kernels at them (see cudagraph_update.h). Graphs are
  // keyed on 16-byte alignment too, as compiled kernels may assume it.
  bool update_addresses = false;
  CudaGraphUpdateFn update_input_addresses;
};

// Runs a capturable part of a model instance eagerly or as CUDA graphs, one
// graph per input layout (dtypes, sizes, strides). The graphs share one
// memory pool, so replays run one at a time; each copies the inputs in and
// clones the outputs out, except in the static-inputs mode, where graphs read
// and write the caller's inputs at the addresses they were captured with and
// replays return views of the graph's outputs. A static-inputs graph keeps
// only where its outputs are and gives their memory back to the pool, so the
// next capture reuses it: the manager's graphs share about one set of
// outputs, the largest layout's if it is captured first, and each call may
// overwrite the outputs of the previous one. When the constants that the
// graphs read move, e.g. to the container's other constant buffer, the graphs
// follow them without being captured from scratch: prepare_rerecord() captures
// each one again and apply_rerecord() updates its executable in place. As with
// torch.cuda.graph, a failed capture's error propagates to the caller; the key
// captures again on its next call. A failed capture's memory stays in the pool
// until reset(), or until the next capture if no graph exists. Unlike
// torch.cuda.graph, a capture doesn't empty the allocator's cache first, so it
// can run out of memory where an eager call wouldn't. Under the
// cudaMallocAsync allocator backend (backend:cudaMallocAsync in
// PYTORCH_ALLOC_CONF or PYTORCH_CUDA_ALLOC_CONF), which the shim's memory pools
// don't support, every capture fails, so each key's calls throw after warm-up;
// use max_graphs=0 there.
class CudaGraphManager {
 public:
  explicit CudaGraphManager(int32_t device_index, CudaGraphOptions options = {})
      : device_index_(device_index),
        options_(checked(options)),
        capture_stream_(device_index),
        last_replay_(device_index) {}

  ~CudaGraphManager() {
    try {
      AOTICudaGuard device_guard(device_index_);
      if (pool_) {
        // The last replay may still be running on the caller's stream, and
        // deleting the pool returns its memory to the device.
        AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(last_replay_.get()));
      }
      rerecordings_.clear();
      graphs_.clear();
      pool_.reset();
    } catch (const std::exception& e) {
      std::cerr << "CudaGraphManager: " << e.what() << '\n';
    }
  }

  CudaGraphManager(const CudaGraphManager&) = delete;
  CudaGraphManager& operator=(const CudaGraphManager&) = delete;
  CudaGraphManager(CudaGraphManager&&) = delete;
  CudaGraphManager& operator=(CudaGraphManager&&) = delete;

  // Calls fn(inputs, outputs, stream) eagerly, or captures it and replays the
  // capture. Requirements:
  // - Every input is a CUDA tensor on the manager's device, and `stream` isn't
  //   capturing; a null `stream` means the device's legacy default stream.
  // - A manager serves one fn, with a fixed number of outputs.
  // - fn borrows `inputs` and writes new references into `outputs`.
  // - fn enqueues all its GPU work on the stream it is passed: `stream` in
  //   eager calls (not made current), the manager's own stream in captures
  //   (made current).
  // - fn returns only tensors on the manager's device, or its capture fails.
  // - fn doesn't mutate its inputs (a replay would only mutate the graph's
  //   copies), and doesn't read other parts of their storage: the graph's
  //   buffers, at other storage offsets, hold the inputs' elements, and
  //   for a gapped input copied as a block also the caller's storage
  //   between them (aot_inductor.cudagraphs rejects models that would).
  // - fn doesn't use random numbers: graphs have no RNG state, so its capture
  //   fails.
  // - fn is safe to call from several threads at once, including while another
  //   thread captures it, and doesn't call back into the manager, since
  //   captures hold the manager's lock.
  // - A graph keeps reading everything else fn read at capture, e.g.
  //   constants, at the same addresses: call reset() before replacing or
  //   freeing any of it, with no run() in flight until that's done, or move
  //   the graphs with prepare_rerecord() and apply_rerecord().
  // - run(), reset() and the destructor may delete the pool, which the shim
  //   forbids while the calling thread, or any thread in global mode, has a
  //   capture open.
  // Results:
  // - On success the caller owns every non-null slot; a failed call leaves
  //   every slot null, deleting any handle fn wrote.
  // - Each slot gets its own handle. Replayed outputs are copies that never
  //   alias the inputs, nor each other unless fn wrote the same handle twice;
  //   eager calls return fn's outputs as they are.
  // - Replayed kernels run at default priority, whatever `stream`'s priority.
  template <typename Fn>
  void run(
      Fn&& fn,
      AtenTensorHandle* inputs,
      size_t num_inputs,
      AtenTensorHandle* outputs,
      size_t num_outputs,
      cudaStream_t stream) {
    std::fill(outputs, outputs + num_outputs, nullptr);
    AOTI_RUNTIME_CHECK(
        !options_.static_inputs,
        std::string(io_mode_error()) + "run() isn't available");
    // A null stream means the legacy default stream of the current device.
    AOTICudaGuard device_guard(device_index_);
    check_not_capturing(stream);

    auto key = make_key(inputs, num_inputs);
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
      bool eager = false;
      if (graphs_.size() >= static_cast<size_t>(options_.max_graphs)) {
        warn_max_graphs();
        eager = true;
      }
      bool warming_up = false;
      if (!eager) {
        if (warmups_.size() >= kMaxWarmupEntries && warmups_.count(key) == 0) {
          warmups_.clear();
        }
        auto& warmup = warmups_[key];
        warming_up = warmup.calls < options_.warmup_calls ||
            (options_.warmup_calls > 0 &&
             warmup.threads.count(thread_token()) == 0);
        eager = warming_up;
      }
      if (eager) {
        lock.unlock();
        run_eagerly(fn, inputs, outputs, num_outputs, stream);
        if (warming_up) {
          // Only a call that succeeded did the thread's lazy setup. The entry
          // is gone if the key was captured or forgotten meanwhile.
          lock.lock();
          auto found = warmups_.find(key);
          if (found != warmups_.end()) {
            auto& threads = found->second.threads;
            ++found->second.calls;
            if (threads.size() >= kMaxWarmupEntries) {
              threads.clear();
            }
            threads.insert(thread_token());
          }
        }
        return;
      }
      auto graph = capture(fn, inputs, num_inputs, num_outputs, stream);
      warmups_.erase(key);
      it = graphs_.emplace(std::move(key), std::move(graph)).first;
    }
    replay(*it->second, inputs, outputs, num_outputs, stream);
  }

  // Static-inputs mode: calls fn eagerly once, then captures it on `inputs`
  // themselves, without replaying the capture. Fails if a graph for the
  // inputs' layouts exists. Requirements as for run(), except that the graph
  // reads and writes `inputs`, which must stay allocated at the same
  // addresses while the graph exists.
  template <typename Fn>
  void capture_static(
      Fn&& fn,
      AtenTensorHandle* inputs,
      size_t num_inputs,
      size_t num_outputs,
      cudaStream_t stream) {
    AOTI_RUNTIME_CHECK(
        options_.static_inputs,
        "CudaGraphManager: capture_static() needs the static-inputs mode");
    AOTICudaGuard device_guard(device_index_);
    check_not_capturing(stream);
    auto key = make_key(inputs, num_inputs);
    std::lock_guard<std::mutex> lock(mutex_);
    AOTI_RUNTIME_CHECK(
        graphs_.count(key) == 0,
        std::string(io_mode_error()) +
            "this model instance already has a graph for these input layouts");
    // Loads kernels and sets up libraries such as cuBLAS for this thread
    // outside the capture.
    std::vector<AtenTensorHandle> eager_outputs(num_outputs, nullptr);
    run_eagerly(fn, inputs, eager_outputs.data(), num_outputs, stream);
    delete_outputs(eager_outputs.data(), num_outputs);
    graphs_.emplace(
        std::move(key), capture(fn, inputs, num_inputs, num_outputs, stream));
  }

  // Static-inputs mode: replays the graph captured on `inputs`, which reads
  // and writes them in place, and writes into `outputs` new handles to the
  // graph's outputs, valid until the manager's next replay. Throws, naming
  // the input, if no graph was captured with the inputs' dtypes, sizes and
  // strides, or if an input isn't where its graph was captured with it. In
  // the update-addresses mode, inputs may be elsewhere, if as aligned.
  void replay_static(
      AtenTensorHandle* inputs,
      size_t num_inputs,
      AtenTensorHandle* outputs,
      size_t num_outputs,
      cudaStream_t stream) {
    std::fill(outputs, outputs + num_outputs, nullptr);
    AOTI_RUNTIME_CHECK(
        options_.static_inputs,
        "CudaGraphManager: replay_static() needs the static-inputs mode");
    AOTICudaGuard device_guard(device_index_);
    check_not_capturing(stream);
    auto key = make_key(inputs, num_inputs);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = graphs_.find(key);
    if (it == graphs_.end()) {
      throw_no_static_graph(inputs, num_inputs);
    }
    auto& graph = *it->second;
    if (options_.update_addresses) {
      update_addresses(graph, inputs, num_inputs);
    } else {
      for (size_t i = 0; i < num_inputs; ++i) {
        auto address = data_address(inputs[i]);
        AOTI_RUNTIME_CHECK(
            address == graph.input_addresses[i],
            std::string(kStaticInputsError) + "input " + std::to_string(i) +
                " is at " + hex(address) + ", but its graph was captured " +
                "with it at " + hex(graph.input_addresses[i]));
      }
    }
    replay(graph, inputs, outputs, num_outputs, stream);
  }

  // Drops all graphs and returns the pool's memory, including any a failed
  // capture left; the next capture starts a new pool.
  void reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    AOTICudaGuard device_guard(device_index_);
    // The last replay may still be using the graphs' buffers.
    AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(last_replay_.get()));
    rerecordings_.clear();
    graphs_.clear();
    pool_.reset();
    warmups_.clear();
    warned_max_graphs_ = false;
  }

  // First half of moving the graphs to constants that moved: captures each
  // graph again, with what fn reads now, without changing the graphs that
  // replay. Each capture reads and writes the inputs its graph holds: the
  // graph's own input buffers, the caller's inputs in the static-inputs mode,
  // or in the update-addresses mode where the last replay's inputs were, which
  // may be freed since, as a capture runs no kernels. Nothing else may call fn
  // meanwhile, e.g. because it reads the new constants. There is no
  // eager warm-up of fn: a small matrix-vector product first sets up cuBLAS on
  // the calling thread, which can't happen inside a capture, and any other
  // library fn calls must already be set up on it. A graph captured again keeps
  // its capture until apply_rerecord() moves the graph to it or
  // discard_rerecord() drops it; a failed capture throws and keeps the others.
  template <typename Fn>
  void prepare_rerecord(Fn&& fn, size_t num_outputs) {
    AOTICudaGuard device_guard(device_index_);
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::pair<const std::vector<int64_t>*, Graph*>> pending;
    for (auto& [key, graph] : graphs_) {
      // What the last apply_rerecord() replaced, which nothing uses now.
      graph->retired.reset();
      if (rerecordings_.count(key) == 0) {
        pending.emplace_back(&key, graph.get());
      }
    }
    if (pending.empty()) {
      return;
    }
    // In capture order, so that the captures use the pool's memory as the
    // first ones did, rather than fragmenting it and growing the pool.
    std::sort(pending.begin(), pending.end(), [](const auto& a, const auto& b) {
      return a.second->capture_order < b.second->capture_order;
    });
    prime_cublas();
    if (!options_.static_inputs) {
      for (const auto& entry : pending) {
        give_outputs_to_pool(*entry.second);
      }
    }
    for (const auto& [key, graph] : pending) {
      rerecordings_.emplace(*key, rerecord(fn, *graph, num_outputs));
    }
  }

  // Second half: moves each graph to its new capture by updating the graph's
  // executable in place (cudaGraphExecUpdate), so nothing waits for the GPU,
  // and replays already enqueued keep the old parameters. If CUDA refuses the
  // update, e.g. because the capture's topology changed, the capture is
  // instantiated and replaces the executable; a graph whose capture fails to
  // instantiate is dropped, with a warning. Every graph must have been
  // captured again. The caller keeps run(), the replays and fn from running
  // meanwhile, and frees the graphs' old outputs, which it gets in
  // `old_outputs`: freeing one that a static-inputs call returned to Python
  // takes the GIL, so it can't happen under a lock that a Python caller
  // waits for.
  void apply_rerecord(std::vector<RAIIAtenTensorHandle>& old_outputs) {
    AOTICudaGuard device_guard(device_index_);
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : graphs_) {
      AOTI_RUNTIME_CHECK(
          rerecordings_.count(entry.first) != 0,
          "CudaGraphManager: a graph wasn't captured again");
    }
    auto rerecordings = std::move(rerecordings_);
    rerecordings_.clear();
    for (auto it = graphs_.begin(); it != graphs_.end();) {
      auto& graph = *it->second;
      auto& fresh = *rerecordings.at(it->first);
      for (auto& output : graph.static_outputs) {
        old_outputs.push_back(std::move(output));
      }
      try {
        move_executable(graph, fresh);
        if (options_.update_addresses) {
          // The executable now holds the input addresses of fresh's capture,
          // and its kernel nodes the capture's arguments, which the updater
          // restarts from.
          auto views = input_views(fresh);
          std::vector<AtenTensorHandle> inputs;
          for (const auto& view : views) {
            inputs.push_back(view.get());
          }
          fresh.updater.init(
              options_.update_input_addresses,
              graph.graph->raw_graph(),
              graph.graph->exec(),
              input_ranges(inputs.data(), inputs.size()));
        }
      } catch (const std::exception& e) {
        warn_dropped_graph(e.what());
        // The last replay may still be using the graph's buffers.
        AOTI_RUNTIME_CUDA_CHECK(cudaEventSynchronize(last_replay_.get()));
        it = graphs_.erase(it);
        continue;
      }
      // Destroyed by the next prepare_rerecord(), outside the caller's lock.
      graph.retired = std::move(fresh.graph);
      take_capture(graph, fresh);
      ++it;
    }
  }

  // Drops the captures prepare_rerecord() made.
  void discard_rerecord() {
    std::lock_guard<std::mutex> lock(mutex_);
    rerecordings_.clear();
  }

  size_t num_graphs() {
    std::lock_guard<std::mutex> lock(mutex_);
    return graphs_.size();
  }

  bool static_inputs() const {
    return options_.static_inputs;
  }

  bool update_addresses() const {
    return options_.update_addresses;
  }

  // Caps the keys remembered for warm-up, and the threads remembered per key.
  // A full table is mostly one-off shapes or exited threads, so it is cleared
  // rather than frozen: live keys just warm up again, while a frozen table
  // would keep any later key from ever being captured.
  static constexpr size_t kMaxWarmupEntries = 1024;
  // Inputs and outputs of at least this size are copied one by one: on a B200,
  // the fused kernel stops beating memcpys for a pair of them around here.
  static constexpr int64_t kMaxFusedCopyBytes = 16 << 10;

 private:
  static constexpr size_t kNoOutput = std::numeric_limits<size_t>::max();
  static constexpr uintptr_t kAlignment = 16;
  static constexpr const char* kStaticInputsError =
      "AOTInductor CUDA graphs (static inputs): ";
  static constexpr const char* kUpdateAddressesError =
      "AOTInductor CUDA graphs (update addresses): ";

  const char* io_mode_error() const {
    return options_.update_addresses ? kUpdateAddressesError
                                     : kStaticInputsError;
  }

  void check_not_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    AOTI_RUNTIME_CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    AOTI_RUNTIME_CHECK(
        status == cudaStreamCaptureStatusNone,
        "CudaGraphManager: can't run inside a CUDA graph capture");
  }

  static uintptr_t data_address(AtenTensorHandle tensor) {
    void* data = nullptr;
    AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(tensor, &data));
    return reinterpret_cast<uintptr_t>(data);
  }

  static std::string hex(uintptr_t address) {
    std::ostringstream out;
    out << "0x" << std::hex << address;
    return out.str();
  }

  static CudaGraphOptions checked(const CudaGraphOptions& options) {
    AOTI_RUNTIME_CHECK(
        options.warmup_calls >= 0 && options.max_graphs >= 0,
        "CudaGraphManager: warmup_calls and max_graphs must be non-negative");
    AOTI_RUNTIME_CHECK(
        !options.update_addresses ||
            (options.static_inputs && options.update_input_addresses),
        "CudaGraphManager: update_addresses needs static_inputs and "
        "update_input_addresses");
    CudaGraphOptions result = options;
#ifdef USE_ROCM
    // Capturing isn't supported on ROCm yet, so never try it.
    result.max_graphs = 0;
#endif
    return result;
  }

  // How a tensor covers its storage extent: every element once, some more than
  // once (e.g. an expand), or with gaps (e.g. a slice).
  enum class Storage { kDense, kOverlapping, kGapped };

  // Same-dtype inputs, copied in with one _foreach_copy_, which the CUDA
  // kernel fuses for the dtypes it dispatches.
  struct CopyGroup {
    std::vector<size_t> inputs;
    std::vector<AtenTensorHandle> destinations;
  };

  struct TensorLayout {
    int32_t dtype = 0;
    int64_t dim = 0;
    int64_t* sizes = nullptr;
    int64_t* strides = nullptr;
  };

  struct Graph {
    // Keeps its captured cudaGraph_t and replays its own executable, so that
    // apply_rerecord(), and in the update-addresses mode the updater, can
    // update it.
    std::unique_ptr<AOTICudaGraph> graph =
        std::make_unique<AOTICudaGraph>(/*keep_graph=*/true);
    // The capture that apply_rerecord() updated `graph` from, or the
    // executable it replaced.
    std::unique_ptr<AOTICudaGraph> retired;
    // Where the graph's first capture came among the manager's.
    uint64_t capture_order = 0;
    // Buffers covering each input's storage extent, and the views over them
    // that fn was captured with.
    std::vector<RAIIAtenTensorHandle> input_buffers;
    std::vector<RAIIAtenTensorHandle> static_inputs;
    std::vector<int64_t> input_extents;
    std::vector<Storage> input_storage;
    std::vector<CopyGroup> copy_groups;
    // Inputs copied one by one.
    std::vector<size_t> separate_inputs;
    // Distinct outputs, and for each output slot its index into them, or
    // kNoOutput for a null output.
    std::vector<RAIIAtenTensorHandle> static_outputs;
    std::vector<size_t> output_slots;
    // Small dense outputs, by dtype, cloned with one _foreach_copy_ per group,
    // and the others, cloned one by one.
    std::vector<std::vector<size_t>> output_groups;
    std::vector<size_t> separate_outputs;
    // Each output's layout, read once; static outputs are never restrided.
    std::vector<TensorLayout> output_layouts;
    // Static-inputs mode: each input's address and layout key at capture,
    // or, in the update-addresses mode, at the last replay.
    std::vector<uintptr_t> input_addresses;
    std::vector<std::vector<int64_t>> input_layout_keys;
    // Update-addresses mode. For each output that views an input, the input
    // and the element offset into it, so a replay returns a view of where the
    // input is now.
    CudaGraphUpdater updater;
    std::vector<std::optional<std::pair<size_t, int64_t>>> output_aliases;
  };

  static TensorLayout layout_of(AtenTensorHandle tensor) {
    TensorLayout layout;
    AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(tensor, &layout.dtype));
    AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_dim(tensor, &layout.dim));
    AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_sizes(tensor, &layout.sizes));
    AOTI_TORCH_ERROR_CODE_CHECK(
        aoti_torch_get_strides(tensor, &layout.strides));
    return layout;
  }

  // Elements from a tensor's storage offset to its last element.
  static int64_t storage_extent(const TensorLayout& layout) {
    int64_t extent = 1;
    for (int64_t d = 0; d < layout.dim; ++d) {
      if (layout.sizes[d] == 0) {
        return 0;
      }
      extent += (layout.sizes[d] - 1) * layout.strides[d];
    }
    return extent;
  }

  // Possible overlap counts as overlap, which only costs a block copy.
  static Storage storage_of(const TensorLayout& layout) {
    std::vector<std::pair<int64_t, int64_t>> dims; // (stride, size)
    int64_t numel = 1;
    for (int64_t d = 0; d < layout.dim; ++d) {
      numel *= layout.sizes[d];
      if (layout.sizes[d] > 1) {
        dims.emplace_back(layout.strides[d], layout.sizes[d]);
      }
    }
    std::sort(dims.begin(), dims.end());
    int64_t max_offset = 0;
    for (const auto& [stride, size] : dims) {
      if (stride <= max_offset) {
        return Storage::kOverlapping;
      }
      max_offset += (size - 1) * stride;
    }
    return storage_extent(layout) > numel ? Storage::kGapped : Storage::kDense;
  }

  // The dtypes _foreach_copy_'s CUDA kernel fuses; it throws on lists of
  // others, such as float8_e8m0fnu. Copying the rest one by one is always
  // correct, so a model built from this header just won't fuse dtypes the
  // kernel learns later. Read from the shim once.
  static bool fused_dtype(int32_t dtype) {
    static const int32_t kFused[] = {
        aoti_torch_dtype_float32(),
        aoti_torch_dtype_float64(),
        aoti_torch_dtype_float16(),
        aoti_torch_dtype_bfloat16(),
        aoti_torch_dtype_float8_e4m3fn(),
        aoti_torch_dtype_float8_e4m3fnuz(),
        aoti_torch_dtype_float8_e5m2(),
        aoti_torch_dtype_float8_e5m2fnuz(),
        aoti_torch_dtype_complex64(),
        aoti_torch_dtype_complex128(),
        aoti_torch_dtype_bool(),
        aoti_torch_dtype_uint8(),
        aoti_torch_dtype_int8(),
        aoti_torch_dtype_int16(),
        aoti_torch_dtype_int32(),
        aoti_torch_dtype_int64()};
    return std::find(std::begin(kFused), std::end(kFused), dtype) !=
        std::end(kFused);
  }

  // Whether an input, or a dense output, covering `extent` elements joins a
  // fused copy: the kernel fuses its dtype, it isn't empty, and it is small
  // enough that the fused kernel copies it no slower than a memcpy.
  static bool fusable(int32_t dtype, int64_t extent) {
    auto element_size =
        static_cast<int64_t>(aoti_torch_dtype_element_size(dtype));
    return fused_dtype(dtype) && extent > 0 &&
        extent * element_size < kMaxFusedCopyBytes;
  }

  // Groups tensors[i], for each i in `indices`, by dtype. A dtype with only
  // one goes to `separate`, as fusing saves nothing.
  static std::vector<std::vector<size_t>> group_by_dtype(
      const std::vector<RAIIAtenTensorHandle>& tensors,
      const std::vector<size_t>& indices,
      std::vector<size_t>& separate) {
    std::map<int32_t, size_t> group_of_dtype;
    std::vector<std::vector<size_t>> groups;
    for (size_t i : indices) {
      int32_t dtype = 0;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_dtype(tensors[i], &dtype));
      auto [it, added] = group_of_dtype.try_emplace(dtype, groups.size());
      if (added) {
        groups.emplace_back();
      }
      groups[it->second].push_back(i);
    }
    std::vector<std::vector<size_t>> fused;
    for (auto& group : groups) {
      if (group.size() == 1) {
        separate.push_back(group[0]);
      } else {
        fused.push_back(std::move(group));
      }
    }
    return fused;
  }

  static void group_input_copies(Graph& graph) {
    std::vector<size_t> candidates;
    for (size_t i = 0; i < graph.input_storage.size(); ++i) {
      bool fuse = fusable(
          layout_of(graph.static_inputs[i]).dtype, graph.input_extents[i]);
      (fuse ? candidates : graph.separate_inputs).push_back(i);
    }
    for (auto& inputs : group_by_dtype(
             graph.static_inputs, candidates, graph.separate_inputs)) {
      CopyGroup group{std::move(inputs), {}};
      for (size_t i : group.inputs) {
        group.destinations.push_back(
            graph.input_storage[i] == Storage::kDense
                ? graph.static_inputs[i].get()
                : graph.input_buffers[i].get());
      }
      graph.copy_groups.push_back(std::move(group));
    }
  }

  static void group_output_copies(Graph& graph) {
    std::vector<size_t> candidates;
    for (size_t i = 0; i < graph.static_outputs.size(); ++i) {
      const auto& layout =
          graph.output_layouts.emplace_back(layout_of(graph.static_outputs[i]));
      bool fuse = storage_of(layout) == Storage::kDense &&
          fusable(layout.dtype, storage_extent(layout));
      (fuse ? candidates : graph.separate_outputs).push_back(i);
    }
    graph.output_groups = group_by_dtype(
        graph.static_outputs, candidates, graph.separate_outputs);
  }

  // Clones, so later replays can't overwrite the returned outputs, with the
  // captured outputs' sizes and strides.
  std::vector<RAIIAtenTensorHandle> clone_outputs(Graph& graph) {
    std::vector<RAIIAtenTensorHandle> clones(graph.static_outputs.size());
    std::vector<AtenTensorHandle> destinations;
    std::vector<AtenTensorHandle> sources;
    for (const auto& group : graph.output_groups) {
      destinations.clear();
      sources.clear();
      for (size_t i : group) {
        const auto& layout = graph.output_layouts[i];
        AtenTensorHandle clone = nullptr;
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
            layout.dim,
            layout.sizes,
            layout.strides,
            layout.dtype,
            aoti_torch_device_type_cuda(),
            device_index_,
            &clone));
        clones[i] = RAIIAtenTensorHandle(clone);
        destinations.push_back(clone);
        sources.push_back(graph.static_outputs[i].get());
      }
      auto n = static_cast<int64_t>(sources.size());
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch__foreach_copy_(
          destinations.data(), n, sources.data(), n, 0));
    }
    for (size_t i : graph.separate_outputs) {
      AtenTensorHandle clone = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_clone_preserve_strides(graph.static_outputs[i], &clone));
      clones[i] = RAIIAtenTensorHandle(clone);
    }
    return clones;
  }

  // The block of storage an input covers, for copying a non-dense input: an
  // overlapping view can't be a copy destination, and a gapped one is copied
  // with its gaps when fused.
  static RAIIAtenTensorHandle block_of(AtenTensorHandle input, int64_t extent) {
    int64_t stride = 1;
    AtenTensorHandle block = nullptr;
    AOTI_TORCH_ERROR_CODE_CHECK(
        aoti_torch__reinterpret_tensor(input, 1, &extent, &stride, 0, &block));
    return RAIIAtenTensorHandle(block);
  }

  static void copy_inputs(Graph& graph, AtenTensorHandle* inputs) {
    std::vector<RAIIAtenTensorHandle> blocks;
    std::vector<AtenTensorHandle> sources;
    for (auto& group : graph.copy_groups) {
      sources.clear();
      for (size_t i : group.inputs) {
        if (graph.input_storage[i] == Storage::kDense) {
          sources.push_back(inputs[i]);
          continue;
        }
        blocks.push_back(block_of(inputs[i], graph.input_extents[i]));
        sources.push_back(blocks.back().get());
      }
      auto n = static_cast<int64_t>(sources.size());
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch__foreach_copy_(
          group.destinations.data(), n, sources.data(), n, 0));
    }
    for (size_t i : graph.separate_inputs) {
      if (graph.input_storage[i] == Storage::kOverlapping) {
        auto block = block_of(inputs[i], graph.input_extents[i]);
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_copy_(graph.input_buffers[i], block.get(), 0));
      } else {
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_copy_(graph.static_inputs[i], inputs[i], 0));
      }
    }
  }

  // An input's dtype, dim, sizes and strides, and in the update-addresses
  // mode whether it is 16-byte aligned.
  std::vector<int64_t> layout_key(AtenTensorHandle input) const {
    auto layout = layout_of(input);
    std::vector<int64_t> key{layout.dtype, layout.dim};
    key.insert(key.end(), layout.sizes, layout.sizes + layout.dim);
    key.insert(key.end(), layout.strides, layout.strides + layout.dim);
    if (options_.update_addresses) {
      key.push_back(data_address(input) % kAlignment == 0);
    }
    return key;
  }

  // Keys don't include the device, so every call checks it.
  std::vector<int64_t> make_key(AtenTensorHandle* inputs, size_t num_inputs) {
    std::vector<int64_t> key;
    for (size_t i = 0; i < num_inputs; ++i) {
      AOTI_RUNTIME_CHECK(
          inputs[i] != nullptr,
          "CudaGraphManager: input " + std::to_string(i) + " is null");
      int32_t device_type = 0;
      int32_t device_index = 0;
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_device_type(inputs[i], &device_type));
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_device_index(inputs[i], &device_index));
      AOTI_RUNTIME_CHECK(
          device_type == aoti_torch_device_type_cuda() &&
              device_index == device_index_,
          "CudaGraphManager: input " + std::to_string(i) +
              " is not on the manager's device, cuda:" +
              std::to_string(device_index_));
      auto input_key = layout_key(inputs[i]);
      key.insert(key.end(), input_key.begin(), input_key.end());
    }
    return key;
  }

  static std::string describe_layout(const std::vector<int64_t>& key) {
    auto dim = static_cast<size_t>(key[1]);
    auto list = [&](size_t begin) {
      std::string s = "[";
      for (size_t d = 0; d < dim; ++d) {
        s += (d ? ", " : "") + std::to_string(key[begin + d]);
      }
      return s + "]";
    };
    std::string aligned;
    if (key.size() > 2 + 2 * dim) {
      aligned = key.back() ? ", 16-byte aligned" : ", not 16-byte aligned";
    }
    return "dtype " + std::to_string(key[0]) + ", sizes " + list(2) +
        " and strides " + list(2 + dim) + aligned;
  }

  // Names the first input whose layout differs from the graph that shares the
  // most input layouts with the call.
  [[noreturn]] void throw_no_static_graph(
      AtenTensorHandle* inputs,
      size_t num_inputs) {
    std::string msg = std::string(io_mode_error()) +
        "no graph of this model instance was captured with these inputs' " +
        (options_.update_addresses ? "dtypes, sizes, strides and alignment"
                                   : "dtypes, sizes and strides");
    const Graph* closest = nullptr;
    size_t closest_matches = 0;
    std::vector<std::vector<int64_t>> keys;
    for (size_t i = 0; i < num_inputs; ++i) {
      keys.push_back(layout_key(inputs[i]));
    }
    for (const auto& [_, graph] : graphs_) {
      size_t matches = 0;
      for (size_t i = 0; i < num_inputs; ++i) {
        matches += keys[i] == graph->input_layout_keys[i];
      }
      if (!closest || matches > closest_matches) {
        closest = graph.get();
        closest_matches = matches;
      }
    }
    if (closest) {
      for (size_t i = 0; i < num_inputs; ++i) {
        if (keys[i] != closest->input_layout_keys[i]) {
          msg += ": input " + std::to_string(i) + " has " +
              describe_layout(keys[i]) + ", but the closest graph was " +
              "captured with " + describe_layout(closest->input_layout_keys[i]);
          break;
        }
      }
    } else {
      msg += ": capture its graphs first";
    }
    AOTI_RUNTIME_CHECK(false, msg);
  }

  template <typename Fn>
  void run_eagerly(
      Fn& fn,
      AtenTensorHandle* inputs,
      AtenTensorHandle* outputs,
      size_t num_outputs,
      cudaStream_t stream) {
    OnExit cleanup([&] { delete_outputs(outputs, num_outputs); });
    fn(inputs, outputs, stream);
    // Each slot gets its own handle, as after a replay.
    for (size_t i = 1; i < num_outputs; ++i) {
      if (outputs[i] != nullptr &&
          std::find(outputs, outputs + i, outputs[i]) != outputs + i) {
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_new_tensor_handle(outputs[i], &outputs[i]));
      }
    }
    cleanup.dismiss();
  }

  // Runs a cleanup when it goes out of scope, unless dismissed.
  template <typename F>
  class OnExit {
   public:
    explicit OnExit(F f) : f_(std::move(f)) {}
    ~OnExit() {
      if (active_) {
        f_();
      }
    }
    OnExit(const OnExit&) = delete;
    OnExit& operator=(const OnExit&) = delete;
    void dismiss() {
      active_ = false;
    }

   private:
    F f_;
    bool active_ = true;
  };

  void warn_max_graphs() {
    if (warned_max_graphs_ || options_.max_graphs == 0) {
      return;
    }
    warned_max_graphs_ = true;
    std::string msg = "AOTInductor CUDA graphs: reached max_graphs=" +
        std::to_string(options_.max_graphs) +
        ", so calls with new input layouts (dtypes, sizes or strides) run "
        "eagerly";
#ifndef DISABLE_WARN
    aoti_torch_warn(
        __func__, __FILE__, static_cast<uint32_t>(__LINE__), msg.c_str());
#endif
  }

  // std::thread::id values are reused once a thread exits, so a new thread
  // could look warm.
  static uint64_t thread_token() {
    static std::atomic<uint64_t> next_token{0};
    thread_local uint64_t token = ++next_token;
    return token;
  }

  // Deletes each distinct output once and nulls every slot.
  static void delete_outputs(AtenTensorHandle* outputs, size_t num_outputs) {
    for (size_t i = 0; i < num_outputs; ++i) {
      if (outputs[i] != nullptr &&
          std::find(outputs, outputs + i, outputs[i]) == outputs + i) {
        (void)aoti_torch_delete_tensor_object(outputs[i]);
      }
    }
    std::fill(outputs, outputs + num_outputs, nullptr);
  }

  // Takes ownership of each distinct output once; generated code can write
  // the same handle into several output slots.
  static void steal_outputs(
      std::vector<AtenTensorHandle>& raw_outputs,
      Graph& graph) {
    // Reserved first, so no handle is taken unless all are.
    graph.static_outputs.reserve(raw_outputs.size());
    graph.output_slots.reserve(raw_outputs.size());
    for (size_t i = 0; i < raw_outputs.size(); ++i) {
      size_t slot = kNoOutput;
      if (raw_outputs[i] != nullptr) {
        for (size_t j = 0; j < i; ++j) {
          if (raw_outputs[j] == raw_outputs[i]) {
            slot = graph.output_slots[j];
            break;
          }
        }
        if (slot == kNoOutput) {
          slot = graph.static_outputs.size();
          graph.static_outputs.emplace_back(raw_outputs[i]);
        }
      }
      graph.output_slots.push_back(slot);
    }
  }

  template <typename Fn>
  std::unique_ptr<Graph> capture(
      Fn& fn,
      AtenTensorHandle* inputs,
      size_t num_inputs,
      size_t num_outputs,
      cudaStream_t stream) {
    // A pool can't take a capture once every graph captured into it is gone.
    if (graphs_.empty()) {
      pool_.emplace(device_index_);
    }
    auto graph = std::make_unique<Graph>();
    graph->capture_order = next_capture_order_++;
    std::vector<AtenTensorHandle> input_handles;
    input_handles.reserve(num_inputs);
    {
      // Allocated outside the capture, for copies outside the graph to write,
      // and on the caller's stream rather than the manager's, which is
      // destroyed with it. Static-inputs graphs read the caller's inputs.
      AOTICudaStreamGuard stream_guard(stream, device_index_);
      for (size_t i = 0; i < num_inputs; ++i) {
        if (options_.static_inputs) {
          input_handles.push_back(inputs[i]);
          graph->input_addresses.push_back(data_address(inputs[i]));
          graph->input_layout_keys.push_back(layout_key(inputs[i]));
          continue;
        }
        auto layout = layout_of(inputs[i]);
        int64_t extent = storage_extent(layout);
        int64_t stride = 1;
        AtenTensorHandle buffer = nullptr;
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
            1,
            &extent,
            &stride,
            layout.dtype,
            aoti_torch_device_type_cuda(),
            device_index_,
            &buffer));
        graph->input_buffers.emplace_back(buffer);
        AtenTensorHandle view = nullptr;
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch__reinterpret_tensor(
            buffer, layout.dim, layout.sizes, layout.strides, 0, &view));
        graph->static_inputs.emplace_back(view);
        graph->input_extents.push_back(extent);
        graph->input_storage.push_back(storage_of(layout));
        input_handles.push_back(view);
      }
    }
    if (!options_.static_inputs) {
      group_input_copies(*graph);
    }
    record(fn, *graph, input_handles.data(), num_inputs, num_outputs);
    auto exec = graph->graph->instantiate();
    if (options_.update_addresses) {
      graph->updater.init(
          options_.update_input_addresses,
          graph->graph->raw_graph(),
          exec,
          input_ranges(inputs, num_inputs));
    }
    return graph;
  }

  // Captures fn on `inputs` into graph.graph, and gives graph fn's outputs. In
  // the update-addresses mode, graph's updater records the capture's Triton
  // launches, for its init().
  template <typename Fn>
  void record(
      Fn& fn,
      Graph& graph,
      AtenTensorHandle* inputs,
      size_t num_inputs,
      size_t num_outputs) {
    std::vector<AtenTensorHandle> raw_outputs(num_outputs, nullptr);
    // The capture ends before fn's outputs are deleted.
    OnExit cleanup([&] {
      graph.graph.reset(); // Ends a capture left open.
      delete_outputs(raw_outputs.data(), raw_outputs.size());
    });
    {
      // The region's allocations come from the pool.
      AOTICudaStreamGuard capture_guard(capture_stream_.get(), device_index_);
      ActiveCudaGraphUpdater active_updater(
          options_.update_addresses ? &graph.updater : nullptr);
      graph.graph->capture_begin(*pool_, cudaStreamCaptureModeThreadLocal);
      fn(inputs, raw_outputs.data(), capture_stream_.get());
      graph.graph->capture_end();
    }
    if (options_.update_addresses) {
      find_input_aliases(graph, inputs, num_inputs, raw_outputs);
    }
    steal_outputs(raw_outputs, graph);
    cleanup.dismiss();
    for (auto& output : graph.static_outputs) {
      // Work on another device would run only at capture.
      int32_t device_type = 0;
      int32_t device_index = 0;
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_device_type(output, &device_type));
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_device_index(output, &device_index));
      AOTI_RUNTIME_CHECK(
          device_type == aoti_torch_device_type_cuda() &&
              device_index == device_index_,
          "CudaGraphManager: an output of fn is not on the manager's device");
    }
    if (options_.static_inputs) {
      keep_output_addresses(graph);
    } else {
      group_output_copies(graph);
    }
  }

  // Static-inputs and update-addresses modes: views of the inputs at the
  // addresses `graph` holds, where the caller's inputs are, or in the
  // update-addresses mode were at the last replay. Those may be freed since,
  // which a capture doesn't mind, as it runs no kernels.
  std::vector<RAIIAtenTensorHandle> input_views(const Graph& graph) {
    std::vector<RAIIAtenTensorHandle> views;
    for (size_t i = 0; i < graph.input_addresses.size(); ++i) {
      const auto& key = graph.input_layout_keys[i];
      auto dim = key[1];
      AtenTensorHandle view = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
          reinterpret_cast<void*>(graph.input_addresses[i]),
          dim,
          key.data() + 2,
          key.data() + 2 + dim,
          0,
          static_cast<int32_t>(key[0]),
          aoti_torch_device_type_cuda(),
          device_index_,
          &view));
      views.emplace_back(view);
    }
    return views;
  }

  // A new capture of fn on the inputs `graph` holds, its input buffers in the
  // copy mode, not instantiated, for apply_rerecord().
  template <typename Fn>
  std::unique_ptr<Graph> rerecord(
      Fn& fn,
      const Graph& graph,
      size_t num_outputs) {
    auto fresh = std::make_unique<Graph>();
    fresh->input_addresses = graph.input_addresses;
    fresh->input_layout_keys = graph.input_layout_keys;
    auto views = input_views(*fresh);
    std::vector<AtenTensorHandle> inputs;
    for (const auto& input : graph.static_inputs) {
      inputs.push_back(input.get());
    }
    for (const auto& view : views) {
      inputs.push_back(view.get());
    }
    record(fn, *fresh, inputs.data(), inputs.size(), num_outputs);
    // For tests of a failed swap: every re-record after a manager's first one
    // fails.
    AOTI_RUNTIME_CHECK(
        rerecordings_.empty() ||
            !testing_switch("AOTI_RUNTIME_CUDA_GRAPH_TESTING_FAIL_RERECORDS"),
        "CudaGraphManager: re-record failed (testing)");
    return fresh;
  }

  // Creates the calling thread's cuBLAS handle if it has none yet, with a
  // matrix-vector product on its current stream, which, unlike a GEMM through
  // cuBLASLt, leaves no workspace bound to that stream.
  void prime_cublas() {
    auto empty = [this](std::vector<int64_t> sizes) {
      std::vector<int64_t> strides(sizes.size(), 1);
      if (sizes.size() == 2) {
        strides[0] = sizes[1];
      }
      AtenTensorHandle tensor = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_empty_strided(
          static_cast<int64_t>(sizes.size()),
          sizes.data(),
          strides.data(),
          aoti_torch_dtype_float32(),
          aoti_torch_device_type_cuda(),
          device_index_,
          &tensor));
      return RAIIAtenTensorHandle(tensor);
    };
    auto bias = empty({16});
    auto mat = empty({16, 16});
    auto vec = empty({16});
    AtenTensorHandle out = nullptr;
    AOTI_TORCH_ERROR_CODE_CHECK(
        aoti_torch_cuda_addmv(bias, mat, vec, 1.0, 1.0, &out));
    RAIIAtenTensorHandle owned_out(out);
  }

  // Updates graph's executable in place with fresh's capture. If CUDA
  // refuses, e.g. because the capture's topology changed, swaps their graphs
  // instead, so that graph replays fresh's capture, instantiated, and fresh
  // holds the old executable.
  static void move_executable(Graph& graph, Graph& fresh) {
#ifndef USE_ROCM
    // The switch is for tests of the fallback.
    if (!testing_switch("AOTI_RUNTIME_CUDA_GRAPH_TESTING_REFUSE_UPDATES")) {
      cudaGraphExecUpdateResultInfo info{};
      if (cudaGraphExecUpdate(
              graph.graph->exec(), fresh.graph->raw_graph(), &info) ==
          cudaSuccess) {
        return;
      }
      // A refused update leaves the executable as it was.
      (void)cudaGetLastError();
    }
#endif
    (void)fresh.graph->instantiate();
    std::swap(graph.graph, fresh.graph);
  }

  static bool testing_switch(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::string(value) == "1";
  }

  // Gives graph what fresh's capture made: its outputs, and in the
  // update-addresses mode its updater and the input addresses it holds.
  static void take_capture(Graph& graph, Graph& fresh) {
    graph.static_outputs = std::move(fresh.static_outputs);
    graph.output_slots = std::move(fresh.output_slots);
    graph.output_groups = std::move(fresh.output_groups);
    graph.separate_outputs = std::move(fresh.separate_outputs);
    graph.output_layouts = std::move(fresh.output_layouts);
    graph.input_addresses = std::move(fresh.input_addresses);
    graph.updater = std::move(fresh.updater);
    graph.output_aliases = std::move(fresh.output_aliases);
  }

  void warn_dropped_graph(const char* error) {
    std::string msg =
        "AOTInductor CUDA graphs: dropped a graph that failed to move to the "
        "new constants: ";
#ifndef DISABLE_WARN
    aoti_torch_warn(
        __func__,
        __FILE__,
        static_cast<uint32_t>(__LINE__),
        (msg + error).c_str());
#endif
  }

  // Copy mode, before the graphs are captured again: gives the graph's outputs
  // back to the pool, as the static-inputs mode does after a capture, so that
  // the new captures reuse their memory rather than growing the pool. The
  // graph keeps writing them there, and each replay clones them before any
  // other graph of the pool runs.
  void give_outputs_to_pool(Graph& graph) {
    keep_output_addresses(graph);
    // Their layouts pointed into the outputs given back.
    graph.output_layouts.clear();
    graph.separate_outputs.clear();
    group_output_copies(graph);
  }

  static std::vector<CudaGraphAddressRange> input_ranges(
      AtenTensorHandle* inputs,
      size_t num_inputs) {
    std::vector<CudaGraphAddressRange> ranges;
    for (size_t i = 0; i < num_inputs; ++i) {
      auto layout = layout_of(inputs[i]);
      auto begin = data_address(inputs[i]);
      auto bytes = storage_extent(layout) *
          static_cast<int64_t>(aoti_torch_dtype_element_size(layout.dtype));
      ranges.push_back({begin, begin + static_cast<uintptr_t>(bytes)});
    }
    return ranges;
  }

  // Update-addresses mode, after a capture: notes the outputs that are views
  // of an input, e.g. an input the model returns or a slice of one.
  static void find_input_aliases(
      Graph& graph,
      AtenTensorHandle* inputs,
      size_t num_inputs,
      const std::vector<AtenTensorHandle>& raw_outputs) {
    auto ranges = input_ranges(inputs, num_inputs);
    for (size_t k = 0; k < raw_outputs.size(); ++k) {
      if (raw_outputs[k] == nullptr) {
        continue;
      }
      auto address = data_address(raw_outputs[k]);
      for (size_t i = 0; i < num_inputs; ++i) {
        if (!ranges[i].contains(address)) {
          continue;
        }
        int32_t dtype = layout_of(raw_outputs[k]).dtype;
        auto element_size = aoti_torch_dtype_element_size(dtype);
        AOTI_RUNTIME_CHECK(
            dtype == layout_of(inputs[i]).dtype &&
                (address - ranges[i].begin) % element_size == 0,
            std::string(kUpdateAddressesError) + "output " + std::to_string(k) +
                " views input " + std::to_string(i) +
                " with another dtype, which a replay can't follow");
        graph.output_aliases.resize(raw_outputs.size());
        graph.output_aliases[k].emplace(
            i, (address - ranges[i].begin) / element_size);
        break;
      }
    }
  }

  // Update-addresses mode, before a replay: points the graph's kernels at
  // the inputs' addresses, and its outputs that view an input at that input.
  void update_addresses(
      Graph& graph,
      AtenTensorHandle* inputs,
      size_t num_inputs) {
    std::vector<uintptr_t> addresses;
    addresses.reserve(num_inputs);
    for (size_t i = 0; i < num_inputs; ++i) {
      addresses.push_back(data_address(inputs[i]));
    }
    graph.updater.update(options_.update_input_addresses, addresses);
    graph.input_addresses = addresses;
    for (size_t k = 0; k < graph.output_aliases.size(); ++k) {
      if (!graph.output_aliases[k]) {
        continue;
      }
      auto [input, offset] = *graph.output_aliases[k];
      size_t slot = graph.output_slots[k];
      auto layout = layout_of(graph.static_outputs[slot]);
      int64_t storage_offset = 0;
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_storage_offset(inputs[input], &storage_offset));
      AtenTensorHandle view = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch__reinterpret_tensor(
          inputs[input],
          layout.dim,
          layout.sizes,
          layout.strides,
          storage_offset + offset,
          &view));
      graph.static_outputs[slot] = RAIIAtenTensorHandle(view);
    }
  }

  // Static-inputs mode, after a capture: swaps each output for a view at the
  // same address that doesn't own it, so fn's outputs go back to the pool for
  // the next capture to reuse, while replays keep writing them there.
  void keep_output_addresses(Graph& graph) {
    for (auto& output : graph.static_outputs) {
      auto layout = layout_of(output);
      void* data = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_data_ptr(output, &data));
      AtenTensorHandle view = nullptr;
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
          data,
          layout.dim,
          layout.sizes,
          layout.strides,
          0,
          layout.dtype,
          aoti_torch_device_type_cuda(),
          device_index_,
          &view));
      output = RAIIAtenTensorHandle(view);
    }
  }

  void replay(
      Graph& graph,
      AtenTensorHandle* inputs,
      AtenTensorHandle* outputs,
      size_t num_outputs,
      cudaStream_t stream) {
    AOTI_RUNTIME_CHECK(
        num_outputs == graph.output_slots.size(),
        "CudaGraphManager: the call has " + std::to_string(num_outputs) +
            " outputs, but the graph was captured with " +
            std::to_string(graph.output_slots.size()));
    AOTICudaStreamGuard stream_guard(stream, device_index_);
    AOTI_RUNTIME_CUDA_CHECK(cudaStreamWaitEvent(stream, last_replay_.get(), 0));
    // Later calls wait for whatever this one enqueued, even if it fails.
    OnExit record([&] {
      log_cuda_error(
          cudaEventRecord(last_replay_.get(), stream), "cudaEventRecord");
    });
    OnExit cleanup([&] { delete_outputs(outputs, num_outputs); });
    if (!options_.static_inputs) {
      copy_inputs(graph, inputs);
    }
    graph.graph->replay();
    auto clones = options_.static_inputs ? std::vector<RAIIAtenTensorHandle>()
                                         : clone_outputs(graph);
    const auto& results =
        options_.static_inputs ? graph.static_outputs : clones;
    for (size_t i = 0; i < num_outputs; ++i) {
      if (graph.output_slots[i] != kNoOutput) {
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_new_tensor_handle(
            results[graph.output_slots[i]], &outputs[i]));
      }
    }
    record.dismiss();
    AOTI_RUNTIME_CUDA_CHECK(cudaEventRecord(last_replay_.get(), stream));
    cleanup.dismiss();
  }

  int32_t device_index_;
  CudaGraphOptions options_;
  // Owned, so no other thread enqueues work into a capture.
  AOTICudaStreamNonBlocking capture_stream_;
  AOTICudaEventDisableTiming last_replay_;
  // Shared by all graphs, created with the first one.
  std::optional<AOTICudaMemPool> pool_;
  std::mutex mutex_;
  bool warned_max_graphs_ = false;
  // Eager calls of each key not yet captured, and the threads that made them.
  struct Warmup {
    int64_t calls = 0;
    std::set<uint64_t> threads;
  };
  std::map<std::vector<int64_t>, Warmup> warmups_;
  std::map<std::vector<int64_t>, std::unique_ptr<Graph>> graphs_;
  // The captures prepare_rerecord() made, by key, for apply_rerecord().
  std::map<std::vector<int64_t>, std::unique_ptr<Graph>> rerecordings_;
  uint64_t next_capture_order_ = 0;
};

} // namespace torch::aot_inductor

#endif // TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0
#endif // USE_CUDA
