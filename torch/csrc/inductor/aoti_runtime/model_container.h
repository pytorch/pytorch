#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <utility>

// WARNING: Be careful when adding new includes here. This header will be used
// in model.so, and should not refer to any aten/c10 headers except the stable
// C ABI defined in torch/csrc/inductor/aoti_torch/c/shim.h. The same rule
// applies to other files under torch/csrc/inductor/aoti_runtime/.
#include <torch/csrc/inductor/aoti_runtime/interface.h>
#include <torch/csrc/inductor/aoti_runtime/model.h>
#include <torch/csrc/inductor/aoti_runtime/model_pool.h>

namespace torch::aot_inductor {
// The state transition is done by:
// (1) NONE state: The default state when created. This state should only exist
// when model_container is created and no constants are being loaded or updated.
// (2) INITIALIZED state: This state get set whenever we load the constants into
// the buffer. This could be done by load_constants or update_constants_buffer.
// (3) FOLDED state: This state should transition from INITIALIZED after
// const_fold is being invoked.
enum class ConstantState : uint8_t { NONE, INITIALIZED, FOLDED, UNKNOWN };

inline std::string toStringConstantState(ConstantState state) {
  switch (state) {
    case ConstantState::NONE:
      return "ConstantState::NONE";
    case ConstantState::INITIALIZED:
      return "ConstantState::INITIALIZED";
    case ConstantState::FOLDED:
      return "ConstantState::FOLDED";
    case ConstantState::UNKNOWN:
      return "ConstantState::UNKNOWN";
    default:
      return "Unknown enum class state for ConstantState";
  }
}

struct ConstantBufferSet {
  RAIIDataPtr blob;
  RAIIDataPtr aux_cpu_blob;
  std::shared_ptr<ConstantMap> map;
  std::shared_ptr<std::vector<ConstantHandle>> array;
  ConstantState fold_state{ConstantState::NONE};

  void* ensure_blob(size_t blob_size, [[maybe_unused]] int32_t device_idx) {
    if (!blob) {
#if defined(USE_CUDA) || defined(USE_XPU) || defined(USE_MPS)
      blob = RAII_gpuMalloc(blob_size);
#elif defined(AOTI_USE_PRIVATEUSE1)
      blob = RAII_privateuse1Malloc(blob_size, device_idx);
#else
      blob = RAII_cpuMalloc(blob_size);
#endif
    }
    return blob.get();
  }

  void* ensure_aux_cpu_blob(size_t aux_cpu_blob_size) {
    if (!aux_cpu_blob) {
      aux_cpu_blob = RAII_cpuMalloc(aux_cpu_blob_size);
    }
    return aux_cpu_blob.get();
  }

  void update_array(AOTInductorModel* model) {
    auto num_constants = model->num_constants();
    for (size_t idx = 0; idx < num_constants; idx++) {
      auto it = map->find(model->constant_name(static_cast<int64_t>(idx)));
      if (it != map->end()) {
        array->at(idx) = ConstantHandle(it->second);
      }
    }
  }

  void reset(AOTInductorModel* model) {
    fold_state = ConstantState::NONE;
    blob.reset();
    aux_cpu_blob.reset();
    int num_constants = static_cast<int>(model->num_constants());
    for (int i = 0; i < num_constants; i++) {
      if (model->constant_from_folded(i)) {
        auto it = map->find(model->constant_name(i));
        if (it != map->end()) {
          it->second.reset();
        }
      }
    }
  }
};

// A shared mutex whose waiting exclusive lockers keep new shared lockers out.
// std::shared_mutex does not promise that, and glibc's prefers readers, so a
// stream of overlapping shared lockers can starve an exclusive locker forever.
// An exclusive locker holds turnstile_ while it waits, and every shared locker
// has to pass through turnstile_. As with std::shared_mutex, a thread must not
// lock it again while holding it: a second lock_shared() deadlocks as soon as
// an exclusive locker is waiting for the first one to be released.
class WritePrioritySharedMutex {
 public:
  void lock() {
    std::lock_guard turnstile(turnstile_);
    mutex_.lock();
  }

  void unlock() {
    mutex_.unlock();
  }

  void lock_shared() {
    std::lock_guard turnstile(turnstile_);
    mutex_.lock_shared();
  }

  void unlock_shared() {
    mutex_.unlock_shared();
  }

 private:
  std::mutex turnstile_;
  std::shared_mutex mutex_;
};

class AOTInductorModelContainer {
 public:
  AOTInductorModelContainer(
      size_t num_models,
      const std::string& device_str,
      const std::optional<std::string>& cubin_dir = std::nullopt) {
    AOTI_RUNTIME_CHECK(num_models > 0, "num_models must be positive");
    buffers_[0].map = std::make_shared<ConstantMap>();
    buffers_[0].array = std::make_shared<std::vector<ConstantHandle>>();

    pool_.reserve(num_models);
    for (size_t i = 0; i < num_models; ++i) {
      pool_.add_model(AOTInductorModel::Create(
          buffers_[0].map, buffers_[0].array, device_str, cubin_dir));
    }

    // Note that the all following fields (input_names_, output_names,
    // etc) can be filled in by the AOT
    // codegen. However, we choose to query such information from
    // a pooled AOTInductorModel for a couple of reasons:
    //   * simplify the codegen templates
    //   * reduce information fragmentation and duplication
    //   * the initialization process below is done only once when the container
    //     is constructed, so it would have little performance impact
    auto* model = &pool_.primary_model();
    size_t num_inputs = model->num_inputs();
    input_names_.reserve(num_inputs);
    for (size_t i = 0; i < num_inputs; i++) {
      input_names_.emplace_back(model->input_name(static_cast<int64_t>(i)));
    }

    size_t num_outputs = model->num_outputs();
    output_names_.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; i++) {
      output_names_.emplace_back(model->output_name(static_cast<int64_t>(i)));
    }
    // Only this model loads the shared constants, so did_call_load_constants()
    // and update_constants_from_blob() must go through primary_model() too.
    model->load_constants();
    buffers_[0].blob = model->release_constant_blob();
    buffers_[0].aux_cpu_blob = model->release_aux_cpu_constant_blob();
    constants_internal_offset_.resize(
        model->num_constants() - model->num_folded_constants());
    aux_cpu_constants_internal_offset_.resize(
        model->num_constants() - model->num_folded_constants());
    model->compute_constant_blob(
        blob_size_,
        constants_internal_offset_,
        aux_cpu_blob_size_,
        aux_cpu_constants_internal_offset_);
    buffers_[0].fold_state = ConstantState::INITIALIZED;

    pool_.for_each_model([this](AOTInductorModel& m) {
      m.update_constants_map(buffers_[0].map);
    });

    buffers_[1].map = std::make_shared<ConstantMap>();
    buffers_[1].array =
        std::make_shared<std::vector<ConstantHandle>>(model->num_constants());

    in_spec_ = model->get_in_spec();
    out_spec_ = model->get_out_spec();
  }

  // Construct with externally-provided weights (e.g. from CUDA IPC).
  // Skips load_constants entirely — no GPU allocation for weights. The caller
  // retains ownership of the provided handles, while the container owns shallow
  // handles to the same tensor storage until they are replaced or the container
  // is deleted.
  AOTInductorModelContainer(
      size_t num_models,
      const std::string& device_str,
      const std::unordered_map<std::string, AtenTensorHandle>& constants,
      const std::optional<std::string>& cubin_dir = std::nullopt) {
    AOTI_RUNTIME_CHECK(num_models > 0, "num_models must be positive");
    buffers_[0].map = std::make_shared<ConstantMap>();
    buffers_[0].array = std::make_shared<std::vector<ConstantHandle>>();

    pool_.reserve(num_models);
    for (size_t i = 0; i < num_models; ++i) {
      pool_
          .add_model(AOTInductorModel::Create(
              buffers_[0].map, buffers_[0].array, device_str, cubin_dir))
          .set_constant_blob_releasable(false);
    }

    auto* model = &pool_.primary_model();
    size_t num_inputs = model->num_inputs();
    input_names_.reserve(num_inputs);
    for (size_t i = 0; i < num_inputs; i++) {
      input_names_.emplace_back(model->input_name(static_cast<int64_t>(i)));
    }

    size_t num_outputs = model->num_outputs();
    output_names_.reserve(num_outputs);
    for (size_t i = 0; i < num_outputs; i++) {
      output_names_.emplace_back(model->output_name(static_cast<int64_t>(i)));
    }

    // This path must not call load_constants(): caller-owned tensors below are
    // the only source of weight storage. release_* is disabled above so common
    // setup code can call it and get an empty handle.
    buffers_[0].blob = model->release_constant_blob();
    buffers_[0].aux_cpu_blob = model->release_aux_cpu_constant_blob();
    buffers_[0].array->resize(model->num_constants());
    buffers_[1].map = std::make_shared<ConstantMap>();
    buffers_[1].array =
        std::make_shared<std::vector<ConstantHandle>>(model->num_constants());
    constants_internal_offset_.resize(
        model->num_constants() - model->num_folded_constants());
    aux_cpu_constants_internal_offset_.resize(
        model->num_constants() - model->num_folded_constants());
    model->compute_constant_blob(
        blob_size_,
        constants_internal_offset_,
        aux_cpu_blob_size_,
        aux_cpu_constants_internal_offset_);

    pool_.for_each_model([this](AOTInductorModel& m) {
      m.update_constants_map(buffers_[0].map);
    });

    // Populate the constants map with user-managed handles.
    update_constant_buffer(constants, false, false, /*user_managed=*/true);

    // Run constant folding and mark as done so run() won't re-fold.
    run_const_fold(false, nullptr, nullptr);

    in_spec_ = model->get_in_spec();
    out_spec_ = model->get_out_spec();
  }

  void set_use_stream_affinity(bool use_stream_affinity) {
    pool_.set_use_stream_affinity(use_stream_affinity);
  }

  int64_t get_stream_affinity_model_index(DeviceStreamType stream) {
    return pool_.get_stream_affinity_model_index(stream);
  }

  // Callers can't capture this into a CUDA graph, e.g. with torch.cuda.graph,
  // since checking out an instance may query events of earlier calls. Capture
  // run_single_threaded() instead, or let run_with_lazy_cuda_graphs() capture.
  void run(
      AtenTensorHandle*
          input_handles, // array of input AtenTensorHandle; handles
                         // are stolen; the array itself is borrowed
      AtenTensorHandle*
          output_handles, // array for writing output AtenTensorHandle; handles
                          // will be stolen by the caller; the array itself is
                          // borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    run_on_available_model(stream, proxy_executor, [&](const auto& lease) {
      lease->run(input_handles, output_handles, stream, proxy_executor);
    });
  }

#ifdef USE_CUDA
  // Like run(), but runs the model as CUDA graphs; see
  // AOTInductorModelContainerRunWithLazyCudaGraphs.
  void run_with_lazy_cuda_graphs(
      AtenTensorHandle*
          input_handles, // array of input AtenTensorHandle; handles
                         // are stolen; the array itself is borrowed
      AtenTensorHandle*
          output_handles, // array for writing output AtenTensorHandle; handles
                          // will be stolen by the caller; the array itself is
                          // borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    AOTI_RUNTIME_CHECK(max_graphs_env_.error.empty(), max_graphs_env_.error);
    AOTI_RUNTIME_CHECK(
        io_mode_ == AOTI_CUDA_GRAPH_IO_COPY,
        "In the static-inputs and update-addresses CUDA graph I/O modes, the "
        "model runs as CUDA graphs only on a given instance");
#ifdef AOTI_CUDA_GRAPHS_UPDATE_ADDRESSES
    if (const char* mutated = AOTInductorModel::cuda_graph_mutated_inputs()) {
      AOTI_RUNTIME_CHECK(
          false,
          std::string("The model mutates ") + mutated +
              ", but copy-mode CUDA graph replays would only mutate their own "
              "copies; use the static-inputs or update-addresses CUDA graph "
              "I/O mode");
    }
#endif // AOTI_CUDA_GRAPHS_UPDATE_ADDRESSES
    // The checkout and its completion event can't be captured.
    AOTI_RUNTIME_CHECK(
        !is_stream_capturing(stream),
        "run_with_lazy_cuda_graphs can't run inside a CUDA graph capture");
    follow_swaps_with_cuda_graphs(proxy_executor);
    run_on_available_model(stream, proxy_executor, [&](const auto& lease) {
      // Set even if the call fails, as long as a graph was captured.
      auto mark_captured = [&] {
        if (lease->has_cuda_graphs()) {
          captured_cuda_graphs_ = true;
        }
      };
      try {
        lease->run_with_lazy_cuda_graphs(
            input_handles,
            output_handles,
            stream,
            proxy_executor,
            max_graphs_env_.value);
      } catch (...) {
        mark_captured();
        throw;
      }
      mark_captured();
    });
  }

  // See AOTInductorModelContainerSetCudaGraphIOMode.
  void set_cuda_graph_io_mode(int32_t io_mode) {
    AOTI_RUNTIME_CHECK(
        io_mode == AOTI_CUDA_GRAPH_IO_COPY ||
            io_mode == AOTI_CUDA_GRAPH_IO_STATIC_INPUTS ||
            io_mode == AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES,
        "Unknown CUDA graph I/O mode " + std::to_string(io_mode));
    AOTI_RUNTIME_CHECK(
        !captured_cuda_graphs_,
        "The CUDA graph I/O mode can't change once graphs are captured");
    if (io_mode == AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES) {
#ifdef AOTI_CUDA_GRAPHS_UPDATE_ADDRESSES
      const char* refusal =
          AOTInductorModel::cuda_graph_update_addresses_refusal();
      AOTI_RUNTIME_CHECK(
          refusal == nullptr,
          std::string("The model can't use the update-addresses CUDA graph "
                      "I/O mode: ") +
              (refusal ? refusal : ""));
#else
      AOTI_RUNTIME_CHECK(
          false,
          "The update-addresses CUDA graph I/O mode requires compiling the "
          "model with aot_inductor.cudagraphs_update_addresses=True");
#endif // AOTI_CUDA_GRAPHS_UPDATE_ADDRESSES
    }
    io_mode_ = io_mode;
  }

  // See AOTInductorModelContainerCaptureCudaGraphsOnInstance.
  void capture_cuda_graphs_on_instance(
      size_t instance,
      AtenTensorHandle* input_handles, // array of input AtenTensorHandle;
                                       // handles are stolen; the array itself
                                       // is borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    check_static_inputs_call(instance, stream);
    follow_swaps_with_cuda_graphs(proxy_executor);
    run_on_available_model(
        stream,
        proxy_executor,
        [&](const auto& lease) {
          lease->capture_cuda_graphs_with_static_inputs(
              input_handles,
              stream,
              proxy_executor,
              update_input_addresses(lease.operator->()));
          captured_cuda_graphs_ = true;
        },
        instance);
  }

  // See AOTInductorModelContainerRunWithCudaGraphsOnInstance.
  void run_with_cuda_graphs_on_instance(
      size_t instance,
      AtenTensorHandle* input_handles, // array of input AtenTensorHandle;
                                       // handles are stolen; the array itself
                                       // is borrowed
      AtenTensorHandle* output_handles, // array for writing output
                                        // AtenTensorHandle; handles will be
                                        // stolen by the caller; the array
                                        // itself is borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    check_static_inputs_call(instance, stream);
    run_on_available_model(
        stream,
        proxy_executor,
        [&](const auto& lease) {
          lease->run_with_static_input_cuda_graphs(
              input_handles,
              output_handles,
              stream,
              update_input_addresses(lease.operator->()));
        },
        instance);
  }
#endif // USE_CUDA

  // Non-thread-aware variant of run(). Obviously unsafe to use in a threaded
  // environment :)
  void run_single_threaded(
      AtenTensorHandle*
          input_handles, // array of input AtenTensorHandle; handles
                         // are stolen; the array itself is borrowed
      AtenTensorHandle*
          output_handles, // array for writing output AtenTensorHandle; handles
                          // will be stolen by the caller; the array itself is
                          // borrowed
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    AOTI_RUNTIME_CHECK(
        !pool_.use_stream_affinity(),
        "Stream affinity cannot be used with single-threaded execution");
    // Always the primary model, whatever its pool state: a constant fold may
    // have left it in flight, and waiting for it would query its completion
    // event, which can't be done inside a CUDA graph capture.
    auto& model = pool_.primary_model();

    auto& const_folded = active().fold_state;
    if (const_folded == ConstantState::INITIALIZED) {
      auto folded_const_map = model.run_const_fold(
          stream, proxy_executor, /* initialization = */ true);
      update_constant_buffer(
          std::move(folded_const_map),
          /* use_inactive = */ false,
          /* validate_full_update = */ false);
      const_folded = ConstantState::FOLDED;
    } else {
      AOTI_RUNTIME_CHECK(
          const_folded == ConstantState::FOLDED,
          "Unknown constant state: " + toStringConstantState(const_folded));
    }

    model.run_single_threaded(
        input_handles, output_handles, stream, proxy_executor);
  }

  const std::unordered_map<std::string, AtenTensorHandle> extract_constants_map(
      bool use_inactive) const {
    size_t n_consts = this->num_constants();
    std::unordered_map<std::string, AtenTensorHandle> ret;
    ret.reserve(n_consts);

    const auto& extract_map = use_inactive ? inactive().map : active().map;
    for (size_t idx = 0; idx < n_consts; idx++) {
      if (this->constant_from_folded(idx)) {
        continue;
      }

      auto it = extract_map->find(this->constant_name(idx));
      if (it != extract_map->end()) {
        ret.emplace(this->constant_original_fqn(idx), it->second);
        continue;
      }
    }

    return ret;
  }

  const std::vector<AOTInductorConstantMapEntry>& extract_constants_map_entries(
      bool use_inactive) {
    size_t n_consts = this->num_constants();
    extracted_constant_map_entry_names_.clear();
    extracted_constant_map_entries_.clear();
    extracted_constant_map_entry_names_.reserve(n_consts);
    extracted_constant_map_entries_.reserve(n_consts);

    const auto& extract_map = use_inactive ? inactive().map : active().map;
    for (size_t idx = 0; idx < n_consts; idx++) {
      if (this->constant_from_folded(idx)) {
        continue;
      }

      auto it = extract_map->find(this->constant_name(idx));
      if (it != extract_map->end()) {
        extracted_constant_map_entry_names_.emplace_back(
            this->constant_original_fqn(idx));
        extracted_constant_map_entries_.push_back(
            {extracted_constant_map_entry_names_.back().c_str(), it->second});
      }
    }

    return extracted_constant_map_entries_;
  }

  size_t num_constants() const {
    return pool_.primary_model().num_constants();
  }

  // retrieve the constant name of constants_info_[idx]
  const char* constant_name(size_t idx) const {
    return pool_.primary_model().constant_name(static_cast<int64_t>(idx));
  }

  // retrieve original FQN of constants_info_[idx]
  const char* constant_original_fqn(size_t idx) const {
    return pool_.primary_model().constant_original_fqn(
        static_cast<int64_t>(idx));
  }

  // retrieve whether constant is from folded of constants_info_[idx]
  bool constant_from_folded(size_t idx) const {
    return pool_.primary_model().constant_from_folded(
        static_cast<int64_t>(idx));
  }

  size_t constant_data_size(size_t idx) const {
    return pool_.primary_model().constant_data_size(static_cast<int64_t>(idx));
  }

  // retrieve type of constants_info_[idx]
  int32_t constant_type(size_t idx) const {
    return pool_.primary_model().constant_type(static_cast<int64_t>(idx));
  }

  // retrieve dtype of constants_info_[idx]
  int32_t constant_dtype(size_t idx) const {
    return pool_.primary_model().constant_dtype(static_cast<int64_t>(idx));
  }

  uint64_t constant_blob_size() const {
    return pool_.primary_model().constant_blob_size();
  }

  bool did_call_load_constants() const {
    return pool_.primary_model().did_call_load_constants();
  }

  void update_constants_from_blob(const uint8_t* weight_blob_ptr) {
    // Exclusive, so that no graph is captured between the check and the reload.
    std::lock_guard unique_lk(model_exec_mutex_);
    check_no_cuda_graphs();
    return pool_.primary_model().update_constants_from_blob(weight_blob_ptr);
  }

  void run_const_fold(
      bool inactive_buffer,
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor) {
    auto& const_folded =
        inactive_buffer ? inactive().fold_state : active().fold_state;
    if (!inactive_buffer) {
      // We would need to acquire a unique lock if we want to run constant
      // folding on the active buffer.
      std::unique_lock constants_folding_lk(model_exec_mutex_);
      // Checked under the lock, which keeps graphs from being captured.
      check_no_cuda_graphs();
      auto lease = pool_.checkout();
      auto folded_const_map = lease->run_const_fold(stream, proxy_executor);
      update_constant_buffer(
          std::move(folded_const_map),
          /* use_inactive = */ false,
          /* validate_full_update = */ false);
      const_folded = ConstantState::FOLDED;
      lease.mark_in_flight();
    } else {
      std::shared_lock model_lk(model_exec_mutex_);
      fold_inactive(stream, proxy_executor);
    }
  }

  bool _is_tensor_constant_type(const size_t idx) const {
    auto constant_type =
        pool_.primary_model().constant_type(static_cast<int64_t>(idx));
    // We should skip constants
    return constant_type == ConstantType::TensorConstant;
  }

  bool _is_buffer_type(const size_t idx) const {
    auto constant_type =
        pool_.primary_model().constant_type(static_cast<int64_t>(idx));
    // Buffer can be optionally skipped, so if it not provided by upstream
    // services, it is OK to relax the check.
    return constant_type == ConstantType::Buffer;
  }

  bool _is_empty_parameter_type(const size_t idx) const {
    const auto& model = pool_.primary_model();
    auto constant_type = model.constant_type(static_cast<int64_t>(idx));
    auto constant_data_size =
        model.constant_data_size(static_cast<int64_t>(idx));
    // Empty parameters are skipped and not provided by the upstream services,
    // it is OK to skip.
    return constant_type == ConstantType::Parameter && constant_data_size == 0;
  }

  bool _is_tensor_constant_or_buffer_type_or_empty_parameter(
      const size_t idx) const {
    return _is_tensor_constant_type(idx) || _is_buffer_type(idx) ||
        _is_empty_parameter_type(idx);
  }

  void assert_all_constants(
      const std::unordered_map<std::string, AtenTensorHandle>& constants_map) {
    const auto& model = pool_.primary_model();
    auto num_constants = model.num_constants();
    for (size_t idx = 0; idx < num_constants; idx++) {
      if (model.constant_from_folded(static_cast<int64_t>(idx))) {
        continue;
      }

      auto constant_name =
          std::string(model.constant_name(static_cast<int64_t>(idx)));
      auto it = constants_map.find(constant_name);
      if (it == constants_map.end()) {
        if (_is_tensor_constant_or_buffer_type_or_empty_parameter(idx)) {
          // tracing sometimes creates tensors that are non-existent in
          // original graph. We could skip those and do a direct copy.
          std::cerr << "[WARNING] Found constant or module state buffer or "
                    << "empty module state parameter " << constant_name
                    << " in model, but not provided by user!\n";
          continue;
        }
        AOTI_RUNTIME_CHECK(
            false,
            std::string("Cannot find constants ") + constant_name +
                std::string(" in constants_map!"));
      }
    }
  }

  // We directly take ownership from AtenTensorHandle if constants are moved.
  void update_constant_buffer(
      std::unordered_map<std::string, AtenTensorHandle>&& constants_map,
      bool use_inactive,
      bool validate_full_update) {
    auto& model = pool_.primary_model();
    if (validate_full_update) {
      assert_all_constants(constants_map);
    }

    auto& target = use_inactive ? inactive() : active();
    auto& source = use_inactive ? active() : inactive();
    target.fold_state = ConstantState::INITIALIZED;

    // constants_map is bound by rvalue-ref to the caller's folded-constant map
    // and owns raw AtenTensorHandles. Each is handed to target.map (as an
    // RAIIAtenTensorHandle) below and its source slot nulled the instant it is
    // transferred. If a call in the loop throws (node alloc in
    // insert_or_assign, string ctor), free the not-yet-transferred handles;
    // already-transferred slots are null so they are skipped -- no double free.
    // On success every consumed slot is null, so the caller's map is discarded
    // without freeing (unchanged semantics). model.so-embedded, so stable C ABI
    // only.
    auto num_constants = model.num_constants();
    try {
      for (size_t idx = 0; idx < num_constants; idx++) {
        auto constant_name =
            std::string(model.constant_name(static_cast<int64_t>(idx)));
        auto it = constants_map.find(constant_name);
        if (it == constants_map.end() &&
            !(use_inactive && _is_tensor_constant_type(idx))) {
          continue;
        }

        AtenTensorHandle tensor = nullptr;
        if (it == constants_map.end()) {
          AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_clone(
              source.map->find(constant_name)->second.get(), &tensor));
        } else {
          tensor = it->second;
          // Null the source slot before RAIIAtenTensorHandle takes ownership so
          // a throw in insert_or_assign (which frees the temporary) cannot
          // leave a dangling handle in constants_map to double free.
          it->second = nullptr;
        }

        target.map->insert_or_assign(
            constant_name, RAIIAtenTensorHandle(tensor));
      }
    } catch (...) {
      for (auto& kv : constants_map) {
        if (kv.second != nullptr) {
          (void)aoti_torch_delete_tensor_object(kv.second);
          kv.second = nullptr;
        }
      }
      // The array borrows from the map, whose replaced entries are freed.
      target.update_array(&model);
      throw;
    }
    target.update_array(&model);
  }

  // This function updates the buffer for storing constants.
  // It will update the buffer, the mapping and the array mapping.
  // With user_managed, the caller retains the incoming handles and the
  // container owns shallow handles to the same tensor storage without copying
  // its data. The container releases a retained handle when its entry is
  // replaced or the container is deleted. When
  // allow_h2d_copy is true, CPU input tensors are silently copied to the
  // model's device (via the same memcpy path used for same-device copies).
  // Note: allow_h2d_copy is incompatible with user_managed.
  void update_constant_buffer(
      const std::unordered_map<std::string, AtenTensorHandle>& constants_map,
      bool use_inactive,
      bool validate_full_update,
      bool user_managed = false,
      bool allow_h2d_copy = false) {
    if (!use_inactive) {
      check_no_cuda_graphs();
    }
    auto& model = pool_.primary_model();
    if (validate_full_update) {
      assert_all_constants(constants_map);
    }
    AOTI_RUNTIME_CHECK(
        !(allow_h2d_copy && user_managed),
        "update_constant_buffer: allow_h2d_copy is not supported with user_managed");
#if TORCH_FEATURE_VERSION >= TORCH_VERSION_2_16_0 && defined(USE_MTIA)
    AOTI_RUNTIME_CHECK(
        user_managed,
        "update_constant_buffer: MTIA supports only user_managed constant updates");
#endif

    int32_t cpu_device_type = aoti_torch_device_type_cpu();
    auto num_constants = model.num_constants();
    for (size_t idx = 0; idx < num_constants; idx++) {
      if (model.constant_from_folded(static_cast<int64_t>(idx))) {
        continue;
      }
      auto constant_name =
          std::string(model.constant_name(static_cast<int64_t>(idx)));
      auto it = constants_map.find(constant_name);
      if (it == constants_map.end()) {
        continue;
      }
      int32_t expected_const_device_type =
          model.constant_device_type(static_cast<int64_t>(idx));
      int32_t tensor_device_type = 0;
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_device_type(it->second, &tensor_device_type));
      if (tensor_device_type != expected_const_device_type) {
#ifndef USE_MPS
        if (allow_h2d_copy && tensor_device_type == cpu_device_type) {
          continue;
        }
#endif
        AOTI_RUNTIME_CHECK(
            false,
            "update_constant_buffer: constant '" + constant_name +
                "' is on device type " + std::to_string(tensor_device_type) +
                " but expected device type " +
                std::to_string(expected_const_device_type));
      }
    }

    int32_t model_device_type = model.get_device_type();

    auto& target = use_inactive ? inactive() : active();
    auto& source = use_inactive ? active() : inactive();
    target.fold_state = ConstantState::INITIALIZED;

    // Running indices into constants_internal_offset_ and
    // aux_cpu_constants_internal_offset_, which hold per-blob offsets
    // only for non-folded constants (mirrors compute_constant_blob's
    // bookkeeping in model_base.h). Advance per-blob for every non-folded
    // constant as we walk.
    size_t main_blob_idx = 0;
    size_t aux_cpu_blob_idx = 0;
#ifdef USE_CUDA
    // Pinned async staging pool for the pageable-host H2D copies below (see
    // usePinnedAsyncConstantsCopy()), created on the first such copy so an
    // update that copies nothing from pageable memory does not allocate one.
    // nullptr (disabled, not needed yet, or allocation failure) keeps the
    // throttled path. Creation is tried once per update, as in
    // load_constants(): retrying per constant under pinned-memory pressure
    // would retry the 2 x 64 MiB allocation for every remaining constant.
    std::unique_ptr<PinnedStagingPool> staging_pool;
    bool staging_pool_tried =
        user_managed || !torch::aot_inductor::usePinnedAsyncConstantsCopy();
#endif
    auto _update_start = std::chrono::steady_clock::now();
    AOTI_LOG_LOADING(
        "update_constant_buffer: starting copy of " << num_constants
                                                    << " constants");
    for (size_t idx = 0; idx < num_constants; idx++) {
      if (model.constant_from_folded(static_cast<int64_t>(idx))) {
        continue;
      }
      int32_t const_device_type =
          model.constant_device_type(static_cast<int64_t>(idx));
      bool is_aux_cpu = const_device_type != model_device_type;

      size_t this_main_idx = main_blob_idx;
      size_t this_aux_cpu_idx = aux_cpu_blob_idx;
      if (is_aux_cpu) {
        aux_cpu_blob_idx++;
      } else {
        main_blob_idx++;
      }

      auto constant_name =
          std::string(model.constant_name(static_cast<int64_t>(idx)));
      auto it = constants_map.find(constant_name);
      if (it == constants_map.end() &&
          !(use_inactive &&
            _is_tensor_constant_or_buffer_type_or_empty_parameter(idx))) {
        continue;
      }

      AtenTensorHandle tensor;
      if (it == constants_map.end()) {
        tensor = source.map->find(constant_name)->second.get();
      } else {
        tensor = it->second;
      }

      if (user_managed) {
        // Retain the tensor without copying its data. The caller owns the
        // incoming handle; the constant map owns this shallow handle copy.
        AtenTensorHandle retained_handle = nullptr;
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_new_tensor_handle(tensor, &retained_handle));
        target.map->insert_or_assign(
            constant_name, RAIIAtenTensorHandle(retained_handle));
        continue;
      }

      void* user_constant_ptr;
      int64_t constant_size;
      int64_t* stride;
      int64_t offset;
      aoti_torch_get_data_ptr(tensor, &user_constant_ptr);
      aoti_torch_get_storage_size(tensor, &constant_size);
      AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_get_strides(tensor, &stride));
      AOTI_TORCH_ERROR_CODE_CHECK(
          aoti_torch_get_storage_offset(tensor, &offset));
      auto dtype = model.constant_dtype(idx);

      AtenTensorHandle tensor_handle = nullptr;

      if (is_aux_cpu) {
        // CPU constant in a mixed-device model. Write into the container's
        // auxiliary CPU blob at the pre-computed offset, mirroring how the
        // primary blob is managed.
        auto* aux_blob_ptr = static_cast<uint8_t*>(
            target.ensure_aux_cpu_blob(aux_cpu_blob_size_));
        uint8_t* internal_constants_ptr =
            aux_blob_ptr + aux_cpu_constants_internal_offset_[this_aux_cpu_idx];
        memcpy(internal_constants_ptr, user_constant_ptr, constant_size);
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
            internal_constants_ptr,
            model.constant_ndim(idx),
            model.constant_shape(idx),
            stride,
            offset,
            dtype,
            cpu_device_type,
            /* device_index = */ 0,
            &tensor_handle));
      } else {
        auto* constants_blob_ptr = static_cast<uint8_t*>(
            target.ensure_blob(blob_size_, model.get_device_idx()));

        // Move the data to container handled blob.
        uint8_t* internal_constants_ptr =
            constants_blob_ptr + constants_internal_offset_[this_main_idx];

#ifdef USE_XPU
        sycl::queue* queue_ptr = nullptr;
        aoti_torch_get_current_sycl_queue((void**)&queue_ptr);
        queue_ptr
            ->memcpy(internal_constants_ptr, user_constant_ptr, constant_size)
            .wait();
#elif USE_MPS
        internal_constants_ptr = constants_blob_ptr;
        aoti_torch_mps_copy_buffer(
            user_constant_ptr,
            constants_blob_ptr,
            constant_size,
            offset,
            constants_internal_offset_[this_main_idx]);
        // For mps tensors, all constants are stored in one buffer, with the
        // offset being where the constant starts. So we want to change the
        // constant tensor's offset to point to
        // constants_internal_offset_[this_main_idx]
        offset = constants_internal_offset_[this_main_idx] /
            aoti_torch_dtype_element_size(dtype);
#elif USE_CUDA
        // Pinned-async staging only helps for pageable host sources (which
        // trigger CUDA/HIP's device-wide implicit sync) and is only safe for
        // them, since copyH2DViaStage CPU-reads the source. Device / pinned
        // sources use the synchronous throttled copy, which serializes with
        // prior device work on the source; the pool's private stream would not.
        // Detect per constant: a single update may mix pageable-host and
        // device/pinned sources, so the type cannot be cached across the loop.
        bool use_staging = false;
        if (!staging_pool_tried || staging_pool != nullptr) {
          cudaPointerAttributes attrs{};
          cudaError_t pointer_attrs_result =
              cudaPointerGetAttributes(&attrs, user_constant_ptr);
          if (pointer_attrs_result != cudaSuccess) {
            (void)cudaGetLastError();
            use_staging = true;
          } else {
            use_staging = (attrs.type == cudaMemoryTypeUnregistered);
          }
          if (use_staging && !staging_pool_tried) {
            staging_pool = tryMakeConstantsStagingPool();
            staging_pool_tried = true;
          }
          use_staging = use_staging && staging_pool != nullptr;
        }
        if (use_staging) {
          staging_pool->copyH2DViaStage(
              internal_constants_ptr,
              user_constant_ptr,
              static_cast<size_t>(constant_size));
        } else {
          aoti_cuda_memcpy_throttled(
              internal_constants_ptr,
              user_constant_ptr,
              static_cast<size_t>(constant_size),
              cudaMemcpyDefault);
        }
#elif defined(AOTI_USE_PRIVATEUSE1)
        // The source is a CPU tensor (allow_h2d_copy) or a device tensor; the
        // backend's copy_ kernel picks H2D or D2D.
        int32_t src_device_type = 0;
        int32_t src_device_idx = 0;
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_get_device_type(tensor, &src_device_type));
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_get_device_index(tensor, &src_device_idx));
        privateuse1_memcpy(
            internal_constants_ptr,
            user_constant_ptr,
            static_cast<size_t>(constant_size),
            model.get_device_idx(),
            src_device_type,
            src_device_idx);
#else
        memcpy(internal_constants_ptr, user_constant_ptr, constant_size);
#endif
        // Generate Tensor from container handled blob.
        // We extract stride and offset from provided Tensor since we do not
        // guarantee that the tensor is contiguous.
        int device_idx = model.get_device_idx();
        AOTI_TORCH_ERROR_CODE_CHECK(aoti_torch_create_tensor_from_blob(
            internal_constants_ptr,
            model.constant_ndim(idx),
            model.constant_shape(idx),
            stride,
            offset,
            dtype,
            model_device_type,
            device_idx,
            &tensor_handle));
      }

      // Now place the tensor to constants_map. Note at this point the
      // ownership of the tensor_handle will be taken over.
      target.map->insert_or_assign(
          constant_name, RAIIAtenTensorHandle(tensor_handle));
    }
#ifdef USE_CUDA
    // Synchronize the staging stream (surfacing any async copy error) and
    // release the pinned buffers before the updated constants are observed by
    // callers.
    if (staging_pool != nullptr) {
      staging_pool->finish();
    }
    staging_pool.reset();
#endif
    auto _update_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                          std::chrono::steady_clock::now() - _update_start)
                          .count();
    AOTI_LOG_LOADING(
        "update_constant_buffer: copy completed in " << _update_ms << " ms");
    target.update_array(&model);

#ifdef USE_CUDA
    // S638065: the GPU constant copies above that skip the staging pool run on
    // the default stream (raw cudaMemcpy), while run_const_fold launches the
    // fold on getCurrentCUDAStream(). On ROCm the default stream is not
    // implicitly ordered with the fold's stream, so without this the fold could
    // read not-yet-copied weights and bake stale values into the folded
    // constants. Wait for the copies to complete before returning, so any
    // subsequent fold (on any stream) sees the updated weights.
    AOTI_RUNTIME_CUDA_CHECK(cudaStreamSynchronize(0));
#endif // USE_CUDA
#ifdef AOTI_USE_PRIVATEUSE1
    // copy_ only orders the copies on the current stream; make the updated
    // constants visible to runs on any stream, as the CUDA path does above.
    AOTI_TORCH_ERROR_CODE_CHECK(
        aoti_torch_synchronize_device(model.get_device_idx()));
#endif // AOTI_USE_PRIVATEUSE1
  }

  void swap_constant_buffer() {
#ifdef USE_CUDA
    if (auto swap = swap_with_cuda_graphs_.load()) {
      swap(*this);
      return;
    }
#endif // USE_CUDA
    std::lock_guard unique_lk(model_exec_mutex_);
    check_no_cuda_graphs();
    flip_constant_buffer();
  }

  void free_inactive_constant_buffer() {
    inactive().reset(&pool_.primary_model());
  }

  size_t num_inputs() const {
    return input_names_.size();
  }

  size_t num_outputs() const {
    return output_names_.size();
  }

  const char* input_name(size_t idx) const {
    return input_names_.at(idx).c_str();
  }

  const char* output_name(size_t idx) const {
    return output_names_.at(idx).c_str();
  }

  size_t num_models() const {
    return pool_.size();
  }

  const char* get_in_spec() const {
    return in_spec_;
  }

  const char* get_out_spec() const {
    return out_spec_;
  }

 private:
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  const char* in_spec_;
  const char* out_spec_;

  std::array<ConstantBufferSet, 2> buffers_;
  int active_idx_{0};

  size_t blob_size_;
  std::vector<size_t> constants_internal_offset_;
  size_t aux_cpu_blob_size_;
  std::vector<size_t> aux_cpu_constants_internal_offset_;

  ModelPool<AOTInductorModel, DeviceStreamType> pool_;

  std::vector<std::string> extracted_constant_map_entry_names_;
  std::vector<AOTInductorConstantMapEntry> extracted_constant_map_entries_;

  ConstantBufferSet& active() {
    return buffers_[active_idx_];
  }
  ConstantBufferSet& inactive() {
    return buffers_[1 - active_idx_];
  }
  const ConstantBufferSet& active() const {
    return buffers_[active_idx_];
  }
  const ConstantBufferSet& inactive() const {
    return buffers_[1 - active_idx_];
  }

  // AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS, read once so every instance gets the
  // same limit; a bad value fails run_with_lazy_cuda_graphs().
  struct MaxGraphsEnv {
    std::optional<int64_t> value;
    std::string error;
  };
  static MaxGraphsEnv read_max_graphs_env() {
    const char* env = std::getenv("AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS");
    if (env == nullptr || env[0] == '\0') {
      return {};
    }
    std::string value(env);
    if (value.size() > 18 ||
        !std::all_of(value.begin(), value.end(), [](unsigned char c) {
          return std::isdigit(c);
        })) {
      return {
          std::nullopt,
          "AOTI_RUNTIME_CUDA_GRAPH_MAX_GRAPHS must be a non-negative integer, "
          "got \"" +
              value + "\""};
    }
    return {std::stoll(value), ""};
  }
  const MaxGraphsEnv max_graphs_env_ = read_max_graphs_env();

  // Captured graphs keep reading the constants they were captured with.
  void check_no_cuda_graphs() const {
    AOTI_RUNTIME_CHECK(
        !captured_cuda_graphs_,
        "Can't change the active constants of a model that captured CUDA "
        "graphs");
  }
  std::atomic<bool> captured_cuda_graphs_{false};
  // One of the AOTI_CUDA_GRAPH_IO_* modes.
  std::atomic<int32_t> io_mode_{AOTI_CUDA_GRAPH_IO_COPY};

#ifdef USE_CUDA
  // In the update-addresses mode, the model's generated
  // _update_input_addresses, which the mode needs; empty otherwise.
  CudaGraphUpdateFn update_input_addresses(AOTInductorModel* model) const {
#ifdef AOTI_CUDA_GRAPHS_UPDATE_ADDRESSES
    if (io_mode_ == AOTI_CUDA_GRAPH_IO_UPDATE_ADDRESSES) {
      return [model](CudaGraphUpdater& updater) {
        model->_update_input_addresses(updater);
      };
    }
#else
    (void)model;
#endif // AOTI_CUDA_GRAPHS_UPDATE_ADDRESSES
    return nullptr;
  }

  void check_static_inputs_call(size_t instance, DeviceStreamType stream) {
    AOTI_RUNTIME_CHECK(
        io_mode_ != AOTI_CUDA_GRAPH_IO_COPY,
        "CUDA graphs on a given instance require the static-inputs or "
        "update-addresses CUDA graph I/O mode; see "
        "AOTInductorModelContainerSetCudaGraphIOMode");
    AOTI_RUNTIME_CHECK(
        instance < pool_.size(),
        "Model instance " + std::to_string(instance) +
            " doesn't exist; the container has " +
            std::to_string(pool_.size()));
    // The checkout and its completion event can't be captured.
    AOTI_RUNTIME_CHECK(
        !is_stream_capturing(stream),
        "CUDA graphs on a given instance can't be captured or run inside a "
        "CUDA graph capture");
  }
#endif // USE_CUDA

  void flip_constant_buffer() {
    active_idx_ = 1 - active_idx_;
    pool_.for_each_model(
        [this](AOTInductorModel& model) { use_constants(&model, active()); });
  }

  // Points a model instance, or a lease of one, at the set's constants.
  template <typename ModelPtr>
  static void use_constants(
      const ModelPtr& model,
      const ConstantBufferSet& set) {
    auto map = set.map;
    auto array = set.array;
    model->update_constants_map(map, /* remap_constants_array = */ false);
    model->update_constants_array(array);
  }

  // Folds the inactive constants on a model instance checked out of the pool.
  // The caller holds model_exec_mutex_. As in run_const_fold(), initialization
  // means the fold wasn't asked for.
  void fold_inactive(
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor,
      bool initialization = false) {
    [[maybe_unused]] auto stream_lock = pool_.acquire_stream_lock(stream);
    auto lease = pool_.checkout(stream);
    // The model folds the constants it points at.
    use_constants(lease, inactive());
    try {
      auto folded_const_map =
          lease->run_const_fold(stream, proxy_executor, initialization);
      update_constant_buffer(
          std::move(folded_const_map),
          /* use_inactive = */ true,
          /* validate_full_update = */ false);
    } catch (...) {
      // Otherwise the model would keep running with the inactive constants.
      use_constants(lease, active());
      throw;
    }
    use_constants(lease, active());
    inactive().fold_state = ConstantState::FOLDED;
    lease.mark_in_flight();
  }

#ifdef USE_CUDA
  // Makes swap_constant_buffer() move the CUDA graphs to the swapped-in
  // constants. Called by the entry points that capture graphs, before they
  // capture, so that models compiled without aot_inductor.cudagraphs don't
  // reference the CUDA graph shim functions.
  void follow_swaps_with_cuda_graphs(AOTIProxyExecutorHandle proxy_executor) {
    cuda_graph_proxy_executor_ = proxy_executor;
    swap_with_cuda_graphs_ = [](AOTInductorModelContainer& container) {
      container.swap_with_cuda_graphs();
    };
  }

  // swap_constant_buffer() of a model whose instances may have captured CUDA
  // graphs, which read the constants they were captured with. First, outside
  // serving, each instance in turn is checked out, pointed at the inactive
  // constants, folded first if they need it, and its graphs are captured
  // again (see CudaGraphManager::prepare_rerecord()), while the other
  // instances keep serving. Then, under the exclusive lock, which no call
  // holds, every graph's executable is updated in place with its new capture
  // and the buffers flip. If a capture fails, the swap throws, and the old
  // constants and graphs keep serving. Waits for each instance's last call.
  void swap_with_cuda_graphs() {
    std::lock_guard swap_lk(cuda_graph_swap_mutex_);
    auto discard = [this] {
      pool_.for_each_model(
          [](AOTInductorModel& model) { model.discard_cuda_graph_rerecord(); });
    };
    try {
      std::shared_lock model_lk(model_exec_mutex_);
      if (inactive().fold_state == ConstantState::INITIALIZED) {
        int32_t device_idx = pool_.primary_model().get_device_idx();
        void* stream = nullptr;
        AOTI_TORCH_ERROR_CODE_CHECK(
            aoti_torch_get_current_cuda_stream(device_idx, &stream));
        fold_inactive(
            static_cast<DeviceStreamType>(stream),
            cuda_graph_proxy_executor_,
            /* initialization = */ true);
        // Replays on any stream read the folded constants after the swap.
        AOTI_RUNTIME_CUDA_CHECK(
            cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
      }
      for (size_t i = 0; i < pool_.size(); ++i) {
        auto lease = pool_.checkout_model(i);
        if (lease->has_cuda_graphs()) {
          rerecord_cuda_graphs(lease);
          lease.mark_in_flight();
        }
      }
    } catch (...) {
      std::lock_guard unique_lk(model_exec_mutex_);
      discard();
      throw;
    }
    // Freed after the lock is released; see
    // CudaGraphManager::apply_rerecord().
    std::vector<RAIIAtenTensorHandle> old_outputs;
    std::lock_guard unique_lk(model_exec_mutex_);
    try {
      // Graphs that calls captured meanwhile.
      pool_.for_each_model(
          [this](AOTInductorModel& model) { rerecord_cuda_graphs(&model); });
    } catch (...) {
      discard();
      throw;
    }
    pool_.for_each_model([&](AOTInductorModel& model) {
      model.apply_cuda_graph_rerecord(old_outputs);
    });
    flip_constant_buffer();
  }

  // Captures the CUDA graphs of a model instance, or a lease of one, again
  // with the inactive constants, which it points at meanwhile. No call may use
  // the instance meanwhile.
  template <typename ModelPtr>
  void rerecord_cuda_graphs(const ModelPtr& model) {
    if (!model->has_cuda_graphs()) {
      return;
    }
    AOTI_RUNTIME_CHECK(
        inactive().fold_state == ConstantState::FOLDED,
        "Can't swap in constants that aren't set: " +
            toStringConstantState(inactive().fold_state));
    use_constants(model, inactive());
    try {
      model->prepare_cuda_graph_rerecord(cuda_graph_proxy_executor_);
    } catch (...) {
      use_constants(model, active());
      throw;
    }
    use_constants(model, active());
  }

  // Set by follow_swaps_with_cuda_graphs(): the proxy executor that the
  // graphs' calls pass, and the swap that moves the graphs.
  std::atomic<AOTIProxyExecutorHandle> cuda_graph_proxy_executor_{nullptr};
  std::atomic<void (*)(AOTInductorModelContainer&)> swap_with_cuda_graphs_{
      nullptr};
  std::mutex cuda_graph_swap_mutex_;
#endif // USE_CUDA

  // Folds the active constants if their state is INITIALIZED (after the .so
  // constants load, an update of the active buffer, or a swap to an updated
  // buffer that wasn't folded), throws unless they are then FOLDED, and runs
  // fn on a model instance checked out of the pool, holding model_exec_mutex_
  // shared and the stream lock. fn must record the instance's run_finished_
  // event after the work it enqueues, as AOTInductorModel::run() does: the
  // pool reclaims an in-flight instance only through that event. fn receives
  // the instance's lease as const, so it can't end or move it; if fn throws,
  // the instance goes back to the pool without waiting for that work. With
  // `instance`, fn runs on that model instance, once it is free.
  template <typename Fn>
  void run_on_available_model(
      DeviceStreamType stream,
      AOTIProxyExecutorHandle proxy_executor,
      Fn&& fn,
      std::optional<size_t> instance = std::nullopt) {
    std::shared_lock model_lk(model_exec_mutex_);

    auto& const_folded = active().fold_state;
    if (const_folded == ConstantState::INITIALIZED) {
      // Do NOT check out a model before upgrading to exclusive lock. Holding a
      // model across the upgrade causes a deadlock when another thread holds a
      // shared lock and waits for the model.
      model_lk.unlock();
      std::unique_lock constants_folding_lk(model_exec_mutex_);
      // Double locking to make sure constant folding is only ran once.
      if (const_folded == ConstantState::INITIALIZED) {
        // A racing active update can pass its own check while a graph is
        // captured; refolding would free the constants the graph reads.
        check_no_cuda_graphs();
        auto lease = pool_.checkout();
        auto folded_const_map = lease->run_const_fold(
            stream, proxy_executor, /* initialization = */ true);
        update_constant_buffer(
            std::move(folded_const_map),
            /* use_inactive = */ false,
            /* validate_full_update = */ false);
        const_folded = ConstantState::FOLDED;
        lease.mark_in_flight();
      }
      constants_folding_lk.unlock();
      model_lk.lock();
    } else {
      AOTI_RUNTIME_CHECK(
          const_folded == ConstantState::FOLDED,
          "Unknown constant state: " + toStringConstantState(const_folded));
    }

    // A given instance serializes its own callers.
    [[maybe_unused]] auto stream_lock = instance
        ? decltype(pool_.acquire_stream_lock(stream)){}
        : pool_.acquire_stream_lock(stream);
    auto lease =
        instance ? pool_.checkout_model(*instance) : pool_.checkout(stream);
    std::forward<Fn>(fn)(std::as_const(lease));
    lease.mark_in_flight();
  }

  // This mutex is used to protect execution of model.
  // We acquire the mutex in shared mode if we allow concurrent execution.
  // We acquire the mutex in unique mode when we want exclusive access of the
  // model. One such case is when we want to do a weight swapping. We want to
  // make sure no one is executing the model.
  // A waiting exclusive locker blocks new shared lockers and waits for the
  // current holders. So, unlike glibc's reader-preferring std::shared_mutex, a
  // thread holding this mutex shared must not lock it again, and must not
  // block on work that needs another thread to take it: either deadlocks as
  // soon as a swap or fold is waiting. Waiting for threads that already hold
  // it is fine. run_on_available_model() and the inactive-buffer branch of
  // run_const_fold() rely on this when they block in
  // pool_.checkout() for a model another holder has checked out.
  WritePrioritySharedMutex model_exec_mutex_;
};

} // namespace torch::aot_inductor
