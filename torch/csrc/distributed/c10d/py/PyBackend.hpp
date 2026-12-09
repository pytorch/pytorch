#pragma once

#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/py/PyProcessGroup.hpp>
#include <torch/csrc/jit/python/pybind_utils.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pyobject_preservation.h>

#include <optional>

namespace c10d {

// PyBackendOptions is a pybind11 trampoline class to allow a Python class to
// inherit from torch.distributed.Backend.Options. ProcessGroup::splitGroup()
// clones the options it hands to a child backend; clone() calls the Python
// object's __copy__ so the copy keeps the Python subclass and its attributes.
class PyBackendOptions : public Backend::Options {
 public:
  using Backend::Options::Options;

  explicit PyBackendOptions(const Backend::Options& other)
      : Backend::Options(other) {}

  c10::intrusive_ptr<Backend::Options> clone() const override {
    pybind11::gil_scoped_acquire gil;
    pybind11::object self;
    if (PyObject* ptr = pyobj_slot()->load_pyobj()) {
      self = pybind11::reinterpret_borrow<pybind11::object>(ptr);
    } else {
      // Returns the registered Python object if there is one.
      self = pybind11::cast(
          static_cast<const Backend::Options*>(this),
          pybind11::return_value_policy::reference);
    }
    // Otherwise pybind wraps this as a plain Backend.Options: the Python
    // object and its attributes are already gone.
    TORCH_CHECK(
        !pybind11::type::of(self).is(pybind11::type::of<Backend::Options>()),
        "cannot clone Python Backend.Options: its Python object was destroyed");
    auto copy = self.attr("__copy__")();
    checkCopy(self, copy);
    return castAndPreserve(copy);
  }

  // Checks that copy is a new instance of self's type (or a subclass), so a
  // copy never slices or aliases the original. Requires the GIL.
  static void checkCopy(
      const pybind11::handle& self,
      const pybind11::handle& copy) {
    auto cls = pybind11::type::of(self);
    TORCH_CHECK_TYPE(
        !copy.is(self) && pybind11::isinstance(copy, cls),
        "copy of ",
        pybind11::str(cls).cast<std::string>(),
        " must return a new instance of that type or a subclass, got ",
        pybind11::repr(copy).cast<std::string>());
  }

  // Casts a Python Options object to C++ and keeps the Python object alive
  // while C++ holds a reference, so the attributes of a Python subclass are
  // not lost when the last Python reference is dropped. Requires the GIL.
  static c10::intrusive_ptr<Backend::Options> castAndPreserve(
      const pybind11::object& o) {
    auto opts = o.cast<c10::intrusive_ptr<Backend::Options>>();
    if (dynamic_cast<PyBackendOptions*>(opts.get()) == nullptr) {
      return opts;
    }
    auto* pyobj = torch::utils::PyObjectPreservation::get_or_init(
        *opts, [&]() { return Py_NewRef(o.ptr()); });
    Py_DECREF(pyobj);
    return opts;
  }
};

// PyBackend is a pybind11 trampoline class to allow a Python
// class to inherit from torch.distributed.Backend
class PyBackend : public Backend {
 public:
  using Backend::Backend;

  // -- Collectives (return intrusive_ptr<Work>) --
  // Use WORK_OVERRIDE for methods where C++ and Python names match.

  c10::intrusive_ptr<Work> broadcast(
      std::vector<at::Tensor>& tensors,
      const BroadcastOptions& opts = BroadcastOptions()) override {
    WORK_OVERRIDE(Backend, broadcast, tensors, opts);
  }

  c10::intrusive_ptr<Work> allreduce(
      std::vector<at::Tensor>& tensors,
      const AllreduceOptions& opts = AllreduceOptions()) override {
    WORK_OVERRIDE(Backend, allreduce, tensors, opts);
  }

  c10::intrusive_ptr<Work> allreduce_sparse(
      std::vector<at::Tensor>& tensors,
      const AllreduceOptions& opts = AllreduceOptions()) override {
    WORK_OVERRIDE(Backend, allreduce_sparse, tensors, opts);
  }

  c10::intrusive_ptr<Work> allreduce_coalesced(
      std::vector<at::Tensor>& tensors,
      const AllreduceCoalescedOptions& opts =
          AllreduceCoalescedOptions()) override {
    WORK_OVERRIDE(Backend, allreduce_coalesced, tensors, opts);
  }

  c10::intrusive_ptr<Work> reduce(
      std::vector<at::Tensor>& tensors,
      const ReduceOptions& opts = ReduceOptions()) override {
    WORK_OVERRIDE(Backend, reduce, tensors, opts);
  }

  c10::intrusive_ptr<Work> allgather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const AllgatherOptions& opts = AllgatherOptions()) override {
    WORK_OVERRIDE(Backend, allgather, outputTensors, inputTensors, opts);
  }

  c10::intrusive_ptr<Work> all_gather_single(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      const AllgatherOptions& opts = AllgatherOptions()) override {
    WORK_OVERRIDE(Backend, all_gather_single, outputBuffer, inputBuffer, opts);
  }

  c10::intrusive_ptr<Work> allgather_coalesced(
      std::vector<std::vector<at::Tensor>>& outputTensorLists,
      std::vector<at::Tensor>& inputTensors,
      const AllgatherOptions& opts = AllgatherOptions()) override {
    WORK_OVERRIDE(
        Backend, allgather_coalesced, outputTensorLists, inputTensors, opts);
  }

  c10::intrusive_ptr<Work> all_gather_single_coalesced(
      std::vector<at::Tensor>& outputs,
      std::vector<at::Tensor>& inputs,
      const AllgatherOptions& opts = AllgatherOptions()) override {
    WORK_OVERRIDE(Backend, all_gather_single_coalesced, outputs, inputs, opts);
  }

  c10::intrusive_ptr<Work> gather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const GatherOptions& opts = GatherOptions()) override {
    WORK_OVERRIDE(Backend, gather, outputTensors, inputTensors, opts);
  }

  c10::intrusive_ptr<Work> gather_single(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      const GatherOptions& opts = GatherOptions()) override {
    WORK_OVERRIDE(Backend, gather_single, outputBuffer, inputBuffer, opts);
  }

  c10::intrusive_ptr<Work> scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const ScatterOptions& opts = ScatterOptions()) override {
    WORK_OVERRIDE(Backend, scatter, outputTensors, inputTensors, opts);
  }

  c10::intrusive_ptr<Work> reduce_scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override {
    WORK_OVERRIDE(Backend, reduce_scatter, outputTensors, inputTensors, opts);
  }

  c10::intrusive_ptr<Work> reduce_scatter_single(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override {
    WORK_OVERRIDE(
        Backend, reduce_scatter_single, outputBuffer, inputBuffer, opts);
  }

  c10::intrusive_ptr<Work> reduce_scatter_single_coalesced(
      std::vector<at::Tensor>& outputs,
      std::vector<at::Tensor>& inputs,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override {
    WORK_OVERRIDE(
        Backend, reduce_scatter_single_coalesced, outputs, inputs, opts);
  }

  c10::intrusive_ptr<Work> all_to_all_single(
      at::Tensor& outputBuffer,
      at::Tensor& inputBuffer,
      std::vector<int64_t>& outputSplitSizes,
      std::vector<int64_t>& inputSplitSizes,
      const AllToAllOptions& opts = AllToAllOptions()) override {
    WORK_OVERRIDE(
        Backend,
        all_to_all_single,
        outputBuffer,
        inputBuffer,
        outputSplitSizes,
        inputSplitSizes,
        opts);
  }

  c10::intrusive_ptr<Work> alltoall(
      std::vector<at::Tensor>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const AllToAllOptions& opts = AllToAllOptions()) override {
    WORK_OVERRIDE(Backend, alltoall, outputTensors, inputTensors, opts);
  }

  c10::intrusive_ptr<Work> send(
      std::vector<at::Tensor>& tensors,
      int dstRank,
      int tag) override {
    WORK_OVERRIDE(Backend, send, tensors, dstRank, tag);
  }

  c10::intrusive_ptr<Work> recv(
      std::vector<at::Tensor>& tensors,
      int srcRank,
      int tag) override {
    WORK_OVERRIDE(Backend, recv, tensors, srcRank, tag);
  }

  c10::intrusive_ptr<Work> recvAnysource(
      std::vector<at::Tensor>& tensors,
      int tag) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "recv_anysource");
    if (override) {
      auto o = override(tensors, tag);
      if (o.is_none()) {
        return c10::intrusive_ptr<Work>();
      }
      return c10::make_intrusive<PyProcessGroup::PyWorkHolder>(o);
    }
    return Backend::recvAnysource(tensors, tag);
  }

  c10::intrusive_ptr<Work> barrier(
      const BarrierOptions& opts = BarrierOptions()) override {
    WORK_OVERRIDE(Backend, barrier, opts);
  }

  c10::intrusive_ptr<Work> reconfigure(
      const ReconfigureOptions& opts) override {
    WORK_OVERRIDE(Backend, reconfigure, opts);
  }

  void registerOnCompletionHook(
      std::function<void(std::shared_ptr<WorkInfo>)>&& hook) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_register_on_completion_hook");
    if (override) {
      // Store the hook on the C++ side so hasHooks() returns true,
      // then forward to the Python override for custom handling.
      onCompletionHook_ = hook;
      override(std::move(hook));
      return;
    }
    return Backend::registerOnCompletionHook(std::move(hook));
  }

  // startCoalescing/endCoalescing: C++ names differ from Python binding
  // names (_start_coalescing/_end_coalescing). Follow PyProcessGroup's
  // pattern of using manual get_override with the Python name.
  void startCoalescing() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "start_coalescing");
    if (override) {
      override();
      return;
    }
    return Backend::startCoalescing();
  }

  c10::intrusive_ptr<Work> endCoalescing() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "end_coalescing");
    if (override) {
      auto o = override();
      if (o.is_none()) {
        return c10::intrusive_ptr<Work>();
      }
      return c10::make_intrusive<PyProcessGroup::PyWorkHolder>(o);
    }
    return Backend::endCoalescing();
  }

  void startTimeEstimate() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_start_time_estimate");
    if (override) {
      override();
      return;
    }
    return Backend::startTimeEstimate();
  }

  float endTimeEstimate() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_end_time_estimate");
    if (override) {
      return override().cast<float>();
    }
    return Backend::endTimeEstimate();
  }

  // -- Methods returning non-Work intrusive_ptr --

  c10::intrusive_ptr<Backend> shrink(
      const std::vector<int64_t>& ranks_to_exclude,
      int shrink_flags = 0,
      const c10::intrusive_ptr<Options>& opts_override = nullptr) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override =
        pybind11::get_override(static_cast<const Backend*>(this), "shrink");
    if (override) {
      py::object o = override(ranks_to_exclude, shrink_flags, opts_override);
      return initSlotAndCast(o);
    }
    return Backend::shrink(ranks_to_exclude, shrink_flags, opts_override);
  }

  c10::intrusive_ptr<Backend> split(
      const c10::intrusive_ptr<Store>& store,
      const std::vector<int>& ranks,
      const c10::intrusive_ptr<Options>& opts) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override =
        pybind11::get_override(static_cast<const Backend*>(this), "split");
    if (override) {
      py::object o = override(store, ranks, opts);
      return initSlotAndCast(o);
    }
    return Backend::split(store, ranks, opts);
  }

  c10::intrusive_ptr<Backend> merge(
      const c10::intrusive_ptr<Store>& store,
      const c10::intrusive_ptr<Options>& opts,
      const int& rank,
      const int& size) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override =
        pybind11::get_override(static_cast<const Backend*>(this), "merge");
    if (override) {
      py::object o = override(store, opts, rank, size);
      return initSlotAndCast(o);
    }
    return Backend::merge(store, opts, rank, size);
  }

  c10::intrusive_ptr<Window> new_window(
      const std::optional<at::Tensor>& tensor = std::nullopt) override {
    PYBIND11_OVERRIDE(c10::intrusive_ptr<Window>, Backend, new_window, tensor);
  }

  c10::intrusive_ptr<Options> getBackendOptions() override {
    pybind11::gil_scoped_acquire gil;
    if (auto o = getPropertyOverride("options")) {
      // None means no backend-specific options; callers such as
      // ProcessGroup::splitGroup dereference the result.
      if (o->is_none()) {
        return c10::make_intrusive<Options>(getBackendName());
      }
      return PyBackendOptions::castAndPreserve(*o);
    }
    return Backend::getBackendOptions();
  }

  // -- Value-returning methods --

  const std::string getBackendName() const override {
    PYBIND11_OVERRIDE(std::string, Backend, getBackendName);
  }

  ReconfigureHandle get_reconfigure_handle() const override {
    PYBIND11_OVERRIDE(ReconfigureHandle, Backend, get_reconfigure_handle);
  }

  uint64_t getSequenceNumberForGroup() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_get_sequence_number_for_group");
    if (override) {
      return override().cast<uint64_t>();
    }
    return Backend::getSequenceNumberForGroup();
  }

  ErrorType getError() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override =
        pybind11::get_override(static_cast<const Backend*>(this), "get_error");
    if (override) {
      return override().cast<ErrorType>();
    }
    return Backend::getError();
  }

  std::shared_ptr<c10::Allocator> getMemAllocator() override {
    PYBIND11_OVERRIDE(
        std::shared_ptr<c10::Allocator>, Backend, getMemAllocator);
  }

  // MemPool segment registration forwards to Python `_register_segment(ptr,
  // size, symmetric)` and `_deregister_segment(ptr)`, with ptr as an int. Once
  // Python is finalizing they raise, so the allocator keeps the storage.
  void checkSegmentRegistration(c10::Device /*device*/, bool /*symmetric*/)
      override {
    pybind11::gil_scoped_acquire gil;
    const auto* self = static_cast<const Backend*>(this);
    TORCH_CHECK(
        pybind11::get_override(self, "_register_segment") &&
            pybind11::get_override(self, "_deregister_segment"),
        "Backend ",
        getBackendName(),
        " does not support MemPool segment registration; define both "
        "_register_segment and _deregister_segment");
  }

  void registerSegment(
      void* ptr,
      size_t size,
      c10::Device /*device*/,
      bool symmetric) override {
    TORCH_CHECK(
        Py_IsInitialized() && !Py_IsFinalizing(), "Python is finalizing");
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_register_segment");
    TORCH_INTERNAL_ASSERT(override, "_register_segment is missing");
    override(reinterpret_cast<uintptr_t>(ptr), size, symmetric);
  }

  void deregisterSegment(void* ptr) override {
    TORCH_CHECK(
        Py_IsInitialized() && !Py_IsFinalizing(), "Python is finalizing");
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_deregister_segment");
    TORCH_INTERNAL_ASSERT(override, "_deregister_segment is missing");
    override(reinterpret_cast<uintptr_t>(ptr));
  }

  at::Tensor allocateTensor(long size, at::TensorOptions options = {})
      override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "allocate_tensor");
    if (override) {
      return override(
                 size,
                 pybind11::arg("dtype") =
                     c10::typeMetaToScalarType(options.dtype()),
                 pybind11::arg("device") = options.device())
          .cast<at::Tensor>();
    }
    return Backend::allocateTensor(size, options);
  }

  std::unordered_map<std::string, uint64_t> getMemoryStats() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "memory_stats");
    if (override) {
      return override().cast<std::unordered_map<std::string, uint64_t>>();
    }
    return Backend::getMemoryStats();
  }

  // -- Bool properties --
  // These are bound as def_property_readonly; see getPropertyOverride.

  bool supportsSplitting() const override {
    return getPropertyOverride(
        "supports_splitting", Backend::supportsSplitting());
  }

  bool supportsCoalescing() const override {
    return getPropertyOverride(
        "supports_coalescing", Backend::supportsCoalescing());
  }

  bool supportsTimeEstimation() const override {
    return getPropertyOverride(
        "_supports_time_estimate", Backend::supportsTimeEstimation());
  }

  bool supportsShrinking() const override {
    return getPropertyOverride(
        "supports_shrinking", Backend::supportsShrinking());
  }

  bool supportsReconfigure() const override {
    return getPropertyOverride(
        "supports_reconfigure", Backend::supportsReconfigure());
  }

  bool supportsWindow() const override {
    return getPropertyOverride("supports_window", Backend::supportsWindow());
  }

  bool supportsAbortHooks() const override {
    return getPropertyOverride(
        "supports_abort_hooks", Backend::supportsAbortHooks());
  }

  bool supportsTensorAlloc(c10::DeviceIndex deviceIdx) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "supports_tensor_alloc");
    if (override) {
      return override(deviceIdx).cast<bool>();
    }
    return Backend::supportsTensorAlloc(deviceIdx);
  }

  // -- Void methods --

  void setTimeout(std::chrono::milliseconds timeout) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "set_timeout");
    if (override) {
      override(timeout);
      return;
    }
    return Backend::setTimeout(timeout);
  }

  void addEphemeralTimeout(const std::chrono::milliseconds& timeout) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_add_ephemeral_timeout");
    if (override) {
      override(timeout);
      return;
    }
    return Backend::addEphemeralTimeout(timeout);
  }

  void abort() override {
    PYBIND11_OVERRIDE(void, Backend, abort);
  }

  void shutdown() override {
    PYBIND11_OVERRIDE(void, Backend, shutdown);
  }

  void suspend() override {
    PYBIND11_OVERRIDE(void, Backend, suspend);
  }

  void resume() override {
    PYBIND11_OVERRIDE(void, Backend, resume);
  }

  void monitoredBarrier(const BarrierOptions& opts, bool waitAllRanks = false)
      override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "monitored_barrier");
    if (override) {
      override(opts, waitAllRanks);
      return;
    }
    return Backend::monitoredBarrier(opts, waitAllRanks);
  }

  void setSequenceNumberForGroup() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_set_sequence_number_for_group");
    if (override) {
      override();
      return;
    }
    return Backend::setSequenceNumberForGroup();
  }

  void waitForPendingWorks() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_wait_for_pending_works");
    if (override) {
      override();
      return;
    }
    return Backend::waitForPendingWorks();
  }

  void enableCollectivesTiming() override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_enable_collectives_timing");
    if (override) {
      override();
      return;
    }
    return Backend::enableCollectivesTiming();
  }

  void eagerConnectSingleDevice(at::Device device) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "eager_connect_single_device");
    if (override) {
      override(device);
      return;
    }
    return Backend::eagerConnectSingleDevice(device);
  }

  void setGroupUid(const std::string& pg_uid) override {
    pybind11::gil_scoped_acquire gil;
    pybind11::function override = pybind11::get_override(
        static_cast<const Backend*>(this), "_set_group_uid");
    if (override) {
      override(pg_uid);
      return;
    }
    return Backend::setGroupUid(pg_uid);
  }

  void registerAbortHook(int64_t hook_id, AbortHook hook) override {
    PYBIND11_OVERRIDE_NAME(
        void, Backend, "register_abort_hook", registerAbortHook, hook_id, hook);
  }

  void unregisterAbortHook(int64_t hook_id) override {
    PYBIND11_OVERRIDE_NAME(
        void, Backend, "unregister_abort_hook", unregisterAbortHook, hook_id);
  }

  // Casts a Python backend to C++ and keeps the Python object alive while C++
  // holds a reference, so a Python subclass's overrides outlive its last
  // Python reference. Requires the GIL.
  static c10::intrusive_ptr<Backend> initSlotAndCast(py::object o) {
    // None (e.g. split() on non-members) maps to nullptr.
    if (o.is_none()) {
      return nullptr;
    }
    auto backend = o.cast<c10::intrusive_ptr<Backend>>();
    auto* pyobj = torch::utils::PyObjectPreservation::get_or_init(
        *backend, [&]() { return Py_NewRef(o.ptr()); });
    Py_DECREF(pyobj);
    return backend;
  }

 private:
  // Returns the value of the Python subclass's override of the readonly
  // property `name`, or std::nullopt if it doesn't override it. get_override
  // can't see properties (or plain class attributes), so compare the attribute
  // found on the subclass against the base Backend's. An override that calls
  // super().<name> gets Backend's implementation without coming back here, see
  // BACKEND_VIRTUAL_PROPERTY in init.cpp. Requires the GIL.
  std::optional<pybind11::object> getPropertyOverride(const char* name) const {
    auto self = pybind11::cast(static_cast<const Backend*>(this));
    auto cls = pybind11::type::of(self);
    auto base = pybind11::type::of<Backend>();
    if (cls.attr(name).is(base.attr(name))) {
      return std::nullopt;
    }
    return self.attr(name);
  }

  bool getPropertyOverride(const char* name, bool defaultValue) const {
    pybind11::gil_scoped_acquire gil;
    if (auto o = getPropertyOverride(name)) {
      return o->cast<bool>();
    }
    return defaultValue;
  }
};

} // namespace c10d
