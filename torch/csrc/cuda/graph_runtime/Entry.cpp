#include <torch/csrc/cuda/graph_runtime/TensorInput.h>
#include <torch/csrc/cuda/graph_runtime/Variant.h>

#if !defined(USE_ROCM)
#include <c10/cuda/CUDACachingAllocatorGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/ScopeExit.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/object_ptr.h>

#include <algorithm>

namespace torch::cuda::graph_runtime {

bool HostTraceVariant::evaluate(
    PyObject* const* args,
    size_t count,
    Frame& frame) const {
  c10::SmallVector<int64_t, 64> leaves(program_.num_leaves());
  if (!program_.bind(args, count, leaves.data())) {
    return false;
  }
  frame.args = args;
  frame.count = count;
  frame.values.resize_for_overwrite(program_.num_rows());
  if (program_.evaluate(
          valid_first_rows_, leaves.data(), frame.values.data()) !=
          CUDAGraphProgram::Status::Success ||
      frame.values[valid_] != 1) {
    return false;
  }
  if (program_.evaluate(
          valid_other_rows_, leaves.data(), frame.values.data()) !=
      CUDAGraphProgram::Status::Success) {
    return false;
  }
  return disjoint(args, count);
}

// after the rows, which hold only for nonempty tensor arguments
bool HostTraceVariant::disjoint(PyObject* const* args, size_t count) const {
  if (argument_pairs_.empty()) {
    return true;
  }
  // each argument's first and last byte
  c10::SmallVector<std::pair<uintptr_t, uintptr_t>, 8> extents(
      pair_arguments_.size());
  TensorInputGuard input_types;
  auto extent = [&](size_t k) {
    const size_t i = pair_arguments_[k];
    if (i >= count || !input_types.check(args[i])) {
      return false;
    }
    const at::Tensor& t = THPVariable_Unpack(args[i]);
    if (t.layout() != at::kStrided) {
      return false;
    }
    const auto sizes = t.sizes();
    const auto strides = t.strides();
    int64_t span = 0;
    for (size_t d = 0; d < sizes.size(); ++d) {
      span += (sizes[d] - 1) * strides[d];
    }
    const auto first = reinterpret_cast<uintptr_t>(t.const_data_ptr());
    extents[k] = {first, first + (span + 1) * t.itemsize() - 1};
    return true;
  };
  for (size_t k = 0; k < pair_arguments_.size(); ++k) {
    if (!extent(k)) {
      return false;
    }
  }
  for (const ArgumentPair& p : argument_pairs_) {
    const auto [a_first, a_last] = extents[p.a];
    const auto [b_first, b_last] = extents[p.b];
    if (a_first <= b_last && b_first <= a_last) {
      return false;
    }
  }
  return true;
}

Outcome HostTraceVariant::commit(Frame& frame, PyObject** result) {
  PyObject* const* args = frame.args;
  c10::cuda::OptionalCUDAGuard guard;
  if (c10::cuda::current_device() != device_) {
    guard.set_index(device_);
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() !=
        c10::cuda::CaptureStatus::None) {
      return Outcome::Capture;
    }
  }
  check_executable();
  // a commit from an eager step's call leaves the outer's nodes at its rows
  ++committing_;
  auto nested = c10::make_scope_exit([this] {
    if (--committing_ > 0) {
      std::fill(dirty_.begin(), dirty_.end(), 1);
    }
  });
  frame.tensors.clear();
  frame.tensors.resize(base_count_);
  frame.bases.assign(base_count_, 0);
  if (!steps_.front().replay && !preflight_argument_copies(frame)) {
    return Outcome::MemoryKind;
  }
  bool ran = false;
  for (size_t i = 0; i <= steps_.size(); ++i) {
    const StepMemory& memory = memory_[i];
    const bool run = i < steps_.size() && steps_[i].replay;
    // the arguments the run's order frees that only the call holds: their
    // Python objects are dropped now, as a finalizer may run Python, and
    // their storages at their frees, under the allocator's lock
    c10::SmallVector<c10::Storage, 4> freed;
    bool took = false;
    if (frame.owned && !memory.freed.empty()) {
      freed.resize(memory.freed.size());
      for (size_t j = 0; j < memory.freed.size(); ++j) {
        const int64_t a = memory.freed[j];
        PyObject* arg = PyTuple_GET_ITEM(frame.owned, a);
        if (Py_REFCNT(arg) != 1 || !THPVariable_Check(arg)) {
          continue;
        }
        const at::Tensor& t = THPVariable_Unpack(arg);
        if (!t.is_cuda() || t.device().index() != device_ || !t.has_storage() ||
            t.storage().unsafeGetStorageImpl()->pyobj_slot()->load_pyobj() ||
            !c10::cuda::CUDACachingAllocator::isAllocationOnStream(
                t.storage().data_ptr(),
                c10::cuda::getCurrentCUDAStream(device_))) {
          continue;
        }
        freed[j] = t.storage();
        PyTuple_SET_ITEM(frame.owned, a, Py_NewRef(Py_None));
        Py_DECREF(arg);
        took = true;
      }
    }
    // Replay hooks can run arbitrary Python. Keep their scratch live instead
    // of freeing it in the schedule before the graph is queued.
    const bool python_replay = run && observed();
    const bool scheduled = !memory.order.empty() && !python_replay;
    at::Tensor scratch;
    bool misaligned = false;
    auto allocate_and_launch = [&] {
      scratch = allocate(memory, scheduled, frame, freed);
      for (int64_t k : memory.tensors) {
        misaligned |= frame.bases[k] % kAlignment != 0;
      }
      for (const Temporary& tmp : memory.temporaries) {
        misaligned |= frame.bases[tmp.alloc] % kAlignment != 0;
      }
      if (run && !misaligned) {
        patch_and_replay(frame, python_replay);
      }
    };
    try {
      if (scheduled) {
        // Prevent another thread from reusing or reclaiming scheduled frees
        // until the graph has been enqueued on their stream.
        using c10::cuda::CUDACachingAllocator::GraphReplayAccess;
        GraphReplayAccess::withDeviceAllocatorLock(
            device_, allocate_and_launch);
      } else {
        allocate_and_launch();
      }
    } catch (const MemoryKindMismatch&) {
      if (!ran && !took) {
        return Outcome::MemoryKind;
      }
      PyErr_SetString(
          disagreement_.ptr(),
          ran ? "cudagraph_runtime: a memcpy node of a later step refused its operand's kind of memory"
              : "cudagraph_runtime: a memcpy node refused its operand's kind of memory after the replay freed a boxed argument");
      throw py::error_already_set();
    }
    if (misaligned) {
      // a step that took arguments cannot hand the call back
      if (!ran && !took) {
        return Outcome::Misaligned;
      }
      PyErr_Format(
          disagreement_.ptr(),
          "an allocation that is not %lld-byte aligned",
          static_cast<long long>(kAlignment));
      throw py::error_already_set();
    }
    if (i < steps_.size()) {
      if (!run) {
        run_eager(eager_[steps_[i].eager], args, frame);
      }
      ran = true;
    }
    // the buffer's bytes are freed after the run's graph is queued, so
    // stream-ordered after every kernel that uses them
    scratch.reset();
    freed.clear();
    for (int64_t b : memory.drops) {
      frame.tensors[b].reset();
    }
    if (frame.owned && !memory.arguments.empty()) {
      for (int64_t a : memory.arguments) {
        PyObject* arg = PyTuple_GET_ITEM(frame.owned, a);
        PyTuple_SET_ITEM(frame.owned, a, Py_NewRef(Py_None));
        Py_DECREF(arg);
      }
    }
  }
  *result = outputs(args, frame);
  return Outcome::Hit;
}

py::tuple HostTraceVariant::call_py(py::handle args) {
  TORCH_CHECK_TYPE(PyTuple_Check(args.ptr()), "args must be a tuple");
  PyObject* const* inputs = &PyTuple_GET_ITEM(args.ptr(), 0);
  const auto count = static_cast<size_t>(PyTuple_GET_SIZE(args.ptr()));
  Frame frame;
  if (!evaluate(inputs, count, frame)) {
    return py::make_tuple(static_cast<int64_t>(Outcome::Miss), py::none());
  }
  PyObject* result = nullptr;
  const Outcome outcome = commit(frame, &result);
  return py::make_tuple(
      static_cast<int64_t>(outcome),
      result ? py::reinterpret_steal<py::object>(result) : py::none());
}

py::tuple HostTraceVariant::call_boxed_py(py::list args) {
  py::object owned =
      py::reinterpret_steal<py::object>(PyList_AsTuple(args.ptr()));
  if (!owned) {
    throw py::error_already_set();
  }
  PyObject* const* inputs = &PyTuple_GET_ITEM(owned.ptr(), 0);
  const auto count = static_cast<size_t>(PyTuple_GET_SIZE(owned.ptr()));
  Frame frame;
  if (!evaluate(inputs, count, frame)) {
    return py::make_tuple(static_cast<int64_t>(Outcome::Miss), py::none());
  }
  if (PyList_SetSlice(args.ptr(), 0, static_cast<Py_ssize_t>(count), nullptr) <
      0) {
    throw py::error_already_set();
  }
  frame.owned = owned.ptr();
  PyObject* result = nullptr;
  const Outcome outcome = commit(frame, &result);
  if (outcome != Outcome::Hit &&
      PyList_SetSlice(args.ptr(), 0, 0, owned.ptr()) < 0) {
    throw py::error_already_set();
  }
  return py::make_tuple(
      static_cast<int64_t>(outcome),
      result ? py::reinterpret_steal<py::object>(result) : py::none());
}

} // namespace torch::cuda::graph_runtime
#endif

namespace torch::cuda {
void initCUDAGraphRuntimeBindings(PyObject* module) {
#if !defined(USE_ROCM)
  using namespace graph_runtime;
  auto m = py::handle(module).cast<py::module>();
  py::class_<HostTraceVariant>(m, "_HostTraceVariant")
      .def(py::init<py::handle>(), py::arg("spec"))
      .def("call", &HostTraceVariant::call_py, py::arg("args"))
      .def("call_boxed", &HostTraceVariant::call_boxed_py, py::arg("args"));
  m.def("_host_trace_buffered_runs", [] { return buffered_runs; });
#endif
}
} // namespace torch::cuda
