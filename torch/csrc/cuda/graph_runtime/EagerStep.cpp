#include <torch/csrc/cuda/graph_runtime/Variant.h>

#if !defined(USE_ROCM)
#include <ATen/core/TorchDispatchUtils.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/EmptyTensor.h>
#include <ATen/ops/as_strided_native.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/autograd/VariableTypeUtils.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/utils/python_numbers.h>

#include <algorithm>

namespace torch::cuda::graph_runtime {

int64_t buffered_runs = 0;

// The caching allocator's block granularity.
constexpr int64_t kBlock = 512;

const at::Tensor& HostTraceVariant::base_tensor(
    const BaseRef& ref,
    PyObject* const* args,
    const Frame& frame) const {
  if (ref.argument) {
    TORCH_CHECK_VALUE(
        static_cast<size_t>(ref.index) < frame.count &&
            THPVariable_Check(args[ref.index]),
        "cudagraph_runtime: argument ",
        ref.index,
        " is not a tensor");
    return THPVariable_Unpack(args[ref.index]);
  }
  const at::Tensor& t = frame.tensors[ref.index];
  if (!t.defined()) {
    PyErr_Format(
        PyExc_AssertionError,
        "cudagraph_runtime: base %lld is not held",
        ref.index);
    throw py::error_already_set();
  }
  return t;
}

at::Tensor HostTraceVariant::view(
    const View& v,
    PyObject* const* args,
    const Frame& frame,
    const int64_t* values) const {
  c10::SmallVector<int64_t, 8> sizes, strides;
  for (int64_t r : v.sizes) {
    sizes.push_back(values[r]);
  }
  for (int64_t r : v.strides) {
    strides.push_back(values[r]);
  }
  const at::Tensor& base = base_tensor(v.base, args, frame);
  if (!v.dtype) {
    // What the dispatcher's as_strided does for a base without autograd meta
    // (no grad, no forward grad, not a view), minus the dispatch.
    const auto tls = c10::impl::tls_local_dispatch_key_set();
    const bool direct = !torch::autograd::impl::get_autograd_meta(base) &&
        base.key_set().has(c10::DispatchKey::CUDA) &&
        base.key_set().has(c10::DispatchKey::ADInplaceOrView) &&
        c10::default_included_set.isSupersetOf(tls.included_) &&
        !tls.excluded_.has(c10::DispatchKey::ADInplaceOrView) &&
        !base.is_conj() && !base.is_neg() &&
        !at::impl::tensor_has_dispatch(base) &&
        !c10::impl::dispatch_mode_enabled() &&
        !c10::AutogradState::get_tls_state().get_view_replay_enabled() &&
        !at::hasCallbacks();
    if (!direct) {
      return base.as_strided(sizes, strides, values[v.offset]);
    }
    using torch::autograd::CreationMeta;
    return torch::autograd::as_view(
        base,
        at::native::as_strided_tensorimpl(
            base, sizes, strides, values[v.offset]),
        /*is_bw_differentiable=*/true,
        /*is_fw_differentiable=*/true,
        nullptr,
        nullptr,
        c10::InferenceMode::is_enabled()
            ? CreationMeta::INFERENCE_MODE
            : (at::GradMode::is_enabled() ? CreationMeta::DEFAULT
                                          : CreationMeta::NO_GRAD_MODE));
  }
  // another dtype over the base's storage, as view_as_complex's alias
  at::Tensor t = at::detail::make_tensor<c10::TensorImpl>(
      c10::Storage(base.storage()),
      base.key_set(),
      c10::scalarTypeToTypeMeta(*v.dtype));
  t.unsafeGetTensorImpl()->set_sizes_and_strides(
      sizes, strides, values[v.offset]);
  return t;
}

int64_t HostTraceVariant::alloc_bytes(int64_t k, const Frame& frame) const {
  return frame.values[allocations_[k].nbytes];
}

void HostTraceVariant::allocate_tensor(int64_t k, Frame& frame) const {
  const int64_t* v = frame.values.data();
  const Allocation& a = allocations_[k];
  c10::SmallVector<int64_t, 8> sizes, strides;
  for (int64_t r : a.sizes) {
    sizes.push_back(v[r]);
  }
  for (int64_t r : a.strides) {
    strides.push_back(v[r]);
  }
  // Initialization is already captured. A prelaunch fill could overwrite
  // donated input bytes before the graph reads them.
  at::Tensor t = at::detail::empty_strided_cuda(
      sizes,
      strides,
      a.dtype,
      at::kStrided,
      at::Device(at::kCUDA, device_),
      std::nullopt);
  frame.bases[k] = reinterpret_cast<int64_t>(t.data_ptr());
  frame.tensors[k] = std::move(t);
}

at::Tensor HostTraceVariant::allocate(
    const StepMemory& memory,
    bool replay,
    Frame& frame,
    std::unique_lock<std::recursive_mutex>& hold,
    c10::SmallVector<c10::Storage, 4>& freed) const {
  auto* allocator = at::cuda::getCUDADeviceAllocator();
  // Eager order frees a temporary before its run's graph is queued, so the
  // allocator stays locked until the launch: another thread's allocation on
  // the stream would take a freed temporary's bytes and queue its kernels
  // ahead of the graph. A segment released meanwhile (our own allocation's
  // OOM retry or garbage collection) may have taken them too, and replay
  // hooks run Python before the launch: then the temporaries go in a run
  // buffer while output tensors keep their scheduled addresses.
  if (memory.order.empty() || (replay && observed())) {
    for (int64_t k : memory.tensors) {
      allocate_tensor(k, frame);
    }
    return run_buffer(memory, frame);
  }
  hold = c10::cuda::CUDACachingAllocator::lockDeviceAllocator(device_);
  const size_t releases =
      c10::cuda::CUDACachingAllocator::getSegmentReleaseCount();
  c10::SmallVector<c10::DataPtr, 16> blocks;
  blocks.resize(memory.temporaries.size());
  bool dropped_argument = false;
  for (const Event& e : memory.order) {
    if (e.op == Op::Tensor) {
      allocate_tensor(e.alloc, frame);
    } else if (e.op == Op::Temporary) {
      blocks[e.block] = allocator->allocate(alloc_bytes(e.alloc, frame));
      frame.bases[e.alloc] = reinterpret_cast<int64_t>(blocks[e.block].get());
    } else if (e.op == Op::Argument) {
      // A fallback buffer can need these bytes before the input's last GPU
      // read. Once reclamation requires that fallback, retain the inputs.
      if (e.block < freed.size() && freed[e.block] &&
          c10::cuda::CUDACachingAllocator::getSegmentReleaseCount() ==
              releases) {
        dropped_argument = true;
        freed[e.block] = c10::Storage();
      }
    } else {
      blocks[e.block].clear();
    }
  }
  const size_t now = c10::cuda::CUDACachingAllocator::getSegmentReleaseCount();
  // the run's launches before an argument's free read its bytes, which a
  // released segment no longer holds; a temporary's are the run's own
  if (dropped_argument && now != releases) {
    PyErr_SetString(
        disagreement_.ptr(),
        "cudagraph_runtime: the allocator released a cached segment (an OOM retry) after the replay freed an argument at its last launch, before the run's graph was queued");
    throw py::error_already_set();
  }
  if (now == releases) {
    return at::Tensor();
  }
  ++buffered_runs;
  return run_buffer(memory, frame);
}

at::Tensor HostTraceVariant::run_buffer(const StepMemory& memory, Frame& frame)
    const {
  if (memory.temporaries.empty()) {
    return at::Tensor();
  }
  // Each temporary takes the lowest gap among those live at its allocation.
  struct Live {
    int64_t offset, end, last;
  };
  const size_t count = memory.temporaries.size();
  auto round_up = [](int64_t n) { return (n + kBlock - 1) / kBlock * kBlock; };
  auto rounded = [&](size_t i) {
    return round_up(alloc_bytes(memory.temporaries[i].alloc, frame));
  };
  const int64_t* v = frame.values.data();
  bool reuse = memory.placed_total >= 0;
  for (size_t k = 0; reuse && k < memory.size_rows.size(); ++k) {
    reuse = v[memory.size_rows[k]] == memory.placed_row_values[k];
  }
  if (!reuse) {
    memory.placed_total = -1;
    memory.placed_sizes.resize(count);
    for (size_t i = 0; i < count; ++i) {
      memory.placed_sizes[i] = rounded(i);
    }
    memory.placed_row_values.resize(memory.size_rows.size());
    for (size_t k = 0; k < memory.size_rows.size(); ++k) {
      memory.placed_row_values[k] = v[memory.size_rows[k]];
    }
    memory.placed_offsets.assign(count, 0);
  }
  const std::vector<int64_t>& sizes = memory.placed_sizes;
  std::vector<int64_t>& offsets = memory.placed_offsets;
  if (memory.placed_total < 0) {
    c10::SmallVector<Live, 16> live;
    auto take = [&](int64_t size, int64_t seq, int64_t last) {
      live.erase(
          std::remove_if(
              live.begin(),
              live.end(),
              [&](const Live& b) { return b.last <= seq; }),
          live.end());
      std::sort(live.begin(), live.end(), [](const Live& a, const Live& b) {
        return std::tie(a.offset, a.end, a.last) <
            std::tie(b.offset, b.end, b.last);
      });
      int64_t at = 0;
      for (const Live& b : live) {
        if (b.offset - at >= size) {
          break;
        }
        at = std::max(at, b.end);
      }
      live.push_back({at, at + size, last});
      memory.placed_total = std::max(memory.placed_total, at + size);
      return at;
    };
    for (size_t i = 0; i < count; ++i) {
      if (sizes[i]) {
        offsets[i] = take(
            sizes[i], memory.temporaries[i].seq, memory.temporaries[i].last);
      }
    }
    if (memory.placed_total < 0) {
      memory.placed_total = 0;
    }
  }
  const int64_t total = memory.placed_total;
  if (total == 0) {
    return at::Tensor();
  }
  at::Tensor scratch = at::detail::empty_cuda(
      {total},
      at::kByte,
      at::kStrided,
      at::Device(at::kCUDA, device_),
      std::nullopt,
      std::nullopt);
  const auto at = reinterpret_cast<int64_t>(scratch.data_ptr());
  for (size_t i = 0; i < count; ++i) {
    if (sizes[i]) {
      frame.bases[memory.temporaries[i].alloc] = at + offsets[i];
    }
  }
  return scratch;
}

bool HostTraceVariant::observed() const {
  // what CUDAGraph.replay does around the C++ replay
  if (PyDict_GET_SIZE(global_replay_start_hooks_.ptr()) ||
      PyDict_GET_SIZE(global_replay_end_hooks_.ptr())) {
    return true;
  }
  static PyObject* const names[] = {
      PyUnicode_InternFromString("_replay_start_hooks"),
      PyUnicode_InternFromString("_replay_end_hooks"),
      PyUnicode_InternFromString("_tracker"),
      PyUnicode_InternFromString("_retained"),
      PyUnicode_InternFromString("sync_before_fire")};
  PyObject* d = graph_dict_.ptr();
  for (int i = 0; i < 2; ++i) {
    PyObject* hooks = PyDict_GetItemWithError(d, names[i]);
    if (!hooks || !PyDict_Check(hooks) || PyDict_GET_SIZE(hooks)) {
      return true;
    }
  }
  PyObject* tracker = PyDict_GetItemWithError(d, names[2]);
  PyObject* retained = PyDict_GetItemWithError(d, names[3]);
  if (tracker != Py_None || !retained) {
    return true;
  }
  THPObjectPtr sync(PyObject_GetAttr(retained, names[4]));
  return sync.get() != Py_False;
}

void HostTraceVariant::run_eager(
    const EagerStep& step,
    PyObject* const* args,
    Frame& frame) {
  const int64_t* v = frame.values.data();
  THPObjectPtr leaves(PyList_New(static_cast<Py_ssize_t>(step.leaves.size())));
  if (!leaves) {
    throw py::error_already_set();
  }
  // a view two leaves share is one tensor, as in the trace
  c10::SmallVector<std::pair<int64_t, PyObject*>, 8> made;
  for (size_t i = 0; i < step.leaves.size(); ++i) {
    const Leaf& leaf = step.leaves[i];
    PyObject* x = nullptr;
    if (leaf.kind == LeafKind::Constant) {
      x = Py_NewRef(leaf.constant.ptr());
    } else if (leaf.kind == LeafKind::Scalar) {
      x = PyLong_FromLongLong(v[leaf.index]);
    } else {
      for (const auto& [index, obj] : made) {
        if (index == leaf.index) {
          x = Py_NewRef(obj);
          break;
        }
      }
      if (!x) {
        x = THPVariable_Wrap(view(views_[leaf.index], args, frame, v));
        if (x) {
          made.emplace_back(leaf.index, x);
        }
      }
    }
    if (!x) {
      throw py::error_already_set();
    }
    PyList_SET_ITEM(leaves.get(), static_cast<Py_ssize_t>(i), x);
  }
  // valid only during the call: released after it
  Py_ssize_t shape = static_cast<Py_ssize_t>(frame.values.size());
  Py_ssize_t stride = sizeof(int64_t);
  Py_buffer buffer{};
  buffer.buf = frame.values.data();
  buffer.len = shape * stride;
  buffer.itemsize = sizeof(int64_t);
  buffer.readonly = 1;
  buffer.ndim = 1;
  buffer.format = const_cast<char*>("q");
  buffer.shape = &shape;
  buffer.strides = &stride;
  THPObjectPtr values(PyMemoryView_FromBuffer(&buffer));
  if (!values) {
    throw py::error_already_set();
  }
  THPObjectPtr out(PyObject_CallFunctionObjArgs(
      step.run.ptr(), leaves.get(), values.get(), nullptr));
  if (!out) {
    // release the view without clobbering the step's error
    PyObject *type = nullptr, *value = nullptr, *traceback = nullptr;
    PyErr_Fetch(&type, &value, &traceback);
    Py_XDECREF(PyObject_CallMethod(values.get(), "release", nullptr));
    PyErr_Clear();
    PyErr_Restore(type, value, traceback);
    throw py::error_already_set();
  }
  THPObjectPtr released(PyObject_CallMethod(values.get(), "release", nullptr));
  if (!released) {
    throw py::error_already_set();
  }
  TORCH_CHECK_TYPE(PyTuple_Check(out.get()), "an eager step's outputs");
  for (Py_ssize_t i = 0; i < PyTuple_GET_SIZE(out.get()); ++i) {
    PyObject* pair = PyTuple_GET_ITEM(out.get(), i);
    TORCH_CHECK_TYPE(
        PyTuple_Check(pair) && PyTuple_GET_SIZE(pair) == 2 &&
            THPVariable_Check(PyTuple_GET_ITEM(pair, 1)),
        "an eager step's (root, tensor)");
    const int64_t root = THPUtils_unpackLong(PyTuple_GET_ITEM(pair, 0));
    const auto b = static_cast<size_t>(n_alloc_ + root);
    TORCH_CHECK_VALUE(root >= 0 && b < base_count_, "no eager output ", root);
    const at::Tensor& t = THPVariable_Unpack(PyTuple_GET_ITEM(pair, 1));
    frame.bases[b] = reinterpret_cast<int64_t>(t.storage().data());
    frame.tensors[b] = t;
  }
}

PyObject* HostTraceVariant::outputs(PyObject* const* args, Frame& frame) const {
  const int64_t* v = frame.values.data();
  c10::SmallVector<THPObjectPtr, 8> outs;
  for (const Output& o : outputs_) {
    PyObject* x = nullptr;
    switch (o.kind) {
      case OutputKind::Scalar:
        x = PyLong_FromLongLong(v[o.index]);
        break;
      case OutputKind::View:
        x = THPVariable_Wrap(view(views_[o.index], args, frame, v));
        break;
      case OutputKind::Base:
        x = THPVariable_Wrap(base_tensor(o.base, args, frame));
        break;
      case OutputKind::Alias:
        x = Py_NewRef(outs[o.index].get());
        break;
    }
    if (!x) {
      throw py::error_already_set();
    }
    outs.emplace_back(x);
  }
  if (result_kind_ == 0) {
    Py_RETURN_NONE;
  }
  if (result_kind_ == 1) {
    return outs[0].release();
  }
  const auto n = static_cast<Py_ssize_t>(outs.size());
  PyObject* result = result_kind_ == 2 ? PyTuple_New(n) : PyList_New(n);
  if (!result) {
    throw py::error_already_set();
  }
  for (Py_ssize_t i = 0; i < n; ++i) {
    if (result_kind_ == 2) {
      PyTuple_SET_ITEM(result, i, outs[i].release());
    } else {
      PyList_SET_ITEM(result, i, outs[i].release());
    }
  }
  return result;
}

} // namespace torch::cuda::graph_runtime
#endif
