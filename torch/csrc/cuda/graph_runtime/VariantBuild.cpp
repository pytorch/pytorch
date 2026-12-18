#include <torch/csrc/cuda/graph_runtime/Variant.h>

#if !defined(USE_ROCM)
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/driver_api.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/jit/python/pybind_utils.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

namespace torch::cuda::graph_runtime {

namespace {

template <typename T>
std::vector<T> ints(py::handle h) {
  return h.cast<std::vector<T>>();
}

} // namespace

HostTraceVariant::HostTraceVariant(py::handle spec)
    : program_(spec.attr("program").cast<const CUDAGraphProgram&>()),
      valid_(spec.attr("valid").cast<size_t>()),
      base_count_(spec.attr("base_count").cast<size_t>()) {
  const size_t rows = program_.num_rows();
  TORCH_CHECK_VALUE(valid_ < rows, "no row ", valid_);
  auto check_rows = [&](std::vector<int64_t> r) {
    for (int64_t row : r) {
      check_row(row);
    }
    return r;
  };
  for (py::handle a : spec.attr("allocations").cast<py::tuple>()) {
    auto t = a.cast<py::tuple>();
    TORCH_CHECK_TYPE(THPDtype_Check(t[2].ptr()), "an allocation's dtype");
    allocations_.push_back(
        {check_rows(ints<int64_t>(t[0])),
         check_rows(ints<int64_t>(t[1])),
         reinterpret_cast<THPDtype*>(t[2].ptr())->scalar_type,
         check_row(t[3].cast<int64_t>())});
  }
  n_alloc_ = allocations_.size();
  TORCH_CHECK_VALUE(n_alloc_ <= base_count_, "more allocations than bases");
  graph_ = spec.attr("graph");
  graph_dict_ = graph_.attr("__dict__");
  native_ = graph_.cast<std::shared_ptr<at::cuda::CUDAGraph>>();
  exec_ = reinterpret_cast<CUgraphExec>(native_->raw_cuda_graph_exec());
  for (py::handle l : spec.attr("launches").cast<py::tuple>()) {
    auto t = l.cast<py::tuple>();
    Record r{};
    r.kind = static_cast<Kind>(t[0].cast<uint8_t>());
    r.node = reinterpret_cast<CUgraphNode>(t[1].cast<uintptr_t>());
    if (r.kind == Kind::Memset) {
      MemsetRow& m = r.memset;
      m.dst = parse_source(t[2]);
      m.value = t[3].cast<unsigned int>();
      m.element_size = check_element_size(t[4]);
      for (size_t k = 0; k < 3; ++k) {
        m.shape_rows[k] = check_row(t[5 + k].cast<int64_t>());
      }
      records_.push_back(std::move(r));
      continue;
    }
    if (r.kind == Kind::Memcpy) {
      const auto kind = static_cast<cudaMemcpyKind>(t[5].cast<int>());
      TORCH_CHECK_VALUE(
          kind == cudaMemcpyDeviceToDevice || kind == cudaMemcpyHostToDevice ||
              kind == cudaMemcpyDeviceToHost,
          "a memcpy kind");
      r.copy = {
          parse_source(t[2]),
          parse_source(t[3]),
          check_row(t[4].cast<int64_t>()),
          kind,
          t[6].cast<int64_t>(),
          -1};
      if (kind != cudaMemcpyDeviceToDevice) {
        host_copies_.push_back(records_.size());
      }
      records_.push_back(std::move(r));
      continue;
    }
    TORCH_CHECK_VALUE(r.kind == Kind::Kernel, "a record kind");
    TORCH_CHECK_NOT_IMPLEMENTED(
        c10::cuda::DriverAPI::get()->cuGraphExecKernelNodeSetParams_,
        "cudagraph_runtime: the driver lacks cuGraphExecKernelNodeSetParams");
    KernelRow& k = r.kernel;
    k.dim_rows = set_launch(k, t[2], t[3], t[4], t[5]);
    for (int64_t row : k.dim_rows) {
      check_row(row);
    }
    append_images(k, t[6], storage_);
    k.packed = t[8].cast<bool>();
    TORCH_CHECK_VALUE(
        !k.packed || k.param_sizes.size() == 1,
        "a packed kernel must have one argument buffer");
    k.first_field = fields_.size();
    for (py::handle x : t[7].cast<py::tuple>()) {
      fields_.push_back(parse_field(x, k));
    }
    k.field_count = fields_.size() - k.first_field;
    records_.push_back(std::move(r));
  }
  // Bind raw pointers only after all records and backing buffers are final.
  held_.resize(records_.size());
  for (size_t i = 0; i < records_.size(); ++i) {
    Record& r = records_[i];
    if (r.kind == Kind::Kernel) {
      bind_row(r.kernel, storage_.data(), fields_.data());
    } else if (r.kind == Kind::Memcpy) {
      cudaMemcpy3DParms p{};
      C10_CUDA_CHECK(cudaGraphMemcpyNodeGetParams(
          reinterpret_cast<cudaGraphNode_t>(r.node), &p));
      held_[i].copy = {
          reinterpret_cast<int64_t>(p.dstPtr.ptr),
          reinterpret_cast<int64_t>(p.srcPtr.ptr),
          static_cast<int64_t>(p.extent.width)};
    }
  }
  auto base_ref = [&](py::handle kind, py::handle index) -> BaseRef {
    const bool argument = kind.cast<bool>();
    const auto i = index.cast<int64_t>();
    TORCH_CHECK_VALUE(argument ? i >= 0 : check_base(i) >= 0, "no base ", i);
    return {argument, i};
  };
  for (py::handle v : spec.attr("views").cast<py::tuple>()) {
    auto t = v.cast<py::tuple>();
    std::optional<at::ScalarType> dtype;
    if (!t[5].is_none()) {
      TORCH_CHECK_TYPE(THPDtype_Check(t[5].ptr()), "a view's dtype");
      dtype = reinterpret_cast<THPDtype*>(t[5].ptr())->scalar_type;
    }
    views_.push_back(
        {base_ref(t[0], t[1]),
         check_rows(ints<int64_t>(t[2])),
         check_rows(ints<int64_t>(t[3])),
         check_row(t[4].cast<int64_t>()),
         dtype});
  }
  auto check_view = [this](int64_t i) {
    TORCH_CHECK_VALUE(
        i >= 0 && static_cast<size_t>(i) < views_.size(), "no view ", i);
    return i;
  };
  bool has_replay = false;
  for (py::handle s : spec.attr("steps").cast<py::tuple>()) {
    if (PyLong_Check(s.ptr())) {
      TORCH_CHECK_VALUE(
          !has_replay && s.cast<int64_t>() == 0, "expected one graph step");
      has_replay = true;
      steps_.push_back({true, 0});
      continue;
    }
    auto t = s.cast<py::tuple>();
    EagerStep step{py::reinterpret_borrow<py::object>(t[0]), {}};
    for (py::handle x : t[1].cast<py::tuple>()) {
      auto leaf = x.cast<py::tuple>();
      const auto kind = static_cast<LeafKind>(leaf[0].cast<uint8_t>());
      if (kind == LeafKind::Constant) {
        step.leaves.push_back(
            {kind, -1, py::reinterpret_borrow<py::object>(leaf[1])});
      } else {
        TORCH_CHECK_VALUE(
            kind == LeafKind::View || kind == LeafKind::Scalar, "a leaf kind");
        const auto i = leaf[1].cast<int64_t>();
        step.leaves.push_back(
            {kind, kind == LeafKind::View ? check_view(i) : check_row(i), {}});
      }
    }
    steps_.push_back({false, eager_.size()});
    eager_.push_back(std::move(step));
  }
  TORCH_CHECK_VALUE(has_replay, "missing graph step");
  for (py::handle m : spec.attr("memory").cast<py::tuple>()) {
    auto t = m.cast<py::tuple>();
    StepMemory memory{ints<int64_t>(t[0]), {}, ints<int64_t>(t[2])};
    memory.arguments = ints<int64_t>(t[4]);
    for (int64_t k : memory.tensors) {
      TORCH_CHECK_VALUE(
          k >= 0 && static_cast<size_t>(k) < n_alloc_, "no allocation ", k);
    }
    for (int64_t b : memory.drops) {
      check_base(b);
    }
    for (py::handle x : t[1].cast<py::tuple>()) {
      auto [k, seq, last] = x.cast<std::tuple<int64_t, int64_t, int64_t>>();
      TORCH_CHECK_VALUE(
          k >= 0 && static_cast<size_t>(k) < n_alloc_, "no allocation ", k);
      memory.temporaries.push_back({k, seq, last});
    }
    for (const Temporary& t : memory.temporaries) {
      memory.size_rows.push_back(allocations_[t.alloc].nbytes);
    }
    std::sort(memory.size_rows.begin(), memory.size_rows.end());
    memory.size_rows.erase(
        std::unique(memory.size_rows.begin(), memory.size_rows.end()),
        memory.size_rows.end());
    for (int64_t e : ints<int64_t>(t[3])) {
      if (e < 0 && -1 - e >= static_cast<int64_t>(n_alloc_)) {
        // an argument's free: -1 - n_alloc - its position
        const int64_t a = -1 - e - static_cast<int64_t>(n_alloc_);
        TORCH_CHECK_VALUE(
            std::find(memory.arguments.begin(), memory.arguments.end(), a) !=
                memory.arguments.end(),
            "an order frees argument ",
            a,
            " before its last step");
        memory.order.push_back({Op::Argument, a, memory.freed.size()});
        memory.freed.push_back(a);
        continue;
      }
      const int64_t k = e < 0 ? -1 - e : e;
      const auto tmp = std::find_if(
          memory.temporaries.begin(),
          memory.temporaries.end(),
          [&](const Temporary& x) { return x.alloc == k; });
      const bool temporary = tmp != memory.temporaries.end();
      TORCH_CHECK_VALUE(
          k >= 0 && static_cast<size_t>(k) < n_alloc_ && (e >= 0 || temporary),
          "no allocation or temporary ",
          k);
      memory.order.push_back(
          {e < 0           ? Op::Free
               : temporary ? Op::Temporary
                           : Op::Tensor,
           k,
           static_cast<size_t>(tmp - memory.temporaries.begin())});
    }
    TORCH_CHECK_VALUE(
        memory.order.empty() ||
            (memory_.size() < steps_.size() && steps_[memory_.size()].replay),
        "an allocation order for a step that is not a run");
    memory_.push_back(std::move(memory));
  }
  TORCH_CHECK_VALUE(
      memory_.size() == steps_.size() + 1, "a memory plan per step and one");
  for (py::handle o : spec.attr("outputs").cast<py::tuple>()) {
    auto t = o.cast<py::tuple>();
    const auto kind = static_cast<OutputKind>(t[0].cast<uint8_t>());
    switch (kind) {
      case OutputKind::Scalar:
        outputs_.push_back({kind, check_row(t[1].cast<int64_t>()), {}});
        break;
      case OutputKind::View:
        outputs_.push_back({kind, check_view(t[1].cast<int64_t>()), {}});
        break;
      case OutputKind::Base:
        outputs_.push_back({kind, -1, base_ref(t[1], t[2])});
        break;
      case OutputKind::Alias: {
        const auto i = t[1].cast<int64_t>();
        TORCH_CHECK_VALUE(
            i >= 0 && static_cast<size_t>(i) < outputs_.size(),
            "no output ",
            i);
        outputs_.push_back({kind, i, {}});
        break;
      }
      default:
        TORCH_CHECK_VALUE(false, "an output kind");
    }
  }
  auto slot = [this](int64_t arg) {
    const auto it =
        std::find(pair_arguments_.begin(), pair_arguments_.end(), arg);
    if (it != pair_arguments_.end()) {
      return static_cast<size_t>(it - pair_arguments_.begin());
    }
    pair_arguments_.push_back(arg);
    return pair_arguments_.size() - 1;
  };
  for (py::handle p : spec.attr("argument_pairs").cast<py::tuple>()) {
    auto [a, b] = p.cast<std::tuple<int64_t, int64_t>>();
    TORCH_CHECK_VALUE(0 <= a && a < b, "an argument pair (", a, ", ", b, ")");
    argument_pairs_.push_back({slot(a), slot(b)});
  }
  result_kind_ = spec.attr("result_kind").cast<int64_t>();
  TORCH_CHECK_VALUE(
      result_kind_ >= 0 && result_kind_ <= 3, "a result kind ", result_kind_);
  TORCH_CHECK_VALUE(
      result_kind_ != 1 || outputs_.size() == 1, "a tensor result's outputs");
  device_ = spec.attr("device").cast<c10::DeviceIndex>();
  disagreement_ = spec.attr("disagreement");
  auto hooks = spec.attr("replay_hooks").cast<py::tuple>();
  global_replay_start_hooks_ = hooks[0];
  global_replay_end_hooks_ = hooks[1];
  TORCH_CHECK_TYPE(
      PyDict_Check(global_replay_start_hooks_.ptr()) &&
          PyDict_Check(global_replay_end_hooks_.ptr()),
      "the global replay hooks");
  if (py::hasattr(spec, "indirects")) {
    for (py::handle item : spec.attr("indirects").cast<py::tuple>()) {
      const auto t = item.cast<py::tuple>();
      TORCH_CHECK_VALUE(t.size() == 5, "an indirect copy specification");
      IndirectCopy copy{
          t[0].cast<int64_t>(),
          t[1].cast<uintptr_t>(),
          t[2].cast<std::string>(),
          {},
          {}};
      TORCH_CHECK_VALUE(!copy.image.empty(), "an empty indirect copy");
      if (copy.record >= 0) {
        TORCH_CHECK_VALUE(
            static_cast<size_t>(copy.record) < records_.size(),
            "an indirect copy's record");
        Record& r = records_[copy.record];
        TORCH_CHECK_VALUE(
            r.kind == Kind::Memcpy && r.copy.kind == cudaMemcpyHostToDevice &&
                r.copy.host_arg == -1 && r.copy.indirect == -1,
            "an owned host-to-device copy");
        TORCH_CHECK_TYPE(
            THPVariable_Check(t[4].ptr()), "an indirect copy's host owner");
        copy.capture_source = THPVariable_Unpack(t[4].ptr());
        TORCH_CHECK_VALUE(
            copy.capture_source.device().is_cpu() &&
                copy.capture_source.scalar_type() == at::kByte &&
                copy.capture_source.is_contiguous() &&
                copy.capture_source.is_pinned() &&
                copy.capture_source.numel() ==
                    static_cast<int64_t>(copy.image.size()),
            "an indirect copy's pinned source");
        r.copy.indirect = static_cast<int64_t>(indirects_.size());
      } else {
        TORCH_CHECK_VALUE(
            copy.record == -1 && copy.destination != 0 && t[4].is_none(),
            "an eager indirect copy's destination");
      }
      size_t end = 0;
      for (py::handle field : t[3].cast<py::tuple>()) {
        const auto pair = field.cast<py::tuple>();
        TORCH_CHECK_VALUE(pair.size() == 2, "an indirect pointer field");
        Field f = parse_source(pair[1]);
        const size_t offset = pair[0].cast<size_t>();
        TORCH_CHECK_VALUE(
            offset >= end && offset <= copy.image.size() &&
                copy.image.size() - offset >= sizeof(int64_t) &&
                offset <= std::numeric_limits<uint32_t>::max(),
            "an indirect pointer outside its source image");
        f.offset = static_cast<uint32_t>(offset);
        end = offset + sizeof(int64_t);
        copy.fields.push_back(f);
      }
      indirects_.push_back(std::move(copy));
    }
  }
  c10::cuda::DriverAPI::get();
  std::vector<uint32_t> all(rows);
  std::iota(all.begin(), all.end(), 0);
  program_.partition(
      static_cast<int64_t>(valid_), all, valid_first_rows_, valid_other_rows_);
  index_users();
}

int64_t HostTraceVariant::check_row(int64_t row) const {
  TORCH_CHECK_VALUE(
      row >= 0 && static_cast<size_t>(row) < program_.num_rows(),
      "no row ",
      row);
  return row;
}

int64_t HostTraceVariant::check_base(int64_t base) const {
  TORCH_CHECK_VALUE(
      base >= 0 && static_cast<size_t>(base) < base_count_, "no base ", base);
  return base;
}

HostTraceVariant::Field HostTraceVariant::parse_source(
    py::handle source) const {
  auto [row, base, delta] =
      source.cast<std::tuple<int64_t, int64_t, int64_t>>();
  TORCH_CHECK_VALUE(base == -1 || check_base(base) >= 0, "no base ", base);
  return {0, 0, 8, true, check_row(row), base, delta};
}

HostTraceVariant::Field HostTraceVariant::parse_field(
    py::handle field,
    const KernelRow& k) const {
  auto t = field.cast<py::tuple>();
  TORCH_CHECK_VALUE(t.size() == 7, "a field of ", t.size(), " items");
  Field f = parse_source(py::make_tuple(t[4], t[5], t[6]));
  f.param = t[0].cast<uint32_t>();
  f.offset = t[1].cast<uint32_t>();
  const auto width = t[2].cast<int64_t>();
  f.pointer = t[3].cast<bool>();
  TORCH_CHECK_VALUE(
      (!f.pointer && (width == 1 || width == 2)) || width == 4 || width == 8,
      "a field of ",
      width,
      " bytes");
  TORCH_CHECK_VALUE(
      f.param < k.param_sizes.size() &&
          f.offset + width <= k.param_sizes[f.param],
      "a field outside its parameter");
  TORCH_CHECK_VALUE(f.pointer || f.base == -1, "a scalar field with a base");
  f.width = static_cast<uint8_t>(width);
  return f;
}

unsigned int HostTraceVariant::check_element_size(py::handle size) {
  const auto n = size.cast<unsigned int>();
  TORCH_CHECK_VALUE(
      n == 1 || n == 2 || n == 4, "a memset element of ", n, " bytes");
  return n;
}

std::array<int64_t, 7> HostTraceVariant::set_launch(
    KernelRow& k,
    py::handle function,
    py::handle block,
    py::handle smem,
    py::handle grid) {
  k.params.func = reinterpret_cast<CUfunction>(function.cast<uintptr_t>());
  const auto g = grid.cast<std::array<int64_t, 3>>();
  const auto b = block.cast<std::array<int64_t, 3>>();
  return {g[0], g[1], g[2], b[0], b[1], b[2], smem.cast<int64_t>()};
}

void HostTraceVariant::append_images(
    KernelRow& k,
    py::handle images,
    std::vector<uint8_t>& bytes) {
  k.offset = bytes.size();
  for (py::handle image : images.cast<py::tuple>()) {
    auto b = image.cast<std::string>();
    // each parameter 8-byte aligned
    bytes.resize((bytes.size() + 7) / 8 * 8);
    k.param_offsets.push_back(bytes.size() - k.offset);
    k.param_sizes.push_back(static_cast<uint32_t>(b.size()));
    bytes.insert(bytes.end(), b.begin(), b.end());
  }
  k.nbytes = bytes.size() - k.offset;
}

void HostTraceVariant::bind_row(
    KernelRow& k,
    uint8_t* image,
    const Field* fields) {
  k.image = image + k.offset;
  k.fields = fields + k.first_field;
  k.arguments.clear();
  for (size_t off : k.param_offsets) {
    k.arguments.push_back(k.image + off);
  }
  if (k.packed) {
    k.packed_size = k.param_sizes[0];
    k.extra = {
        CU_LAUNCH_PARAM_BUFFER_POINTER,
        k.image + k.param_offsets[0],
        CU_LAUNCH_PARAM_BUFFER_SIZE,
        &k.packed_size,
        CU_LAUNCH_PARAM_END};
    k.params.kernelParams = nullptr;
    k.params.extra = k.extra.data();
  } else {
    k.params.kernelParams = k.arguments.data();
    k.params.extra = nullptr;
  }
}

} // namespace torch::cuda::graph_runtime
#endif
