#include <torch/csrc/cuda/graph_runtime/Variant.h>

#if !defined(USE_ROCM)
#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/driver_api.h>
#include <c10/util/safe_numerics.h>
#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/utils/object_ptr.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace torch::cuda::graph_runtime {

void raise_dynamic_smem_limit(CUfunction f, unsigned int bytes) {
  if (bytes == 0) {
    return;
  }
  auto* driver = c10::cuda::DriverAPI::get();
  int limit = 0;
  C10_CUDA_DRIVER_CHECK(driver->cuFuncGetAttribute_(
      &limit, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, f));
  if (static_cast<int64_t>(bytes) > limit) {
    C10_CUDA_DRIVER_CHECK(driver->cuFuncSetAttribute_(
        f,
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        static_cast<int>(bytes)));
  }
}

int64_t HostTraceVariant::field_value(
    const Field& f,
    const int64_t* v,
    const int64_t* bases) const {
  int64_t x = v[f.row];
  TORCH_CHECK_VALUE(
      !c10::add_overflows(x, f.delta, &x) &&
          (f.base < 0 || !c10::add_overflows(bases[f.base], x, &x)),
      "cudagraph_runtime: a value outside int64");
  return x;
}

void HostTraceVariant::pack(
    const KernelRow& k,
    const int64_t* v,
    const int64_t* bases,
    uint8_t* image) const {
  for (size_t i = 0; i < k.field_count; ++i) {
    const Field& f = k.fields[i];
    const int64_t x = field_value(f, v, bases);
    uint8_t* at = image + k.param_offsets[f.param] + f.offset;
    if (f.pointer) {
      TORCH_CHECK_VALUE(x >= 0, "cudagraph_runtime: a negative pointer ", x);
      if (f.width == 4) {
        const auto y = static_cast<uint32_t>(x);
        std::memcpy(at, &y, sizeof(y));
      } else {
        std::memcpy(at, &x, sizeof(x));
      }
    } else if (f.width == 1) {
      TORCH_CHECK_VALUE(
          x >= std::numeric_limits<int8_t>::min() &&
              x <= std::numeric_limits<int8_t>::max(),
          "cudagraph_runtime: ",
          x,
          " is not a 1-byte field's");
      const auto y = static_cast<int8_t>(x);
      std::memcpy(at, &y, sizeof(y));
    } else if (f.width == 2) {
      TORCH_CHECK_VALUE(
          x >= std::numeric_limits<int16_t>::min() &&
              x <= std::numeric_limits<int16_t>::max(),
          "cudagraph_runtime: ",
          x,
          " is not a 2-byte field's");
      const auto y = static_cast<int16_t>(x);
      std::memcpy(at, &y, sizeof(y));
    } else if (f.width == 4) {
      TORCH_CHECK_VALUE(
          x >= std::numeric_limits<int32_t>::min() &&
              x <= std::numeric_limits<int32_t>::max(),
          "cudagraph_runtime: ",
          x,
          " is not a 4-byte field's");
      const auto y = static_cast<int32_t>(x);
      std::memcpy(at, &y, sizeof(y));
    } else {
      std::memcpy(at, &x, sizeof(x));
    }
  }
}

std::array<int64_t, 4> HostTraceVariant::memset_shape(
    const MemsetRow& m,
    const int64_t* v,
    const int64_t* bases) const {
  const int64_t address = field_value(m.dst, v, bases);
  return {address, v[m.shape_rows[0]], v[m.shape_rows[1]], v[m.shape_rows[2]]};
}

std::array<int64_t, 3> HostTraceVariant::memcpy_shape(
    const MemcpyRow& m,
    const int64_t* v,
    const int64_t* bases) const {
  return {
      field_value(m.dst, v, bases),
      field_value(m.src, v, bases),
      v[m.bytes_row]};
}

namespace {

// (key, record) pairs as CSR over n keys
void to_csr(
    std::vector<std::pair<uint32_t, uint32_t>>& pairs,
    size_t n,
    std::vector<uint32_t>& first,
    std::vector<uint32_t>& records) {
  std::sort(pairs.begin(), pairs.end());
  pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
  first.assign(n + 1, 0);
  records.resize(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    ++first[pairs[i].first + 1];
    records[i] = pairs[i].second;
  }
  for (size_t i = 0; i < n; ++i) {
    first[i + 1] += first[i];
  }
}

} // namespace

void HostTraceVariant::index_users() {
  std::vector<std::pair<uint32_t, uint32_t>> rows, bases;
  always_.resize(records_.size());
  for (uint32_t i = 0; i < records_.size(); ++i) {
    const Record& r = records_[i];
    auto add_row = [&](int64_t row) { rows.emplace_back(row, i); };
    auto add_field = [&](const Field& field) {
      add_row(field.row);
      if (field.base >= 0) {
        bases.emplace_back(field.base, i);
      }
    };
    if (r.kind == Kind::Kernel) {
      for (size_t j = 0; j < r.kernel.field_count; ++j) {
        add_field(r.kernel.fields[j]);
      }
      for (int64_t row : r.kernel.dim_rows) {
        add_row(row);
      }
    } else if (r.kind == Kind::Memset) {
      add_field(r.memset.dst);
      for (int64_t row : r.memset.shape_rows) {
        add_row(row);
      }
    } else {
      add_field(r.copy.dst);
      add_field(r.copy.src);
      add_row(r.copy.bytes_row);
      // Host pointers can use new staging storage on every launch.
      always_[i] = r.copy.kind != cudaMemcpyDeviceToDevice;
    }
  }
  to_csr(rows, program_.num_rows(), users_.row_first, users_.row_records);
  to_csr(bases, base_count_, users_.base_first, users_.base_records);
  for (uint32_t row = 0; row < program_.num_rows(); ++row) {
    if (users_.row_first[row] != users_.row_first[row + 1]) {
      users_.rows.push_back(row);
    }
  }
  for (uint32_t base = 0; base < base_count_; ++base) {
    if (users_.base_first[base] != users_.base_first[base + 1]) {
      users_.bases.push_back(base);
    }
  }
  dirty_.assign(records_.size(), 1);
  seen_values_.resize(program_.num_rows());
  seen_bases_.resize(base_count_);
}

void HostTraceVariant::mark(
    const std::vector<uint32_t>& first,
    const std::vector<uint32_t>& records,
    size_t i) {
  for (uint32_t k = first[i]; k < first[i + 1]; ++k) {
    dirty_[records[k]] = 1;
  }
}

void HostTraceVariant::mark_dirty(const Frame& frame) {
  for (uint32_t row : users_.rows) {
    if (frame.values[row] != seen_values_[row]) {
      seen_values_[row] = frame.values[row];
      mark(users_.row_first, users_.row_records, row);
    }
  }
  for (uint32_t base : users_.bases) {
    if (frame.bases[base] != seen_bases_[base]) {
      seen_bases_[base] = frame.bases[base];
      mark(users_.base_first, users_.base_records, base);
    }
  }
}

void HostTraceVariant::check_executable() const {
  TORCH_CHECK(
      native_->has_graph_exec() &&
          reinterpret_cast<CUgraphExec>(native_->raw_cuda_graph_exec()) ==
              exec_,
      "cudagraph_runtime: a replay's graph was reset or re-instantiated");
}

bool HostTraceVariant::preflight_argument_copies(const Frame& frame) {
  const int64_t* v = frame.values.data();
  for (size_t i = 0; i < records_.size(); ++i) {
    Record& r = records_[i];
    HeldParams& h = held_[i];
    if (r.kind != Kind::Memcpy) {
      continue;
    }
    // an argument's address is its row's value; another operand keeps the
    // node's (an allocation of the caching allocator's)
    std::array<int64_t, 3> held = h.copy;
    bool moved = false;
    for (const auto& [f, k] :
         {std::pair{&r.copy.dst, 0}, std::pair{&r.copy.src, 1}}) {
      if (f->base < 0) {
        const int64_t x = field_value(*f, v, nullptr);
        moved |= x != held[k];
        held[k] = x;
      }
    }
    if (!moved) {
      continue;
    }
    const cudaError_t set = cudaGraphExecMemcpyNodeSetParams1D(
        reinterpret_cast<cudaGraphExec_t>(exec_),
        reinterpret_cast<cudaGraphNode_t>(r.node),
        reinterpret_cast<void*>(held[0]),
        reinterpret_cast<const void*>(held[1]),
        static_cast<size_t>(held[2]),
        r.copy.kind);
    if (set == cudaErrorInvalidValue) {
      (void)cudaGetLastError();
      return false;
    }
    C10_CUDA_CHECK(set);
    h.copy = held;
  }
  return true;
}

void HostTraceVariant::patch_and_replay(Frame& frame, bool python_replay) {
  const int64_t* v = frame.values.data();
  const int64_t* bases = frame.bases.data();
  auto* driver = c10::cuda::DriverAPI::get();
  check_executable();
  mark_dirty(frame);
  frame.indirect_hosts.resize(indirects_.size());
  for (size_t i = 0; i < indirects_.size(); ++i) {
    const IndirectCopy& copy = indirects_[i];
    auto& host = frame.indirect_hosts[i];
    host = at::getHostAllocator(at::kCUDA)->allocate(copy.image.size());
    auto* image = static_cast<uint8_t*>(host.get());
    std::copy(copy.image.begin(), copy.image.end(), image);
    for (const Field& field : copy.fields) {
      const int64_t value = field_value(field, v, bases);
      TORCH_CHECK_VALUE(value >= 0, "an indirect pointer is negative");
      std::memcpy(image + field.offset, &value, sizeof(value));
    }
    // A fresh block per invocation lets the CPU enqueue replays while earlier
    // graphs still read their host sources. The allocator records on free.
    at::getHostAllocator(at::kCUDA)->record_event(
        host.get(),
        host.get_context(),
        at::cuda::getCurrentCUDAStream(device_));
    if (copy.record >= 0) {
      continue;
    }
    for (size_t field = 0; field < copy.fields.size();) {
      const size_t begin = copy.fields[field++].offset;
      size_t end = begin + sizeof(int64_t);
      while (field < copy.fields.size() && copy.fields[field].offset == end) {
        ++field;
        end += sizeof(int64_t);
      }
      // External workspace counters and other non-pointer bytes stay intact.
      C10_CUDA_CHECK(cudaMemcpyAsync(
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          reinterpret_cast<void*>(copy.destination + begin),
          image + begin,
          end - begin,
          cudaMemcpyHostToDevice,
          at::cuda::getCurrentCUDAStream(device_)));
    }
  }
  auto patch = [&](Record& r, HeldParams& h) {
    if (r.kind == Kind::Memset) {
      const MemsetRow& m = r.memset;
      const std::array<int64_t, 4> held = memset_shape(m, v, bases);
      // a node holds its destination's address, not the allocation there
      // (probe_memset_alloc.py: after a free and reallocation, or a VMM remap,
      // at the address, the unchanged node writes the new memory)
      if (h.initialized && held == h.memset) {
        return;
      }
      h.initialized = false;
      for (size_t k = 1; k < 4; ++k) {
        TORCH_CHECK_VALUE(
            held[k] >= 0, "cudagraph_runtime: a memset of ", held[k]);
      }
      cudaMemsetParams params{};
      params.dst = reinterpret_cast<void*>(held[0]);
      params.value = m.value;
      params.elementSize = m.element_size;
      params.width = static_cast<size_t>(held[1]);
      params.height = static_cast<size_t>(held[2]);
      params.pitch = static_cast<size_t>(held[3]);
      C10_CUDA_CHECK(cudaGraphExecMemsetNodeSetParams(
          reinterpret_cast<cudaGraphExec_t>(exec_),
          reinterpret_cast<cudaGraphNode_t>(r.node),
          &params));
      h.memset = held;
      h.initialized = true;
      return;
    }
    if (r.kind == Kind::Memcpy) {
      const MemcpyRow& m = r.copy;
      std::array<int64_t, 3> held = memcpy_shape(m, v, bases);
      if (m.indirect >= 0) {
        held[1] =
            reinterpret_cast<int64_t>(frame.indirect_hosts[m.indirect].get());
      }
      // a device node holds its operands' addresses; a host one is set every
      // replay (index_users)
      if (h.initialized && held == h.copy &&
          m.kind == cudaMemcpyDeviceToDevice) {
        return;
      }
      h.initialized = false;
      TORCH_CHECK_VALUE(
          held[2] > 0, "cudagraph_runtime: a memcpy of ", held[2], " bytes");
      const cudaError_t set = cudaGraphExecMemcpyNodeSetParams1D(
          reinterpret_cast<cudaGraphExec_t>(exec_),
          reinterpret_cast<cudaGraphNode_t>(r.node),
          reinterpret_cast<void*>(held[0]),
          reinterpret_cast<const void*>(held[1]),
          static_cast<size_t>(held[2]),
          m.kind);
      if (set == cudaErrorInvalidValue) {
        // an operand of the other kind of memory: the node is unchanged
        (void)cudaGetLastError();
        // @allow-raw-throw: commit handles this typed pre-launch decline.
        throw MemoryKindMismatch{};
      }
      C10_CUDA_CHECK(set);
      h.copy = held;
      h.initialized = true;
      return;
    }
    KernelRow& k = r.kernel;
    pack(k, v, bases, k.image);
    std::array<int64_t, 7> dims{};
    for (size_t i = 0; i < dims.size(); ++i) {
      dims[i] = v[k.dim_rows[i]];
    }
    if (h.initialized && dims == h.dims && h.image.size() == k.nbytes &&
        (k.nbytes == 0 ||
         std::memcmp(k.image, h.image.data(), k.nbytes) == 0)) {
      return;
    }
    // a patch cut short leaves the node unknown, never stale
    h.initialized = false;
    for (int64_t d : dims) {
      TORCH_CHECK_VALUE(
          d >= 0 && d <= std::numeric_limits<unsigned int>::max(),
          "cudagraph_runtime: a launch dimension of ",
          d);
    }
    k.params.gridDimX = static_cast<unsigned int>(dims[0]);
    k.params.gridDimY = static_cast<unsigned int>(dims[1]);
    k.params.gridDimZ = static_cast<unsigned int>(dims[2]);
    k.params.blockDimX = static_cast<unsigned int>(dims[3]);
    k.params.blockDimY = static_cast<unsigned int>(dims[4]);
    k.params.blockDimZ = static_cast<unsigned int>(dims[5]);
    k.params.sharedMemBytes = static_cast<unsigned int>(dims[6]);
    raise_dynamic_smem_limit(k.params.func, k.params.sharedMemBytes);
    C10_CUDA_DRIVER_CHECK(
        driver->cuGraphExecKernelNodeSetParams_(exec_, r.node, &k.params));
    if (k.nbytes != 0) {
      h.image.assign(k.image, k.image + k.nbytes);
    }
    h.dims = dims;
    h.initialized = true;
  };
  if (!uploaded_) {
    C10_CUDA_CHECK(cudaGraphUpload(
        reinterpret_cast<cudaGraphExec_t>(exec_),
        at::cuda::getCurrentCUDAStream(device_)));
    uploaded_ = true;
  }
  for (size_t i = 0; i < records_.size(); ++i) {
    if (dirty_[i]) {
      patch(records_[i], held_[i]);
      dirty_[i] = always_[i];
    }
  }
  // as eager's non_blocking copy_, at every replay whether or not its node
  // was set: the pinned block a host memcpy reads or writes is not reused
  // before the work queued on this stream (the replay) completes
  for (size_t i : host_copies_) {
    const Record& r = records_[i];
    if (r.copy.indirect >= 0) {
      continue;
    }
    const int64_t a = r.copy.host_arg;
    TORCH_CHECK(
        a >= 0 && static_cast<size_t>(a) < frame.count &&
            THPVariable_Check(frame.args[a]),
        "cudagraph_runtime: a memcpy's host argument is not a tensor");
    const std::array<int64_t, 3> held = memcpy_shape(r.copy, v, bases);
    void* ptr = reinterpret_cast<void*>(
        held[r.copy.kind == cudaMemcpyHostToDevice ? 1 : 0]);
    void* ctx =
        THPVariable_Unpack(frame.args[a]).storage().data_ptr().get_context();
    at::getHostAllocator(at::kCUDA)->record_event(
        ptr, ctx, at::cuda::getCurrentCUDAStream(device_));
  }
  if (python_replay) {
    if (PyErr_Occurred()) {
      throw py::error_already_set();
    }
    // the Python wrapper runs the hooks, the liveness check and the replay
    // stream's record for synchronize_before_release
    THPObjectPtr r(PyObject_CallMethod(graph_.ptr(), "replay", nullptr));
    if (!r) {
      throw py::error_already_set();
    }
  } else {
    native_->replay();
  }
}

} // namespace torch::cuda::graph_runtime
#endif
