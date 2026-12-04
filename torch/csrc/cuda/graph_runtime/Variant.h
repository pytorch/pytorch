#pragma once

#include <torch/csrc/python_headers.h>

#if !defined(USE_ROCM)
#include <ATen/cuda/CUDAGraph.h>
#include <c10/util/SmallVector.h>
#include <cuda.h>
#include <torch/csrc/cuda/graph_runtime/Program.h>
#include <torch/csrc/utils/pybind.h>

#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#endif

namespace torch::cuda {
void initCUDAGraphRuntimeBindings(PyObject* module);
} // namespace torch::cuda

#if !defined(USE_ROCM)
namespace torch::cuda::graph_runtime {

// the trace's assumed alignment (_ALLOC_ALIGNMENT)
constexpr int64_t kAlignment = 256;

// test-only: runs whose temporaries went in a run buffer though the variant
// allocates in eager order
extern int64_t buffered_runs;
// A library sets a function's dynamic shared memory limit to its launch's
// bytes before the launch (cuDNN and cuBLASLt leave it at the last launch's),
// and the driver refuses a node set or launch above it. A replay's node set
// or launch at another key's bytes raises it the same way first.
void raise_dynamic_smem_limit(CUfunction f, unsigned int bytes);
// One call's state; a call from inside an eager step has its own
struct Frame {
  PyObject* const* args = nullptr;
  size_t count = 0;
  c10::SmallVector<int64_t, 256> values;
  // per base (allocation k, eager output n_alloc + j) while held
  c10::SmallVector<at::Tensor, 16> tensors;
  c10::SmallVector<int64_t, 16> bases;
  std::vector<c10::DataPtr> indirect_hosts;
  // the arguments' tuple when only the call holds it (call_boxed): an
  // argument is dropped after the step of its last use
  PyObject* owned = nullptr;
};

// MemoryKind: a memcpy node can only be set to operands of its capture's kind
// of memory (cudaMalloc'd or cuMem-mapped), and an argument it copies is of
// the other kind: the variant does not hold the call. No step has run
enum class Outcome : int64_t {
  Miss = 0,
  Misaligned = 1,
  Capture = 2,
  Hit = 3,
  MemoryKind = 4
};

// a memcpy node's update refused an operand of another kind of memory
struct MemoryKindMismatch {};

// A tensor an eager leaf or an output views: an argument, or a held base
struct BaseRef {
  bool argument;
  int64_t index;
};

struct View {
  BaseRef base;
  std::vector<int64_t> sizes; // rows
  std::vector<int64_t> strides; // rows
  int64_t offset; // row
  // set when the view reinterprets its base's storage (view_as_complex)
  std::optional<at::ScalarType> dtype;
};

class HostTraceVariant {
 public:
  explicit HostTraceVariant(py::handle spec);
  HostTraceVariant(const HostTraceVariant&) = delete;
  HostTraceVariant& operator=(const HostTraceVariant&) = delete;
  // Runs a validated call's steps; on a hit, *result is its return value
  Outcome commit(Frame& frame, PyObject** result);
  // (outcome, result): evaluate and commit, for the entry's slow path
  py::tuple call_py(py::handle args);
  py::tuple call_boxed_py(py::list args);

 private:
  // A value a record's node holds: row's value plus delta, plus a base's
  // address for a pointer. Opaque operands and scratch buffers are bases
  struct Field {
    uint32_t param;
    uint32_t offset; // in the parameter's image
    // 1, 2, 4 or 8; a 4-byte pointer is the address's low half
    uint8_t width;
    bool pointer;
    int64_t row;
    int64_t base; // index in the bases, or -1: the row is the whole value
    int64_t delta;
  };
  struct KernelRow {
    CUDA_KERNEL_NODE_PARAMS params; // func; grid, block, smem per call
    // grid xyz, block xyz, shared bytes
    std::array<int64_t, 7> dim_rows;
    size_t first_field; // while built, then fields
    size_t field_count;
    size_t offset; // of its images in its bytes, while built
    size_t nbytes;
    std::vector<size_t> param_offsets; // within its images
    std::vector<uint32_t> param_sizes;
    std::vector<void*> arguments; // params.kernelParams, into image
    bool packed = false;
    size_t packed_size = 0;
    std::array<void*, 5> extra{};
    const Field* fields;
    uint8_t* image; // what a patch passes the driver
  };
  struct MemsetRow {
    Field dst;
    unsigned int value;
    unsigned int element_size;
    std::array<int64_t, 3> shape_rows; // width, height, pitch
  };
  // A host-to-device
  // or device-to-host one copies from or to pinned argument host_arg
  struct MemcpyRow {
    Field dst;
    Field src;
    int64_t bytes_row;
    cudaMemcpyKind kind;
    int64_t host_arg;
    int64_t indirect;
  };
  struct IndirectCopy {
    int64_t record;
    uintptr_t destination;
    std::string image;
    std::vector<Field> fields;
    at::Tensor capture_source;
  };
  enum class Kind : uint8_t { Kernel, Memset, Memcpy };
  struct Record {
    Kind kind;
    CUgraphNode node;
    KernelRow kernel; // a kernel's
    MemsetRow memset; // a memset's
    MemcpyRow copy; // a memcpy's
  };
  struct HeldParams {
    bool initialized = false;
    std::array<int64_t, 7> dims{};
    std::vector<uint8_t> image;
    std::array<int64_t, 4> memset{};
    std::array<int64_t, 3> copy{};
  };
  struct Allocation {
    std::vector<int64_t> sizes; // rows
    std::vector<int64_t> strides; // rows
    at::ScalarType dtype;
    int64_t nbytes; // row
  };
  struct Temporary {
    int64_t alloc;
    int64_t seq;
    int64_t last; // the seq of its last use
  };
  // Argument: a boxed call's argument `alloc` (its position) is freed
  enum class Op : uint8_t { Tensor, Temporary, Free, Argument };
  struct Event {
    Op op;
    int64_t alloc;
    // a temporary's index among the step's temporaries, an argument's in
    // StepMemory::freed
    size_t block;
  };
  struct StepMemory {
    std::vector<int64_t> tensors;
    std::vector<Temporary> temporaries;
    std::vector<int64_t> drops;
    // eager order (StepMemory.order), or empty
    std::vector<Event> order;
    std::vector<int64_t> arguments;
    // the arguments `order` frees, in its order
    std::vector<int64_t> freed;
    // run_buffer's last placement: the temporaries' sizes, their offsets and
    // the total (-1: none)
    mutable std::vector<int64_t> placed_sizes;
    mutable std::vector<int64_t> placed_offsets;
    mutable int64_t placed_total = -1;
    std::vector<int64_t> size_rows;
    mutable std::vector<int64_t> placed_row_values;
  };
  enum class LeafKind : uint8_t { View, Scalar, Constant };
  struct Leaf {
    LeafKind kind;
    int64_t index; // a view's index, a scalar's row
    py::object constant;
  };
  struct EagerStep {
    py::object run;
    std::vector<Leaf> leaves;
  };
  struct Step {
    bool replay;
    size_t eager;
  };
  // Arguments pair_arguments_[a] and pair_arguments_[b], disjoint at the
  // trace, where a traced step writes one and reads the other
  // (Tape.argument_pairs)
  struct ArgumentPair {
    size_t a;
    size_t b;
  };
  enum class OutputKind : uint8_t { Scalar, View, Base, Alias };
  struct Output {
    OutputKind kind;
    int64_t index; // a scalar's row, a view's index, an alias's output
    BaseRef base;
  };

  const at::Tensor& base_tensor(
      const BaseRef& ref,
      PyObject* const* args,
      const Frame& frame) const;
  at::Tensor view(
      const View& v,
      PyObject* const* args,
      const Frame& frame,
      const int64_t* values) const;
  at::Tensor allocate(
      const StepMemory& memory,
      bool replay,
      Frame& frame,
      std::unique_lock<std::recursive_mutex>& hold,
      c10::SmallVector<c10::Storage, 4>& freed) const;
  void allocate_tensor(int64_t k, Frame& frame) const;
  int64_t alloc_bytes(int64_t k, const Frame& frame) const;
  at::Tensor run_buffer(const StepMemory& memory, Frame& frame) const;
  bool evaluate(PyObject* const* args, size_t count, Frame& frame) const;
  bool disjoint(PyObject* const* args, size_t count) const;
  int64_t check_row(int64_t row) const;
  int64_t check_base(int64_t base) const;
  // (param, offset, width, pointer, row, base, delta)
  Field parse_field(py::handle field, const KernelRow& k) const;
  // (row, base, delta)
  Field parse_source(py::handle source) const;
  static unsigned int check_element_size(py::handle size);
  static std::array<int64_t, 7> set_launch(
      KernelRow& k,
      py::handle function,
      py::handle block,
      py::handle smem,
      py::handle grid);
  static void append_images(
      KernelRow& k,
      py::handle images,
      std::vector<uint8_t>& bytes);
  static void bind_row(KernelRow& k, uint8_t* image, const Field* fields);
  int64_t field_value(const Field& f, const int64_t* v, const int64_t* bases)
      const;
  // A kernel's images at rows v and bases into image
  void pack(
      const KernelRow& k,
      const int64_t* v,
      const int64_t* bases,
      uint8_t* image) const;
  std::array<int64_t, 4> memset_shape(
      const MemsetRow& m,
      const int64_t* v,
      const int64_t* bases) const;
  std::array<int64_t, 3> memcpy_shape(
      const MemcpyRow& m,
      const int64_t* v,
      const int64_t* bases) const;
  void check_executable() const;
  void patch_and_replay(Frame& frame);
  bool preflight_argument_copies(const Frame& frame);
  void run_eager(const EagerStep& step, PyObject* const* args, Frame& frame);
  PyObject* outputs(PyObject* const* args, Frame& frame) const;
  bool observed() const;

  CUDAGraphProgram program_;
  size_t valid_;
  size_t base_count_;
  size_t n_alloc_;
  py::object graph_;
  py::object graph_dict_;
  std::shared_ptr<at::cuda::CUDAGraph> native_;
  CUgraphExec exec_;
  bool uploaded_ = false;
  std::vector<HeldParams> held_;
  std::vector<size_t> host_copies_;
  std::vector<Record> records_;
  std::vector<IndirectCopy> indirects_;
  std::vector<Field> fields_;
  std::vector<uint8_t> storage_; // the images a patch passes the driver
  std::vector<Allocation> allocations_;
  std::vector<View> views_;
  std::vector<EagerStep> eager_;
  std::vector<Step> steps_;
  std::vector<StepMemory> memory_; // per step, then after the last
  std::vector<Output> outputs_;
  std::vector<ArgumentPair> argument_pairs_;
  std::vector<size_t> pair_arguments_;
  std::vector<uint32_t> valid_first_rows_;
  std::vector<uint32_t> valid_other_rows_;
  struct Users {
    std::vector<uint32_t> row_first;
    std::vector<uint32_t> row_records;
    std::vector<uint32_t> base_first;
    std::vector<uint32_t> base_records;
    std::vector<uint32_t> rows; // the rows some record reads
    std::vector<uint32_t> bases; // the bases some record reads
  };
  void index_users();
  void mark_dirty(const Frame& frame);
  void mark(
      const std::vector<uint32_t>& first,
      const std::vector<uint32_t>& records,
      size_t i);
  Users users_;
  std::vector<uint8_t> dirty_; // per record
  std::vector<uint8_t> always_; // per record
  std::vector<int64_t> seen_values_;
  std::vector<int64_t> seen_bases_;
  int committing_ = 0;
  int64_t result_kind_; // none, tensor, tuple, list
  c10::DeviceIndex device_;
  py::object disagreement_;
  py::object global_replay_start_hooks_;
  py::object global_replay_end_hooks_;
};

} // namespace torch::cuda::graph_runtime
#endif
