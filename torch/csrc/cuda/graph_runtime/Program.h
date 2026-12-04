#pragma once

#include <torch/csrc/python_headers.h>

#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace torch {

namespace cuda::graph_runtime {
class TensorInputGuard;
}

// The integer program used for launch parameters and allocation sizes.
// Rows are checked once at construction, so
// evaluation does no bounds checks.
class CUDAGraphProgram {
 public:
  enum class Status : int32_t {
    Success = 0,
    AddOverflow = 1,
    MultiplyOverflow = 2,
    DivisionDomain = 3,
    BooleanDomain = 4,
    ShiftDomain = 5,
    FloatDomain = 6,
  };

  CUDAGraphProgram(
      const std::vector<std::pair<std::string, std::vector<int64_t>>>& rows,
      int64_t input_count);

  size_t num_rows() const {
    return rows_.size();
  }
  size_t num_leaves() const {
    return leaves_.size();
  }
  // Reads the leaves from the call's inputs; false when there are not
  // input_count inputs or an input is not of its leaves' kind.
  bool bind(PyObject* const* inputs, size_t count, int64_t* leaves) const;
  // values[i] is row i's value when this returns Status::Success.
  Status evaluate(const int64_t* leaves, int64_t* values) const;
  Status evaluate(
      const std::vector<uint32_t>& rows,
      const int64_t* leaves,
      int64_t* values) const;
  // `rows` (in order) as those row `target` reads, itself included, and the
  // rest, each in order
  void partition(
      int64_t target,
      const std::vector<uint32_t>& rows,
      std::vector<uint32_t>& reads,
      std::vector<uint32_t>& rest) const;
  // leaf i's (input, kind, dim)
  std::tuple<int64_t, int64_t, int64_t> leaf(size_t i) const {
    const Leaf& l = leaves_[i];
    return {l.input, static_cast<int64_t>(l.kind), l.dim};
  }

 private:
  enum class Op : uint8_t {
    Constant,
    Leaf,
    Add,
    Multiply,
    FloorDiv,
    CeilDiv,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    BitAnd,
    BitOr,
    BitXor,
    BitLength,
    LShift,
    F32Div,
    ToFloat,
    FSqrt,
    FDiv,
    FEq,
    FLt,
    FAdd,
    FSub,
    FMul,
    F32I,
    F32R,
    F32Add,
    F32Sub,
    F32Mul,
    F32Quot,
    F32Fma,
    Min,
    Max,
    Select,
  };
  enum class LeafKind : uint8_t { Boxed, Pointer, StorageOffset, Size, Stride };
  // operands_[first, first + count) are earlier rows; a constant's is its
  // value and a leaf's its index in leaves_
  struct Row {
    Op op;
    uint32_t first;
    uint32_t count;
  };
  struct Leaf {
    int64_t input;
    LeafKind kind;
    int64_t dim;
  };

  bool bind_leaf(
      size_t i,
      PyObject* const* inputs,
      int64_t* leaves,
      cuda::graph_runtime::TensorInputGuard& input_types) const;
  Status step(size_t i, const int64_t* leaves, int64_t* values) const;

  std::vector<Row> rows_;
  std::vector<int64_t> operands_;
  std::vector<Leaf> leaves_;
  int64_t input_count_;
};

void initCUDAGraphProgramBindings(PyObject* module);

} // namespace torch
