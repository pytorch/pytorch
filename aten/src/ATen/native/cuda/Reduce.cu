#define TORCH_ASSERT_NO_OPERATORS
#include <ATen/native/cuda/Reduce.cuh>
#include <c10/util/ArrayRef.h>

#include <iostream>


namespace at::native {

// Not an operator<<, which would be ambiguous with the one in cutlass/core_io.h.
static void print_dim3(std::ostream& out, dim3 dim) {
  if (dim.y == 1 && dim.z == 1) {
    out << dim.x;
  } else {
    out << '[' << dim.x << ',' << dim.y << ',' << dim.z << ']';
  }
}

std::ostream& operator<<(std::ostream& out, const ReduceConfig& config) {
  out << "ReduceConfig(";
  out << "element_size_bytes=" << config.element_size_bytes << ", ";
  out << "num_inputs=" << config.num_inputs << ", ";
  out << "num_outputs=" << config.num_outputs << ", ";
  out << "step_input=" << config.step_input << ", ";
  out << "step_output=" << config.step_output << ", ";
  out << "ctas_per_output=" << config.ctas_per_output << ", ";
  out << "input_mult=[";
  for (int i = 0; i < 3; i++) {
    if (i != 0) {
      out << ',';
    }
    out << config.input_mult[i];
  }
  out << "], ";
  out << "output_mult=[";
  for (int i = 0; i < 2; i++) {
    if (i != 0) {
      out << ',';
    }
    out << config.output_mult[i];
  }
  out << "], ";
  out << "vectorize_input=" << config.vectorize_input << ", ";
  out << "output_vec_size=" << config.output_vec_size << ", ";
  out << "block_width=" << config.block_width << ", ";
  out << "block_height=" << config.block_height << ", ";
  out << "num_threads=" << config.num_threads << ", ";
  out << "values_per_thread=" << config.values_per_thread() << ", ";
  out << "block=";
  print_dim3(out, config.block());
  out << ", grid=";
  print_dim3(out, config.grid());
  out << ", ";
  out << "global_memory_size=" << config.global_memory_size();
  out << ')';
  return out;
}

}  // namespace at::native
