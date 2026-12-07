#ifndef TORCH_STABLE_BOXED_KERNEL_H
#define TORCH_STABLE_BOXED_KERNEL_H

#include <stdint.h>

#define TORCH_BOXED_CONCRETE 0u
#define TORCH_BOXED_SYMBOLIC 1u

// modes contains inputs followed by outputs, one byte per schema slot.
// Each byte applies recursively through optional/list to the scalar family:
// 0 is concrete numeric transport, 1 is symbolic (currently owning SymInt only).
// Non-scalars require 0. Callback types/container shapes must conform to schema.
// Descriptor/modes are borrowed for registration and copied by the runtime;
// callback code must outlive registration. The callback consumes owning inputs
// and writes owning returns in schema order from stack[0], using the runtime's
// max(num_inputs, num_outputs)-slot buffer. Counts are not versions.
typedef struct TorchBoxedKernelDescriptor {
  void (*fn)(uint64_t*, uint64_t, uint64_t);
  uint64_t num_inputs;
  uint64_t num_outputs;
  const uint8_t* modes;
} TorchBoxedKernelDescriptor;

#endif // TORCH_STABLE_BOXED_KERNEL_H
