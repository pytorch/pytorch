#pragma once

#include <c10/macros/Export.h>
#include <cstddef>

namespace at::native::torq_tile {

enum class Capability { RvvFp16, Count };

// Initialize under a stable, uniform ISA/vector policy across execution
// threads.
TORCH_API void initialize_capabilities();
TORCH_API bool is_available(Capability capability) noexcept;

} // namespace at::native::torq_tile
