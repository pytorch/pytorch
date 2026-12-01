#pragma once

namespace at::mkl {

// Serially initializes oneMKL VML kernel dispatch. Must run before VML functions
// are called concurrently from multiple threads; cheap after the first call.
void init_vml_dispatch();

} // namespace at::mkl
