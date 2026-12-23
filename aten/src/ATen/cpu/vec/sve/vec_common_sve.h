#pragma once

#include <torch/headeronly/cpu/vec/sve/vec_common_sve.h>

#if defined(CPU_CAPABILITY_SVE256)
#include <ATen/cpu/vec/sve/vec_qint.h>
#endif
