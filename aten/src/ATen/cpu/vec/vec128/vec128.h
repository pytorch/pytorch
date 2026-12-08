#pragma once

#if defined(__aarch64__) || defined(CPU_CAPABILITY_ZVECTOR)
#include <ATen/cpu/vec/vec_base.h>
#endif

#if defined(CPU_CAPABILITY_ZVECTOR)
#include <ATen/cpu/vec/vec128/zarch/vec128_zarch.h>
#endif

#include <torch/headeronly/cpu/vec/vec128/vec128.h>
