#pragma once

#include <ATen/native/Math.h>
#include <c10/util/Exception.h>
// ARM NEON uses 128-bit vector registers.

#include <ATen/cpu/vec/intrinsics.h>

#include <torch/headeronly/cpu/vec/vec128/vec128.h>

#if defined(CPU_CAPABILITY_ZVECTOR)
// clang-format off
#include <ATen/cpu/vec/vec128/zarch/vec128_zarch.h>
// clang-format on
#endif
