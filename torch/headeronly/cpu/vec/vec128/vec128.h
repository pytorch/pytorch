#pragma once
// ARM NEON uses 128-bit vector registers.

#include <torch/headeronly/cpu/vec/intrinsics.h>

#ifdef __aarch64__
#if !defined(CPU_CAPABILITY_SVE256)
#include <torch/headeronly/cpu/vec/vec128/vec128_bfloat16_neon.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_double_neon.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_float_neon.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_half_neon.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_int_aarch64.h>
#include <torch/headeronly/cpu/vec/vec128/vec128_uint_aarch64.h>

#include <torch/headeronly/cpu/vec/vec128/vec128_cast_neon.h>
#endif

#include <torch/headeronly/cpu/vec/vec128/vec128_convert.h>
#endif

#if defined(CPU_CAPABILITY_ZVECTOR)
// clang-format off
#include <torch/headeronly/cpu/vec/vec128/zarch/vec128_zarch.h>
// clang-format on
#endif
