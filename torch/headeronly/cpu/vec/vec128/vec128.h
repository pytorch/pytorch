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

#if (defined(__aarch64__) && !defined(CPU_CAPABILITY_SVE256)) || \
    defined(CPU_CAPABILITY_ZVECTOR)
// Publish the generic names after loading the backend specializations.
HIDDEN_NAMESPACE_BEGIN(torch, headeronly, vec)
using at::vec::cast;
using at::vec::clamp;
using at::vec::clamp_max;
using at::vec::clamp_min;
using at::vec::convert;
#if defined(CPU_CAPABILITY_ZVECTOR)
using at::vec::convert_float_to_int8;
using at::vec::convert_int8_to_float;
#elif !defined(C10_MOBILE)
using at::vec::convert_bfloat16_float;
using at::vec::convert_float_bfloat16;
using at::vec::convert_float_half;
using at::vec::convert_half_float;
#endif
using at::vec::convert_to_fp_of_same_size;
using at::vec::convert_to_int_of_same_size;
using at::vec::deinterleave2;
using at::vec::flip;
using at::vec::fmadd;
using at::vec::fmsub;
using at::vec::fnmadd;
using at::vec::fnmsub;
using at::vec::gather;
using at::vec::interleave2;
using at::vec::is_vec_specialized_for;
using at::vec::is_vec_specialized_for_v;
using at::vec::mask_gather;
using at::vec::maximum;
using at::vec::minimum;
using at::vec::transpose_mxn;
using at::vec::VecBool;
using at::vec::VecBoolType;
using at::vec::Vectorized;
HIDDEN_NAMESPACE_END(torch, headeronly, vec)
#endif
