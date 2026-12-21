#pragma once

#include <torch/headeronly/cpu/vec/intrinsics.h>
#include <torch/headeronly/cpu/vec/vec128/vec128.h>

#include <torch/headeronly/cpu/vec/vec_base.h>
#if !(                                                 \
    defined(__VSX__) || defined(CPU_CAPABILITY_VSX) || \
    defined(CPU_CAPABILITY_ZVECTOR))
#if defined(CPU_CAPABILITY_SVE256)
#include <torch/headeronly/cpu/vec/sve/vec_common_sve.h>
#else
// clang-format off
#include <torch/headeronly/cpu/vec/vec256/vec256_float.h>
#include <torch/headeronly/cpu/vec/vec256/vec256_double.h>
#include <torch/headeronly/cpu/vec/vec256/vec256_int.h>
#endif
#if !defined(CPU_CAPABILITY_SVE256) || !defined(__ARM_FEATURE_BF16)
#include <torch/headeronly/cpu/vec/vec256/vec256_bfloat16.h>
#endif
#include <torch/headeronly/cpu/vec/vec256/vec256_half.h>
#include <torch/headeronly/cpu/vec/vec256/vec256_complex_float.h>
#include <torch/headeronly/cpu/vec/vec256/vec256_complex_double.h>
// clang-format on
#elif defined(__VSX__) || defined(CPU_CAPABILITY_VSX)
#include <torch/headeronly/cpu/vec/vec256/vsx/vec256_common_vsx.h>
#else
// clang-format off
#include <torch/headeronly/cpu/vec/vec256/vec256_bfloat16.h>
#include <torch/headeronly/cpu/vec/vec256/vec256_half.h>
// clang-format on
#endif
