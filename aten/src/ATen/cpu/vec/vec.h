#pragma once

#include <ATen/cpu/vec/vec_base.h>
#include <c10/util/Exception.h>

#if defined(CPU_CAPABILITY_AVX512)
#include <ATen/cpu/vec/vec512/vec512.h>
#else
#include <ATen/cpu/vec/vec128/vec128.h>
#include <ATen/cpu/vec/vec256/vec256.h>
#endif

#if (                                                                 \
    defined(CPU_CAPABILITY_AVX512) || defined(CPU_CAPABILITY_AVX2) || \
    defined(__aarch64__)) &&                                          \
    defined(AT_VEC_CUSTOM_MATH) && defined(FBCODE_CAFFE2)
#include <ATen/cpu/vec/fb/mathlib.h>
#endif

#include <torch/headeronly/cpu/vec/vec.h>
