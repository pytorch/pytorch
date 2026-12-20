#pragma once

#include <torch/headeronly/cpu/vec/vec256/vec256.h>

#if defined(CPU_CAPABILITY_SVE256)
#include <ATen/cpu/vec/sve/vec_common_sve.h>
#elif defined(__VSX__) || defined(CPU_CAPABILITY_VSX)
#include <ATen/cpu/vec/vec256/vsx/vec256_common_vsx.h>
#elif !defined(CPU_CAPABILITY_ZVECTOR)
#include <ATen/cpu/vec/vec256/vec256_qint.h>
#endif

#include <torch/headeronly/cpu/vec/functional.h>
