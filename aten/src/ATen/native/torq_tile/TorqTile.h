#pragma once
#include <ATen/native/TransposeType.h>
#include <c10/core/ScalarType.h>

namespace at::native::torq_tile {
bool gemm(
    c10::ScalarType dtype,
    TransposeType transa,
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const void* a,
    int64_t lda,
    const void* b,
    int64_t ldb,
    float beta,
    void* c,
    int64_t ldc);
}
