#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
// Internal scalar ABI. Callers must check runtime ISA support before entry.
typedef enum {
  TQT_ATEN_FLOAT32 = 0,
  TQT_ATEN_FLOAT16 = 1,
  TQT_ATEN_BFLOAT16 = 2,
} tqt_aten_dtype;

size_t tqt_aten_nr16(void);
void tqt_aten_pack16(
    size_t rows,
    size_t k,
    const void* src,
    size_t rs,
    size_t cs,
    size_t panel,
    void* dst);
void tqt_aten_gemm16(
    tqt_aten_dtype dtype,
    size_t m,
    size_t n,
    size_t k,
    const void* a,
    const void* b,
    void* c,
    size_t ldc);
void tqt_aten_gemm_fp16(
    size_t m,
    size_t n,
    size_t k,
    const void* a,
    const void* b,
    void* c,
    size_t ldc);
#ifdef __cplusplus
}
#endif
