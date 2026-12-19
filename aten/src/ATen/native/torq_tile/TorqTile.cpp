#include <ATen/Parallel.h>
#include <ATen/native/torq_tile/Capabilities.h>
#include <ATen/native/torq_tile/KernelOps.h>
#include <ATen/native/torq_tile/TorqTile.h>
#include <ATen/record_function.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>

namespace at::native::torq_tile {
namespace {
bool enabled() {
  // Read once per process: benchmark ON/OFF with identical binaries in fresh
  // processes.
  static const bool value = [] {
    const char* env = std::getenv("TORCH_TORQ_TILE");
    return !env || std::strcmp(env, "0") != 0;
  }();
  return value;
}

template <typename T = float>
std::unique_ptr<T[]> buffer(int64_t rows, int64_t cols) {
  TORCH_CHECK(
      rows >= 0 && cols >= 0 &&
          (cols == 0 ||
           static_cast<uint64_t>(rows) <=
               std::numeric_limits<size_t>::max() / sizeof(T) / cols),
      "torq-tile GEMM buffer size overflow");
  return std::unique_ptr<T[]>(new T[static_cast<size_t>(rows) * cols]);
}

void pack16(
    int64_t rows,
    int64_t k,
    const void* src,
    int64_t rs,
    int64_t cs,
    int64_t panel,
    uint16_t* dst) {
  const int64_t panels = (rows + panel - 1) / panel;
  at::parallel_for(
      0,
      panels,
      std::max<int64_t>(1, 16384 / k / panel),
      [&](int64_t begin, int64_t end) {
        const int64_t first = begin * panel;
        tqt_aten_pack16(
            std::min(rows, end * panel) - first,
            k,
            static_cast<const uint16_t*>(src) + first * rs,
            rs,
            cs,
            panel,
            dst + first * k);
      });
}

void gemm16(
    tqt_aten_dtype dtype,
    TransposeType transa,
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    const void* a,
    int64_t lda,
    const void* b,
    int64_t ldb,
    void* c,
    int64_t ldc) {
  RECORD_FUNCTION("torq_tile::gemm16_fp32acc", std::vector<c10::IValue>());
  const int64_t nr = tqt_aten_nr16();
  const int64_t threads = at::get_num_threads();
  const int64_t default_mc = 32, default_nc = 12 * nr;
  const int64_t default_tiles =
      ((m + default_mc - 1) / default_mc) * ((n + default_nc - 1) / default_nc);
  auto ap = buffer<uint16_t>(m, k);
  auto bp = buffer<uint16_t>(n, k);
  pack16(
      m,
      k,
      a,
      transa == TransposeType::NoTranspose ? lda : 1,
      transa == TransposeType::NoTranspose ? 1 : lda,
      8,
      ap.get());
  if (m <= 8 ||
      (m <= 64 && n >= m && default_tiles > 1 && default_tiles < threads)) {
    // Keep B packing, compute and conversion on one CPU for short, wide GEMMs.
    const int64_t panels = (n + nr - 1) / nr;
    const int64_t nc = ((panels + threads - 1) / threads) * nr;
    const bool tb = transb != TransposeType::NoTranspose;
    at::parallel_for(0, (n + nc - 1) / nc, 1, [&](int64_t begin, int64_t end) {
      for (int64_t t = begin; t < end; ++t) {
        const int64_t j = t * nc, width = std::min(nc, n - j);
        tqt_aten_pack16(
            width,
            k,
            static_cast<const uint16_t*>(b) + j * (tb ? ldb : 1),
            tb ? ldb : 1,
            tb ? 1 : ldb,
            nr,
            bp.get() + j * k);
        void* output = static_cast<uint16_t*>(c) + j;
        tqt_aten_gemm16(
            dtype, m, width, k, ap.get(), bp.get() + j * k, output, ldc);
      }
    });
    return;
  }
  // B is packed as N x K panels; bitwise packing preserves both 16-bit formats.
  pack16(
      n,
      k,
      b,
      transb == TransposeType::NoTranspose ? 1 : ldb,
      transb == TransposeType::NoTranspose ? ldb : 1,
      nr,
      bp.get());
  void* output = c;
  int64_t stride = ldc;

  int64_t mc = default_mc, nc = default_nc;
  if (default_tiles > 1 && default_tiles < threads) {
    // Use complete microkernel panels to fill otherwise idle CPU threads.
    mc = 8;
    const int64_t column_tasks =
        std::max<int64_t>(1, threads / ((m + mc - 1) / mc));
    const int64_t panels = (n + nr - 1) / nr;
    nc = ((panels + column_tasks - 1) / column_tasks) * nr;
  }
  const int64_t nt = (n + nc - 1) / nc;
  const int64_t tiles = ((m + mc - 1) / mc) * nt;
  const int64_t bytes = 2;
  at::parallel_for(0, tiles, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int64_t i = (t / nt) * mc, j = (t % nt) * nc;
      tqt_aten_gemm16(
          dtype,
          std::min(mc, m - i),
          std::min(nc, n - j),
          k,
          ap.get() + i * k,
          bp.get() + j * k,
          static_cast<char*>(output) + (i * stride + j) * bytes,
          stride);
    }
  });
}

} // namespace

bool gemm(
    c10::ScalarType type,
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
    int64_t ldc) {
  if (!enabled() || m <= 0 || n <= 0 || k <= 0 || alpha != 1 || beta != 0) {
    return false;
  }
  // These queries include the build-time gates and only read the cache
  // populated during Torch initialization. Check before any RVV getter or pack.
  switch (type) {
    case at::kHalf:
      if (!is_available(Capability::RvvFp16)) {
        return false;
      }
      break;
    default:
      return false;
  }
  RECORD_FUNCTION("torq_tile::gemm", std::vector<c10::IValue>());
  // CPUBlas is column-major. C^T = op(B)^T * op(A)^T is row-major.
  std::swap(m, n);
  std::swap(a, b);
  std::swap(lda, ldb);
  std::swap(transa, transb);
  const auto dtype = TQT_ATEN_FLOAT16;
  gemm16(dtype, transa, transb, m, n, k, a, lda, b, ldb, c, ldc);
  return true;
}
} // namespace at::native::torq_tile
