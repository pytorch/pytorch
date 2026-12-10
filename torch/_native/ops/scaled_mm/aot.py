"""Native-AOT declaration for MXFP6 ``aten::_scaled_mm_v2`` @ CUDA.

MXFP6 (``torch.float6_e2m3fn_x4`` operands with BlockWise1x32 SWIZZLE_32_4_4
e8m0 scales) has no other aten kernel, so these kernels are the implementation
(``UNCONDITIONAL``: the user-facing native-AOT switch does not turn it off).
The stub runs after the structured meta, which validates the call, so MXFP6
never enters Python. One point per (output dtype, QuACK tile config).

Module scope must stay torch-free: torchgen loads this before torch is built.
"""

ATEN_OP = "_scaled_mm_v2"
DISPATCH_KEY = "CUDA"
KERNEL_MODULE = "mxfp6_aot_kernels.py"
ARCHS = ("sm_100f",)
UNCONDITIONAL = True

_OUT_DTYPES = {"bfloat16": "at::kBFloat16", "float32": "at::kFloat"}
# (tile_m, tile_n, cluster_m, cluster_n): every config the prelude picks.
_CONFIGS = (
    (256, 256, 2, 1),
    (256, 128, 2, 1),
    (128, 128, 1, 1),
    (128, 256, 1, 2),
    (128, 128, 1, 2),
    (128, 64, 1, 2),
    (128, 256, 1, 1),
    (128, 64, 1, 1),
)


def kernel_precompile_grid():
    return [
        {
            "mxfp6": True,
            "out_dtype": list(_OUT_DTYPES),
            "tile_m": tm,
            "tile_n": tn,
            "cluster_m": cm,
            "cluster_n": cn,
        }
        for tm, tn, cm, cn in _CONFIGS
    ]


def covered_axes(
    self,
    mat2,
    scale_a,
    recipe_a,
    swizzle_a,
    scale_b,
    recipe_b,
    swizzle_b,
    bias=None,
    out_dtype=None,
    contraction_dim=(),
    use_fast_accum=False,
    out=None,
):
    import torch

    fp6 = torch.float6_e2m3fn_x4
    return {
        "mxfp6": self.dtype == fp6 and mat2.dtype == fp6 and self.is_cuda,
        "out_dtype": out_dtype if out_dtype is not None else self.dtype,
    }


_IS_MXFP6 = """
  const auto fp6 = at::ScalarType::Float6_e2m3fn_x4;
  if (self.scalar_type() != fp6 || mat2.scalar_type() != fp6) return false;
"""


def cpp_covers():
    return (
        _IS_MXFP6
        + """
      const auto od = out_dtype.value_or(self.scalar_type());
      return od == at::kBFloat16 || od == at::kFloat;
    """
    )


def cpp_dispatch_prelude():
    # The structured meta already ran validate_mxfp6_scaled_mm_inputs and the
    # out_dtype and bias checks, so only the kernel's own limits are left.
    return (
        _IS_MXFP6
        + """
      const int64_t M = self.size(0), N = mat2.size(1), K = 4 * self.size(1);
      // The kernels see K as 3K/4 bytes, which the generated size gate (on
      // the logical sizes) does not bound.
      TORCH_CHECK_NOT_IMPLEMENTED(!_naot_dim_too_big(3 * self.size(1)),
          "MXFP6 scaled_mm requires 3K/4 to fit in int32, got K=", K);
      if (M == 0 || N == 0) return true;
      if (K == 0) { out.zero_(); return true; }
      const int64_t rk = K / 128, rm = (M + 127) / 128, rn = (N + 127) / 128;
      const auto od = out.scalar_type();
      // QuACK's config by shape; eager calls cannot autotune. QuACK's default
      // from M=512 up; below that 128-row tiles, with a grid of ceil(N / tn)
      // CTAs per 128 rows: M <= 16 multicasts A over a 2-CTA cluster along N
      // with tn=256 when that grid reaches half the SMs, else 128 when it
      // reaches a quarter, else 64; 16 < M <= 128 takes the widest tn whose
      // grid reaches half the SMs, else 64; 128 < M < 512 runs 256x128 tiles
      // on a 2-CTA cluster along M. Measured on GB300 (152 SMs) for M in
      // 16-768, N in 512-28672, K in 1024-8192: 1.0-1.9x over the default.
      const int64_t half = _naot_props->multiProcessorCount / 2;
      int64_t tm = 128, tn = 64, cm = 1, cn = 1;
      if (M >= 512) {
        if (N >= 256) { tm = 256; tn = 256; cm = 2; }
        else if (N >= 128) { tm = 256; tn = 128; cm = 2; }
        else { tn = 128; }
      } else if (M > 128) {
        tm = 256; tn = 128; cm = 2;
      } else if (M <= 16) {
        cn = 2;
        tn = (N + 255) / 256 >= half ? 256 : (N + 127) / 128 >= half / 2 ? 128 : 64;
      } else {
        tn = (N + 255) / 256 >= half ? 256 : (N + 127) / 128 >= half ? 128 : 64;
      }
      // QuACK reads the packed operands as K-contiguous 3K/4-byte rows; a
      // single row's stride is arbitrary, so give it the canonical one.
      at::Tensor a = self.view(at::kByte);
      if (M == 1) a = a.as_strided(a.sizes(), {a.size(1), 1});
      at::Tensor b = mat2.mT().view(at::kByte);
      if (N == 1) b = b.as_strided(b.sizes(), {b.size(1), 1});
      for (const at::Tensor& t : {a, b}) {
        TORCH_CHECK_VALUE(
            reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 32 == 0 && t.stride(0) % 32 == 0,
            "MXFP6 scaled_mm requires 32-byte aligned operand rows");
      }
      // TMA needs 16-byte aligned scale bases.
      auto blocked = [&](const at::Tensor& s, int64_t rows) {
        at::Tensor v = s.view({rows, rk, 32, 4, 4});
        return reinterpret_cast<uintptr_t>(v.const_data_ptr()) % 16 ? v.clone() : v;
      };
      const at::Tensor sfa = blocked(*scale_a.begin(), rm);
      const at::Tensor sfb = blocked(*scale_b.begin(), rn);
      // TMA stores need a 16-byte aligned base and row stride; run into a
      // padded buffer otherwise. This work precedes the dispatch chain, which
      // cannot decline: meta pins od to bf16 or fp32, and every config above is
      // exported for both.
      const int64_t per16 = 16 / out.element_size();
      const bool aligned = out.stride(1) == 1 && out.stride(0) % per16 == 0 &&
          reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0;
      const at::Tensor d = aligned ? out
          : at::empty({M, (N + per16 - 1) / per16 * per16}, out.options()).narrow(1, 0, N);
    """
    )


def cpp_dispatch(spec):
    return (
        f"od == {_OUT_DTYPES[spec['out_dtype']]} && tm == {spec['tile_m']} && "
        f"tn == {spec['tile_n']} && cm == {spec['cluster_m']} && "
        f"cn == {spec['cluster_n']}"
    )


def cpp_launch(spec, launch_fn):
    return f"""
      {launch_fn}(a, b.mT(), d, sfa, sfb, at::cuda::getCurrentCUDAStream());
      if (!aligned) out.copy_(d);
    """
