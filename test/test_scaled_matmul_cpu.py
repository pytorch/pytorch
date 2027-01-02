# Owner(s): ["module: linear algebra"]

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.functional import scaled_mm, ScalingType, SwizzleType
from torch.testing._internal.common_quantized import (
    _float32_to_float4_e2m1fn_x2,
    ceil_div,
    data_to_nvfp4_scale,
    to_blocked,
)
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TestCase,
)


_BW16, _TW = ScalingType.BlockWise1x16, ScalingType.TensorWise
_NO_SWZ, _SWZ32 = SwizzleType.NO_SWIZZLE, SwizzleType.SWIZZLE_32_4_4
_R2, _S2_BLK, _S2_NO = [_BW16, _TW], [_SWZ32, _NO_SWZ], [_NO_SWZ, _NO_SWZ]
_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1_TABLE = torch.tensor(_E2M1_POS + [-x for x in _E2M1_POS], dtype=torch.float32)
# Covers M/N/K tiles, K % 16 != 0 (odd K_packed / partial tail), and nb < 8 (K < 128).
_SINGLE_MKN = [
    (1, 16, 1),
    (1, 128, 7),
    (1, 128, 8),
    (1, 144, 17),
    (1, 256, 33),
    (1, 304, 129),
    (2, 128, 9),
    (3, 240, 15),
    (5, 144, 16),
    (7, 256, 33),
    (8, 256, 16),
    (9, 128, 17),
    (13, 304, 33),
    (65, 144, 17),
    (129, 256, 129),
    (1, 2, 3),
    (4, 18, 7),
    (9, 142, 17),
    (1, 32, 9),
    (7, 48, 13),
    (1, 64, 5),
    (7, 80, 11),
]
_SWZ_PAIRS = [(a, b) for a in (_NO_SWZ, _SWZ32) for b in (_NO_SWZ, _SWZ32)]


def _dequantize_nvfp4(qdata: torch.Tensor, scales_2d: torch.Tensor) -> torch.Tensor:
    packed = qdata.contiguous().view(torch.uint8)
    nibbles = torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).flatten(-2)
    vals = _E2M1_TABLE[nibbles.to(torch.long)]
    scales = torch.repeat_interleave(scales_2d.float(), 16, dim=-1)
    return vals * scales[:, : vals.shape[1]]


def _make_nvfp4_operand(
    rows: int, k_unpacked: int, seed: int, *, allow_neg: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if k_unpacked % 16 == 0 and not allow_neg:
        x = torch.randn((rows, k_unpacked), generator=gen, dtype=torch.float32) * 3.0
        scales = data_to_nvfp4_scale(x, block_size=16)
        s_rep = torch.repeat_interleave(scales.float(), 16, dim=-1)
        qdata = _float32_to_float4_e2m1fn_x2((x / s_rep.clamp(min=1e-12)).clamp(-6, 6))
        return qdata, scales
    shape = (rows, k_unpacked // 2)
    raw = torch.randint(0, 256, shape, generator=gen, dtype=torch.uint8)
    sv = torch.randn((rows, ceil_div(k_unpacked, 16)), generator=gen) * 1.5
    if not allow_neg:
        sv = sv.abs() + 0.0625
    return raw.view(torch.float4_e2m1fn_x2), sv.to(torch.float8_e4m3fn)


def _reference_nvfp4_mm(
    a_q, a_s, b_nk, b_s, *, gs_a=None, gs_b=None, bias=None, dtype=torch.bfloat16
) -> torch.Tensor:
    out = _dequantize_nvfp4(a_q, a_s) @ _dequantize_nvfp4(b_nk, b_s).t()
    if gs_a is not None:
        if gs_b is None:
            raise AssertionError("gs_b must be provided with gs_a")
        out = out * (gs_a.item() * gs_b.item())
    if bias is not None:
        out = out + bias.float().reshape(1, -1)
    return out.to(dtype)


def _v2(a, b, sa, sb, *, ra=_BW16, rb=_BW16, **kw):
    return scaled_mm(
        a,
        b,
        scale_a=sa,
        scale_recipe_a=ra,
        scale_b=sb,
        scale_recipe_b=rb,
        swizzle_a=kw.pop("swz_a", None),
        swizzle_b=kw.pop("swz_b", None),
        output_dtype=kw.pop("dtype", torch.bfloat16),
        **kw,
    )


def _v2_out(a, b, sa, sb, out, *, swz_a=(), swz_b=(), bias=None, dtype=torch.float32):
    va, vb, r = [s.value for s in swz_a], [s.value for s in swz_b], [_BW16.value]
    return torch.ops.aten._scaled_mm_v2.out(
        a, b, [sa], r, va, [sb], r, vb, bias, dtype, [], False, out=out
    )


def _clean_cpu_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "TORCH_CPU_NVFP4_FORCE_TIER"}
    env["HIP_VISIBLE_DEVICES"] = ""
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _pack_e2m1_nibbles(nibbles: torch.Tensor) -> torch.Tensor:
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2)


def _run_forced_tier_suite() -> None:
    # 1) All 256 E4M3FN scale bytes (negative scales, subnormals, 0x7F and 0xFF NaNs)
    #    in both scale_a and scale_b under NO_SWIZZLE and SWIZZLE_32_4_4.
    K = 128
    nb = K // 16
    row1 = torch.zeros((1, K // 2), dtype=torch.uint8)
    row1[0, 0] = 0x02
    q1 = row1.view(torch.float4_e2m1fn_x2)
    q8 = row1.expand(8, -1).contiguous().view(torch.float4_e2m1fn_x2)
    q256 = row1.expand(256, -1).contiguous().view(torch.float4_e2m1fn_x2)
    all_bytes = torch.arange(256, dtype=torch.uint8)
    s256 = torch.zeros((256, nb), dtype=torch.uint8)
    s256[:, 0] = all_bytes
    s256_f8 = s256.view(torch.float8_e4m3fn)
    s1_f8 = torch.ones((1, nb), dtype=torch.float8_e4m3fn)
    s8_f8 = torch.ones((8, nb), dtype=torch.float8_e4m3fn)
    expected_scales = all_bytes.view(torch.float8_e4m3fn).float()
    finite_idx = [i for i in range(256) if i not in (0x7F, 0xFF)]

    for swz in (_NO_SWZ, _SWZ32):
        s1_arg = to_blocked(s1_f8) if swz == _SWZ32 else s1_f8
        s8_arg = to_blocked(s8_f8) if swz == _SWZ32 else s8_f8
        s256_arg = to_blocked(s256_f8) if swz == _SWZ32 else s256_f8

        out_b = _v2(
            q1, q256.t(), s1_arg, s256_arg, swz_a=swz, swz_b=swz, dtype=torch.float32
        )[0]
        torch.testing.assert_close(
            out_b[finite_idx], expected_scales[finite_idx], atol=0.0, rtol=0.0
        )
        if not (torch.isnan(out_b[0x7F]).item() and torch.isnan(out_b[0xFF]).item()):
            raise AssertionError("expected NaN for E4M3FN 0x7F and 0xFF scale_b")

        out_a = _v2(
            q256, q8.t(), s256_arg, s8_arg, swz_a=swz, swz_b=swz, dtype=torch.float32
        )[:, 0]
        torch.testing.assert_close(
            out_a[finite_idx], expected_scales[finite_idx], atol=0.0, rtol=0.0
        )
        if not (torch.isnan(out_a[0x7F]).item() and torch.isnan(out_a[0xFF]).item()):
            raise AssertionError("expected NaN for E4M3FN 0x7F and 0xFF scale_a")

    # 2) Max-magnitude E2M1 (+/-6 * +/-6 across K=128) stressing VPMADDUBSW non-saturation.
    alt_pn = torch.tensor([7, 15], dtype=torch.uint8).repeat(K // 2)
    alt_np = torch.tensor([15, 7], dtype=torch.uint8).repeat(K // 2)
    a_nib = torch.stack(
        [
            torch.full((K,), 7, dtype=torch.uint8),
            torch.full((K,), 15, dtype=torch.uint8),
            alt_pn,
            alt_np,
        ]
    )
    b_nib = torch.cat([a_nib, a_nib], dim=0)
    a_max, b_max = _pack_e2m1_nibbles(a_nib), _pack_e2m1_nibbles(b_nib)
    sa_max = torch.ones((4, nb), dtype=torch.float8_e4m3fn)
    sb_max = torch.ones((8, nb), dtype=torch.float8_e4m3fn)
    expected_max = _E2M1_TABLE[a_nib.long()] @ _E2M1_TABLE[b_nib.long()].t()
    got_max = _v2(a_max, b_max.t(), sa_max, sb_max, dtype=torch.float32)
    torch.testing.assert_close(got_max, expected_max, atol=0.0, rtol=0.0)

    # 3) M=1 (4/8-row decode + N tail) and M=15 (8+4+2+1 / 4+4+4+2+1), N=13,
    #    K=80 (AVX2 main + K-tail) and K=144 (AVX2/AVX-512 main + K-tail), two-level + bias.
    N = 13
    gs_a, gs_b = torch.tensor(1.25), torch.tensor(-0.75)
    gen = torch.Generator(device="cpu").manual_seed(5277)
    bias_f32 = torch.randn((N,), generator=gen, dtype=torch.float32)
    for K_tail in (80, 144):
        b_nk, b_s = _make_nvfp4_operand(N, K_tail, seed=5276 + K_tail, allow_neg=True)
        for swz in (_NO_SWZ, _SWZ32):
            sb_lvl = to_blocked(b_s) if swz == _SWZ32 else b_s
            swz2 = _S2_BLK if swz == _SWZ32 else _S2_NO
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                bias = bias_f32.to(dtype)
                for M in (1, 15):
                    a_q, a_s = _make_nvfp4_operand(
                        M, K_tail, seed=5278 + K_tail + M, allow_neg=True
                    )
                    sa_lvl = to_blocked(a_s) if swz == _SWZ32 else a_s
                    got = _v2(
                        a_q,
                        b_nk.t(),
                        [sa_lvl, gs_a],
                        [sb_lvl, gs_b],
                        ra=_R2,
                        rb=_R2,
                        swz_a=swz2,
                        swz_b=swz2,
                        bias=bias,
                        dtype=dtype,
                    )
                    ref = _reference_nvfp4_mm(
                        a_q,
                        a_s,
                        b_nk,
                        b_s,
                        gs_a=gs_a,
                        gs_b=gs_b,
                        bias=bias,
                        dtype=dtype,
                    )
                    tol = 1e-4 if dtype == torch.float32 else 2e-2
                    torch.testing.assert_close(got, ref, atol=tol, rtol=tol)

    # 4) Skinny-N / large-M M-parallel shapes across forced tiers (ensure >=4 threads).
    prev_threads = torch.get_num_threads()
    changed_threads = prev_threads < 4
    try:
        if changed_threads:
            torch.set_num_threads(4)
        for M, K_mp, N_mp in ((256, 256, 16), (137, 144, 13), (143, 144, 7)):
            swz = _SWZ32 if N_mp != 16 else _NO_SWZ
            a_q, a_s = _make_nvfp4_operand(M, K_mp, seed=6001 + M)
            b_nk, b_s = _make_nvfp4_operand(N_mp, K_mp, seed=6002 + N_mp)
            sa = to_blocked(a_s) if swz == _SWZ32 else a_s
            sb = to_blocked(b_s) if swz == _SWZ32 else b_s
            gen = torch.Generator(device="cpu").manual_seed(6003)
            bias_mp = torch.randn((N_mp,), generator=gen, dtype=torch.float32)
            for dtype in (torch.float32, torch.bfloat16):
                bias = bias_mp.to(dtype)
                got = _v2(
                    a_q,
                    b_nk.t(),
                    sa,
                    sb,
                    swz_a=swz,
                    swz_b=swz,
                    bias=bias,
                    dtype=dtype,
                )
                ref = _reference_nvfp4_mm(a_q, a_s, b_nk, b_s, bias=bias, dtype=dtype)
                tol = 1e-4 if dtype == torch.float32 else 2e-2
                torch.testing.assert_close(got, ref, atol=tol, rtol=tol)
    finally:
        if changed_threads:
            torch.set_num_threads(prev_threads)


class TestScaledMatmulCPU(TestCase):
    hw_classification = HardwareClassification.CPU

    @parametrize("mkn", _SINGLE_MKN)
    @parametrize("swz_pair", _SWZ_PAIRS)
    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_nvfp4_v2_single_level_numerics(self, mkn, swz_pair, dtype):
        M, K, N = mkn
        swz_a, swz_b = swz_pair
        a_q, a_s = _make_nvfp4_operand(M, K, seed=101 + M + K)
        b_nk, b_s = _make_nvfp4_operand(N, K, seed=202 + N + K)
        sa = to_blocked(a_s) if swz_a == _SWZ32 else a_s
        sb = to_blocked(b_s) if swz_b == _SWZ32 else b_s
        out = _v2(a_q, b_nk.t(), sa, sb, swz_a=swz_a, swz_b=swz_b, dtype=dtype)
        ref = _reference_nvfp4_mm(a_q, a_s, b_nk, b_s, dtype=dtype)
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        self.assertEqual(out, ref, atol=tol, rtol=tol)

    @parametrize("mkn", [(1, 256, 17), (9, 144, 33), (65, 240, 19), (5, 18, 11)])
    @parametrize("two_level", [False, True])
    @parametrize("bias_dtype", [None, torch.float32, torch.bfloat16, torch.float16])
    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_nvfp4_v2_two_level_and_bias(self, mkn, two_level, bias_dtype, dtype):
        M, K, N = mkn
        a_q, a_s = _make_nvfp4_operand(M, K, seed=303 + M, allow_neg=True)
        b_nk, b_s = _make_nvfp4_operand(N, K, seed=404 + N, allow_neg=True)
        bias = None
        if bias_dtype is not None:
            gen = torch.Generator(device="cpu").manual_seed(505)
            bias = (torch.randn((N * 2,), generator=gen) * 0.5).to(bias_dtype)[::2]
        gs_a = torch.tensor(0.375) if two_level else None
        gs_b = torch.tensor(-1.25) if two_level else None
        sa = [to_blocked(a_s), gs_a] if two_level else a_s
        sb = [to_blocked(b_s), gs_b] if two_level else b_s
        kw = dict(ra=_R2, rb=_R2, swz_a=_S2_BLK, swz_b=_S2_BLK) if two_level else {}
        out = _v2(a_q, b_nk.t(), sa, sb, bias=bias, dtype=dtype, **kw)
        ref = _reference_nvfp4_mm(
            a_q, a_s, b_nk, b_s, gs_a=gs_a, gs_b=gs_b, bias=bias, dtype=dtype
        )
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        self.assertEqual(out, ref, atol=tol, rtol=tol)

    @parametrize("mkn", [(1, 144, 17), (11, 256, 23), (5, 18, 9)])
    def test_nvfp4_non_compact_strides_and_strided_out(self, mkn):
        M, K, N = mkn
        kp = K // 2
        a_q, a_s = _make_nvfp4_operand(M, K, seed=601)
        b_nk, b_s = _make_nvfp4_operand(N, K, seed=602)

        def _pad(src, rows, ro, co, pad):
            buf = torch.full((rows + ro + 1, kp + pad), 0x77, dtype=torch.uint8)
            v = buf[ro : ro + rows, co : co + kp].view(torch.float4_e2m1fn_x2)
            return v.copy_(src)

        a_v, b_v = _pad(a_q, M, 2, 5, 19), _pad(b_nk, N, 3, 7, 23).t()
        self.assertEqual((a_v.stride(1), b_v.stride(0)), (1, 1))
        self.assertGreater(a_v.stride(0), kp)
        self.assertGreater(b_v.stride(1), kp)
        ref = _reference_nvfp4_mm(a_q, a_s, b_nk, b_s, dtype=torch.float32)

        sa_b, sb_b = to_blocked(a_s), to_blocked(b_s)
        out_t = torch.full((N, M), -999.0).t()
        _v2_out(a_v, b_v, sa_b, b_s, out_t, swz_a=(_SWZ32,), swz_b=(_NO_SWZ,))
        self.assertEqual(out_t, ref, atol=1e-4, rtol=1e-4)
        skip_buf = torch.full((M, N * 2), -999.0)
        _v2_out(a_v, b_v, a_s, sb_b, skip_buf[:, ::2], swz_b=(_SWZ32,))
        self.assertEqual(skip_buf[:, ::2], ref, atol=1e-4, rtol=1e-4)
        self.assertEqual(skip_buf[:, 1::2], torch.full((M, N), -999.0))

    @parametrize("mkn", [(1, 128, 8), (7, 256, 17), (13, 144, 9)])
    @parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
    def test_nvfp4_v1_scaled_mm(self, mkn, dtype):
        M, K, N = mkn
        a_q, a_s = _make_nvfp4_operand(M, K, seed=701 + M)
        b_nk, b_s = _make_nvfp4_operand(N, K, seed=702 + N)
        b_t, bias = b_nk.t(), torch.linspace(-0.5, 0.5, N, dtype=torch.bfloat16)
        sa_b, sb_b = to_blocked(a_s), to_blocked(b_s)
        ref = _reference_nvfp4_mm(a_q, a_s, b_nk, b_s, bias=bias, dtype=dtype)
        tol = 1e-4 if dtype == torch.float32 else 2e-2
        out = torch._scaled_mm(
            a_q, b_t, sa_b, sb_b, bias, torch.tensor(2.0), dtype, False
        )
        self.assertEqual(out, ref, atol=tol, rtol=tol)
        out_buf = torch.empty((M, N), dtype=dtype)
        torch._scaled_mm(a_q, b_t, sa_b, sb_b, bias, None, dtype, out=out_buf)
        self.assertEqual(out_buf, ref, atol=tol, rtol=tol)

    def test_nvfp4_ieee754_special_values(self):
        M, K, N = 2, 128, 8
        a0 = torch.zeros((M, K // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        b0 = torch.zeros((N, K // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        sa = torch.ones((M, K // 16), dtype=torch.float8_e4m3fn)
        sb = torch.ones((N, K // 16), dtype=torch.float8_e4m3fn)
        one = torch.tensor(1.0)
        kw = dict(ra=_R2, rb=_R2, swz_a=_S2_NO, swz_b=_S2_NO, dtype=torch.float32)
        for bad in (float("nan"), float("inf")):
            out = _v2(a0, b0.t(), [sa, torch.tensor(bad)], [sb, one], **kw)
            self.assertTrue(torch.isnan(out).all().item())
        # E4M3FN NaN byte (0x7F) in scale_a propagates NaN in row 1 only.
        a_q, a_s = _make_nvfp4_operand(2, 128, seed=801)
        b_nk, b_s = _make_nvfp4_operand(8, 128, seed=802)
        a_s_u8 = a_s.view(torch.uint8).clone()
        a_s_u8[1, 3] = 0x7F
        sa_nan = a_s_u8.view(torch.float8_e4m3fn)
        out_nan = _v2(a_q, b_nk.t(), sa_nan, b_s, dtype=torch.float32)
        self.assertTrue(torch.isfinite(out_nan[0]).all().item())
        self.assertTrue(torch.isnan(out_nan[1]).all().item())

    def test_nvfp4_all_16_e2m1_nibbles_exact(self):
        codes = torch.arange(16, dtype=torch.uint8)
        a_q = (codes | (torch.flip(codes, (0,)) << 4)).repeat(4).unsqueeze(0)
        b_row = ((codes << 4) | codes).repeat(4).unsqueeze(0)
        a_q = a_q.view(torch.float4_e2m1fn_x2)
        b_nk = b_row.expand(9, -1).contiguous().view(torch.float4_e2m1fn_x2)
        sa = torch.ones((1, 8), dtype=torch.float8_e4m3fn)
        sb = torch.ones((9, 8), dtype=torch.float8_e4m3fn)
        out = _v2(a_q, b_nk.t(), sa, sb, dtype=torch.float32)
        ref = _reference_nvfp4_mm(a_q, sa, b_nk, sb, dtype=torch.float32)
        self.assertEqual(out, ref, atol=0.0, rtol=0.0)

    @parametrize("mkn", [(0, 128, 8), (4, 0, 8), (4, 128, 0)])
    def test_nvfp4_zero_dims(self, mkn):
        M, K, N = mkn
        a_q = torch.empty((M, K // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        b_nk = torch.empty((N, K // 2), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
        nb = ceil_div(K, 16)
        sa = torch.ones((M, nb), dtype=torch.float8_e4m3fn)
        sb = torch.ones((N, nb), dtype=torch.float8_e4m3fn)
        out_v2 = _v2(a_q, b_nk.t(), sa, sb, dtype=torch.float32)
        out_v1 = torch._scaled_mm(
            a_q, b_nk.t(), to_blocked(sa), to_blocked(sb), out_dtype=torch.float32
        )
        for out in (out_v2, out_v1):
            self.assertEqual(out.shape, (M, N))
            if K == 0:
                self.assertEqual(out, torch.zeros((M, N), dtype=torch.float32))

    @skipIfTorchDynamo("error message checks rely on eager exception types")
    def test_nvfp4_validation_errors(self):
        M, K, N = 4, 128, 8
        a_q, a_s = _make_nvfp4_operand(M, K, seed=901)
        b_nk, b_s = _make_nvfp4_operand(N, K, seed=902)
        b_t, sa_b, sb_b = b_nk.t(), to_blocked(a_s), to_blocked(b_s)
        gs, s128 = torch.tensor(1.0), SwizzleType.SWIZZLE_128
        kw2 = dict(ra=_R2, rb=_R2, swz_a=[_SWZ32, _SWZ32], swz_b=_S2_BLK)
        bad_2lvl = {**kw2, "sa": [sa_b, gs], "sb": [sb_b, gs]}
        out_msg = "only supports BFloat16, Half, or Float"

        v2_errors = [
            (dict(dtype=None), out_msg),
            (dict(dtype=torch.float8_e4m3fn), out_msg),
            (dict(a=a_q.t().contiguous().t()), r"mat_a\.stride\(1\) == 1"),
            (dict(b=b_t.contiguous()), r"mat_b\.stride\(0\) == 1"),
            (dict(swz_a=s128, swz_b=s128), "NO_SWIZZLE or SWIZZLE_32_4_4"),
            (bad_2lvl, "tensorwise scale_a swizzle must be NO_SWIZZLE"),
            (dict(use_fast_accum=True), "use_fast_accum"),
        ]
        for overrides, regex in v2_errors:
            with self.assertRaisesRegex(ValueError, regex):
                _v2(**{**dict(a=a_q, b=b_t, sa=a_s, sb=b_s), **overrides})
        with self.assertRaisesRegex(ValueError, "use_fast_accum"):
            torch._scaled_mm(a_q, b_t, sa_b, sb_b, None, None, torch.bfloat16, True)
        with self.assertRaisesRegex(ValueError, out_msg):
            torch._scaled_mm(a_q, b_t, sa_b, sb_b)

        f8_a = torch.ones((4, 16), dtype=torch.float8_e4m3fn)
        f8_b = torch.ones((16, 4), dtype=torch.float8_e4m3fn)
        f8_s = torch.ones((1,), dtype=torch.float32)
        with self.assertRaisesRegex(ValueError, "CPU does not support swizzle"):
            _v2(f8_a, f8_b, f8_s, f8_s, ra=_TW, rb=_TW, swz_a=_SWZ32, swz_b=_SWZ32)

        overlap_out = torch.empty((1, N)).expand(M, N)
        ao = torch.empty((M, N))
        b_al = ao[0]
        shared = torch.empty(max(M * N * 4, a_s.numel()), dtype=torch.uint8)
        al_out_s = shared[: M * N * 4].view(torch.float32).view(M, N)
        al_sa = shared[: a_s.numel()].view(torch.float8_e4m3fn).view(a_s.shape)
        al_sa.copy_(a_s)
        f32 = torch.float32
        for call in (
            lambda: _v2_out(a_q, b_t, a_s, b_s, overlap_out),
            lambda: _v2_out(a_q, b_t, a_s, b_s, ao, bias=b_al),
            lambda: _v2_out(a_q, b_t, al_sa, b_s, al_out_s),
            lambda: torch._scaled_mm(a_q, b_t, sa_b, sb_b, b_al, None, f32, out=ao),
        ):
            with self.assertRaisesRegex(RuntimeError, "unsupported operation"):
                call()

    def test_nvfp4_fake_tensor_and_torch_compile(self):
        M, K, N = 9, 144, 17
        a_q, a_s = _make_nvfp4_operand(M, K, seed=1001)
        b_nk, b_s = _make_nvfp4_operand(N, K, seed=1002)
        sa_b, sb_b = to_blocked(a_s), to_blocked(b_s)
        gs_a, gs_b = torch.tensor(0.5), torch.tensor(1.5)
        gen = torch.Generator(device="cpu").manual_seed(1003)
        bias = torch.randn((N,), generator=gen, dtype=torch.bfloat16)

        def fn_v2(a, b, sa, gsa, sb, gsb, b_vec):
            kw = dict(ra=_R2, rb=_R2, swz_a=_S2_BLK, swz_b=_S2_BLK)
            return _v2(a, b, [sa, gsa], [sb, gsb], bias=b_vec, **kw)

        def fn_v1(a, b, sa, sb, b_vec):
            return torch._scaled_mm(a, b, sa, sb, bias=b_vec, out_dtype=torch.bfloat16)

        with FakeTensorMode():
            fa = torch.empty((M, K // 2), dtype=torch.float4_e2m1fn_x2)
            fb = torch.empty((N, K // 2), dtype=torch.float4_e2m1fn_x2).t()
            fsa = torch.empty(sa_b.shape, dtype=torch.float8_e4m3fn)
            fsb = torch.empty(sb_b.shape, dtype=torch.float8_e4m3fn)
            fsb_no = torch.empty(b_s.shape, dtype=torch.float8_e4m3fn)
            fgs, fbias = torch.empty(()), torch.empty((N,), dtype=torch.bfloat16)
            fout_buf = torch.empty((M, N), dtype=torch.float32)
            _v2_out(fa, fb, fsa, fsb_no, fout_buf, swz_a=(_SWZ32,), swz_b=(_NO_SWZ,))
            for fout in (
                fn_v2(fa, fb, fsa, fgs, fsb, fgs, fbias),
                fn_v1(fa, fb, fsa, fsb, fbias),
            ):
                self.assertEqual((fout.shape, fout.dtype), ((M, N), torch.bfloat16))

        for fn, args in (
            (fn_v2, (a_q, b_nk.t(), sa_b, gs_a, sb_b, gs_b, bias)),
            (fn_v1, (a_q, b_nk.t(), sa_b, sb_b, bias)),
        ):
            compiled = torch.compile(fn, fullgraph=True)(*args)
            self.assertEqual(compiled, fn(*args), atol=0.0, rtol=0.0)

    @skipIfTorchDynamo("subprocess env-var capability switching")
    def test_nvfp4_cross_isa_capability_parity(self):
        probe = (
            "import json, torch; "
            "from torch.nn.functional import scaled_mm, ScalingType, SwizzleType; "
            "from torch.testing._internal.common_quantized import to_blocked; "
            "g = torch.Generator().manual_seed(42); "
            "u = lambda s, lo=0, hi=256: torch.randint(lo, hi, s, generator=g, dtype=torch.uint8); "
            "a, b = u((17, 136)).view(torch.float4_e2m1fn_x2), u((33, 136)).view(torch.float4_e2m1fn_x2); "
            "sa, sb = u((17, 17), 1, 120).view(torch.float8_e4m3fn), u((33, 17), 1, 120).view(torch.float8_e4m3fn); "
            "r, s = ScalingType.BlockWise1x16, SwizzleType.SWIZZLE_32_4_4; "
            "out = scaled_mm(a, b.t(), scale_a=to_blocked(sa), scale_recipe_a=r, "
            "scale_b=to_blocked(sb), scale_recipe_b=r, swizzle_a=s, swizzle_b=s, "
            "output_dtype=torch.float32); "
            "print(json.dumps([float(x).hex() for x in out.reshape(-1).tolist()]))"
        )
        cap = torch.backends.cpu.get_cpu_capability()
        n_caps = 1 + int(cap in ("AVX2", "AVX512")) + int(cap == "AVX512")
        base_env = _clean_cpu_env()
        outputs = []
        for isa in ("default", "avx2", "avx512")[:n_caps]:
            env = {**base_env, "ATEN_CPU_CAPABILITY": isa}
            kw = dict(env=env, capture_output=True, text=True, check=True)
            proc = subprocess.run([sys.executable, "-c", probe], **kw)
            vals = [float.fromhex(h) for h in json.loads(proc.stdout.strip())]
            outputs.append(torch.tensor(vals, dtype=torch.float32).reshape(17, 33))
        for cur_out in outputs[1:]:
            self.assertEqual(cur_out, outputs[0], atol=1e-4, rtol=1e-4)

        # Verify CPU capability guard rejects forcing AVX-512 tiers under default/avx2.
        guard_probe = (
            "import torch\n"
            "from torch.nn.functional import scaled_mm, ScalingType\n"
            "a = torch.zeros((1, 64), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)\n"
            "b = torch.zeros((8, 64), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)\n"
            "sa = torch.ones((1, 8), dtype=torch.float8_e4m3fn)\n"
            "sb = torch.ones((8, 8), dtype=torch.float8_e4m3fn)\n"
            "r = ScalingType.BlockWise1x16\n"
            "try:\n"
            "  scaled_mm(a, b.t(), scale_a=sa, scale_recipe_a=r, "
            "scale_b=sb, scale_recipe_b=r, output_dtype=torch.float32)\n"
            "  raise SystemExit('expected ValueError')\n"
            "except ValueError as e:\n"
            "  assert 'is not supported on this CPU' in str(e), str(e)\n"
        )
        guard_caps = ("default", "avx2") if cap in ("AVX2", "AVX512") else ("default",)
        for gcap in guard_caps:
            for bad_tier in ("base", "vbmi"):
                guard_env = {
                    **base_env,
                    "ATEN_CPU_CAPABILITY": gcap,
                    "TORCH_CPU_NVFP4_FORCE_TIER": bad_tier,
                }
                subprocess.run(
                    [sys.executable, "-c", guard_probe], env=guard_env, check=True
                )

    @skipIfTorchDynamo("subprocess env-var tier switching")
    @parametrize("tier", ["scalar", "avx2", "base", "vbmi"])
    def test_nvfp4_forced_tier_parity(self, tier):
        test_dir = os.path.dirname(os.path.abspath(__file__))
        runner = (
            f"import sys; sys.path.insert(0, {test_dir!r}); "
            "import test_scaled_matmul_cpu as m\n"
            "try:\n"
            "  m._run_forced_tier_suite()\n"
            "except ValueError as e:\n"
            "  if 'is not supported on this CPU' in str(e):\n"
            "    print(e); sys.exit(77)\n"
            "  raise\n"
        )
        if tier == "avx2":
            if torch.backends.cpu.get_cpu_capability() not in ("AVX2", "AVX512"):
                self.skipTest("AVX2 capability not available on this CPU")
            env = {**_clean_cpu_env(), "ATEN_CPU_CAPABILITY": "avx2"}
        else:
            env = {**_clean_cpu_env(), "TORCH_CPU_NVFP4_FORCE_TIER": tier}
        proc = subprocess.run(
            [sys.executable, "-c", runner], env=env, capture_output=True, text=True
        )
        if proc.returncode == 77:
            self.skipTest(proc.stdout.strip())
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

        if tier == "scalar":
            bad_probe = (
                "import torch\n"
                "from torch.nn.functional import scaled_mm, ScalingType\n"
                "a = torch.zeros((1, 64), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)\n"
                "b = torch.zeros((8, 64), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)\n"
                "sa = torch.ones((1, 8), dtype=torch.float8_e4m3fn)\n"
                "sb = torch.ones((8, 8), dtype=torch.float8_e4m3fn)\n"
                "r = ScalingType.BlockWise1x16\n"
                "try:\n"
                "  scaled_mm(a, b.t(), scale_a=sa, scale_recipe_a=r, "
                "scale_b=sb, scale_recipe_b=r, output_dtype=torch.float32)\n"
                "  raise SystemExit('expected ValueError')\n"
                "except ValueError as e:\n"
                "  assert 'unknown tier' in str(e), str(e)\n"
            )
            bad_env = {**_clean_cpu_env(), "TORCH_CPU_NVFP4_FORCE_TIER": "bogus"}
            subprocess.run([sys.executable, "-c", bad_probe], env=bad_env, check=True)

    @skipIfTorchDynamo("multithreaded TLS workspace and thread-count stress")
    def test_nvfp4_skinny_n_m_parallel_and_workspace(self):
        # Ensure >=4 threads so skinny-N M-parallel executes even on 1-2 thread CI shards.
        prev_threads = torch.get_num_threads()
        changed_threads = prev_threads < 4
        try:
            if changed_threads:
                torch.set_num_threads(4)
            for M, K, N in ((256, 256, 16), (137, 144, 13), (143, 144, 7)):
                swz = _SWZ32 if N != 16 else _NO_SWZ
                a_q, a_s = _make_nvfp4_operand(M, K, seed=6001 + M)
                b_nk, b_s = _make_nvfp4_operand(N, K, seed=6002 + N)
                sa = to_blocked(a_s) if swz == _SWZ32 else a_s
                sb = to_blocked(b_s) if swz == _SWZ32 else b_s
                gen = torch.Generator(device="cpu").manual_seed(6003)
                bias_f32 = torch.randn((N,), generator=gen, dtype=torch.float32)
                for dtype in (torch.float32, torch.bfloat16):
                    bias = bias_f32.to(dtype)
                    got = _v2(
                        a_q,
                        b_nk.t(),
                        sa,
                        sb,
                        swz_a=swz,
                        swz_b=swz,
                        bias=bias,
                        dtype=dtype,
                    )
                    ref = _reference_nvfp4_mm(
                        a_q, a_s, b_nk, b_s, bias=bias, dtype=dtype
                    )
                    tol = 1e-4 if dtype == torch.float32 else 2e-2
                    self.assertEqual(got, ref, atol=tol, rtol=tol)
        finally:
            if changed_threads:
                torch.set_num_threads(prev_threads)

        # Concurrent TLS scratch alloc -> grow+free (K=512 -> K=1024) -> reuse (K=512).
        a_512, sa_512 = _make_nvfp4_operand(64, 512, seed=6101)
        b_512, sb_512 = _make_nvfp4_operand(64, 512, seed=6102)
        ref_512 = _reference_nvfp4_mm(a_512, sa_512, b_512, sb_512, dtype=torch.float32)
        a_1024, sa_1024 = _make_nvfp4_operand(64, 1024, seed=6103)
        b_1024, sb_1024 = _make_nvfp4_operand(64, 1024, seed=6104)
        ref_1024 = _reference_nvfp4_mm(
            a_1024, sa_1024, b_1024, sb_1024, dtype=torch.float32
        )

        def _tls_cycle():
            o1 = _v2(a_512, b_512.t(), sa_512, sb_512, dtype=torch.float32)
            o2 = _v2(a_1024, b_1024.t(), sa_1024, sb_1024, dtype=torch.float32)
            o3 = _v2(a_512, b_512.t(), sa_512, sb_512, dtype=torch.float32)
            return o1, o2, o3

        with ThreadPoolExecutor(max_workers=4) as pool:
            for fut in [pool.submit(_tls_cycle) for _ in range(4)]:
                o1, o2, o3 = fut.result()
                self.assertEqual(o1, ref_512, atol=1e-4, rtol=1e-4)
                self.assertEqual(o2, ref_1024, atol=1e-4, rtol=1e-4)
                self.assertEqual(o3, ref_512, atol=1e-4, rtol=1e-4)

        # > 2 MiB heap fallback (M=64, K=16512 -> 64 * 1032 * 32 = 2,113,536 B = 2.016 MiB).
        a_big, sa_big = _make_nvfp4_operand(64, 16512, seed=6201)
        b_big, sb_big = _make_nvfp4_operand(64, 16512, seed=6202)
        ref_big = _reference_nvfp4_mm(a_big, sa_big, b_big, sb_big, dtype=torch.float32)
        got_big = _v2(a_big, b_big.t(), sa_big, sb_big, dtype=torch.float32)
        self.assertEqual(got_big, ref_big, atol=1e-3, rtol=1e-4)

        # Valid contiguous K_packed == 1 (K == 2) with non-unit inner stride.
        a_k1_u8 = torch.tensor([[0x21, 0x34, 0x56, 0x78]], dtype=torch.uint8).t()
        b_k1_u8 = torch.tensor([[0x12, 0x43, 0x65]], dtype=torch.uint8).t()
        a_k1 = a_k1_u8.view(torch.float4_e2m1fn_x2)
        b_k1 = b_k1_u8.view(torch.float4_e2m1fn_x2)
        self.assertTrue(a_k1.is_contiguous() and b_k1.is_contiguous())
        sa_k1 = torch.ones((4, 1), dtype=torch.float8_e4m3fn)
        sb_k1 = torch.ones((3, 1), dtype=torch.float8_e4m3fn)
        got_k1 = _v2(a_k1, b_k1.t(), sa_k1, sb_k1, dtype=torch.float32)
        ref_k1 = _reference_nvfp4_mm(
            a_k1.contiguous(), sa_k1, b_k1.contiguous(), sb_k1, dtype=torch.float32
        )
        self.assertEqual(got_k1, ref_k1, atol=1e-4, rtol=1e-4)


instantiate_parametrized_tests(TestScaledMatmulCPU)

if __name__ == "__main__":
    run_tests()
