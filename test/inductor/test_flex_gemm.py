# Owner(s): ["module: inductor"]

import contextlib
import dataclasses
import importlib
import inspect
import itertools
import math
import os
import re
import struct
import subprocess
import sys
import unittest
from types import SimpleNamespace
from typing import get_args
from unittest import mock

import torch
import torch.nn.functional as F
from torch._higher_order_ops import flex_gemm
from torch._higher_order_ops.flex_gemm import (
    _SUPPORTED_FLEX_GEMM_OP_NAMES,
    nvfp4_pack,
    to_blocked,
)
from torch._higher_order_ops.inline_asm_elementwise import inline_asm_elementwise
from torch._inductor import config as inductor_config, ir
from torch._inductor.exc import InductorError
from torch._inductor.heuristics.template.flex_gemm import (
    flex_gemm_default_config,
    flex_gemm_search_space,
)
from torch._inductor.kernel.flex_gemm import lowering
from torch._inductor.ops_handler import ReductionType
from torch._inductor.utils import run_and_get_code
from torch._subclasses.fake_tensor import FakeTensorMode, is_fake, maybe_get_fake_mode
from torch.testing import FileCheck
from torch.testing._internal.common_cuda import (
    BF16X9_SUPPORTED,
    CDNA5OrLater,
    PLATFORM_SUPPORTS_BF16,
    PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM,
    RDNA3OrLater,
    SM100OrLater,
    SM120OrLater,
    SM90OrLater,
    TEST_CUDA,
    xfailIfSM120OrLater,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_quantized import (
    _float32_to_float4_e2m1fn_x2,
    data_to_nvfp4_scale,
    from_blocked,
    to_blocked as to_blocked_reference,
    to_mxfp,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    recover_orig_fp32_precision,
    run_tests,
    skipIfNoCuteDSL,
    subtest,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_CUDA_AND_TRITON


def mx_e8m0_scale(
    amax: torch.Tensor,
    max_value: float = 448.0,
    rounding: str | None = None,
) -> torch.Tensor:
    """Encode E8M0 scales with public tensor operations and inline assembly."""
    if (
        not isinstance(max_value, float)
        or not math.isfinite(max_value)
        or max_value <= 0
    ):
        raise ValueError(
            "mx_e8m0_scale max_value must be a finite positive float, "
            f"got {max_value!r}"
        )
    if rounding not in (None, "floor", "rceil"):
        raise ValueError(
            "mx_e8m0_scale rounding must be 'floor', 'rceil', or None, "
            f"got {rounding!r}"
        )
    rounding = "rceil" if rounding is None else rounding
    max_abs = amax.float()
    if torch.compiler.is_compiling() or is_fake(max_abs):
        if rounding == "rceil":
            conversion_input = max_abs / max_value
            instruction = "cvt.rp.satfinite.ue8m0x2.f32"
            infinity_bits = None
        else:
            max_power = math.floor(math.log2(max_value))
            conversion_input = max_abs * 2.0**-max_power
            instruction = "cvt.rz.ue8m0x2.f32"
            infinity_bits = (
                struct.unpack("<I", struct.pack("<f", 2.0 ** (128 - max_power)))[0]
                if max_power > 0
                else None
            )
        asm = f"{instruction} $0, 0.0, $1;"
        if infinity_bits is not None:
            asm = (
                "{ .reg .pred is_inf; .reg .f32 finite; "
                "testp.infinite.f32 is_inf, $1; "
                f"selp.f32 finite, 0f{infinity_bits:08x}, $1, is_inf; "
                f"{instruction} $0, 0.0, finite; }}"
            )
        return inline_asm_elementwise(
            conversion_input,
            asm_str=asm,
            constraints="=h,r",
            dtype=torch.float8_e8m0fnu,
        )

    if rounding == "floor":
        max_power = math.floor(math.log2(max_value))
        exponent = ((max_abs.view(torch.int32) >> 23) & 0xFF) - 127
        encoded = torch.clamp(exponent - max_power, min=-127, max=128) + 127
    else:
        bits = (max_abs / max_value).view(torch.int32)
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        encoded = exponent + (mantissa != 0).to(torch.int32)
        encoded = torch.where(
            (exponent == 0) & (mantissa <= 0x400000),
            torch.zeros_like(encoded),
            encoded,
        )
        encoded = torch.clamp(encoded, max=254)
    encoded = encoded.to(torch.uint8)
    encoded = torch.where(torch.isnan(max_abs), torch.full_like(encoded, 255), encoded)
    return encoded.view(torch.float8_e8m0fnu)


def nvfp4_e4m3_scale(amax: torch.Tensor, max_value: float = 6.0) -> torch.Tensor:
    """Compute the ordinary E4M3 scale used by NVFP4 test epilogues."""
    if (
        not isinstance(max_value, float)
        or not math.isfinite(max_value)
        or max_value <= 0
    ):
        raise ValueError(
            "nvfp4_e4m3_scale max_value must be a finite positive float, "
            f"got {max_value!r}"
        )
    return torch.clamp(
        amax.float() / max_value,
        min=torch.finfo(torch.float8_e4m3fn).tiny,
        max=torch.finfo(torch.float8_e4m3fn).max,
    ).to(torch.float8_e4m3fn)


class TestFlexGemmRuntimeImport(TestCase):
    def test_import_does_not_load_vendored_quack(self):
        for name in list(sys.modules):
            if name == "torch._vendor.quack" or name.startswith("torch._vendor.quack."):
                del sys.modules[name]
        sys.modules.pop("torch._inductor.kernel.flex_gemm.runtime", None)
        importlib.import_module("torch._inductor.kernel.flex_gemm.runtime")
        self.assertNotIn("torch._vendor.quack", sys.modules)

    def test_quack_support_probe_requires_cutlass(self):
        with mock.patch.object(lowering.importlib.util, "find_spec", return_value=None):
            self.assertFalse(lowering.has_flex_gemm_quack())
        with mock.patch.object(
            lowering.importlib.util,
            "find_spec",
            side_effect=lambda name: SimpleNamespace() if name == "cutlass" else None,
        ):
            self.assertFalse(lowering.has_flex_gemm_quack())
        with mock.patch.object(
            lowering.importlib.util, "find_spec", return_value=SimpleNamespace()
        ):
            self.assertTrue(lowering.has_flex_gemm_quack())


@instantiate_parametrized_tests
class TestFlexGemmOutputLayout(TestCase):
    @parametrize("capacity", (9, 10, 11, 12))
    @parametrize("swap_ab", (False, True))
    def test_blocked_layout_supports_config(self, capacity, swap_ab):
        from torch._inductor.kernel.flex_gemm.output_layout import BLOCKED_128X4

        config = SimpleNamespace(
            device_capacity=capacity,
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            swap_ab=swap_ab,
        )
        self.assertEqual(
            BLOCKED_128X4.supports_config_fn(config, 1, 32), capacity in (10, 11)
        )
        self.assertFalse(BLOCKED_128X4.supports_config_fn(config, 0, 32))

    def test_builtin_layout_contracts(self):
        from torch._inductor.kernel.flex_gemm.output_layout import (
            BLOCKED_128X4,
            TRANSPOSED,
        )

        self.assertEqual(BLOCKED_128X4.carrier_shape_fn(2, 129, 5), (2, 2, 2, 512))
        blocked_config = SimpleNamespace(
            device_capacity=10,
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            swap_ab=False,
        )
        self.assertTrue(BLOCKED_128X4.supports_config_fn(blocked_config, 1, 32))
        self.assertFalse(BLOCKED_128X4.supports_config_fn(blocked_config, 0, 32))
        with self.assertRaisesRegex(NotImplementedError, "only axis 1"):
            BLOCKED_128X4.validate_geometry(SimpleNamespace(axis=0))

        carrier = torch.empty(24)
        transposed = TRANSPOSED.runtime_view(carrier, 2, 3, 4)
        self.assertEqual(transposed.shape, (2, 4, 3))
        self.assertEqual(transposed.stride(), (12, 3, 1))
        self.assertTrue(
            TRANSPOSED.supports_config_fn(SimpleNamespace(swap_ab=False), 0, 8)
        )
        self.assertFalse(
            TRANSPOSED.supports_config_fn(SimpleNamespace(swap_ab=True), 0, 8)
        )
        singleton = torch.empty(4).as_strided((4, 1), (1, 4))
        TRANSPOSED.validate_carrier_fn(singleton)
        with self.assertRaisesRegex(ValueError, "must be contiguous"):
            TRANSPOSED.validate_carrier_fn(torch.empty_strided((4, 3), (4, 1)))

    def test_layout_passes_first_class_callbacks_to_quack(self):
        from torch._inductor.kernel.flex_gemm import output_layout

        tensor_fn = mock.Mock()
        fake_shape_fn = mock.Mock()
        constructor = mock.Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
        grouped_reduce = SimpleNamespace(GroupedLocalReduceOutputLayout=constructor)
        cutedsl = SimpleNamespace(
            blocked_128x4_output_tensor=tensor_fn,
            blocked_128x4_fake_shape=fake_shape_fn,
        )
        with mock.patch.object(
            output_layout, "output_layout_cutedsl", return_value=cutedsl
        ):
            quack_layout = output_layout.BLOCKED_128X4.quack_layout(grouped_reduce)

        self.assertIs(quack_layout.tensor_fn, tensor_fn)
        self.assertIs(quack_layout.fake_shape_fn, fake_shape_fn)
        self.assertIs(
            quack_layout.carrier_shape_fn,
            output_layout.blocked_128x4_carrier_shape,
        )
        self.assertIs(
            quack_layout.validate_carrier_fn,
            output_layout.blocked_128x4_validate_carrier,
        )
        self.assertEqual(
            output_layout.BLOCKED_128X4.codegen_reference(),
            "flex_gemm_output_layout.BLOCKED_128X4",
        )
        with self.assertRaisesRegex(ValueError, "must be bound"):
            dataclasses.replace(
                output_layout.BLOCKED_128X4, symbol="MISSING"
            ).codegen_reference()

    def test_blocked_layout_owns_carrier_validation(self):
        from torch._inductor.kernel.flex_gemm.output_layout import BLOCKED_128X4

        BLOCKED_128X4.validate_carrier_fn(torch.empty(8))
        with self.assertRaisesRegex(ValueError, "carrier must be contiguous"):
            BLOCKED_128X4.validate_carrier_fn(torch.empty(4, 4).t())


def _skip_unless_quack_deps(test, block_copy=False):
    # The vendored QuACK imports tvm_ffi, and its copy utils import
    # cutlass.utils.block_copy, which older nvidia-cutlass-dsl releases (e.g.
    # fbcode's default) do not provide.
    if importlib.util.find_spec("tvm_ffi") is None:
        test.skipTest("vendored QuACK needs tvm_ffi")
    if block_copy:
        if not hasattr(importlib.import_module("cutlass.utils"), "block_copy"):
            test.skipTest("vendored QuACK needs a newer nvidia-cutlass-dsl")


@instantiate_parametrized_tests
class TestFlexGemmRuntimeHelpers(TestCase):
    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    @parametrize("capacity", (10, 11))
    def test_quack_config_space_includes_device_default(self, capacity):
        _skip_unless_quack_deps(self)
        from torch._vendor.quack.gemm_config import (
            _default_config_for_cap,
            get_all_configs,
        )

        configs = [c for c in get_all_configs() if c.device_capacity == capacity]
        self.assertTrue(configs)
        self.assertIn(_default_config_for_cap(capacity), configs)

    @recover_orig_fp32_precision
    def test_quack_fp32_operands_follow_matmul_precision(self):
        def operand(dtype, device="cuda"):
            return SimpleNamespace(
                get_dtype=lambda: dtype,
                get_device_or_error=lambda: torch.device(device),
            )

        fp32 = operand(torch.float32)
        torch.set_float32_matmul_precision("highest")
        with self.assertRaisesRegex(
            NotImplementedError,
            r"fp32_precision is 'ieee'.*set_float32_matmul_precision\('high'\)",
        ):
            lowering.check_quack_fp32_operand(fp32)
        lowering.check_quack_fp32_operand(operand(torch.bfloat16))
        lowering.check_quack_fp32_operand(operand(torch.float16))
        lowering.check_quack_fp32_operand(operand(torch.float32, device="cpu"))
        lowering.check_quack_fp32_operand(operand(torch.float32, device="xpu"))
        for precision in ("high", "medium"):
            torch.set_float32_matmul_precision(precision)
            lowering.check_quack_fp32_operand(fp32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = True
        lowering.check_quack_fp32_operand(fp32)

        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = False
        with self.assertRaisesRegex(NotImplementedError, r"fp32_precision is 'ieee'"):
            lowering.check_quack_fp32_operand(fp32)

    @parametrize(
        "case",
        (
            # (name, group sizes, K, total_M or None, extra scale rows, form)
            ("ragged", (200, 0, 130, 182), 256, None, 0, "rows"),
            ("tile_multiples", (128, 256, 0, 128), 256, None, 0, "rows"),
            ("leading_empty_tail_rows", (0, 0, 300, 5), 256, 384, 0, "rows"),
            ("one_row_groups", (1, 3, 17, 129, 0, 255, 2, 1), 256, None, 0, "rows"),
            ("zero_tokens", (0, 0, 0), 256, None, 0, "rows"),
            # 12-byte scale rows are copied as 4-byte words.
            ("int32_words", (200, 0, 130, 182), 384, None, 0, "rows"),
            ("extra_rows", (200, 0, 130, 182), 256, None, 7, "rows"),
            ("undersized", (200, 0, 130, 182), 256, None, -129, "rows"),
            ("column_major", (200, 0, 130, 182), 384, None, 0, "column_major"),
            # Public K // 32 = 2 columns of 4-byte rows plus a partial trailing row.
            ("public_columns_tail", (200, 0, 130, 182), 64, None, 0, "public_tail"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_varlen_m_scale_layout_matches_reference(self, case):
        _, seqlens, k, total_m, extra_rows, form = case
        offs = torch.tensor(seqlens).cumsum(0).to(torch.int32)
        starts = [0, *offs.tolist()]
        total_m = total_m or starts[-1]
        row_bytes = math.ceil(k / 128) * 4
        public_rows = sum(math.ceil(m / 128) for m in seqlens) * 128
        scale = torch.randint(
            256, (public_rows + extra_rows, row_bytes), dtype=torch.uint8
        )
        scale_e8m0 = scale.view(torch.float8_e8m0fnu)
        if form == "column_major":
            scale_e8m0 = scale_e8m0.t().contiguous().t()
        elif form == "public_tail":
            tail = torch.randint(256, (k // 32,), dtype=torch.uint8)
            scale_e8m0 = torch.cat([scale.flatten(), tail]).view(-1, k // 32)
            scale_e8m0 = scale_e8m0.view(torch.float8_e8m0fnu)

        actual, cu_seqlens = lowering.quack_varlen_m_scale_layout(
            scale_e8m0, offs, torch.empty(total_m, k, dtype=torch.float8_e4m3fn)
        )

        # Group g's padded public rows move to QuACK's tile starts[g] // 128 + g;
        # rows an undersized scale lacks read as E8M0 NaN.
        source = torch.cat([scale, scale.new_full((public_rows, row_bytes), 255)])
        expected = scale.new_zeros(
            ((total_m + 127) // 128 + len(seqlens)) * 128, row_bytes
        )
        public_start = 0
        for group, (start, end) in enumerate(itertools.pairwise(starts)):
            rows = math.ceil((end - start) / 128) * 128
            dst_start = (start // 128 + group) * 128
            expected[dst_start : dst_start + rows] = source[
                public_start : public_start + rows
            ]
            public_start += rows
        self.assertEqual(actual.view(-1, row_bytes), expected)
        self.assertEqual(cu_seqlens, torch.tensor(starts, dtype=torch.int32))

    def test_quack_cache_dir_follows_inductor_cache_dir(self):
        from torch._inductor.kernel.flex_gemm.runtime import inductor_quack_cache_dir
        from torch._inductor.utils import fresh_cache

        # Memoization must respect fresh_cache() changes to TORCHINDUCTOR_CACHE_DIR.
        seen = set()
        for _ in range(2):
            with fresh_cache():
                root = os.environ["TORCHINDUCTOR_CACHE_DIR"]
                self.assertEqual(
                    inductor_quack_cache_dir(),
                    os.path.join(os.path.abspath(root), "quack"),
                )
                seen.add(root)
        self.assertEqual(len(seen), 2)

    def test_clamp_codegen_uses_public_cutlass_api(self):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            FlexGemmCuteDSLOpOverrides,
        )

        self.assertEqual(
            FlexGemmCuteDSLOpOverrides.clamp("x", "lower", "upper"),
            "cutlass.min(cutlass.max(x, lower), upper)",
        )

    def test_tensorssa_math_respects_fast_math(self):
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import (
            use_cutedsl_fast_math,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            FlexGemmCuteDSLOpOverrides,
        )

        with use_cutedsl_fast_math(False):
            self.assertEqual(FlexGemmCuteDSLOpOverrides.sqrt("a"), "cute.math.sqrt(a)")
        with use_cutedsl_fast_math(True):
            self.assertEqual(
                FlexGemmCuteDSLOpOverrides.sqrt("a"),
                "cute.math.sqrt(a, fastmath=True)",
            )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    def test_epimod_cache_identity_and_capture_load_selection(self):
        from torch._inductor.kernel.flex_gemm import runtime
        from torch._inductor.kernel.flex_gemm.quack_ops.col_load import ScalarColVecLoad
        from torch._vendor.quack.epilogue.ops import ColVecLoad, RowVecLoad

        def epilogue_fn(acc, operand0):
            return {"D": acc + operand0}

        def build(dtype, kind="row", varlen_m=False):
            return runtime.flex_gemm_epimod(
                epilogue_fn,
                (dtype,),
                (kind,),
                0,
                None,
                None,
                varlen_m=varlen_m,
            )

        with mock.patch.object(runtime, "_EPIMOD_CACHE", {}):
            fp32 = build(torch.float32)
            self.assertIs(fp32, build(torch.float32))
            self.assertIsNot(fp32, build(torch.bfloat16))
            for dtype in (
                torch.uint8,
                torch.float16,
                torch.bfloat16,
                torch.float32,
                torch.int64,
            ):
                with self.subTest(dtype=str(dtype)):
                    dense = build(dtype, "col")
                    varlen = build(dtype, "col", True)
                    self.assertIsNot(dense, varlen)
                    self.assertIs(varlen, build(dtype, "col", True))
                    self.assertIs(type(dense.ops["operand0"]), ColVecLoad)
                    self.assertIs(
                        type(varlen.ops["operand0"]),
                        ScalarColVecLoad if dtype.itemsize < 4 else ColVecLoad,
                    )
                    self.assertIs(
                        type(build(dtype, "row", True).ops["operand0"]), RowVecLoad
                    )

    @staticmethod
    def searchSpaceKey(
        tile_m,
        tile_n,
        cluster_m,
        cluster_n,
        dynamic,
        *,
        swap_ab=False,
        device_capacity=10,
    ):
        fields = dict(
            tile_m=tile_m,
            tile_n=tile_n,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            is_dynamic_persistent=dynamic,
            swap_ab=swap_ab,
            pingpong=False,
            device_capacity=device_capacity,
            tile_k=None,
            num_warps=None,
            cluster_k=1,
            split_k=1,
            max_swizzle_size=8,
            use_tma_gather=False,
        )
        return tuple(sorted(fields.items()))

    def test_flex_gemm_search_space(self):
        key = self.searchSpaceKey
        default = key(256, 256, 2, 1, True)
        legal = (
            default,
            key(128, 32, 1, 1, True),
            key(128, 128, 1, 1, False),
            key(128, 256, 2, 1, True, swap_ab=True),
            key(128, 256, 2, 1, True),
        )
        self.assertEqual(
            flex_gemm_search_space(legal),
            (key(128, 256, 2, 1, True), default, key(128, 128, 1, 1, False)),
        )
        with inductor_config.patch(max_autotune_gemm_search_space="EXHAUSTIVE"):
            self.assertEqual(flex_gemm_search_space(legal), legal)

        no_match = (
            key(128, 256, 2, 1, True, swap_ab=True),
            key(128, 32, 1, 1, True),
        )
        self.assertEqual(flex_gemm_search_space(no_match), no_match)
        odd_default = (
            key(128, 32, 1, 1, True),
            key(128, 128, 1, 1, False),
        )
        self.assertEqual(flex_gemm_search_space(odd_default), odd_default)
        sm120 = tuple(
            key(128, tile_n, 1, 1, True, device_capacity=12)
            for tile_n in range(16, 256 + 1, 16)
        )
        self.assertEqual(flex_gemm_search_space(sm120), sm120[:12])

    @parametrize(
        "m,varlen,include_skinny",
        (
            (32, False, True),
            (128, False, True),
            (129, False, False),
            (2048, False, False),
            (32, True, False),
        ),
    )
    def test_flex_gemm_skinny_search_space(self, m, varlen, include_skinny):
        key = self.searchSpaceKey
        default = key(128, 128, 2, 1, True)
        skinny = (
            key(128, 32, 2, 1, True, swap_ab=True),
            key(128, 32, 2, 2, False, swap_ab=True),
        )
        m64 = key(64, 64, 1, 1, True)
        legal = (default, skinny[1], key(128, 64, 1, 1, True), m64, skinny[0])
        expected = (default, *skinny, m64) if include_skinny else (default,)
        self.assertEqual(
            flex_gemm_search_space(legal, varlen=varlen, dense_shape=(m, 2048)),
            expected,
        )

    def test_flex_gemm_dense_default_config_by_shape(self):
        key = self.searchSpaceKey
        quack_default = key(256, 256, 2, 1, True)
        default, skinny = key(128, 256, 2, 1, True), key(128, 192, 2, 1, True)
        large_rect, large = quack_default, key(256, 256, 2, 2, True)
        legal = (quack_default, key(128, 32, 1, 1, True), large, skinny, default)
        cases = {
            (256, 4096): skinny,
            (1024, 1024): skinny,
            (4096, 768): large,
            (4096, 1024): large_rect,
            (2048, 2048): large,
            (1024, 2048): default,
        }
        for shape, expected in cases.items():
            with self.subTest(shape=shape):
                self.assertEqual(
                    flex_gemm_default_config(legal, dense_shape=shape), expected
                )
        self.assertEqual(flex_gemm_default_config(legal), quack_default)
        # Unranked legal sets keep QuACK's default.
        unranked = (quack_default, key(128, 32, 1, 1, True))
        self.assertEqual(
            flex_gemm_default_config(unranked, dense_shape=(256, 256)), quack_default
        )

    def test_flex_gemm_fp8_varlen_default(self):
        key = self.searchSpaceKey
        varlen_default, fp8_default = (
            key(128, 128, 2, 1, True),
            key(128, 256, 2, 1, True),
        )
        legal = (key(256, 256, 2, 1, True), varlen_default, fp8_default)
        self.assertEqual(
            flex_gemm_default_config(legal, varlen=True, fp8=True), fp8_default
        )
        self.assertEqual(flex_gemm_default_config(legal, varlen=True), varlen_default)
        # Dense fp8 calls and illegal fp8 defaults keep their usual picks.
        self.assertEqual(flex_gemm_default_config(legal, fp8=True), legal[0])
        self.assertEqual(
            flex_gemm_default_config(legal[:2], varlen=True, fp8=True), varlen_default
        )

    def test_flex_gemm_varlen_search_space_and_default(self):
        key = self.searchSpaceKey
        quack_default = key(256, 256, 2, 1, True)
        varlen_default = key(128, 128, 2, 1, True)
        legal = (
            quack_default,
            key(128, 32, 1, 1, True),
            key(256, 256, 2, 2, False),
            key(128, 256, 2, 1, True),
            key(128, 128, 2, 1, False),
            varlen_default,
        )
        # Dense selection is unchanged by the varlen tables.
        self.assertEqual(flex_gemm_default_config(legal), quack_default)
        self.assertEqual(
            flex_gemm_search_space(legal),
            (key(128, 256, 2, 1, True), quack_default, varlen_default),
        )
        self.assertEqual(flex_gemm_default_config(legal, varlen=True), varlen_default)
        self.assertEqual(
            flex_gemm_search_space(legal, varlen=True),
            (
                varlen_default,
                key(256, 256, 2, 2, False),
                key(128, 128, 2, 1, False),
                quack_default,
                key(128, 256, 2, 1, True),
            ),
        )
        with inductor_config.patch(max_autotune_gemm_search_space="EXHAUSTIVE"):
            self.assertEqual(flex_gemm_search_space(legal, varlen=True), legal)
            self.assertEqual(
                flex_gemm_default_config(legal, varlen=True), varlen_default
            )
        # Legal sets without a ranked varlen config keep QuACK's default first.
        unranked = (key(256, 192, 2, 1, True), key(128, 32, 1, 1, True))
        self.assertEqual(flex_gemm_default_config(unranked, varlen=True), unranked[0])
        self.assertEqual(flex_gemm_search_space(unranked, varlen=True), unranked)
        # Grouped-main stores only accept cluster_n == 1 configs (tile_m 128 needs
        # cluster_m 1); the varlen table ranks three of them after the others.
        output_contraction_legal = (
            quack_default,
            key(128, 128, 1, 1, False),
            key(256, 128, 2, 1, True),
            key(128, 128, 1, 1, True),
        )
        self.assertEqual(
            flex_gemm_default_config(output_contraction_legal, varlen=True),
            key(128, 128, 1, 1, True),
        )
        self.assertEqual(
            flex_gemm_search_space(output_contraction_legal, varlen=True),
            (key(128, 128, 1, 1, True), key(256, 128, 2, 1, True), quack_default),
        )

    @parametrize(
        "reduction_type",
        get_args(ReductionType),
        name_fn=lambda reduction_type: reduction_type,
    )
    def test_tensorssa_reduction_table_covers_inductor_vocabulary(self, reduction_type):
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import (
            tensorssa_reduction,
            TENSORSSA_REDUCTIONS,
        )

        expected = {
            "sum": ("cute.ReductionOp.ADD", "0.0", "lhs + rhs"),
            "prod": ("cute.ReductionOp.MUL", "1.0", "lhs * rhs"),
            "max": (
                "cute.ReductionOp.MAX",
                'float("-inf")',
                "cutlass.max(lhs, rhs)",
            ),
            "min": (
                "cute.ReductionOp.MIN",
                'float("inf")',
                "cutlass.min(lhs, rhs)",
            ),
        }
        self.assertEqual(set(TENSORSSA_REDUCTIONS), set(expected))
        if reduction_type not in expected:
            with self.assertRaisesRegex(
                NotImplementedError,
                f"{reduction_type} does not map to a CuTe TensorSSA reduction",
            ):
                tensorssa_reduction(reduction_type)
            return

        actual = tensorssa_reduction(reduction_type)
        self.assertIs(actual, TENSORSSA_REDUCTIONS[reduction_type])
        self.assertEqual(
            (actual.cute_op, actual.init_val, actual.combine_expr),
            expected[reduction_type],
        )

    @parametrize(
        "reduction_type,op_name,init_val",
        (
            ("sum", "ADD", 0.0),
            ("prod", "MUL", 1.0),
            ("max", "MAX", float("-inf")),
            ("min", "MIN", float("inf")),
        ),
    )
    def test_materialize_tensorssa_reduction_reuses_descriptor(
        self, reduction_type, op_name, init_val
    ):
        from torch._inductor.codegen.cutedsl.cutedsl_op_overrides import (
            tensorssa_reduction,
        )
        from torch._inductor.kernel import gemm_epilogue_codegen

        descriptor = tensorssa_reduction(reduction_type)
        reduction_ops = SimpleNamespace(
            ADD=object(), MUL=object(), MAX=object(), MIN=object()
        )
        cute = SimpleNamespace(ReductionOp=reduction_ops)
        combine = object()
        with mock.patch.object(
            gemm_epilogue_codegen,
            "materialize_epilogue_function",
            side_effect=(combine, lambda: init_val),
        ) as materialize:
            reduction = gemm_epilogue_codegen.materialize_tensorssa_reduction(
                reduction_type, cute
            )

        self.assertIs(reduction.reduce_op, getattr(reduction_ops, op_name))
        self.assertEqual(reduction.init_val, init_val)
        self.assertIs(reduction.combine, combine)
        self.assertEqual(
            [call.args[0] for call in materialize.call_args_list],
            [
                f"def combine(lhs, rhs):\n    return {descriptor.combine_expr}",
                f"def init():\n    return {descriptor.init_val}",
            ],
        )
        for call in materialize.call_args_list:
            self.assertIs(call.args[1], cute)

    @parametrize(
        "case",
        (
            (
                "sigmoid_fp16",
                torch.ops.aten.sigmoid.default,
                torch.float16,
                (torch.float32, torch.float16),
                torch.float16,
            ),
            (
                "sigmoid_bf16",
                torch.ops.aten.sigmoid.default,
                torch.bfloat16,
                (torch.float32, torch.bfloat16),
                torch.bfloat16,
            ),
            (
                "sigmoid_int",
                torch.ops.aten.sigmoid.default,
                torch.int32,
                (torch.float32,),
                torch.float32,
            ),
            (
                "sigmoid_bool",
                torch.ops.aten.sigmoid.default,
                torch.bool,
                (torch.float32,),
                torch.float32,
            ),
            (
                "silu_fp16",
                torch.ops.aten.silu.default,
                torch.float16,
                (torch.float32, torch.float16),
                torch.float16,
            ),
            (
                "silu_bf16",
                torch.ops.aten.silu.default,
                torch.bfloat16,
                (torch.float32, torch.bfloat16),
                torch.bfloat16,
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_fast_math_decompositions_preserve_type_promotion(self, case):
        from torch._higher_order_ops.flex_gemm import flex_gemm_body_decomposition_table
        from torch._inductor.decomposition import decompositions
        from torch.fx.experimental.proxy_tensor import make_fx

        _, op, input_dtype, conversion_dtypes, result_dtype = case
        decomposition_table = flex_gemm_body_decomposition_table(
            {"backend": "QUACK", "fast_math": True}, decompositions
        )
        graph_module = make_fx(
            lambda x: op(x), decomposition_table=decomposition_table
        )(torch.ones(4, dtype=input_dtype))

        self.assertEqual(
            tuple(
                node.args[1]
                for node in graph_module.graph.nodes
                if node.target is torch.ops.prims.convert_element_type.default
            ),
            conversion_dtypes,
        )
        self.assertEqual(
            graph_module(torch.ones(4, dtype=input_dtype)).dtype, result_dtype
        )
        self.assertTrue(
            any(
                node.target is torch.ops.aten.tanh.default
                for node in graph_module.graph.nodes
            )
        )

    def test_quant_scale_fake_strides_match_eager(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        amax = torch.rand(2, 1).expand(2, 4)
        ops = (mx_e8m0_scale, nvfp4_e4m3_scale)
        eager_strides = tuple(op(amax).stride() for op in ops)
        with FakeTensorMode() as mode:
            fake_amax = mode.from_tensor(amax)
            for op, eager_stride in zip(ops, eager_strides):
                with self.subTest(op=str(op)):
                    self.assertEqual(op(fake_amax).stride(), eager_stride)

    def test_quant_scale_rounding_args(self):
        amax = torch.tensor(
            [0.0, 448.0, 449.0, 500.0, 511.0, 512.0, float("inf"), float("nan")]
        )
        floor = mx_e8m0_scale(amax, rounding="floor").view(torch.uint8)
        rceil = mx_e8m0_scale(amax, rounding="rceil").view(torch.uint8)

        self.assertEqual(
            floor,
            torch.tensor([0, 127, 127, 127, 127, 128, 247, 255], dtype=torch.uint8),
        )
        self.assertEqual(
            rceil,
            torch.tensor([0, 127, 128, 128, 128, 128, 254, 255], dtype=torch.uint8),
        )
        self.assertEqual(mx_e8m0_scale(amax).view(torch.uint8), rceil)
        with self.assertRaisesRegex(ValueError, "rounding must be"):
            mx_e8m0_scale(amax, rounding="nearest")
        with self.assertRaisesRegex(ValueError, "finite positive float"):
            nvfp4_e4m3_scale(amax, max_value=0.0)

    def test_nvfp4_pack_known_codes(self):
        from torch._higher_order_ops.flex_gemm import nvfp4_pack

        values = torch.tensor(
            [[0.25, 0.75], [-0.25, -0.75], [-6.0, 6.0]], dtype=torch.float32
        )
        packed = nvfp4_pack(values)
        self.assertEqual(packed.dtype, torch.float4_e2m1fn_x2)
        self.assertEqual(
            packed.view(torch.uint8),
            torch.tensor([0x20, 0xA8, 0x7F], dtype=torch.uint8),
        )

    def test_to_blocked_matches_reference_and_fake_shape(self):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.testing._internal.common_quantized import (
            to_blocked as reference_to_blocked,
        )

        scale = torch.arange(129 * 5, dtype=torch.float32).view(5, 129).mT
        self.assertFalse(scale.is_contiguous())
        self.assertEqual(to_blocked(scale), to_blocked(scale.contiguous()))
        self.assertEqual(to_blocked(scale), reference_to_blocked(scale))
        self.assertEqual(to_blocked(scale).shape, (2048,))

        with FakeTensorMode() as mode:
            blocked = to_blocked(mode.from_tensor(scale))
            self.assertEqual(blocked.shape, (2048,))
            self.assertEqual(blocked.dtype, scale.dtype)

        with self.assertRaisesRegex(ValueError, "expects a 2-D tensor"):
            to_blocked(torch.ones(4))

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    def test_quack_feed_main_host_guards_match_runtime_contract(self):
        _skip_unless_quack_deps(self, block_copy=True)
        from torch._inductor.kernel.flex_gemm.constraints import (
            LOCAL_REDUCE_FRAGMENT_WIDTH,
        )
        from torch._inductor.kernel.flex_gemm.quack_ops.grouped_reduce import (
            GROUPED_FRAGMENT_WIDTH,
        )

        self.assertEqual(LOCAL_REDUCE_FRAGMENT_WIDTH, GROUPED_FRAGMENT_WIDTH)

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    def test_grouped_n_reduce_rejects_sm120_config(self):
        _skip_unless_quack_deps(self, block_copy=True)
        from torch._inductor.kernel.flex_gemm.quack_ops.grouped_reduce import (
            grouped_reduce_supports_config,
        )
        from torch._vendor.quack.gemm_config import GemmConfig

        sm100 = GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=False, device_capacity=10
        )
        sm120 = dataclasses.replace(sm100, pingpong=True, device_capacity=12)
        sm120_coop = dataclasses.replace(sm100, pingpong=False, device_capacity=12)
        self.assertTrue(grouped_reduce_supports_config(sm100, axis=1, group=32))
        self.assertFalse(grouped_reduce_supports_config(sm120, axis=1, group=16))
        self.assertFalse(grouped_reduce_supports_config(sm120, axis=1, group=32))
        self.assertFalse(grouped_reduce_supports_config(sm120, axis=0, group=32))
        self.assertTrue(grouped_reduce_supports_config(sm120, axis=0, group=16))
        self.assertTrue(grouped_reduce_supports_config(sm120, axis=0, group=64))
        self.assertTrue(grouped_reduce_supports_config(sm120_coop, axis=0, group=32))

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    @parametrize("capacity", (9, 10, 11, 12))
    def test_swapped_grouped_n_reduce_supports_config(self, capacity):
        _skip_unless_quack_deps(self, block_copy=True)
        from torch._inductor.kernel.flex_gemm.quack_ops.grouped_reduce import (
            grouped_reduce_supports_config,
        )

        config = SimpleNamespace(
            device_capacity=capacity,
            tile_m=256,
            tile_n=256,
            cluster_m=2,
            cluster_n=1,
            swap_ab=True,
        )
        self.assertEqual(
            grouped_reduce_supports_config(config, axis=1, group=32),
            capacity in (10, 11),
        )
        self.assertFalse(grouped_reduce_supports_config(config, axis=0, group=32))

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    @parametrize("capacity", (9, 10, 11, 12))
    @parametrize("swap_ab", (False, True))
    def test_interleaved_supports_config(self, capacity, swap_ab):
        _skip_unless_quack_deps(self, block_copy=True)
        from torch._inductor.kernel.flex_gemm.quack_ops.interleaved import (
            InterleavedMainStore,
            InterleavedTileLoad,
        )

        config = SimpleNamespace(device_capacity=capacity, swap_ab=swap_ab)
        expected = capacity in (10, 11) and not swap_ab
        self.assertEqual(InterleavedMainStore("out").supports_config(config), expected)
        self.assertEqual(InterleavedTileLoad("h").supports_config(config), expected)

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    def test_grouped_main_store_sm90_legality(self):
        _skip_unless_quack_deps(self, block_copy=True)
        from torch._inductor.kernel.flex_gemm.quack_ops.main_store import (
            GroupedMainStore,
        )
        from torch._vendor.quack.gemm_config import GemmConfig

        sm90 = GemmConfig(
            tile_m=128, tile_n=128, cluster_m=1, pingpong=True, device_capacity=9
        )
        pair = GroupedMainStore("main", 2)
        self.assertTrue(pair.supports_config(sm90))
        self.assertTrue(pair.supports_config(dataclasses.replace(sm90, tile_n=192)))
        # The SM90 STSM store needs tile_n % 32; group 4 and paired fragment
        # reductions are not supported on SM90.
        self.assertFalse(pair.supports_config(dataclasses.replace(sm90, tile_n=208)))
        self.assertFalse(pair.supports_config(dataclasses.replace(sm90, swap_ab=True)))
        self.assertFalse(GroupedMainStore("main", 4).supports_config(sm90))
        self.assertFalse(
            GroupedMainStore("main", 2, min_fragment_n=64).supports_config(sm90)
        )

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    def test_grouped_reduce_sm90_legality(self):
        _skip_unless_quack_deps(self, block_copy=True)
        from torch._inductor.kernel.flex_gemm.quack_ops.grouped_reduce import (
            GroupedLocalReduce,
            GroupedLocalReduceFeed,
        )
        from torch._vendor.quack.gemm_config import GemmConfig

        pingpong = GemmConfig(
            tile_m=128, tile_n=128, cluster_m=2, pingpong=True, device_capacity=9
        )
        coop = dataclasses.replace(
            pingpong, tile_n=256, cluster_m=1, cluster_n=2, pingpong=False
        )

        def feed(group):
            return GroupedLocalReduceFeed("r", axis=0, group=group, combine="max")

        def sink(axis, group):
            return GroupedLocalReduce("r", axis=axis, group=group)

        sm120 = dataclasses.replace(coop, tile_n=128, cluster_n=1, device_capacity=12)
        sm100 = dataclasses.replace(sm120, device_capacity=10)
        split_n = dataclasses.replace(coop, tile_m=192, tile_n=192)
        for op, cfg, expected in (
            # WGMMA threads own rows r and r + 8; in-pass feed shuffles 8 row lanes.
            (feed(8), coop, True),
            (feed(16), coop, False),
            (feed(8), sm120, True),
            (feed(16), sm120, False),
            (feed(32), sm100, True),
            # Wide M sinks stitch warps inside one 64-row (pingpong/SM120) or 128-row (coop) subtile.
            (sink(0, 16), pingpong, True),
            (sink(0, 64), pingpong, True),
            (sink(0, 128), pingpong, False),
            (sink(0, 128), coop, True),
            (sink(0, 64), sm120, True),
            (sink(0, 128), sm120, False),
            # N sinks fold interleaved column runs; cooperative N-split tiles are unsupported.
            (sink(1, 4), coop, True),
            (sink(1, 128), coop, True),
            (sink(1, 32), split_n, False),
        ):
            self.assertEqual(op.supports_config(cfg), expected)
        self.assertIn("axis-0 groups <= 8", feed(16).config_support_error([coop]))

    def test_post_grad_addmm_fusion_preserves_flex_gemm_body_mm(self):
        from torch._higher_order_ops.flex_gemm import mark_flex_gemm_body_gemm_node
        from torch._inductor.fx_passes.post_grad import is_valid_addmm_fusion
        from torch.fx.experimental.proxy_tensor import make_fx

        graph_module = make_fx(lambda a, b, bias: torch.mm(a, b) + bias)(
            torch.randn(4, 8), torch.randn(8, 16), torch.randn(16)
        )
        placeholders = [
            node for node in graph_module.graph.nodes if node.op == "placeholder"
        ]
        match = SimpleNamespace(
            args=tuple(placeholders[:2]),
            kwargs={"inp": placeholders[2]},
            nodes=list(graph_module.graph.nodes),
        )
        self.assertTrue(is_valid_addmm_fusion(match))

        mark_flex_gemm_body_gemm_node(graph_module, torch.ops.aten.mm.default)
        self.assertFalse(is_valid_addmm_fusion(match))

    @parametrize(
        "case",
        (
            (
                "addmm",
                torch.ops.aten.addmm.default,
                ((4, 16), (4, 8), (8, 16)),
            ),
            (
                "baddbmm",
                torch.ops.aten.baddbmm.default,
                ((2, 4, 16), (2, 4, 8), (2, 8, 16)),
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_post_grad_unfuse_preserves_flex_gemm_body_gemm(self, case):
        from torch._higher_order_ops.flex_gemm import mark_flex_gemm_body_gemm_node
        from torch._inductor.fx_passes.post_grad import (
            should_prefer_unfused_addmm,
            should_prefer_unfused_baddbmm,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx

        _, gemm_op, input_shapes = case
        check = {
            torch.ops.aten.addmm.default: should_prefer_unfused_addmm,
            torch.ops.aten.baddbmm.default: should_prefer_unfused_baddbmm,
        }[gemm_op]
        with FakeTensorMode():
            input_values = [torch.empty(shape, device="cuda") for shape in input_shapes]
        graph_module = make_fx(
            lambda inp, mat1, mat2: gemm_op(inp, mat1, mat2).relu(),
            tracing_mode="fake",
        )(*input_values)
        inputs = [node for node in graph_module.graph.nodes if node.op == "placeholder"]
        gemm = next(node for node in graph_module.graph.nodes if node.target is gemm_op)
        match = SimpleNamespace(
            args=tuple(inputs[1:]),
            kwargs={"inp": inputs[0]},
            output_node=lambda: gemm,
        )
        self.assertTrue(check(match))

        mark_flex_gemm_body_gemm_node(graph_module, gemm_op)
        self.assertFalse(check(match))

    def test_local_reduce_propagates_before_grouped_view_matching(self):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import gemm_node
        from torch._inductor.kernel.gemm_epilogue_analysis import (
            GemmLocalReduceAnalysis,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            grouped = torch.mm(a, b).view(4, 6, 2)
            reduced = grouped.sum(dim=-1, keepdim=True).squeeze(-1)
            return reduced.view(4, 2, 3)

        graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 12))
        analysis = GemmLocalReduceAnalysis.from_graph_module(
            graph_module,
            gemm_node(graph_module, torch.ops.aten.mm.default),
        )
        output = next(
            node for node in graph_module.graph.nodes if node.op == "output"
        ).args[0]
        self.assertIsInstance(output, torch.fx.Node)
        self.assertIn(output, analysis.matches)
        self.assertNotIn(output, analysis.grouped_tensors)
        self.assertEqual(
            analysis.matches[output].value_node.target,
            torch.ops.aten.sum.dim_IntList,
        )

    def test_grouped_layout_rejects_inexact_inferred_preserved_dimension(self):
        from torch._inductor.kernel.gemm_epilogue_layout import grouped_tensor_layout

        with self.assertRaisesRegex(
            NotImplementedError, "grouped reshape must split exactly"
        ):
            grouped_tensor_layout((-1, 2, 2), (4, 5))

    @parametrize("unbacked_dim", (1, 2))
    def test_grouped_layout_rejects_unbacked_structural_dimensions(self, unbacked_dim):
        from torch._inductor.kernel.gemm_epilogue_layout import grouped_tensor_layout
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape = [4, -1, 2]
        shape[unbacked_dim] = ShapeEnv().create_unbacked_symint()
        self.assertIsNone(grouped_tensor_layout(tuple(shape), (4, 8)))

    def test_grouped_layout_rejected_backed_group_does_not_guard(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.kernel.gemm_epilogue_layout import grouped_tensor_layout
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        symbol = shape_env.create_symbol(3, ConstantSource("group"))
        group = shape_env.create_symintnode(symbol, hint=3)

        self.assertIsNone(grouped_tensor_layout((4, 5, group), (4, 8)))
        self.assertEqual(shape_env.guards, [])

    @parametrize("symbolic", (False, True))
    def test_output_contraction_plan_only_mutates_analysis_on_match(self, symbolic):
        """Rejected recognitions must not leak grouped layouts or guards."""
        from torch._dynamo.source import ConstantSource
        from torch._inductor.kernel.flex_gemm.constraints import (
            FlexGemmOutputContraction,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def swap_halves_plus_acc(a, b):
            acc = torch.mm(a, b)
            halves = acc.chunk(2, dim=-1)
            return torch.cat((halves[1], halves[0]), dim=-1) + acc

        def silu_mul_halves(a, b):
            acc = torch.mm(a, b)
            halves = acc.chunk(2, dim=-1)
            return torch.nn.functional.silu(halves[0]) * halves[1]

        chunked = FlexGemmOutputContraction(group=2, chunked=True)
        for body, expected_transform in (
            (swap_halves_plus_acc, None),
            (silu_mul_halves, chunked),
        ):
            with self.subTest(body=body.__name__):
                graph_module = make_fx(
                    body, tracing_mode="symbolic" if symbolic else "real"
                )(torch.randn(4, 8), torch.randn(8, 16))
                gemm = gemm_node(graph_module, torch.ops.aten.mm.default)
                val = gemm.meta["val"]
                shape_env = maybe_get_fake_mode(val).shape_env if symbolic else None
                if not symbolic and expected_transform is None:
                    shape_env = ShapeEnv()
                    symbol = shape_env.create_symbol(8, ConstantSource("split_size"))
                    split_size = shape_env.create_symintnode(symbol, hint=8)
                    for node in graph_module.graph.nodes:
                        if node.target is torch.ops.aten.split.Tensor:
                            node.args = (node.args[0], split_size, node.args[2])
                guards_before = len(shape_env.guards) if shape_env is not None else 0
                analysis = analyze_flex_gemm_epilogue(graph_module, gemm)
                split_nodes = [
                    node
                    for node in graph_module.graph.nodes
                    if node.target is torch.ops.aten.split.Tensor
                ]
                self.assertTrue(split_nodes)
                self.assertEqual(analysis.outputs.output_transform, expected_transform)
                registered = [
                    node
                    for node in split_nodes
                    if node in analysis.output_contraction_layouts
                ]
                self.assertEqual(registered, split_nodes if expected_transform else [])
                if shape_env is not None:
                    if expected_transform is None:
                        self.assertEqual(len(shape_env.guards), guards_before)
                    else:
                        self.assertGreater(len(shape_env.guards), guards_before)

    @parametrize("case", ("mixed_physical", "mixed_singleton", "unknown_transform"))
    def test_nested_tensorssa_composition_fails_closed(self, case):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            acc = torch.mm(a, b)
            gate, up = acc.chunk(2, dim=-1)
            if case == "mixed_physical":
                hidden = gate * up + acc[:, :64]
            elif case == "mixed_singleton":
                hidden = gate * up + acc[:1, :1]
            else:
                hidden = torch.flip(gate, (-1,)) * up
            grouped = hidden.view(4, -1, 32)
            scale = grouped.abs().amax(-1, keepdim=True)
            return (grouped / scale).view(4, 64)

        graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 128))
        with self.assertRaisesRegex(NotImplementedError, "mixing.*GEMM-derived values"):
            analyze_flex_gemm_epilogue(
                graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
            )

    @parametrize("case", ("four_chunks", "cross_row_chunks"))
    def test_chunked_lane_selection_requires_physical_halves(self, case):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            acc = torch.mm(a, b)
            if case == "four_chunks":
                return acc.chunk(4, dim=-1)[1]
            return acc.reshape(2, 512).chunk(2, dim=-1)[0].reshape(4, 128)

        graph = make_fx(body)(torch.randn(4, 128), torch.randn(128, 256))
        with self.assertRaisesRegex(
            NotImplementedError, "two groups.*physical GEMM row"
        ):
            analyze_flex_gemm_epilogue(
                graph, gemm_node(graph, torch.ops.aten.mm.default)
            )

    @parametrize("case", ("storage_reduce", "span4_reduce", "axis_m", "store_only"))
    def test_nested_tensorssa_reduction_domain_fails_closed(self, case):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            acc = torch.mm(a, b)
            if case == "axis_m":
                selected = acc.view(4, 64, 2)[..., 0]
                grouped = selected.reshape(2, 2, 64)
                return (grouped * grouped.sum(1, keepdim=True)).reshape(4, 64)
            if case == "span4_reduce":
                lanes = acc.view(4, 64, 4)
                hidden = sum(lanes.select(-1, index) for index in range(4))
            else:
                gate, up = acc.chunk(2, dim=-1)
                hidden = torch.nn.functional.silu(gate) * up
            if case == "storage_reduce":
                slots = hidden.view(4, 32, 2)
                hidden = slots.select(-1, 0) + slots.select(-1, 1)
            grouped = hidden.view(4, -1, 32)
            scale = grouped.abs().amax(-1)
            if case == "store_only":
                return acc, scale
            return (grouped / scale.unsqueeze(-1)).view(4, -1)

        n = 256 if case == "span4_reduce" else 128
        graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, n))
        error = {
            "store_only": "must feed the main output",
            "axis_m": "logical axis N only",
        }.get(case, "physical span 2 only")
        with self.assertRaisesRegex(NotImplementedError, error):
            analyze_flex_gemm_epilogue(
                graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
            )

    def test_rejected_grouped_select_does_not_install_index_guard(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def duplicate_grouped_lane(a, b):
            grouped = torch.mm(a, b).view(4, 4, 4)
            return torch.cat(
                (
                    grouped.select(-1, 0),
                    grouped.select(-1, 1),
                    grouped.select(-1, 2),
                    grouped.select(-1, 2),
                ),
                dim=-1,
            )

        graph_module = make_fx(duplicate_grouped_lane)(
            torch.randn(4, 8), torch.randn(8, 16)
        )
        shape_env = ShapeEnv()
        index_symbol = shape_env.create_symbol(2, ConstantSource("select_index"))
        index = shape_env.create_symintnode(index_symbol, hint=2)
        group_symbol = shape_env.create_symbol(4, ConstantSource("view_group"))
        group = shape_env.create_symintnode(group_symbol, hint=4)
        view = next(
            node
            for node in graph_module.graph.nodes
            if node.target is torch.ops.aten.view.default
        )
        view.args = (view.args[0], (4, 4, group))
        select = next(
            node
            for node in graph_module.graph.nodes
            if node.target is torch.ops.aten.select.int and node.args[2] == 2
        )
        select.args = (select.args[0], select.args[1], index)

        analysis = analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        self.assertIsNone(analysis.outputs.output_transform)
        self.assertEqual(analysis.output_contraction_layouts, {})
        self.assertEqual(shape_env.guards, [])

    @parametrize("pointwise", (False, True))
    def test_accepted_grouped_reduction_installs_group_guard(self, pointwise):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def grouped_reduction(a, b):
            grouped = torch.mm(a, b).view(4, 8, 2)
            source = grouped + 1 if pointwise else grouped
            reduced = source.sum(-1, keepdim=True)
            return (grouped / reduced).view(4, 16)

        graph_module = make_fx(grouped_reduction)(torch.randn(4, 8), torch.randn(8, 16))
        shape_env = ShapeEnv()
        symbol = shape_env.create_symbol(2, ConstantSource("view_group"))
        group = shape_env.create_symintnode(symbol, hint=2)
        view = next(
            node
            for node in graph_module.graph.nodes
            if node.target is torch.ops.aten.view.default
            and tuple(node.meta["val"].shape) == (4, 8, 2)
        )
        view.args = (view.args[0], (4, 8, group))

        analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        self.assertEqual(len(shape_env.guards), 1)

    def test_active_grouped_layout_installs_own_structural_guard(self):
        from torch._dynamo.source import ConstantSource
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        def grouped_reduction_with_sibling(a, b):
            acc = torch.mm(a, b)
            sibling = acc.view(4, 8, 2)
            reduced = acc.view(4, 8, 2).sum(-1, keepdim=True)
            return (sibling * reduced).view(4, 16)

        graph_module = make_fx(grouped_reduction_with_sibling)(
            torch.randn(4, 8), torch.randn(8, 16)
        )
        reduction = next(
            node
            for node in graph_module.graph.nodes
            if node.target is torch.ops.aten.sum.dim_IntList
        )
        sibling_view = next(
            node
            for node in graph_module.graph.nodes
            if node.target is torch.ops.aten.view.default
            and node is not reduction.args[0]
            and tuple(node.meta["val"].shape) == (4, 8, 2)
        )
        shape_env = ShapeEnv()
        symbol = shape_env.create_symbol(2, ConstantSource("sibling_group"))
        group = shape_env.create_symintnode(symbol, hint=2)
        sibling_view.args = (sibling_view.args[0], (4, 8, group))

        analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        self.assertEqual(len(shape_env.guards), 1)

    @parametrize(
        "case",
        (
            ("capture", 1, lambda x, r, acc, row, col: r - x * col.view(1, 8, 2), None),
            ("transform", 1, lambda x, r, acc, row, col: r - x.exp(), None),
            ("sibling", 1, lambda x, r, acc, row, col: r - acc.view(4, 8, 2) * 2, None),
            ("m_scale", 0, lambda x, r, acc, row, col: x * 2.0 - r, None),
            (
                "m_row_capture",
                0,
                lambda x, r, acc, row, col: x * row.view(2, 2, 1) - r,
                None,
            ),
            (
                "m_column_capture",
                0,
                lambda x, r, acc, row, col: x * col.view(1, 1, 16) - r,
                "different grouped layouts",
            ),
            (
                "mixed_views",
                1,
                lambda x, r, acc, row, col: r - x * acc.view(4, 8, 2).exp(),
                "recognized broadcast",
            ),
            (
                "second_reduction",
                1,
                lambda x, r, acc, row, col: r - x * x.amax(-1, keepdim=True),
                "one generated physical reduction",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_feed_main_scaled_source_analysis(self, case):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        _, axis, combine, error = case
        shape, dim = ((2, 2, 16), 1) if axis == 0 else ((4, 8, 2), -1)

        def body(a, b, row, col):
            acc = torch.mm(a, b)
            x = acc.view(shape)
            return combine(x, x.sum(dim, keepdim=True), acc, row, col).view(4, 16)

        a, b = torch.randn(4, 8), torch.randn(8, 16)
        graph_module = make_fx(body)(a, b, torch.randn(4, 1), torch.randn(1, 16))
        gemm = gemm_node(graph_module, torch.ops.aten.mm.default)
        if error is not None:
            with self.assertRaisesRegex(NotImplementedError, error):
                analyze_flex_gemm_epilogue(graph_module, gemm)
            return
        analysis = analyze_flex_gemm_epilogue(graph_module, gemm)
        local_reduce = analysis.outputs.local_reduce
        self.assertTrue(local_reduce.feeds_main)
        self.assertEqual(local_reduce.match.geometry.axis, axis)

    def test_m_axis_pointwise_main_with_large_group_aux_not_rejected_as_feed_main(self):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            acc = torch.mm(a, b)
            x = acc.view(2, 64, 16)
            return (x.exp() * x.sigmoid()).view(128, 16), x.abs().amax(1)

        graph_module = make_fx(body)(torch.randn(128, 8), torch.randn(8, 16))
        analysis = analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        local_reduce = analysis.outputs.local_reduce
        self.assertIsNotNone(local_reduce)
        self.assertFalse(local_reduce.feeds_main)
        self.assertEqual(local_reduce.match.geometry.axis, 0)
        self.assertEqual(local_reduce.match.geometry.group, 64)

    def test_n_axis_grouped_rejects_unviewed_col_capture_when_m_equals_n_groups(self):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        for expr in (
            lambda x, r, col: (r - x * col).view(8, 16),
            lambda x, r, col: (x - r * col).view(8, 16),
        ):

            def body(a, b, col):
                acc = torch.mm(a, b)
                x = acc.view(8, 8, 2)
                return expr(x, x.sum(-1, keepdim=True), col)

            graph_module = make_fx(body)(
                torch.randn(8, 8), torch.randn(8, 16), torch.randn(8, 1)
            )
            with self.assertRaisesRegex(
                NotImplementedError, "different grouped layouts"
            ):
                analyze_flex_gemm_epilogue(
                    graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
                )

    def test_output_contraction_does_not_contract_other_axes(self):
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def reassemble_row_pairs(a, b):
            acc = torch.mm(a, b)
            rows = acc.view(2, 2, 16)
            return torch.cat((rows.select(1, 0), rows.select(1, 1)), dim=0)

        def split_grouped_view(a, b):
            acc = torch.mm(a, b)
            chunks = acc.view(4, 8, 2).split(1, dim=1)
            pair = (chunks[0] - chunks[1]).reshape(4, 2)
            return pair.repeat(1, 8)

        for body in (reassemble_row_pairs, split_grouped_view):
            with self.subTest(body=body.__name__):
                graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 16))
                analysis = analyze_flex_gemm_epilogue(
                    graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
                )
                self.assertIsNone(analysis.outputs.output_transform)

    def test_output_expansion_matches_stacked_lanes(self):
        from torch._inductor.kernel.flex_gemm.constraints import FlexGemmOutputExpansion
        from torch._inductor.kernel.flex_gemm.debug import format_flex_gemm_analysis
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def stacked_lanes_with_aux(a, b):
            acc = torch.mm(a, b)
            packed = torch.stack([acc, acc * 2], dim=-1).view(4, 32)
            return (packed * 0.5 + 1).to(torch.bfloat16), acc.relu()

        def unsqueezed_lanes(a, b):
            acc = torch.mm(a, b)
            lanes = [acc.unsqueeze(2), acc.sigmoid().unsqueeze(-1)]
            return torch.cat(lanes, dim=-1).reshape(4, 32)

        def chunked_lanes(a, b):
            acc = torch.mm(a, b)
            packed = torch.cat([acc, acc * 2], dim=1).view(4, 32)
            return (packed * 0.5).reshape(4, 32).to(torch.bfloat16)

        def three_lanes(a, b):
            acc = torch.mm(a, b)
            return torch.stack([acc, acc, acc], dim=-1).view(4, 48)

        def chunked_three_lanes(a, b):
            acc = torch.mm(a, b)
            return torch.cat([acc, acc, acc], dim=-1)

        def chunked_rows(a, b):
            acc = torch.mm(a, b)
            return torch.cat([acc, acc * 2], dim=0)

        def packed_aux(a, b):
            acc = torch.mm(a, b)
            packed = torch.stack([acc, acc * 2], dim=-1).view(4, 32)
            return packed, packed.view(4, 16, 2)[..., 0]

        def expanded_aux(a, b):
            acc = torch.mm(a, b)
            return torch.stack([acc, acc * 2], dim=-1).view(4, 32), acc.repeat(1, 2)

        for body, error in (
            (stacked_lanes_with_aux, None),
            (unsqueezed_lanes, None),
            (chunked_lanes, None),
            (three_lanes, "output shape"),
            (chunked_three_lanes, "output shape"),
            (chunked_rows, "output shape"),
            (packed_aux, "before the lanes are packed"),
            (expanded_aux, "GEMM-shaped auxiliaries"),
        ):
            with self.subTest(body=body.__name__):
                graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 16))
                gemm = gemm_node(graph_module, torch.ops.aten.mm.default)
                if error is not None:
                    with self.assertRaisesRegex(NotImplementedError, error):
                        analyze_flex_gemm_epilogue(graph_module, gemm)
                    continue
                analysis = analyze_flex_gemm_epilogue(graph_module, gemm)
                self.assertEqual(
                    analysis.outputs.output_transform,
                    FlexGemmOutputExpansion(chunked=body is chunked_lanes),
                )
                self.assertEqual(analysis.output_expansion.lanes[0], gemm)
                self.assertIn("expansion", format_flex_gemm_analysis(analysis))

    def test_flex_gemm_debug_report(self):
        from torch._inductor.kernel.flex_gemm.debug import (
            flex_gemm_log,
            format_flex_gemm_analysis,
            format_flex_gemm_analysis_details,
            log_flex_gemm_artifact,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            acc = torch.mm(a, b)
            return torch.relu(acc), (acc * acc).view(4, -1, 32).sum(-1)

        graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 64))
        analysis = analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        report = format_flex_gemm_analysis(analysis)
        details = format_flex_gemm_analysis_details(analysis)
        self.assertIn("outputs:\n  main: relu: shape=(4, 64)", report)
        self.assertIn("  auxiliary: (none)", report)
        self.assertIn("output_transform: none", report)
        self.assertIn("geometry: axis=N, group=32", report)
        self.assertIn("consumers: returned", report)
        self.assertIn("output_layout: dense", report)
        self.assertIn("config_constraints:\n  axis=N, group=32", report)
        self.assertIn("grouped_layouts:\n  view:", details)
        self.assertIn("local_reduce_matches:\n", details)
        self.assertIn("output_contraction_select_indices:\n  (none)", details)
        with self.assertLogs(flex_gemm_log, level="INFO") as records:
            log_flex_gemm_artifact("analysis", lambda: report)
            log_flex_gemm_artifact("analysis_details", lambda: details, verbose=True)
        self.assertEqual(len(records.output), 1)
        self.assertIn(" ===== ANALYSIS =====", records.output[0])

    def test_output_contraction_debug_report(self):
        from torch._inductor.kernel.flex_gemm.debug import (
            format_flex_gemm_analysis,
            format_flex_gemm_analysis_details,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            grouped = torch.mm(a, b).view(4, 8, 2)
            return grouped.select(-1, 0) - grouped.select(-1, 1)

        graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 16))
        analysis = analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        self.assertIn(
            "output_transform: N-axis, group=2, layout=interleaved",
            format_flex_gemm_analysis(analysis),
        )
        details = format_flex_gemm_analysis_details(analysis)
        self.assertIn("aten.select.int", details)
        self.assertNotIn("output_contraction_select_indices:\n  (none)", details)

    def test_nvfp4_pack_debug_report(self):
        from torch._higher_order_ops.flex_gemm import nvfp4_pack
        from torch._inductor.kernel.flex_gemm.debug import (
            format_flex_gemm_analysis,
            format_flex_gemm_analysis_details,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            return nvfp4_pack(torch.mm(a, b).float().view(4, 8, 2))

        with FakeTensorMode() as mode:
            graph_module = make_fx(body, tracing_mode="fake")(
                mode.from_tensor(torch.randn(4, 8)),
                mode.from_tensor(torch.randn(8, 16)),
            )
        analysis = analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        self.assertIn(
            "output_transform: N-axis, group=2, layout=interleaved",
            format_flex_gemm_analysis(analysis),
        )
        self.assertIn(
            "inline_asm_elementwise",
            format_flex_gemm_analysis_details(analysis),
        )

    def test_to_blocked_debug_report(self):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._inductor.kernel.flex_gemm.debug import (
            format_flex_gemm_analysis,
            format_flex_gemm_analysis_details,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        def body(a, b):
            acc = torch.mm(a, b)
            grouped = acc.float().view(4, 2, 32)
            return acc, to_blocked(grouped.abs().amax(-1))

        graph_module = make_fx(body)(torch.randn(4, 8), torch.randn(8, 64))
        analysis = analyze_flex_gemm_epilogue(
            graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
        )
        self.assertIn(
            "output_layout: blocked_128x4", format_flex_gemm_analysis(analysis)
        )
        self.assertIn(
            "flex_gemm.to_blocked.default",
            format_flex_gemm_analysis_details(analysis),
        )


# ROCm gfx11/gfx12 report a capability >= (10, 0) and took this skip before
# SM100OrLater became NVIDIA-only; keep that.
ROCM_CAPABILITY_GE_10 = torch.version.hip is not None and (
    RDNA3OrLater() or CDNA5OrLater()
)
MISSING_CUTEDSL = (
    SM100OrLater or ROCM_CAPABILITY_GE_10
) and not lowering.has_flex_gemm_quack()


@unittest.skipIf(MISSING_CUTEDSL, "requires CuTeDSL")
class FlexGemmTestCase(TestCase):
    K, N = 32, 16
    # Unit roundoff of the GEMM accumulator, for the rounding slack in the
    # low-precision comparisons.
    accumulator_eps = torch.finfo(torch.float32).eps

    @contextlib.contextmanager
    def limitEpiModAutotune(self):
        """Limit tests after production search-space selection."""
        search_space = lowering.flex_gemm_search_space

        def limited_search_space(configs, **kwargs):
            return search_space(configs, **kwargs)[:2]

        with mock.patch.object(
            lowering, "flex_gemm_search_space", side_effect=limited_search_space
        ):
            yield

    def quackGemmConfigs(self, device):
        """Return vendored QuACK configs eligible for dense EpiMod calls."""
        from torch._vendor.quack.cute_dsl_utils import get_device_capacity
        from torch._vendor.quack.gemm_config import get_all_configs

        capacity = get_device_capacity(device)[0]
        configs = tuple(
            config
            for config in get_all_configs()
            if config.device_capacity == capacity
            and not config.use_tma_gather
            and config.split_k in (None, 1)
        )
        self.assertTrue(configs)
        return configs

    @staticmethod
    def quackConfigKey(config):
        """Return canonical vendored QuACK config constraints."""
        return tuple(sorted(dataclasses.asdict(config).items()))

    def makeTensor(self, *shape, device="cuda", dtype=torch.bfloat16):
        return torch.testing.make_tensor(
            *shape, device=device, dtype=dtype, low=-0.1, high=0.1
        )

    def makeGroupedMm(self, seqlens=(24, 0, 40), device="cpu", *, total_m=None):
        """Return bf16 MoE-forward operands and int32 cumulative offsets."""
        offs = torch.tensor(seqlens, device=device).cumsum(0).to(torch.int32)
        x = self.makeTensor(total_m or sum(seqlens), self.K, device=device)
        w = self.makeTensor(len(seqlens), self.N, self.K, device=device)
        return x, w.transpose(-2, -1), offs

    def makeBlockScaledMm(
        self, format_name, m, n, k, *, global_scales=None, device="cuda"
    ):
        """Return quantized tensors, scales, public options, and a native GEMM reference."""

        global_a, global_b = (None, None) if global_scales is None else global_scales
        a = torch.randn(m, k, device=device, dtype=torch.float32)
        b = torch.randn(n, k, device=device, dtype=torch.float32) / math.sqrt(k)
        operands, scales = [], []
        for value, global_scale in zip((a, b), (global_a, global_b)):
            if global_scale is not None:
                value = value / global_scale
            if format_name == "mxfp8_e4m3":
                scale, quantized = to_mxfp(value)
            else:
                scale = data_to_nvfp4_scale(value)
                normalized = value.unflatten(-1, (-1, 16)) / scale.float().unsqueeze(-1)
                quantized = _float32_to_float4_e2m1fn_x2(normalized.flatten(-2))
            operands.append(quantized)
            scales.append([to_blocked_reference(scale)])
            if global_scale is not None:
                scales[-1].append(global_scale)
        a, b = operands[0], operands[1].t()
        scale_a, scale_b = scales
        block_recipe = (
            F.ScalingType.BlockWise1x32
            if format_name == "mxfp8_e4m3"
            else F.ScalingType.BlockWise1x16
        )
        recipes, swizzles = [block_recipe], [F.SwizzleType.SWIZZLE_32_4_4]
        if global_scales is not None:
            recipes.append(F.ScalingType.TensorWise)
            swizzles.append(F.SwizzleType.NO_SWIZZLE)
        gemm_kwargs = {
            "scale_recipe_a": recipes,
            "scale_recipe_b": recipes,
            "swizzle_a": swizzles,
            "swizzle_b": swizzles,
            "output_dtype": torch.bfloat16,
        }
        reference = F.scaled_mm(a, b, scale_a, scale_b=scale_b, **gemm_kwargs)
        return a, b, scale_a, scale_b, gemm_kwargs, reference

    def assertFlexGemmGeneratedCode(self, code, *checks):
        (
            FileCheck()
            .check("from torch._inductor.kernel.flex_gemm.runtime import (")
            .check("gemm_epilogue as flex_gemm_epilogue")
            .check("@cute.jit")
            .check("flex_gemm_epilogue(")
            .check("config=((")
            .check("stream=stream")
            .check_not("config_key=")
            .check_not("epilogue_source=")
            .check_not("from torch._vendor.quack")
            .check_not("import torch._vendor.quack")
            .run(code)
        )
        self.assertNotIn("quack_cache_dir", code)
        for check in checks:
            self.assertIn(check, code)

    def assertMatchesLowPrecisionEager(
        self,
        actual,
        low_precision_expected,
        high_precision_expected,
        reduction_size,
    ):
        actual_error = (actual.double() - high_precision_expected).abs().mean()
        eager_error = (
            (low_precision_expected.double() - high_precision_expected).abs().mean()
        )
        # Model the extra slack as accumulator rounding across K plus final output rounding.
        accumulation_eps = math.sqrt(reduction_size) * self.accumulator_eps
        result_rounding_eps = torch.finfo(actual.dtype).eps
        output_scale = high_precision_expected.abs().mean().item()
        rounding_atol = (accumulation_eps + result_rounding_eps) * output_scale
        self.assertLessEqual(
            actual_error.item(),
            eager_error.item() + rounding_atol,
            msg=(
                lambda msg: (
                    f"{msg}\nactual error {actual_error.item()} exceeded low precision eager "
                    f"error {eager_error.item()} with accumulation_eps="
                    f"{accumulation_eps}, result_rounding_eps="
                    f"{result_rounding_eps}, output_scale={output_scale}, "
                    f"and atol={rounding_atol}"
                )
            ),
        )

    def assertWorstElementMatchesLowPrecisionEager(
        self, actual, low_precision_expected, high_precision_expected, reduction_size
    ):
        """Bound the worst element so a dropped row or lane cannot hide in a mean."""
        rounding_eps = (
            math.sqrt(reduction_size) * self.accumulator_eps
            + torch.finfo(actual.dtype).eps
        )
        self.assertLessEqual(
            (actual.double() - high_precision_expected).abs().max().item(),
            (low_precision_expected.double() - high_precision_expected)
            .abs()
            .max()
            .item()
            + rounding_eps * high_precision_expected.abs().max().item(),
        )

    def assertTupleAuxMatchesReference(self, actual, aux, a, b, epilogue_fn):
        """Validate tuple-aux epilogues against low/high precision references."""
        expected, expected_aux = epilogue_fn(a @ b)
        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            (high_precision_acc + 1.0) * 0.5,
            a.shape[-1],
        )
        self.assertMatchesLowPrecisionEager(
            aux,
            expected_aux,
            high_precision_acc.square() + 2.0,
            a.shape[-1],
        )

    def assertCapturedTupleAuxMatchesReference(
        self, actual, aux, a, b, col_bias, row_scale, tile_bias
    ):
        """Validate composed captured-load and tuple-aux epilogues."""
        acc = a @ b
        acc_float = acc.float()
        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            actual,
            ((acc_float + col_bias) * row_scale + tile_bias).relu(),
            (
                (high_precision_acc + col_bias.double()) * row_scale.double()
                + tile_bias.double()
            ).relu(),
            a.shape[-1],
        )
        self.assertMatchesLowPrecisionEager(
            aux,
            acc_float * row_scale + tile_bias,
            high_precision_acc * row_scale.double() + tile_bias.double(),
            a.shape[-1],
        )

    def localReduceGeometryPattern(self, group, axis):
        """Return the generated structural local-reduce geometry pattern."""
        return f"FlexGemmLocalReduceGeometry(group={group}, axis={axis})"

    def assertLocalReduceAuxCode(self, code, group, axis=1):
        """Check generated code passes a structural EpiMod compressed-aux plan."""
        (
            FileCheck()
            .check("local_reduce=FlexGemmRuntimeLocalReducePlan")
            .check(self.localReduceGeometryPattern(group, axis))
            .check("out=")
            .check("combine=")
            .run(code)
        )

    def assertMxScaleCode(self, code, rounding="rceil"):
        """Check direct E8M0 conversion code without requiring a named helper."""
        instruction = {
            "floor": "cvt.rz.ue8m0x2.f32",
            "rceil": "cvt.rp.satfinite.ue8m0x2.f32",
        }[rounding]
        self.assertIn(instruction, code)
        self.assertIn("result_type=cutlass.Float8E8M0FNU", code)

    def assertNvfp4ScaleCode(self, code, max_value=6.0):
        """Check direct E4M3 scale rounding in generated code."""
        # Normal fp32 power-of-two reciprocals preserve scale rounding.
        power_of_two = math.frexp(max_value)[0] == 0.5
        op, value = ("*", 1 / max_value) if power_of_two else ("/", max_value)
        precise_division = (
            f"(value {op} cute.full_like(value, {value!r}))",
            f"{op} cute.full_like(local_reduce0, {value!r})",
        )
        self.assertTrue(any(expression in code for expression in precise_division))
        self.assertTrue("torch.float8_e4m3fn" in code or "cutlass.Float8E4M3FN" in code)

    def assertMatchesEpilogue(
        self, actual, expected, high_precision_expected, reduction_size
    ):
        """Compare one or multiple epilogue outputs against eager references."""
        if isinstance(expected, tuple):
            self.assertEqual(len(actual), len(expected))
            self.assertEqual(len(expected), len(high_precision_expected))
            for actual_item, expected_item, high_precision_item in zip(
                actual, expected, high_precision_expected
            ):
                self.assertMatchesLowPrecisionEager(
                    actual_item,
                    expected_item,
                    high_precision_item,
                    reduction_size,
                )
            return
        self.assertMatchesLowPrecisionEager(
            actual, expected, high_precision_expected, reduction_size
        )

    def assertLocalReduceAuxMatches(self, actual, aux, a, b, epilogue_fn):
        """Validate compressed local-reduce aux output against high precision GEMM."""
        expected, _ = epilogue_fn(a @ b)
        high_precision_expected, high_precision_aux = epilogue_fn(
            a.double() @ b.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            high_precision_expected,
            a.shape[1],
        )
        torch.testing.assert_close(
            aux,
            high_precision_aux.float(),
            atol=1e-3,
            rtol=1e-3,
        )

    def assertPhysicalFeedMainCode(self, code, group=None):
        """Check generated code uses the QuACK EpiMod feed-main plan."""
        file_check = FileCheck().check("local_reduce=FlexGemmRuntimeLocalReducePlan")
        if group is None:
            file_check = file_check.check("FlexGemmLocalReduceGeometry(group=").check(
                "axis=0)"
            )
        else:
            file_check = file_check.check(self.localReduceGeometryPattern(group, 0))
        file_check.check("feeds_main=True").check("combine=").run(code)


@instantiate_parametrized_tests
class TestFlexGemmAnalysis(TestCase):
    @parametrize("autotune", (False, True))
    def test_nvgemm_backend_overrides_global_backend(self, autotune):
        graph = torch.fx.Graph()
        bias = graph.placeholder("bias")
        mat1 = graph.placeholder("mat1")
        mat2 = graph.placeholder("mat2")
        output = graph.call_function(torch.ops.aten.addmm.default, (bias, mat1, mat2))
        graph.output(output)
        graph_module = torch.fx.GraphModule({}, graph)
        expected = object()

        def process(lowered_graph, args):
            self.assertFalse(
                lowered_graph.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.addmm.default
                )
            )
            self.assertTrue(
                lowered_graph.graph.find_nodes(
                    op="call_function", target=torch.ops.aten.mm.default
                )
            )
            self.assertTrue(inductor_config.max_autotune)
            self.assertEqual(inductor_config.max_autotune_gemm_backends, "NVGEMM")
            # This limits each heuristic family, not the total candidate count.
            self.assertEqual(
                inductor_config.nvgemm_max_profiling_configs, None if autotune else 1
            )
            return expected

        with (
            inductor_config.patch(
                max_autotune=False, max_autotune_gemm_backends="TRITON"
            ),
            mock.patch.object(lowering, "process_subgraph_nodes", side_effect=process),
        ):
            actual = inspect.unwrap(lowering.flex_gemm_lowering)(
                torch.ops.aten.addmm.default,
                SimpleNamespace(graph_module=graph_module),
                (object(), object(), object()),
                {},
                {"backend": "NVGEMM", "autotune": autotune},
            )
        self.assertIs(actual, expected)

    @parametrize("pinned", (False, True))
    def test_quack_rejects_unsupported_without_fallback(self, pinned):
        graph = torch.fx.Graph()
        mat1 = graph.placeholder("mat1")
        mat2 = graph.placeholder("mat2")
        graph.output(graph.call_function(torch.ops.aten.mm.default, (mat1, mat2)))
        subgraph = ir.Subgraph(
            name="flex_gemm_body_0", graph_module=torch.fx.GraphModule({}, graph)
        )
        options = {"backend": "QUACK"}
        if pinned:
            options["config"] = {"swap_ab": False}
        error = NotImplementedError("unsupported recipe")

        with (
            mock.patch.object(lowering, "lower_quack_flex_gemm", side_effect=error),
            mock.patch.object(lowering, "process_subgraph_nodes") as process,
        ):
            with self.assertRaisesRegex(NotImplementedError, "unsupported recipe"):
                inspect.unwrap(lowering.flex_gemm_lowering)(
                    torch.ops.aten.mm.default,
                    subgraph,
                    (object(), object()),
                    {},
                    options,
                )
            process.assert_not_called()

    def test_local_reduce_plan_rejects_invalid_group_axis(self):
        from torch._inductor.kernel.flex_gemm.constraints import (
            FlexGemmLocalReduceGeometry,
        )

        with self.assertRaisesRegex(
            RuntimeError, "local_reduce_group must be positive"
        ):
            FlexGemmLocalReduceGeometry(0, 0)
        with self.assertRaisesRegex(RuntimeError, "local_reduce_axis must be 0 or 1"):
            FlexGemmLocalReduceGeometry(8, 2)

    def test_runtime_local_reduce_plan_validates_consumers(self):
        from torch._inductor.kernel.flex_gemm.constraints import (
            FlexGemmLocalReduceGeometry,
        )
        from torch._inductor.kernel.flex_gemm.runtime import (
            FlexGemmRuntimeLocalReducePlan,
        )

        axis0 = FlexGemmLocalReduceGeometry(8, 0)
        with self.assertRaisesRegex(RuntimeError, "local_reduce_out"):
            FlexGemmRuntimeLocalReducePlan(axis0, combine="add")
        with self.assertRaisesRegex(RuntimeError, "require a combine"):
            FlexGemmRuntimeLocalReducePlan(axis0, stores=True, out=torch.empty(1))
        with self.assertRaisesRegex(RuntimeError, "prepass finalizers"):
            FlexGemmRuntimeLocalReducePlan(
                axis0,
                stores=True,
                out=torch.empty(1),
                combine="add",
                prepass_finalize="mean",
            )
        FlexGemmRuntimeLocalReducePlan(
            FlexGemmLocalReduceGeometry(16, 1),
            feeds_main=True,
            combine="add",
            prepass=lambda acc: {"local_reduce0": acc},
            prepass_combine="add",
        )
        FlexGemmRuntimeLocalReducePlan(
            axis0, stores=True, out=torch.empty(1), combine="max"
        )

    @parametrize(
        "case",
        (
            ("sum", lambda acc, t: (acc, acc.float().sum(-1)), "reduction aten.sum:"),
            ("sum_all", lambda acc, t: (acc, acc.float().sum()), "reduction aten.sum:"),
            ("sum_m", lambda acc, t: (acc, acc.float().sum(0)), "reduction aten.sum:"),
            (
                "mean",
                lambda acc, t: (acc, acc.float().mean(-1)),
                "reduction aten.mean:",
            ),
            (
                "pow_sum",
                lambda acc, t: (acc, acc.float().pow(2).sum(-1)),
                "reduction aten.sum:",
            ),
            (
                "amax_feed_main",
                lambda acc, t: acc / acc.float().amax(-1, keepdim=True),
                "reduction aten.amax:",
            ),
            # Inductor's post-grad pass rewrites softmax to prepare_softmax_online
            # on CUDA only; make_fx keeps the decomposed amax on CPU.
            (
                "softmax",
                lambda acc, t: torch.nn.functional.softmax(acc.float(), -1),
                "reduction aten.amax:",
            ),
            (
                "partials_reduced_again",
                lambda acc, t: (acc, acc.float().view(4, -1, 4).sum(-1).sum(-1)),
                "reduction aten.sum:",
            ),
            (
                "topk",
                lambda acc, t: (
                    acc,
                    acc.float().view(4, -1, 4).topk(2, dim=-1)[0].sum(-1),
                ),
                "unsupported FlexGEMM reduction op: aten.topk",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_analysis_diagnoses_ungrouped_reductions(self, case):
        from torch._inductor.decomposition import select_decomp_table
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            analyze_flex_gemm_epilogue,
            gemm_node,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        _, epilogue_fn, error = case

        def body(a, b, t):
            return epilogue_fn(torch.mm(a, b), t)

        graph_module = make_fx(body, decomposition_table=select_decomp_table())(
            torch.randn(4, 8, dtype=torch.bfloat16),
            torch.randn(8, 16, dtype=torch.bfloat16),
            torch.tensor([0, 7, 8, 15]),
        )
        with self.assertRaisesRegex(NotImplementedError, error):
            analyze_flex_gemm_epilogue(
                graph_module, gemm_node(graph_module, torch.ops.aten.mm.default)
            )

    def test_output_plan_rejects_invalid_state(self):
        from torch._inductor.kernel.flex_gemm.constraints import (
            FlexGemmLocalReduceGeometry,
        )
        from torch._inductor.kernel.flex_gemm.fx_cutedsl_codegen import (
            tuple_output_plan,
        )
        from torch._inductor.kernel.gemm_epilogue import GemmEpilogueGraph
        from torch._inductor.kernel.gemm_epilogue_analysis import (
            GemmLocalReduceAnalysis,
            GemmLocalReduceMatch,
            GemmLocalReduceStore,
            GemmOutputLocalReducePlan,
            GemmOutputPlan,
        )

        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        aux = graph.placeholder("aux")
        geometry = FlexGemmLocalReduceGeometry(8, 0)
        match = GemmLocalReduceMatch(aux, geometry)
        analysis = GemmLocalReduceAnalysis(GemmEpilogueGraph({}, {}))
        with self.assertRaisesRegex(RuntimeError, "output nodes"):
            GemmOutputPlan(object())
        with self.assertRaisesRegex(RuntimeError, "output nodes"):
            GemmOutputPlan(node, (object(),))
        with self.assertRaisesRegex(RuntimeError, "tensor nodes"):
            GemmLocalReduceMatch(object(), geometry)
        with self.assertRaisesRegex(RuntimeError, "output plans"):
            GemmOutputLocalReducePlan(object())
        with self.assertRaisesRegex(RuntimeError, "output plans"):
            GemmOutputLocalReducePlan(match)
        with self.assertRaisesRegex(RuntimeError, "output plans"):
            GemmLocalReduceStore(object())
        with self.assertRaisesRegex(RuntimeError, "output plans"):
            GemmLocalReduceStore(aux, object())
        with self.assertRaisesRegex(NotImplementedError, "tensor outputs"):
            tuple_output_plan(object(), (), analysis)
        with self.assertRaisesRegex(NotImplementedError, "tensor outputs"):
            tuple_output_plan(node, (object(),), analysis)
        GemmOutputPlan(
            node,
            (aux,),
            GemmOutputLocalReducePlan(match, store=GemmLocalReduceStore(aux)),
        )
        GemmOutputPlan(
            node,
            (aux,),
            GemmOutputLocalReducePlan(match, feeds_main=True),
        )

    @parametrize(
        "case",
        (
            ("t", lambda x: x.t(), (4, 8), 2),
            ("transpose", lambda x: x.transpose(0, 1), (1, 8), 1),
            ("permute", lambda x: x.permute(1, 0), (8, 1), 1),
            ("identity", lambda x: x.permute(0, 1), (4, 4), None),
        ),
        name_fn=lambda case: case[0],
    )
    def test_flex_gemm_local_reduce_output_storage_classifies_transpose(self, case):
        from torch._inductor.kernel.flex_gemm.output_layout import TRANSPOSED
        from torch._inductor.kernel.gemm_epilogue_analysis import (
            FlexGemmLocalReduceOutputStorage,
            match_flex_gemm_local_reduce_output_storage,
        )
        from torch.fx.experimental.proxy_tensor import make_fx

        _, transpose, shape, expected_nodes = case
        graph_module = make_fx(lambda x: transpose(x).contiguous())(torch.randn(shape))
        output = next(
            node for node in graph_module.graph.nodes if node.op == "output"
        ).args[0]
        storage = match_flex_gemm_local_reduce_output_storage(output)
        if expected_nodes is None:
            self.assertIsNone(storage)
            return
        self.assertIsInstance(storage, FlexGemmLocalReduceOutputStorage)
        self.assertIs(storage.layout, TRANSPOSED)
        self.assertEqual(len(storage.nodes), expected_nodes)
        self.assertIs(storage.nodes[-1], output)
        self.assertEqual(storage.source.op, "placeholder")


@instantiate_parametrized_tests
class TestFlexGemmEpilogueHOP(FlexGemmTestCase):
    def test_supported_op_names_match_dense_scope(self):
        self.assertEqual(
            _SUPPORTED_FLEX_GEMM_OP_NAMES,
            "mm/addmm/bmm/baddbmm/scaled_mm/grouped_mm/scaled_grouped_mm",
        )

    def test_scaled_mm_requires_functional_api(self):
        for name, gemm_op, api in (
            ("packet", torch.ops.aten._scaled_mm_v2, "scaled_mm"),
            ("default", torch.ops.aten._scaled_mm_v2.default, "scaled_mm"),
            ("legacy_grouped", torch._scaled_grouped_mm, "scaled_grouped_mm"),
            (
                "grouped_default",
                torch.ops.aten._scaled_grouped_mm_v2.default,
                "scaled_grouped_mm",
            ),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(
                    RuntimeError, f"use torch.nn.functional.{api}$"
                ):
                    flex_gemm(gemm_op, (), lambda acc: acc)

    @parametrize(
        "case",
        (
            ("nvfp4", "matching BlockWise1x32 MXFP8"),
            ("swizzle", "SWIZZLE_32_4_4"),
            ("scale_dtype", "float8_e8m0fnu scales"),
            ("varlen_k", "variable-length M"),
            ("output_dtype", "output_dtype=torch.bfloat16"),
            ("bias", "bias"),
            ("fast_accum", "fast accumulation"),
            ("no_offs", "one end offset per mat_b group"),
            ("offs_per_row_group", "one end offset per mat_b group"),
            ("zero_k", r"require K > 0"),
            ("TRITON", "requires backend='QUACK'"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_scaled_grouped_mm_rejects_unsupported_forms(self, case):
        case, error = case
        a = torch.empty(256, 128, dtype=torch.float8_e4m3fn)
        b = torch.empty(2, 64, 128, dtype=torch.float8_e4m3fn).mT
        scale_a = torch.empty(512, 4, dtype=torch.float8_e8m0fnu)
        scale_b = torch.empty(2, 512, dtype=torch.float8_e8m0fnu)
        gemm_kwargs = {
            "scale_recipe_a": F.ScalingType.BlockWise1x32,
            "scale_recipe_b": F.ScalingType.BlockWise1x32,
            "swizzle_a": F.SwizzleType.SWIZZLE_32_4_4,
            "swizzle_b": F.SwizzleType.SWIZZLE_32_4_4,
            "offs": torch.tensor([100, 256], dtype=torch.int32),
        }
        kernel_options = {"backend": "QUACK"}
        match case:
            case "nvfp4":
                for side in ("a", "b"):
                    gemm_kwargs[f"scale_recipe_{side}"] = F.ScalingType.BlockWise1x16
            case "swizzle":
                gemm_kwargs["swizzle_b"] = F.SwizzleType.NO_SWIZZLE
            case "scale_dtype":
                scale_b = scale_b.float()
            case "varlen_k":
                b = a
            case "output_dtype":
                gemm_kwargs["output_dtype"] = torch.float32
            case "bias":
                gemm_kwargs["bias"] = torch.zeros(64, dtype=torch.bfloat16)
            case "fast_accum":
                gemm_kwargs["use_fast_accum"] = True
            case "no_offs":
                del gemm_kwargs["offs"]
            case "offs_per_row_group":
                gemm_kwargs["offs"] = torch.tensor([100], dtype=torch.int32)
            case "zero_k":
                a = torch.empty(256, 0, dtype=torch.float8_e4m3fn)
                b = torch.empty(2, 64, 0, dtype=torch.float8_e4m3fn).mT
            case "TRITON":
                kernel_options = {"backend": "TRITON"}
        with self.assertRaisesRegex(NotImplementedError, error):
            flex_gemm(
                F.scaled_grouped_mm,
                (a, b, scale_a, scale_b),
                lambda acc: acc,
                gemm_kwargs=gemm_kwargs,
                kernel_options=kernel_options,
            )

    @parametrize(
        "case",
        (
            # The _scaled_grouped_mm_v2 meta checks these while tracing the body.
            ("k_mismatch", "contraction dimension of mat_a and mat_b must match"),
            ("offs_int64", "Offsets have to be int32"),
            ("k_not_multiple_of_32", "K divisible by 32, got K=272"),
            # Eager MSLK checks these scale shapes; FlexGEMM checks them up front.
            ("dense_scale_a", "2-D scale_a with at least total_M rows"),
            ("undersized_scale_a", "2-D scale_a with at least total_M rows"),
            ("scale_b_shape", r"scale_b of shape \(num_groups,"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_scaled_grouped_mm_rejects_invalid_shapes(self, case):
        case, error = case
        with FakeTensorMode():
            a = torch.empty(256, 128, dtype=torch.float8_e4m3fn)
            b = torch.empty(2, 64, 128, dtype=torch.float8_e4m3fn).mT
            scale_a = torch.empty(512, 4, dtype=torch.float8_e8m0fnu)
            scale_b = torch.empty(2, 512, dtype=torch.float8_e8m0fnu)
            offs = torch.tensor([100, 256], dtype=torch.int32)
            match case:
                case "k_mismatch":
                    b = torch.empty(2, 64, 96, dtype=torch.float8_e4m3fn).mT
                case "k_not_multiple_of_32":
                    a = torch.empty(256, 272, dtype=torch.float8_e4m3fn)
                    b = torch.empty(2, 64, 272, dtype=torch.float8_e4m3fn).mT
                case "offs_int64":
                    offs = offs.long()
                case "dense_scale_a":
                    # One scale table for all tokens, as quantizing x at once gives.
                    scale_a = scale_a.view(1, -1)
                case "undersized_scale_a":
                    scale_a = scale_a[:128]
                case "scale_b_shape":
                    scale_b = scale_b.view(2, 2, 256)[:, 0]
            with self.assertRaisesRegex(ValueError, error):
                flex_gemm(
                    F.scaled_grouped_mm,
                    (a, b, scale_a, scale_b),
                    lambda acc: acc,
                    gemm_kwargs={
                        "scale_recipe_a": F.ScalingType.BlockWise1x32,
                        "scale_recipe_b": F.ScalingType.BlockWise1x32,
                        "swizzle_a": F.SwizzleType.SWIZZLE_32_4_4,
                        "swizzle_b": F.SwizzleType.SWIZZLE_32_4_4,
                        "offs": offs,
                    },
                    kernel_options={"backend": "QUACK"},
                )

    @parametrize(
        "case",
        (
            ("mixed_recipes", "MXFP8, TensorWise, or RowWise recipes"),
            ("e5m2", "require float8_e4m3fn inputs"),
            ("swizzle", "one unswizzled float32 scale per operand"),
            ("tensorwise_shape", "one value or one value per group"),
            ("rowwise_shape", r"\[total_M\] A scales and \[groups, N\] B scales"),
            ("rowwise_output_dtype", "RowWise .* require output_dtype=torch.bfloat16"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_scaled_grouped_mm_rejects_unsupported_accumulator_scales(self, case):
        case, error = case
        a = torch.empty(256, 128, dtype=torch.float8_e4m3fn)
        b = torch.empty(2, 64, 128, dtype=torch.float8_e4m3fn).mT
        scale_a, scale_b = torch.empty(256), torch.empty(2, 64)
        recipe_a = recipe_b = F.ScalingType.RowWise
        gemm_kwargs = {"offs": torch.tensor([100, 256], dtype=torch.int32)}
        match case:
            case "mixed_recipes":
                recipe_a = F.ScalingType.TensorWise
            case "e5m2":
                a = torch.empty(256, 128, dtype=torch.float8_e5m2)
            case "swizzle":
                gemm_kwargs["swizzle_b"] = F.SwizzleType.SWIZZLE_32_4_4
            case "tensorwise_shape":
                recipe_a = recipe_b = F.ScalingType.TensorWise
                scale_a, scale_b = torch.empty(()), torch.empty(3)
            case "rowwise_shape":
                scale_b = torch.empty(64)
            case "rowwise_output_dtype":
                gemm_kwargs["output_dtype"] = torch.float32
        with self.assertRaisesRegex(NotImplementedError, error):
            flex_gemm(
                F.scaled_grouped_mm,
                (a, b, scale_a, scale_b),
                lambda acc: acc,
                gemm_kwargs={
                    "scale_recipe_a": recipe_a,
                    "scale_recipe_b": recipe_b,
                    **gemm_kwargs,
                },
                kernel_options={"backend": "QUACK"},
            )

    @parametrize(
        "case",
        (
            ("mm", torch.mm, lambda a, b: (a, b), lambda a, b: a @ b),
            ("bmm", torch.bmm, lambda a, b: (a, b), lambda a, b: torch.bmm(a, b)),
        ),
        name_fn=lambda case: case[0],
    )
    def test_default_backend_eager_matches_reference(self, case):
        _, op, args_fn, ref_fn = case
        a = torch.randn(2, 8, 16)
        b = torch.randn(2, 16, 12)
        if op is torch.mm:
            a = a[0]
            b = b[0]

        def epilogue_fn(acc):
            return acc.relu()

        actual = flex_gemm(op, args_fn(a, b), epilogue_fn)

        torch.testing.assert_close(actual, epilogue_fn(ref_fn(a, b)))

    def test_default_backend_compiled_matches_reference(self):
        def fn(a, b):
            return F.flex_mm(a, b, epilogue_fn=lambda acc: acc.relu())

        a = torch.randn(8, 16)
        b = torch.randn(16, 12)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        torch.testing.assert_close(actual, (a @ b).relu())

    def test_default_backend_eager_tuple_aux_matches_reference(self):
        a = torch.randn(8, 16)
        b = torch.randn(16, 12)

        def epilogue_fn(acc):
            return acc.relu(), acc + 1

        actual, aux = F.flex_mm(a, b, epilogue_fn=epilogue_fn)
        expected, expected_aux = epilogue_fn(a @ b)

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(aux, expected_aux)

    @parametrize(
        "case",
        (
            ("functional", torch.nn.functional.grouped_mm),
            ("private", torch._grouped_mm),
        ),
        name_fn=lambda case: case[0],
    )
    def test_grouped_mm_default_backend_eager_matches_reference(self, case):
        _, gemm_op = case
        x, w_t, offs = self.makeGroupedMm()

        actual = flex_gemm(
            gemm_op, (x, w_t), lambda acc: acc.relu(), gemm_kwargs={"offs": offs}
        )

        torch.testing.assert_close(actual, F.grouped_mm(x, w_t, offs=offs).relu())

    @parametrize("varlen_k", (False, True))
    def test_grouped_mm_compiled_reads_offs_at_runtime(self, varlen_k):
        from torch._dynamo.testing import CompileCounterWithBackend

        counter = CompileCounterWithBackend("eager")

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x, w_t, offs=offs, epilogue_fn=lambda acc: acc.relu()
            )

        x, w_t, offs = self.makeGroupedMm()
        if varlen_k:
            x, w_t = x.mT, x
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        for seqlens in ((24, 0, 40), (16, 24, 24)):
            offs.copy_(torch.tensor(seqlens).cumsum(0))
            expected = F.grouped_mm(x, w_t, offs=offs).relu()
            self.assertEqual(compiled(x, w_t, offs), expected)
        self.assertEqual(counter.frame_count, 1)
        self.assertEqual(
            torch.compile(fn, backend="inductor", fullgraph=True)(x, w_t, offs),
            expected,
        )

    def test_grouped_mm_rejects_unsupported_forms(self):
        x, w_t, offs = self.makeGroupedMm()
        cases = (
            (
                "bias",
                F.grouped_mm,
                (x, w_t),
                {"offs": offs, "bias": x[:1, :16]},
                "bias",
            ),
            (
                "out_dtype",
                F.grouped_mm,
                (x, w_t),
                {"offs": offs, "out_dtype": torch.float32},
                "out_dtype",
            ),
            ("no_offs", F.grouped_mm, (x, w_t), {}, "offs=None"),
            (
                "3d_a",
                F.grouped_mm,
                (x.view(2, 32, 32), w_t.transpose(0, 1)[:2]),
                {"offs": offs},
                "3-D A",
            ),
            (
                "1d_b",
                F.grouped_mm,
                (x, x[0]),
                {"offs": offs},
                "2-D A",
            ),
        )
        for name, gemm_op, gemm_args, gemm_kwargs, error in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(NotImplementedError, error):
                    flex_gemm(
                        gemm_op, gemm_args, lambda acc: acc, gemm_kwargs=gemm_kwargs
                    )
        with self.assertRaisesRegex(RuntimeError, "gemm_kwargs={'offs': offs}"):
            flex_gemm(
                torch.ops.aten._grouped_mm.default, (x, w_t, offs), lambda acc: acc
            )

    def test_grouped_mm_varlen_k_quack_contract(self):
        x, _, offs = self.makeGroupedMm()
        a, b = x.mT, x
        graph = torch.fx.Graph()
        args = tuple(graph.placeholder(name) for name in ("a", "b", "offs"))
        gemm = graph.call_function(torch.ops.aten._grouped_mm.default, args)
        cases = (
            ("valid", a, b, offs, None),
            ("a_layout", a.contiguous(), b, offs, "varlen-K requires m-major"),
            ("b_layout", a, b.mT.contiguous().mT, offs, "varlen-K requires m-major"),
            ("unequal_totals", a, b[:-1], offs, "equal reduction extents"),
            ("mixed_dtype", a, b.half(), offs, "supports only bf16/fp16"),
            ("fp32", a.float(), b.float(), offs, "supports only bf16/fp16"),
        )
        for name, mat_a, mat_b, offsets, error in cases:
            with self.subTest(name=name):
                for node, value in zip(args, (mat_a, mat_b, offsets)):
                    node.meta["val"] = value
                if error is None:
                    self.assertEqual(
                        lowering.quack_grouped_mm_contract(gemm), (args, "k")
                    )
                else:
                    with self.assertRaisesRegex(NotImplementedError, error):
                        lowering.quack_grouped_mm_contract(gemm)

    @unittest.skipUnless(importlib.util.find_spec("cutlass"), "requires CuTeDSL")
    @parametrize("case", ("m_groups", "feed_main", "blocked_n", "prepass_chain"))
    def test_grouped_mm_quack_rejects_unsupported_grouped_reductions(self, case):
        # M groups straddle experts, feed-main and max-then-sum chains need the
        # accumulator prepass, and the compressed varlen-M store has no blocked
        # output layout.
        from torch._higher_order_ops.flex_gemm import to_blocked

        _skip_unless_quack_deps(self)
        x, w_t, offs = self.makeGroupedMm()

        def epilogue_fn(acc):
            if case == "m_groups":
                return acc, acc.float().view(-1, 8, self.N).sum(1)
            grouped = acc.float().view(acc.shape[0], -1, 8)
            if case == "feed_main":
                return (grouped / grouped.sum(-1, keepdim=True)).view(acc.shape)
            if case == "prepass_chain":
                return acc, (grouped - grouped.amax(-1, keepdim=True)).exp().sum(-1)
            return acc, to_blocked(grouped.sum(-1))

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        error = (
            "accumulator prepass" if case == "prepass_chain" else "grouped reductions"
        )
        with self.assertRaisesRegex(InductorError, rf"grouped_mm \(varlen\).*{error}"):
            torch.compile(fn, backend="inductor", fullgraph=True)(x, w_t, offs)

    def test_fake_tensor_mode_tuple_aux_returns_fake_tensors(self):
        from torch._subclasses.fake_tensor import FakeTensorMode, maybe_get_fake_mode

        with FakeTensorMode() as mode:
            a = mode.from_tensor(torch.randn(8, 16))
            b = mode.from_tensor(torch.randn(16, 12))

            def epilogue_fn(acc):
                return acc.relu(), acc + 1

            actual, aux = F.flex_mm(a, b, epilogue_fn=epilogue_fn)

        self.assertEqual(actual.shape, torch.Size([8, 12]))
        self.assertEqual(aux.shape, torch.Size([8, 12]))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(aux.dtype, torch.float32)
        self.assertIs(maybe_get_fake_mode(actual), mode)
        self.assertIs(maybe_get_fake_mode(aux), mode)

    @unittest.skipUnless(
        BF16X9_SUPPORTED, "requires CUDA 12.9+ and compute capability 10.0 or 10.3"
    )
    @recover_orig_fp32_precision
    @parametrize("backend", ("QUACK", "NVGEMM"))
    def test_bfx9_flex_gemm_backend_policy(self, backend):
        def fn(a, b):
            return flex_gemm(
                torch.mm,
                (a, b),
                torch.relu,
                kernel_options={"backend": backend},
            )

        torch.backends.cuda.matmul.fp32_precision = "bfx9"
        a = self.makeTensor(64, 64, dtype=torch.float32)
        b = self.makeTensor(64, 64, dtype=torch.float32)
        compiled = torch.compile(fn, fullgraph=True)
        if backend == "QUACK":
            with self.assertRaisesRegex(InductorError, "fp32_precision is 'bfx9'"):
                compiled(a, b)
        else:
            actual, code = run_and_get_code(compiled, a, b)
            self.assertEqual(actual, torch.relu(torch.mm(a, b)))
            source = "\n".join(code)
            self.assertIn("extern_kernels.mm(", source)
            self.assertNotIn("flex_gemm_epilogue(", source)

    def test_autograd_is_not_implemented(self):
        a = torch.randn(8, 16, requires_grad=True)
        b = torch.randn(16, 12, requires_grad=True)

        def epilogue_fn(acc):
            return acc.relu()

        actual = F.flex_mm(a, b, epilogue_fn=epilogue_fn)

        with self.assertRaisesRegex(NotImplementedError, "torch.autograd.Function"):
            actual.sum().backward()

    def test_compiled_autograd_raises_on_backward(self):
        a = torch.randn(8, 16, requires_grad=True)
        b = torch.randn(16, 12, requires_grad=True)

        def fn(a, b):
            return F.flex_mm(a, b, epilogue_fn=lambda acc: (acc.relu(), acc + 1))

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        actual, aux = compiled(a, b)
        self.assertEqual(actual, fn(a, b)[0])
        with self.assertRaisesRegex(
            NotImplementedError, "Autograd not implemented for flex_gemm"
        ):
            (actual.sum() + aux.sum()).backward()
        self.assertIsNone(a.grad)
        self.assertIsNone(b.grad)

        with torch.no_grad():
            inference, _ = compiled(a, b)
        self.assertFalse(inference.requires_grad)
        self.assertEqual(inference, actual)

    @parametrize("scalar_type", (int, float))
    def test_dynamic_options_are_specialized_and_guarded(self, scalar_type):
        from torch._dynamo.testing import CompileCounterWithBackend

        gemm_kwargs = {"alpha": scalar_type(2), "beta": scalar_type(3)}
        options = {"backend": "TRITON", "config": {"tile_m": 64}}
        counter = CompileCounterWithBackend("eager")

        def fn(a, b, bias):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                torch.relu,
                gemm_kwargs=gemm_kwargs,
                kernel_options=options,
            )

        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        b = torch.randn(16, 12)
        for alpha, beta, tile_m, frames in (
            (2, 3, 64, 1),
            (4, 3, 64, 2),
            (4, 5, 64, 3),
            (4, 5, 128, 4),
            (2, 3, 64, 4),
        ):
            gemm_kwargs.update(alpha=scalar_type(alpha), beta=scalar_type(beta))
            options["config"]["tile_m"] = tile_m
            for m in (8, 10):
                a, bias = torch.randn(m, 16), torch.randn(m, 12)
                expected = torch.addmm(bias, a, b, **gemm_kwargs).relu()
                self.assertEqual(compiled(a, b, bias), expected)
                self.assertEqual(counter.frame_count, frames)

    def test_kernel_options_key_set_is_guarded(self):
        from torch._dynamo.testing import CompileCounterWithBackend

        a = torch.randn(8, 16)
        b = torch.randn(16, 12)
        counter = CompileCounterWithBackend("inductor")

        def make(options):
            def fn(a, b):
                return F.flex_mm(a, b, epilogue_fn=torch.relu, kernel_options=options)

            return torch.compile(fn, backend=counter, fullgraph=True)

        base = {"backend": "TRITON"}
        make(base)(a, b)
        self.assertEqual(counter.frame_count, 1)
        make({**base, "fast_math": True})(a, b)
        self.assertEqual(counter.frame_count, 2)
        make(dict(base))(a, b)
        self.assertEqual(counter.frame_count, 2)
        make({**base, "config": {"swap_ab": False}})(a, b)
        self.assertEqual(counter.frame_count, 3)
        make({**base, "config": {"swap_ab": False, "cluster": 2}})(a, b)
        self.assertEqual(counter.frame_count, 4)

    @unittest.skipUnless(
        lowering.has_flex_gemm_quack() and sys.platform != "win32",
        "requires CuTeDSL on non-Windows",
    )
    def test_generated_captured_arg_rejects_unsupported_shape(self):
        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc * scale[0],
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, 5)
        scale = torch.randn(2, 5)

        with self.assertRaisesRegex(
            Exception,
            r"captured tensor epilogue args must match .* got \[2, 5\]",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b, scale)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_generated_captured_scalar_scales_reduction_finalizer(self):
        m, n, group = 64, 64, 16

        def epilogue_fn(acc, scale):
            return acc, acc.float().view(m, -1, group).sum(-1) * scale

        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, scale),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(m, 32, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(32, n, device="cuda", dtype=torch.bfloat16)
        scale = torch.full((1, 1), 2.5, device="cuda")
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, scale
        )
        self.assertLocalReduceAuxMatches(
            actual, aux, a, b, lambda acc: epilogue_fn(acc, scale.double())
        )
        FileCheck().check("_local_reduce_finalize(value, operand0)").check(
            "finalize_operands=('operand0',)"
        ).run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_generated_captured_vector_rejects_reduction_finalizer_read(self):
        m = 64

        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: (
                    acc,
                    acc.float().view(m, -1, 16).sum(-1) * scale,
                ),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(m, 32, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        scale = torch.full((m, 1), 2.0, device="cuda")
        with self.assertRaisesRegex(
            Exception, "cannot be read while finalizing a compressed grouped reduction"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b, scale)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_grouped_finalizer_preserves_integer_inline_asm_results(self):
        from torch._higher_order_ops.inline_asm_elementwise import (
            inline_asm_elementwise,
        )

        m, n, k, group = 64, 128, 32, 16

        def epilogue_fn(acc):
            total = acc.float().view(m, -1, group).sum(-1)
            bits = inline_asm_elementwise(
                total,
                asm_str="mov.b32 $0, 16777217;",
                constraints="=r,f",
                dtype=torch.int32,
            )
            shifted = inline_asm_elementwise(
                bits,
                asm_str="sub.s32 $0, $1, 16777216;",
                constraints="=r,r",
                dtype=torch.int32,
            )
            return acc, shifted.float()

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        torch.testing.assert_close(actual, a @ b)
        self.assertEqual(aux, torch.ones(m, n // group, device="cuda"))
        FileCheck().check("_local_reduce_finalize(value)").check(
            "result_type=cutlass.Int32"
        ).check("result_type=cutlass.Int32").run(code)

    @unittest.skipUnless(
        lowering.has_flex_gemm_quack() and sys.platform != "win32",
        "requires CuTeDSL on non-Windows",
    )
    def test_generated_captured_arg_rejects_addmm_scope(self):
        def fn(bias, a, b, scale):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                lambda acc: acc * scale,
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(4, 5)
        a = torch.randn(4, 8)
        b = torch.randn(8, 5)
        scale = torch.randn(4, 5)

        with self.assertRaisesRegex(
            Exception,
            "captured tensor reads currently support only aten.mm",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b, scale)

    def test_generated_tuple_aux_rejects_unsupported_scope(self):
        def addmm_fn(bias, a, b):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                lambda acc: (acc.relu(), acc + 1),
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(4, 5)
        a = torch.randn(4, 8)
        b = torch.randn(8, 5)

        with self.assertRaisesRegex(Exception, "currently support only aten.mm"):
            torch.compile(addmm_fn, backend="inductor", fullgraph=True)(bias, a, b)

    @unittest.skipUnless(lowering.has_flex_gemm_quack(), "requires CuTeDSL")
    @parametrize(
        "case",
        (
            # QuACK reads tiles per batch; a batch-shared tile is not a bmm capture.
            (
                "shared_tile",
                torch.bmm,
                lambda acc, t: acc * t,
                (4, 5),
                "captured tensor epilogue args must match",
            ),
            (
                "aux",
                torch.bmm,
                lambda acc, t: (acc * t, acc + 1),
                (2, 1, 5),
                "generic aux tuple epilogues currently support only",
            ),
            (
                "baddbmm",
                torch.baddbmm,
                lambda acc, t: acc * t,
                (2, 1, 5),
                "captured tensor reads currently support only aten.mm, aten.bmm",
            ),
            # An expanded [B, M, 2N] main output would read the row in the wrong domain.
            (
                "output_transform",
                torch.bmm,
                lambda acc, t: torch.cat([acc * t, acc], -1),
                (2, 1, 8),
                "shape-preserving main output",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_bmm_capture_rejects_unsupported_scope(self, case):
        _, gemm, epilogue, capture_shape, error = case
        n = capture_shape[-1]
        a, b = torch.randn(2, 4, 8), torch.randn(2, 8, n)
        operands = (torch.randn(2, 4, n), a, b) if gemm is torch.baddbmm else (a, b)

        def fn(capture, *operands):
            return flex_gemm(
                gemm,
                operands,
                lambda acc: epilogue(acc, capture),
                kernel_options={"backend": "QUACK"},
            )

        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(
                torch.randn(capture_shape), *operands
            )

    @unittest.skipUnless(lowering.has_flex_gemm_quack(), "requires CuTeDSL")
    @parametrize(
        "case",
        (
            (
                "vector",
                torch.bmm,
                (8,),
                lambda acc, c: acc * c.view(8, 1, 1),
                "reshape or reinterpret captures",
            ),
            (
                "cast_column",
                torch.bmm,
                (8, 1),
                lambda acc, c: acc * c.bfloat16().float().view(8, 1, 1),
                "reshape or reinterpret captures",
            ),
            (
                "squeezed_row",
                torch.bmm,
                (8, 1, 8),
                lambda acc, c: acc * c.squeeze(1),
                "reshape or reinterpret captures",
            ),
            (
                "prims_reshape",
                torch.bmm,
                (8,),
                lambda acc, c: acc * torch.ops.prims.reshape.default(c, [8, 1, 1]),
                "reshape or reinterpret captures",
            ),
            (
                "dtype_view",
                torch.bmm,
                (8,),
                lambda acc, c: acc * c.view(torch.int32).float(),
                "reshape or reinterpret captures",
            ),
            # Eager scales each batch; a [B, 1] capture would read as a column.
            (
                "flattened_acc",
                torch.bmm,
                (8, 1),
                lambda acc, c: (acc.view(8, 64) * c).view(8, 8, 8),
                r"keep the \[B, M, N\] axes",
            ),
            # Non-bmm epilogues also drop non-terminal dtype views and axis flips.
            (
                "mm_axis_flip",
                torch.mm,
                (1, 8),
                lambda acc, c: acc * c.view(8, 1),
                "reshape or reinterpret captures",
            ),
            (
                "mm_nonterminal_dtype_view",
                torch.mm,
                (1, 8),
                lambda acc, c: acc.view(torch.int32).float() + c,
                "GEMM-derived dtype views must be terminal",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_epilogue_rejects_axis_and_dtype_views(self, case):
        _, gemm, shape, epilogue, fix = case
        gemm_shape = (8, 8) if gemm is torch.mm else (8, 8, 8)
        a, b = torch.randn(gemm_shape), torch.randn(gemm_shape)

        def fn(a, b, capture):
            return flex_gemm(
                gemm,
                (a, b),
                lambda acc: epilogue(acc, capture),
                kernel_options={"backend": "QUACK"},
            )

        with self.assertRaisesRegex(
            InductorError, f"preserve broadcast axes and dtype.*{fix}"
        ):
            torch.compile(fn, fullgraph=True)(a, b, torch.randn(shape))

    def test_capture_view_preserves_axes_nd_splits(self):
        from torch._inductor.kernel.flex_gemm.lowering import (
            _capture_view_preserves_axes,
        )

        # Varlen-K interleaved captures split the last axis of a 3-D tensor.
        self.assertTrue(
            _capture_view_preserves_axes(
                (6, 72, 192), (6, 72, 96, 2), bmm_captures=False
            )
        )
        self.assertFalse(
            _capture_view_preserves_axes(
                (6, 72, 192), (6, 72, 96, 2), bmm_captures=True
            )
        )
        # Normalized 1-D [N] captures have [1, N] metadata before w.view(N/g, g).
        self.assertTrue(
            _capture_view_preserves_axes((1, 64), (8, 8), bmm_captures=False)
        )
        self.assertFalse(
            _capture_view_preserves_axes((1, 8), (8, 1), bmm_captures=False)
        )
        self.assertFalse(
            _capture_view_preserves_axes((1, 8), (1, 8, 1), bmm_captures=False)
        )
        self.assertFalse(
            _capture_view_preserves_axes((4, 4), (4, 4, 1), bmm_captures=False)
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_flex_gemm_route_uses_only_vendored_quack(self):
        # A pip `quack` may be installed; the fused route must not load it.
        script = (
            "import sys, torch\n"
            "from torch._higher_order_ops.flex_gemm import flex_gemm\n"
            "a = torch.randn(64, 32, device='cuda', dtype=torch.bfloat16)\n"
            "b = torch.randn(32, 64, device='cuda', dtype=torch.bfloat16)\n"
            "fn = torch.compile(lambda a, b: flex_gemm(torch.mm, (a, b), torch.relu,"
            " kernel_options={'backend': 'QUACK', 'autotune': True}), fullgraph=True)\n"
            "fn(a, b)\n"
            "assert 'quack' not in sys.modules, 'pip quack was imported'\n"
            "assert 'cloudpickle' not in sys.modules, 'cloudpickle was imported'\n"
        )
        subprocess.run([sys.executable, "-c", script], check=True, timeout=900)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @inductor_config.patch(force_disable_caches=True)
    def test_tuned_winner_is_not_recompiled_by_final_wrapper(self):
        # QuACK keys compiled kernels by the epilogue function's module; the
        # benchmark and output-code modules can differ, so the selected kernel
        # must carry a stable identity or it compiles a second time. Force a
        # distinct module per kernel load to make the mismatch deterministic:
        # every candidate and the final wrapper must present one EpiMod digest.
        import torch._vendor.quack.gemm_runtime.host as quack_host
        from torch._inductor.codecache import PyCodeCache

        digests: list[str] = []
        original_compile = quack_host._compile_gemm_epi
        original_write = PyCodeCache.write.__func__

        def recording_compile(gemm_cls_ref, *args, **kwargs):
            digests.append(gemm_cls_ref.semantic_digest)
            return original_compile(gemm_cls_ref, *args, **kwargs)

        def unique_write(cls, source_code, extra=""):
            return original_write(cls, source_code, extra + str(id(source_code)))

        a = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)
        fn = torch.compile(
            lambda a, b: F.flex_mm(
                a,
                b,
                epilogue_fn=torch.relu,
                kernel_options={"backend": "QUACK", "autotune": True},
            ),
            fullgraph=True,
        )
        with (
            mock.patch.object(quack_host, "_compile_gemm_epi", recording_compile),
            mock.patch.object(PyCodeCache, "write", classmethod(unique_write)),
        ):
            fn(a, b)
            torch.cuda.synchronize()
        self.assertGreater(len(digests), 2)
        self.assertEqual(len(set(digests)), 1)

    def _tuned_compile_with_worker_pool(self, fn, *args):
        """Compile ``fn`` with autotuning on cold caches.

        Returns (submitted key -> worker state, in-process EpiMod compile count).
        """
        import traceback

        import torch._vendor.quack.gemm_runtime.host as quack_host
        import torch._vendor.quack.gemm_tvm_ffi_utils as tvm_ffi_utils
        from torch._inductor.kernel.flex_gemm import compile_pool
        from torch._inductor.utils import fresh_cache

        in_process = []
        original_compile = tvm_ffi_utils.cute.compile

        def recording_compile(*compile_args, **kwargs):
            if any(f.name == "_compile_gemm_epi" for f in traceback.extract_stack()):
                in_process.append(None)
            return original_compile(*compile_args, **kwargs)

        states = {}
        original_wait = compile_pool.InductorCompilePool.wait

        def recording_wait(pool, sha):
            succeeded = original_wait(pool, sha)
            states[sha] = pool.poll(sha)[0]
            return succeeded

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        # fresh_cache moves QuACK's .o cache (it lives under the Inductor cache
        # dir); QuACK's in-memory jit cache must be cleared separately.
        quack_host._compile_gemm_epi.cache_clear()
        compile_pool.workers_ready.cache_clear()
        self.addCleanup(compile_pool.workers_ready.cache_clear)
        with (
            fresh_cache(),
            mock.patch.object(tvm_ffi_utils.cute, "compile", recording_compile),
            mock.patch.object(compile_pool.InductorCompilePool, "wait", recording_wait),
        ):
            result = compiled(*args)
            torch.cuda.synchronize()
        torch.testing.assert_close(result, fn(*args), atol=0.1, rtol=0.05)
        return states, len(in_process)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_tuned_candidates_compile_in_workers(self):
        # Every candidate's QuACK kernel compiles in an Inductor compile worker
        # from the shipped recipe (NOTE [FlexGEMM compile workers]); the main
        # process only loads the .o files. A digest mismatch in the worker would
        # fall back to in-process compiles, which the count catches. The
        # compressed local reduction exercises generated combine/finalize
        # callbacks in the rebuilt EpiMod.
        from torch._inductor.async_compile import AsyncCompile

        if not AsyncCompile.wait_process_pool_ready():
            self.skipTest("Inductor compile worker pool unavailable")
        m, k, n, group = 256, 128, 256, 32

        def epilogue_fn(acc):
            return torch.relu(acc), acc.float().view(m, -1, group).abs().amax(-1)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        states, in_process = self._tuned_compile_with_worker_pool(fn, a, b)
        self.assertGreater(len(states), 1)
        self.assertEqual(set(states.values()), {"done"})
        self.assertEqual(in_process, 0)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("failure", ["no_pool", "submit_raises"])
    def test_tuned_candidates_compile_in_process_without_workers(self, failure):
        # No worker pool, or a pool whose submission raises, compiles in-process.
        from torch._inductor.async_compile import AsyncCompile

        a = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=torch.relu,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        if failure == "no_pool":
            patch = mock.patch.object(
                AsyncCompile, "wait_process_pool_ready", return_value=False
            )
        else:
            if not AsyncCompile.wait_process_pool_ready():
                self.skipTest("Inductor compile worker pool unavailable")
            from torch._inductor.kernel.flex_gemm import compile_pool

            process_pool = AsyncCompile.process_pool()
            original_submit = type(process_pool).submit

            def failing_submit(self, job_fn, *args, **kwargs):
                if job_fn is compile_pool._compile_in_worker:
                    raise OSError("pipe")
                return original_submit(self, job_fn, *args, **kwargs)

            patch = mock.patch.object(type(process_pool), "submit", failing_submit)
        with patch:
            states, in_process = self._tuned_compile_with_worker_pool(fn, a, b)
        self.assertEqual(states, {})
        self.assertGreater(in_process, 1)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_tuned_candidates_fall_back_when_worker_fails(self):
        # A worker that cannot rebuild the EpiMod (digest mismatch) reports
        # failure; the choice then compiles in-process and stays selectable.
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.kernel.flex_gemm import compile_pool

        if not AsyncCompile.wait_process_pool_ready():
            self.skipTest("Inductor compile worker pool unavailable")
        original_submit = compile_pool.InductorCompilePool.submit

        def corrupt_submit(self, sha, fn, args, kwargs, o_path):
            args = (args[0]._replace(semantic_digest="0" * 64), *args[1:])
            return original_submit(self, sha, fn, args, kwargs, o_path)

        a = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=torch.sigmoid,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        with (
            mock.patch.object(
                compile_pool.InductorCompilePool, "submit", corrupt_submit
            ),
            self.assertLogs(compile_pool.log, level="WARNING") as logs,
        ):
            states, in_process = self._tuned_compile_with_worker_pool(fn, a, b)
        self.assertGreater(len(states), 1)
        self.assertEqual(set(states.values()), {"failed"})
        self.assertEqual(in_process, len(states))
        self.assertTrue(all("compiling in-process" in line for line in logs.output))

    @skipIfNoCuteDSL
    def test_quack_pool_active_is_thread_local(self):
        import threading

        from torch._vendor.quack.cache import async_compile as quack_async

        pool = object()
        seen_by_other_thread = []
        inside = threading.Event()
        release = threading.Event()

        def other_thread():
            inside.wait()
            seen_by_other_thread.append(quack_async.get_active_pool())
            release.set()

        thread = threading.Thread(target=other_thread)
        thread.start()
        with quack_async.pool_active(pool):
            self.assertIs(quack_async.get_active_pool(), pool)
            inside.set()
            release.wait()
            with quack_async.suppress_pool():
                self.assertIsNone(quack_async.get_active_pool())
        thread.join()
        self.assertEqual(seen_by_other_thread, [None])
        self.assertIsNone(quack_async.get_active_pool())

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_compiled_uses_current_stream(self):
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.relu(),
                kernel_options={"backend": "QUACK"},
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            a.fill_(0.25)
            b.fill_(0.5)
            actual = compiled(a, b)
        torch.cuda.current_stream().wait_stream(stream)
        self.assertEqual(actual, (a @ b).relu())

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("view_dtype", (torch.float16, torch.int16))
    def test_mm_terminal_dtype_view_reinterprets_bits(self, view_dtype):
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.view(view_dtype)

        actual, (code,) = run_and_get_code(
            torch.compile(flex_gemm, backend="inductor", fullgraph=True),
            torch.mm,
            (a, b),
            epilogue_fn,
            kernel_options={"backend": "QUACK"},
        )

        self.assertEqual(actual.dtype, view_dtype)
        # The kernel stores bf16 and the result is re-viewed, not converted.
        FileCheck().check("flex_gemm_epilogue(").run(code)
        self.assertEqual(actual.view(torch.bfloat16), a @ b, atol=0, rtol=0)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_compiled_matches_reference(self):
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return (acc + 1).relu()

        actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
            torch.mm,
            (a, b),
            epilogue_fn,
            kernel_options={"backend": "QUACK"},
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )

    def makeRouterFp32Mm(self):
        """torchtitan-style router gate GEMM kept in fp32 on purpose."""
        torch.manual_seed(0)
        a = torch.randn(2048, 2048, device="cuda", dtype=torch.float32)
        b = torch.randn(2048, 64, device="cuda", dtype=torch.float32) / 2048**0.5
        return a, b

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @unittest.skipIf(SM120OrLater, "Quack TF32 GEMM requires SM100/SM110")
    @recover_orig_fp32_precision
    def test_mm_fp32_high_precision_runs_tf32_on_quack(self):
        torch.set_float32_matmul_precision("high")
        a, b = self.makeRouterFp32Mm()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.relu(),
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertIn("flex_gemm_epilogue(", code)
        self.assertMatchesLowPrecisionEager(
            actual, (a @ b).relu(), (a.double() @ b.double()).relu(), a.shape[1]
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @recover_orig_fp32_precision
    def test_mm_fp32_highest_precision_rejected(self):
        torch.set_float32_matmul_precision("highest")
        a, b = self.makeRouterFp32Mm()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.relu(),
                kernel_options={"backend": "QUACK"},
            )

        with self.assertRaisesRegex(
            InductorError,
            r"float32 GEMM operands in TF32.*fp32_precision is 'ieee'.*set_float32_matmul_precision\('high'\)",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @parametrize(
        "case",
        (
            ("tensorwise", NotImplementedError),
            ("recipe_mismatch", NotImplementedError),
            ("swizzle_mismatch", NotImplementedError),
            ("data_dtype", NotImplementedError),
            ("scale_dtype", NotImplementedError),
            ("scale_count", NotImplementedError),
            ("global_dtype", NotImplementedError),
            ("global_shape", NotImplementedError),
            ("bias", NotImplementedError),
            ("contraction_dim", NotImplementedError),
            ("use_fast_accum", NotImplementedError),
            ("missing_recipe", RuntimeError),
            ("bad_recipe_enum", RuntimeError),
            ("bad_swizzle_enum", RuntimeError),
            ("unknown_option", RuntimeError),
            ("argument_count", RuntimeError),
            ("non_tensor_scale", RuntimeError),
            ("empty_scale", RuntimeError),
            ("missing_backend", NotImplementedError),
            ("TRITON", NotImplementedError),
            ("NVGEMM", NotImplementedError),
        ),
        name_fn=lambda case: case[0],
    )
    def test_scaled_mm_eager_rejects_invalid_inputs(self, case):
        case, error = case
        nvfp4 = case in ("global_dtype", "global_shape")
        dtype, scale_dtype, k, scale_size = (
            (torch.float4_e2m1fn_x2, torch.float8_e4m3fn, 128, 4096)
            if nvfp4
            else (torch.float8_e4m3fn, torch.float8_e8m0fnu, 256, 2048)
        )
        a = torch.empty(256, k, dtype=dtype)
        b = torch.empty_like(a).t()
        scale_a = [torch.empty(scale_size, dtype=scale_dtype)]
        scale_b = [torch.empty_like(scale_a[0])]
        recipes = [
            F.ScalingType.BlockWise1x16 if nvfp4 else F.ScalingType.BlockWise1x32
        ]
        swizzles = [F.SwizzleType.SWIZZLE_32_4_4]
        if nvfp4:
            scale_a.append(torch.ones(1))
            scale_b.append(torch.ones(1))
            recipes.append(F.ScalingType.TensorWise)
            swizzles.append(F.SwizzleType.NO_SWIZZLE)
        gemm_kwargs = {
            "scale_recipe_a": list(recipes),
            "scale_recipe_b": list(recipes),
            "swizzle_a": list(swizzles),
            "swizzle_b": list(swizzles),
        }
        kernel_options = {"backend": "QUACK"}
        match case:
            case "tensorwise":
                for side in ("a", "b"):
                    gemm_kwargs[f"scale_recipe_{side}"] = F.ScalingType.TensorWise
                    gemm_kwargs[f"swizzle_{side}"] = F.SwizzleType.NO_SWIZZLE
                scale_a = scale_b = [torch.ones(1)]
            case "recipe_mismatch":
                gemm_kwargs["scale_recipe_b"] = F.ScalingType.BlockWise1x16
            case "swizzle_mismatch":
                gemm_kwargs["swizzle_b"] = F.SwizzleType.NO_SWIZZLE
            case "data_dtype":
                a = torch.empty_like(a, dtype=torch.bfloat16)
            case "scale_dtype":
                scale_b = [torch.empty(2048, dtype=torch.float32)]
            case "scale_count":
                scale_a *= 2
            case "global_dtype":
                scale_a[1] = torch.ones(1, dtype=torch.bfloat16)
            case "global_shape":
                scale_a[1] = torch.ones(1, 1, 1)
            case "bias":
                gemm_kwargs["bias"] = torch.zeros(256, dtype=torch.bfloat16)
            case "contraction_dim":
                gemm_kwargs["contraction_dim"] = (1, 0)
            case "use_fast_accum":
                gemm_kwargs["use_fast_accum"] = True
            case "missing_recipe":
                gemm_kwargs.pop("scale_recipe_a")
            case "bad_recipe_enum":
                gemm_kwargs["scale_recipe_a"] = F.SwizzleType.NO_SWIZZLE
            case "bad_swizzle_enum":
                gemm_kwargs["swizzle_b"] = 0
            case "unknown_option":
                gemm_kwargs["unknown"] = True
            case "non_tensor_scale":
                scale_a = [1]
            case "empty_scale":
                scale_a = []
            case "missing_backend":
                kernel_options = None
            case "TRITON" | "NVGEMM":
                kernel_options["backend"] = case
        args = (a, b, scale_a, scale_b)
        if case == "argument_count":
            args = args[:3]
        with (
            mock.patch.object(
                importlib.import_module("torch._higher_order_ops.flex_gemm"),
                "flex_gemm_hop",
                side_effect=AssertionError("invalid input reached HOP dispatch"),
            ),
            self.assertRaises(error) as raised,
        ):
            flex_gemm(
                F.scaled_mm,
                args,
                torch.relu,
                gemm_kwargs=gemm_kwargs,
                kernel_options=kernel_options,
            )
        self.assertIs(type(raised.exception), error)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("interleaved_group2", 2, False, False, 256, None),
            ("chunked_group2", 2, True, False, 256, None),
            ("interleaved_group4", 4, False, False, 256, None),
            ("interleaved_group4_single_lane", 4, False, False, 256, None),
            ("interleaved_mixed_sources", 2, False, False, 256, None),
            ("interleaved_group2_tuned", 2, False, True, 256, None),
            ("interleaved_group2_partial_n", 2, False, False, 192, {"tile_n": 128}),
            ("chunked_group2_partial_n", 2, True, False, 192, {"tile_n": 128}),
            # 1-CTA M64 reads TMEM through 16-datapath atoms (two rows per thread).
            (
                "interleaved_group2_m64",
                2,
                False,
                False,
                256,
                {"tile_m": 64, "tile_n": 64},
            ),
            ("chunked_group2_m64", 2, True, False, 256, {"tile_m": 64, "tile_n": 64}),
            (
                "interleaved_group2_m64_cluster_n2",
                2,
                False,
                False,
                256,
                {"tile_m": 64, "tile_n": 32, "cluster_n": 2},
            ),
            ("swiglu_group2_m64", 2, False, False, 256, {"tile_m": 64, "tile_n": 32}),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_output_contraction_matches_reference(self, case):
        name, group, chunked, autotune, n, config = case
        if group == 4 and torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("group-4 grouped main outputs are currently SM100-only")
        m, k = 128, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = (
            torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
            if chunked
            else torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        )

        def epilogue_fn(acc):
            if chunked:
                lanes = acc.chunk(group, dim=-1)
            else:
                grouped = acc.view(acc.shape[0], acc.shape[1] // group, group)
                lanes = tuple(grouped.select(-1, index) for index in range(group))
            if name == "interleaved_group4_single_lane":
                return lanes[1]
            if name == "swiglu_group2_m64":
                return F.silu(lanes[0]) * lanes[1]
            if name == "interleaved_mixed_sources":
                squared = acc.square().view(m, n // group, group)
                return squared[..., 0] - lanes[1]
            return sum(lanes[1:], lanes[0])

        def fn(lhs, rhs):
            return F.flex_mm(
                lhs,
                rhs,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "autotune": autotune,
                    **({} if config is None else {"config": config}),
                },
            )

        tune_context = (
            self.limitEpiModAutotune() if autotune else contextlib.nullcontext()
        )
        with tune_context:
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )
        eager = epilogue_fn(a @ b)
        self.assertMatchesLowPrecisionEager(
            actual,
            eager,
            epilogue_fn(a.double() @ b.double()),
            k,
        )
        self.assertIn("flex_gemm_epilogue(", code)
        self.assertNotIn("extern_kernels.mm", code)
        self.assertEqual(actual.stride(-1), eager.stride(-1))
        for field, value in (config or {}).items():
            self.assertIn(f"('{field}', {value})", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_output_contraction_group4_rejects_m64(self):
        a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)

        def fn(lhs, rhs):
            return F.flex_mm(
                lhs,
                rhs,
                epilogue_fn=lambda acc: sum(
                    acc.view(64, 64, 4).select(-1, i) for i in range(4)
                ),
                kernel_options={"backend": "QUACK", "config": {"tile_m": 64}},
            )

        with self.assertRaisesRegex(Exception, "no supported GemmConfig"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_output_contraction_uint8(self):
        m = n = k = 64
        group = 2

        def epilogue_fn(acc):
            lanes = acc.float().view(m, n, group)
            return (lanes[..., 0] - lanes[..., 1]).to(torch.uint8)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.eye(m, k, device="cuda", dtype=torch.float16)
        columns = torch.arange(group * n, device="cuda")
        pair = (columns // group) % 8
        b = torch.where(columns % group == 0, 3 * pair + 2, pair)
        b = b.expand(k, -1).contiguous().to(torch.float16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertEqual(actual, fn(a, b))
        self.assertEqual(actual.shape, (m, n))
        self.assertIn("FlexGemmOutputContraction(group=2", code)
        self.assertNotIn("extern_kernels.mm", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_epilogue_alpha_clamp_compiled_matches_reference(self):
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return torch.add(acc, 2.0, alpha=0.25).clamp(min=0.0)

        actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
            torch.mm,
            (a, b),
            epilogue_fn,
            kernel_options={"backend": "QUACK"},
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_dynamic_shapes_compiled_matches_reference(self):
        def epilogue_fn(acc):
            return (acc + 1).relu()

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
        for m in (128, 256):
            a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
            actual = compiled(a, b)
            self.assertMatchesLowPrecisionEager(
                actual,
                epilogue_fn(a @ b),
                epilogue_fn(a.double() @ b.double()),
                a.shape[1],
            )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_swap_ab_dynamic_shapes_tuned_matches_reference(self):
        def epilogue_fn(acc):
            return (acc + 1).relu()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "autotune": True,
                    "config": {"swap_ab": True},
                },
            )

        with self.limitEpiModAutotune():
            compiled = torch.compile(
                fn, backend="inductor", fullgraph=True, dynamic=True
            )
            for m, n in ((128, 128), (256, 192)):
                a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
                actual = compiled(a, b)
                self.assertMatchesLowPrecisionEager(
                    actual,
                    epilogue_fn(a @ b),
                    epilogue_fn(a.double() @ b.double()),
                    a.shape[1],
                )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_swap_ab_dynamic_n_guards_alignment(self):
        # The pinned config was selected from the first N; an unaligned N must
        # recompile and reject swap_ab instead of launching the pinned kernel.
        def epilogue_fn(acc):
            return (acc + 1).relu()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": {"swap_ab": True}},
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
        for n in (128, 136):
            b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
            self.assertMatchesLowPrecisionEager(
                compiled(a, b),
                epilogue_fn(a @ b),
                epilogue_fn(a.double() @ b.double()),
                a.shape[1],
            )
        b = torch.randn(64, 129, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            InductorError, "mat2.*16-byte aligned outer strides"
        ):
            compiled(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("tile", lambda m, n: (m, n)),
            ("row", lambda m, n: (1, n)),
            ("col", lambda m, n: (m, 1)),
        ),
        name_fn=lambda case: case[0],
    )
    @parametrize(
        "autotune",
        (False, True),
        name_fn=lambda autotune: "autotune" if autotune else "default",
    )
    def test_mm_dynamic_shapes_reads_captured_tensor_epilogue_arg(self, case, autotune):
        torch._dynamo.reset()
        _, shape_fn = case

        def epilogue_fn(acc, scale):
            return (acc.float() * scale).relu()

        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, scale),
                kernel_options={"backend": "QUACK", "autotune": autotune},
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
        with self.limitEpiModAutotune():
            for m, k, n in ((128, 64, 128), (256, 64, 192)):
                a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
                scale = torch.randn(*shape_fn(m, n), device="cuda", dtype=torch.float32)
                actual = compiled(a, b, scale)
                self.assertMatchesLowPrecisionEager(
                    actual,
                    epilogue_fn(a @ b, scale),
                    epilogue_fn(a.double() @ b.double(), scale.double()),
                    a.shape[1],
                )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("tile", lambda m, n: (m, n)),
            ("row", lambda m, n: (1, n)),
            ("col", lambda m, n: (m, 1)),
            ("scalar", lambda m, n: (1, 1)),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_reads_bool_mask_captured_tensor_epilogue_arg(self, case):
        _, shape_fn = case

        def epilogue_fn(acc, mask):
            acc_float = acc.float()
            return torch.where(mask, acc_float, -acc_float)

        def fn(a, b, mask):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, mask),
                kernel_options={"backend": "QUACK"},
            )

        m, k, n = 128, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        mask = torch.randint(0, 2, shape_fn(m, n), device="cuda", dtype=torch.bool)

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b, mask)

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, mask),
            epilogue_fn(a.double() @ b.double(), mask),
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_reads_bool_mask_captured_scalar_feed_main_arg(self):
        m, k, n, group = 128, 64, 64, 8

        def epilogue_fn(acc, mask):
            x = acc.float().view(-1, group, n)
            mean = x.mean(1, keepdim=True)
            centered = (x - mean).view(m, n)
            return torch.where(mask, centered, -centered)

        def fn(a, b, mask):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, mask),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        mask = torch.randint(0, 2, (m, n), device="cuda", dtype=torch.bool)

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b, mask)

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, mask),
            epilogue_fn(a.double() @ b.double(), mask),
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_preserves_integer_scalar_captured_tensor_epilogue_arg(self):
        def epilogue_fn(acc, selector):
            acc_float = acc.float()
            return torch.where(selector.bitwise_and(1).bool(), acc_float, -acc_float)

        def fn(a, b, selector):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, selector),
                kernel_options={"backend": "QUACK"},
            )

        m, k, n = 128, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        selector = torch.tensor([[2**24 + 1]], device="cuda", dtype=torch.int64)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, selector
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, selector),
            epilogue_fn(a.double() @ b.double(), selector),
            a.shape[1],
        )
        FileCheck().check("epilogue_arg_kinds=('scalar',)").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("tile", lambda m, n: (m, n)),
            ("row", lambda m, n: (1, n)),
            ("col", lambda m, n: (m, 1)),
            ("scalar", lambda m, n: (1, 1)),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_promotes_low_precision_captured_tensor_epilogue_arg(self, case):
        kind, shape_fn = case

        def epilogue_fn(acc, scale):
            return scale * acc.float()

        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, scale),
                kernel_options={"backend": "QUACK"},
            )

        m, k, n = 128, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        scale = torch.randn(*shape_fn(m, n), device="cuda", dtype=torch.bfloat16)

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b, scale)

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, scale),
            epilogue_fn(a.double() @ b.double(), scale.double()),
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("extra_output", ("none", "aux"))
    @parametrize("swap_ab", (False, True))
    def test_mm_bool_main_output(self, extra_output, swap_ab):
        m, k, n = 256, 64, 256

        def epilogue_fn(acc):
            value = acc.float()
            main = value > 0
            return main if extra_output == "none" else (main, value * 0.5)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "config": {"swap_ab": swap_ab},
                },
            )

        a = torch.eye(m, k, device="cuda", dtype=torch.bfloat16)
        rows = torch.arange(k, device="cuda")[:, None]
        cols = torch.arange(n, device="cuda")[None, :]
        b = (((rows + cols) % 17) - 8).to(torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertEqual(actual, epilogue_fn(a @ b))
        self.assertFlexGemmGeneratedCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "dtype",
        (torch.uint8, torch.int32),
        name_fn=lambda dtype: str(dtype).removeprefix("torch."),
    )
    def test_mm_generic_integer_main_output_rejected(self, dtype):
        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.to(dtype),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            Exception,
            "generic main outputs support only floating-point and bool dtypes",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "autotune",
        (False, True),
        name_fn=lambda autotune: "autotune" if autotune else "default",
    )
    def test_mm_scalar_captured_arg_fp8_quant_matches_reference(self, autotune):
        torch._dynamo.reset()
        m, k, n = 128, 64, 128

        def epilogue_fn(acc, scale):
            return acc * scale.abs()

        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc.float(), scale).to(
                    torch.float8_e4m3fn
                ),
                kernel_options={"backend": "QUACK", "autotune": autotune},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        scale = torch.tensor([[-0.25]], device="cuda", dtype=torch.float32)
        with self.limitEpiModAutotune():
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b, scale
            )

        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn((a @ b).float(), scale).to(torch.float8_e4m3fn),
            epilogue_fn(a.double() @ b.double(), scale.double()),
            a.shape[1],
        )
        FileCheck().check("epilogue_arg_kinds=('scalar',)").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_scalar_and_row_captured_args_matches_reference(self):
        m, k, n = 128, 64, 128

        def epilogue_fn(acc, scale, row_scale):
            return (acc.float() * scale * row_scale).relu()

        def fn(a, b, scale, row_scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, scale, row_scale),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        scale = torch.tensor([[0.5]], device="cuda", dtype=torch.float32)
        row_scale = torch.randn(1, n, device="cuda", dtype=torch.float32)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            scale,
            row_scale,
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, scale, row_scale),
            epilogue_fn(a.double() @ b.double(), scale.double(), row_scale.double()),
            a.shape[1],
        )
        FileCheck().check("epilogue_arg_kinds=('scalar', 'row')").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_scalar_captured_arg_composes_with_compressed_local_reduce(self):
        m, k, n = 128, 64, 128
        group = 32

        def epilogue_fn(acc, scale):
            x = acc.float().view(m, -1, group)
            return acc.float() * scale, x.abs().amax(-1)

        def fn(a, b, scale):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, scale),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        scale = torch.tensor([[0.25]], device="cuda", dtype=torch.float32)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, scale
        )

        expected, _ = epilogue_fn(a @ b, scale)
        high_precision_expected, high_precision_aux = epilogue_fn(
            a.double() @ b.double(), scale.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual, expected, high_precision_expected, a.shape[1]
        )
        torch.testing.assert_close(
            aux, high_precision_aux.float(), atol=1e-3, rtol=1e-3
        )
        FileCheck().check("epilogue_arg_kinds=('scalar',)").run(code)
        self.assertLocalReduceAuxCode(code, group)

    @parametrize(
        "case",
        (
            ("reduce_n_keepdim", lambda acc: acc.sum(dim=1, keepdim=True)),
            ("reduce_m_keepdim", lambda acc: acc.sum(dim=0, keepdim=True)),
            ("reduce_n", lambda acc: acc.sum(dim=1)),
            ("reduce_m", lambda acc: acc.sum(dim=0)),
            ("reduce_all", lambda acc: acc.sum()),
            ("mean_n_keepdim", lambda acc: acc.mean(dim=1, keepdim=True)),
            ("logsumexp_n_keepdim", lambda acc: acc.logsumexp(dim=1, keepdim=True)),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_tuple_aux_rejects_partial_reduction_without_contract(self, case):
        _, aux_fn = case

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: (acc.relu(), aux_fn(acc)),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, 5)

        with self.assertRaisesRegex(Exception, "no grouped view splits"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_generated_tuple_aux_rejects_dbias_reduction_without_contract(self):
        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: (acc.relu(), acc.float().sum(dim=0)),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, 5)

        with self.assertRaisesRegex(Exception, "no grouped view splits"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_generated_local_reduce_aux_rejects_addmm_scope(self):
        def fn(bias, a, b):
            def epilogue(acc):
                x = acc.float().view(4, -1, 4)
                return acc.relu(), x.sum(-1)

            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue,
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(4, 8)
        a = torch.randn(4, 8)
        b = torch.randn(8, 8)

        with self.assertRaisesRegex(Exception, "currently support only aten.mm"):
            torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

    def test_generated_local_reduce_rejects_empty_dim_list(self):
        def fn(a, b):
            def epilogue(acc):
                x = acc.float().view(4, -1, 4)
                return acc.relu(), torch.ops.aten.sum.dim_IntList(x, [], False)

            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, 8)

        with self.assertRaisesRegex(Exception, "innermost grouped dimension"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_generated_local_reduce_feed_main_rejects_addmm_scope(self):
        def fn(bias, a, b):
            def epilogue(acc):
                x = acc.float().view(-1, 4, 5)
                scale = x.sum(1, keepdim=True)
                return (x * scale.reciprocal()).view(4, 5)

            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue,
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(4, 5)
        a = torch.randn(4, 8)
        b = torch.randn(8, 5)

        with self.assertRaisesRegex(Exception, "currently support only aten.mm"):
            torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

    def test_generated_local_reduce_fragment_feed_main_rejects_addmm_scope(self):
        def fn(bias, a, b):
            def epilogue(acc):
                x = acc.float().view(4, -1, 4)
                scale = x.sum(-1, keepdim=True)
                return (x * scale.reciprocal()).view(4, 8)

            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue,
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(4, 8)
        a = torch.randn(4, 8)
        b = torch.randn(8, 8)

        with self.assertRaisesRegex(Exception, "currently support only aten.mm"):
            torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

    def test_generated_local_reduce_rejects_bmm_scope(self):
        def fn(a, b):
            def epilogue(acc):
                x = acc.float().view(2, 4, -1, 4)
                return acc.relu(), x.sum(-1)

            return F.flex_bmm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(2, 4, 8)
        b = torch.randn(2, 8, 8)

        with self.assertRaisesRegex(Exception, "currently support only aten.mm"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @parametrize(
        "case",
        (
            (
                "non_innermost",
                lambda acc: (acc.relu(), acc.float().view(4, -1, 4).sum(1)),
                8,
                "innermost grouped dimension",
            ),
            (
                "fragment_unsupported",
                lambda acc: (acc.relu(), acc.float().view(4, -1, 7).sum(-1)),
                14,
                "fragment width 32",
            ),
            (
                "fragment_not_dividing",
                lambda acc: (acc.relu(), acc.float().view(4, -1, 24).sum(-1)),
                48,
                "fragment width 32",
            ),
            (
                "large_group",
                lambda acc: (acc.relu(), acc.float().view(4, -1, 48).sum(-1)),
                96,
                "fragment width 32",
            ),
            (
                "degenerate_group",
                lambda acc: (acc.relu(), acc.float().view(4, -1, 1).sum(-1)),
                8,
                "group size greater than 1",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_local_reduce_rejects_invalid_group(self, case):
        _, epilogue, n, error = case

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, n)

        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @parametrize(
        "case",
        (
            ("kwarg", lambda x: x.sum(-1, dtype=torch.float64)),
            (
                "aten_kwarg",
                lambda x: torch.ops.aten.sum.dim_IntList(
                    x, [-1], False, dtype=torch.float64
                ),
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_local_reduce_rejects_explicit_reduction_dtype(self, case):
        _, reduce_fn = case

        def fn(a, b):
            def epilogue(acc):
                x = acc.float().view(4, -1, 4)
                return acc.relu(), reduce_fn(x)

            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, 8)

        with self.assertRaisesRegex(Exception, "explicit reduction dtype"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @parametrize(
        "case",
        (
            ("any", lambda x: (x > 0).any(-1)),
            ("all", lambda x: (x > 0).all(-1)),
            ("argmax", lambda x: x.argmax(-1)),
            ("argmin", lambda x: x.argmin(-1)),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_local_reduce_rejects_non_value_reductions(self, case):
        _, reduce_fn = case

        def fn(a, b):
            def epilogue(acc):
                x = acc.float().view(4, -1, 4)
                return acc.relu(), reduce_fn(x)

            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(4, 8)
        b = torch.randn(8, 8)

        with self.assertRaisesRegex(Exception, "unsupported FlexGEMM reduction op"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @parametrize(
        "case",
        (
            (
                "large_n_reduce_feeds_main",
                lambda acc: (
                    acc.float().view(4, -1, 64)
                    * (acc.float().view(4, -1, 64).sum(-1, keepdim=True) + 1.0)
                ).view(4, 128),
                (4, 128),
                "larger than one TensorSSA fragment",
            ),
            (
                "large_n_reduce_feeds_same_shape_aux",
                lambda acc: (
                    acc.relu(),
                    (
                        acc.float().view(4, -1, 64)
                        * (acc.float().view(4, -1, 64).mean(-1, keepdim=True) + 1.0)
                    ).view(4, 128),
                ),
                (4, 128),
                "larger than one TensorSSA fragment",
            ),
            (
                "m_then_n",
                lambda acc: (
                    acc.relu(),
                    acc.float().view(-1, 4, 8).sum(1).view(1, -1, 4).sum(-1),
                ),
                (4, 8),
                "no grouped view splits",
            ),
            (
                "n_then_m",
                lambda acc: (
                    acc.relu(),
                    acc.float().view(4, -1, 4).sum(-1).view(-1, 4, 2).sum(1),
                ),
                (4, 8),
                "no grouped view splits",
            ),
            (
                "direct_block",
                lambda acc: (
                    acc.relu(),
                    acc.float().view(-1, 4, 2, 4).sum((1, 3)),
                ),
                (4, 8),
                "no grouped view splits",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_local_reduce_rejects_unsupported_compositions(self, case):
        _, epilogue_fn, shape, error = case

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        m, n = shape
        a = torch.randn(m, 8)
        b = torch.randn(8, n)

        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_generated_local_reduce_rejects_mixed_row_column_grouping(self):
        m = 8
        n = 64
        group = 4
        bad_inner_n = 32

        def fn(a, b):
            def epilogue(acc):
                x = acc.float().view(-1, group, bad_inner_n)
                scale = x.sum(1, keepdim=True)
                return (x * scale.reciprocal()).view(m, n)

            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 8)
        b = torch.randn(8, n)

        with self.assertRaisesRegex(Exception, "grouped reshape must split exactly"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_dynamic_shapes_compiled_matches_reference(self):
        def epilogue_fn(acc):
            main = (acc.float() + 1.0) * 0.5
            aux = acc.float().square() + 2.0
            return main, aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
        for m, k, n in ((128, 64, 128), (256, 64, 192)):
            a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
            actual, aux = compiled(a, b)
            self.assertTupleAuxMatchesReference(actual, aux, a, b, epilogue_fn)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_temporary_grouped_reshape_without_reduction(self):
        m, n, k, group = 128, 96, 64, 3

        def epilogue(acc):
            grouped = acc.float().view(m, n // group, group)
            return (grouped + 1.0).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

        self.assertMatchesLowPrecisionEager(
            actual,
            (a @ b).float() + 1.0,
            (a.double() @ b.double()) + 1.0,
            k,
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("chunked", (False, True))
    def test_mm_output_contraction_dynamic_m(self, chunked):
        group, n, k = 2, 256, 64

        def epilogue_fn(acc):
            if chunked:
                lhs, rhs = acc.chunk(group, dim=-1)
                return lhs - rhs
            grouped = acc.view(acc.shape[0], acc.shape[1] // group, group)
            return grouped.select(-1, 0) - grouped.select(-1, 1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        b = (
            torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
            if chunked
            else torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        )
        for index, m in enumerate((128, 192)):
            a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            if index == 0:
                torch._dynamo.mark_dynamic(a, 0)
            actual = compiled(a, b)
            self.assertMatchesLowPrecisionEager(
                actual,
                epilogue_fn(a @ b),
                epilogue_fn(a.double() @ b.double()),
                k,
            )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_output_contraction_dynamic_n(self):
        m = k = 64

        def epilogue_fn(acc):
            lanes = acc.view(m, -1, 2)
            return lanes[..., 0] - lanes[..., 1]

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        for index, output_n in enumerate((64, 68, 80)):
            b = torch.randn(k, 2 * output_n, device="cuda", dtype=torch.float16)
            if index == 0:
                torch._dynamo.mark_dynamic(b, 1)
            actual = compiled(a, b)
            torch.testing.assert_close(actual, fn(a, b), atol=0.2, rtol=0.05)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_output_contraction_dynamic_row_capture(self):
        # The row capture is widened to the physical N with a symbolic logical N.
        # The bias is sliced from the symbolic width so both share one symbol.
        m = k = 64
        a = self.makeTensor(m, k, dtype=torch.float16)
        full_bias = self.makeTensor(1, 80, dtype=torch.float16)

        def epilogue(acc, bias):
            lanes = acc.view(m, -1, 2)
            return (lanes[..., 0] - lanes[..., 1]) * bias

        def fn(a, b, full_bias):
            bias = full_bias[:, : b.shape[1] // 2]
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue(acc, bias),
                kernel_options={"backend": "QUACK"},
            )

        compiled = torch.compile(fn, fullgraph=True)
        for index, n in enumerate((64, 68, 80)):
            b = self.makeTensor(k, 2 * n, dtype=torch.float16)
            bias = full_bias[:, :n]
            if index == 0:
                torch._dynamo.mark_dynamic(b, 1)
                actual, (code,) = run_and_get_code(compiled, a, b, full_bias)
                self.assertIn("flex_gemm_epilogue(", code)
                self.assertNotIn("extern_kernels.mm", code)
            else:
                actual = compiled(a, b, full_bias)
            eager = epilogue(a @ b, bias)
            reference = epilogue(a.double() @ b.double(), bias.double())
            self.assertEqual(actual.shape, (m, n))
            self.assertTrue(actual.isfinite().all())
            self.assertMatchesLowPrecisionEager(actual, eager, reference, k)
            self.assertWorstElementMatchesLowPrecisionEager(actual, eager, reference, k)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_output_contraction_dynamic_n_guards_tile_n(self):
        # GroupedMainStore requires tile_n <= physical N. A pinned tile_n=256
        # selected at N=512 must not be reused when N shrinks below it.
        m = k = 64

        def epilogue_fn(acc):
            lanes = acc.view(m, -1, 2)
            return lanes[..., 0] - lanes[..., 1]

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": {"tile_n": 256}},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        for index, physical_n in enumerate((512, 256)):
            b = torch.randn(k, physical_n, device="cuda", dtype=torch.float16)
            if index == 0:
                torch._dynamo.mark_dynamic(b, 1)
            torch.testing.assert_close(compiled(a, b), fn(a, b), atol=0.2, rtol=0.05)
        b = torch.randn(k, 128, device="cuda", dtype=torch.float16)
        with self.assertRaisesRegex(InductorError, "config_constraints.*tile_n"):
            compiled(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("split_size", (64, 128))
    def test_mm_output_contraction_specializes_split_size(self, split_size):
        torch._dynamo.reset()
        m = k = 64

        def epilogue_fn(acc):
            lanes = acc.float().split(split_size, dim=-1)
            return (lanes[0] - lanes[1]).to(acc.dtype)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(2 * split_size, k, device="cuda", dtype=torch.float16).t()
        torch._dynamo.mark_static(b, 1)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        torch.testing.assert_close(actual, epilogue_fn(a @ b), atol=0.2, rtol=0.05)
        FileCheck().check("FlexGemmOutputContraction(group=2").check(
            "chunked=True"
        ).check_not("extern_kernels.mm").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case,error",
        (
            ("group_eight", "group 2 or 4"),
            # A logical-shaped tile capture has no physical lane geometry to load.
            ("tile_capture", "only scalar, row, and column"),
            # Chunked forward only saves the unchanged accumulator auxiliary.
            ("chunked_derived_aux", "unchanged accumulator auxiliary"),
            # A row read against physical columns would index row[c // 2], not row[c % n].
            ("physical_row_view", "row capture.*pointwise ops"),
            ("physical_row", "row capture.*selected lanes"),
        ),
    )
    def test_mm_output_contraction_rejects_unsupported_composition(self, case, error):
        m = n = k = 64
        group = 8 if case == "group_eight" else 2
        a = self.makeTensor(m, k, dtype=torch.float16)
        b = self.makeTensor(k, group * n, dtype=torch.float16)
        if case == "chunked_derived_aux":
            b = b.t().contiguous().t()
        scale = self.makeTensor(m, n, dtype=torch.float16)
        bias = self.makeTensor(1, n, dtype=torch.float16)

        def epilogue_fn(acc):
            if case == "chunked_derived_aux":
                first, second = acc.chunk(2, dim=-1)
                return first - second, acc.relu()
            if case.startswith("physical_row"):
                row = bias.view(1, 1, n) if case == "physical_row_view" else bias
                lanes = (acc.view(m, 2, n) * row).view(m, n, 2)
                return lanes[..., 0] * lanes[..., 1]
            lanes = acc.view(m, n, group)
            if case == "group_eight":
                return sum(lanes[..., index] for index in range(group))
            return (lanes[..., 0] - lanes[..., 1]) * scale

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        with self.assertRaisesRegex(InductorError, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("case", ("identity_group2", "derived_group4_reduce"))
    def test_mm_output_contraction_stores_physical_aux(self, case):
        # Interleaved lanes leave the physical accumulator in logical order, so a
        # fused SwiGLU can keep the pre-activation for backward, and any derived
        # GEMM-shaped auxiliary or physical N-group partials ride along.
        group = 2 if case == "identity_group2" else 4
        if group == 4 and torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("group-4 grouped main outputs are currently SM100-only")
        m, h, k = 128, 128, 64
        a = self.makeTensor(m, k)
        b = self.makeTensor(k, group * h)

        def epilogue_fn(acc):
            lanes = acc.float().view(m, h, group)
            main = (F.silu(lanes[..., 0]) * lanes[..., group - 1]).to(acc.dtype)
            if case == "identity_group2":
                return main, acc
            return main, acc.relu(), acc.float().view(m, -1, 32).sum(-1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        self.assertIn("flex_gemm_epilogue(", code)
        self.assertNotIn("extern_kernels.mm", code)
        eager = epilogue_fn(a @ b)
        reference = epilogue_fn(a.double() @ b.double())
        for result, low_precision, high_precision in zip(
            actual, eager, reference, strict=True
        ):
            self.assertEqual(result.shape, low_precision.shape)
            self.assertEqual(result.dtype, low_precision.dtype)
            self.assertTrue(result.isfinite().all())
            self.assertMatchesLowPrecisionEager(
                result, low_precision, high_precision, k
            )
            self.assertWorstElementMatchesLowPrecisionEager(
                result, low_precision, high_precision, k
            )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            # Lane-uniform captures: a per-token score, a per-feature bias, an
            # expression of both, and a column scale applied before the lanes
            # are selected (physical use), across lane spellings and group 4.
            ("col_interleaved", 2, False, lambda g, u, s, b: F.silu(g) * u * s),
            ("row_interleaved", 2, False, lambda g, u, s, b: F.silu(g) * u * b),
            (
                "row_col_chunked",
                2,
                True,
                lambda g, u, s, b: F.silu(g) * u * (s * b + 1),
            ),
            ("row_col_group4", 4, False, lambda g, u, s, b: (g - u) * (s * b + 1)),
            ("physical_col", 2, False, lambda g, u, s, b: g * u * b),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_output_contraction_lane_uniform_captures(self, case):
        name, group, chunked, combine = case
        if group == 4 and torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("group-4 grouped main outputs are currently SM100-only")
        m, h, k = 333, 136, 64
        score = torch.rand(m, 1, device="cuda") + 0.5
        bias = torch.rand(1, h, device="cuda") + 0.5
        a = self.makeTensor(m, k)
        b = (
            self.makeTensor(group * h, k).t()
            if chunked
            else self.makeTensor(k, group * h)
        )

        def epilogue_fn(acc):
            value = acc.float() * score if name == "physical_col" else acc.float()
            if chunked:
                gate, up = value.chunk(2, dim=-1)
            else:
                lanes = value.view(m, h, group)
                gate, up = lanes[..., 0], lanes[..., group - 1]
            return combine(gate, up, score, bias).to(acc.dtype)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        self.assertIn("flex_gemm_epilogue(", code)
        self.assertNotIn("extern_kernels.mm", code)
        eager = epilogue_fn(a @ b)
        reference = epilogue_fn(a.double() @ b.double())
        self.assertEqual(actual.shape, eager.shape)
        self.assertTrue(actual.isfinite().all())
        self.assertMatchesLowPrecisionEager(actual, eager, reference, k)
        self.assertWorstElementMatchesLowPrecisionEager(actual, eager, reference, k)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_output_contraction_chunked_view(self):
        m, n, k = 128, 128, 64

        def epilogue_fn(acc):
            grouped = acc.view(m, 2, n)
            return grouped.select(1, 0) + grouped.select(1, 1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2 * n, k, device="cuda", dtype=torch.bfloat16).t()
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            k,
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("indices", ((0, 1), (1, 0), (-1, -2)))
    def test_mm_output_contraction_specializes_select_indices(self, indices):
        m, n, k = 128, 128, 64
        first, second = indices

        def epilogue_fn(acc):
            grouped = acc.view(m, n, 2)
            return grouped.select(-1, first) - grouped.select(-1, second)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, 2 * n, device="cuda", dtype=torch.bfloat16)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            k,
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_chunked_output_contraction_rejects_grouped_reduction(self):
        m, n, k, group = 128, 128, 64, 16

        def epilogue_fn(acc):
            lanes = acc.chunk(2, dim=-1)
            main = lanes[0] + lanes[1]
            aux = acc.float().view(m, -1, group).sum(-1)
            return main, aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2 * n, k, device="cuda", dtype=torch.bfloat16).t()
        with self.assertRaisesRegex(
            Exception, "chunked grouped main outputs do not compose"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_chunked_output_contraction_rejects_contiguous_b(self):
        def epilogue_fn(acc):
            lhs, rhs = acc.chunk(2, dim=-1)
            return lhs + rhs

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(InductorError, "column-major B storage"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("sum_method", lambda x: x.sum(-1), "combine='add'"),
            ("sum_function", lambda x: torch.sum(x, dim=-1), "combine='add'"),
            ("mean_method", lambda x: x.mean(-1), "finalize='mean'"),
            ("mean_function", lambda x: torch.mean(x, dim=-1), "finalize='mean'"),
            ("prod_method", lambda x: (x * 0.05).prod(-1), "combine='mul'"),
            (
                "prod_function",
                lambda x: torch.prod(x * 0.05, dim=-1),
                "combine='mul'",
            ),
            ("amax_method", lambda x: x.amax(-1), "combine='max'"),
            ("amax_function", lambda x: torch.amax(x, dim=-1), "combine='max'"),
            ("amin_method", lambda x: x.amin(-1), "combine='min'"),
            ("amin_function", lambda x: torch.amin(x, dim=-1), "combine='min'"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_n_reduce_compiled_matches_reference(self, case):
        _, reduce_fn, code_check = case
        m = 128
        group = 16

        for n in (128, 96):

            def epilogue_fn(acc):
                x = acc.float().view(m, -1, group)
                return acc.relu(), reduce_fn(x)

            def fn(a, b):
                return F.flex_mm(
                    a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
                )

            a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
            (actual, aux), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

            self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
            FileCheck().check(code_check).run(code)
            self.assertLocalReduceAuxCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("axis", (0, 1))
    def test_mm_tuple_aux_local_reduce_supports_explicit_group_count(self, axis):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            match axis:
                case 1:
                    x = acc.float().view(m, n // group, group)
                    return acc.relu(), x.sum(-1)
                case 0:
                    x = acc.float().view(m // group, group, n)
                    return acc.relu(), x.sum(1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertLocalReduceAuxCode(code, group, axis=axis)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("axis", (0, 1))
    def test_mm_tuple_aux_local_reduce_dynamic_explicit_group_count(self, axis):
        def epilogue_fn(acc):
            m, n = acc.shape
            match axis:
                case 1:
                    x = acc.float().view(m, n // 16, 16)
                    return acc.relu(), x.sum(-1)
                case 0:
                    x = acc.float().view(m // 16, 16, n)
                    return acc.relu(), x.sum(1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=True)
        cases = (
            ((128, 64, 128), (128, 64, 192))
            if axis == 0
            else ((128, 64, 128), (256, 64, 128))
        )
        for m, k, n in cases:
            a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
            actual, aux = compiled(a, b)

            self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (2, 16, 32))
    @parametrize(
        "case",
        (
            ("sum", lambda x: x.sum(1), "combine='add'"),
            ("mean", lambda x: x.mean(1), "finalize='mean'"),
            ("prod", lambda x: (x * 0.05).prod(1), "combine='mul'"),
            ("amax", lambda x: x.amax(1), "combine='max'"),
            ("amin", lambda x: x.amin(1), "combine='min'"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_m_reduce_compiled_matches_reference(self, case, group):
        _, reduce_fn, code_check = case
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), reduce_fn(x)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        FileCheck().check(code_check).run(code)
        self.assertLocalReduceAuxCode(code, group, axis=0)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_supports_multiple_same_shape_outputs(self):
        m = 128
        n = 128

        def epilogue_fn(acc):
            acc_f = acc.float()
            return acc.relu(), acc_f + 1, acc_f * 2

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux0, aux1), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            (actual, aux0, aux1),
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        FileCheck().check("aux_outs=(").check(",)").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_combines_same_shape_and_compressed_local_reduce(self):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), x.sum(1), (x * 0.5).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, local_reduce_aux, same_shape_aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected_actual, _, expected_aux = epilogue_fn(a @ b)
        (
            high_precision_actual,
            high_precision_local_reduce_aux,
            high_precision_aux,
        ) = epilogue_fn(a.double() @ b.double())

        self.assertMatchesLowPrecisionEager(
            actual, expected_actual, high_precision_actual, a.shape[1]
        )
        torch.testing.assert_close(
            local_reduce_aux,
            high_precision_local_reduce_aux.float(),
            atol=1e-3,
            rtol=1e-3,
        )
        self.assertMatchesLowPrecisionEager(
            same_shape_aux, expected_aux, high_precision_aux, a.shape[1]
        )
        FileCheck().check("aux_outs=").run(code)
        self.assertLocalReduceAuxCode(code, group, axis=0)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_physical_local_reduce_supports_finalize_expression(self):
        m = 128
        n = 128
        group = 64

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), (x.abs().amax(1) + 1.0).sqrt()

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        FileCheck().check("cute.math.sqrt").check("finalize=").run(code)
        self.assertLocalReduceAuxCode(code, group, axis=0)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("wrapper", ("squeeze", "view"))
    def test_mm_tuple_aux_physical_local_reduce_supports_wrapped_finalize(
        self, wrapper
    ):
        m = 128
        n = 128
        group = 64

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            reduced = x.sum(-1, keepdim=True)
            reduced = (
                reduced.squeeze(-1)
                if wrapper == "squeeze"
                else reduced.view(m, n // group)
            )
            return acc.relu(), reduced + 1.0

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        FileCheck().check("local_reduce_finalize").check("finalize=").run(code)
        self.assertLocalReduceAuxCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_rejects_composite_physical_local_reductions(self):
        m = 128
        n = 128
        group = 64

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), x.sum(1) + x.amax(1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "supports two grouped reductions only"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("rounding", ("floor", "rceil"))
    def test_mm_tuple_aux_mx_scale_rounding(self, rounding):
        m, n, k, group = 128, 128, 16, 16
        maxima = torch.tensor(
            [0.0, 1.0, 448.0, 500.0, 512.0, 1024.0, 2.0**-120, 2.0**120],
            device="cuda",
            dtype=torch.bfloat16,
        )
        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        a[:, 0] = 1
        b[0] = maxima.repeat_interleave(group)

        def epilogue_fn(acc):
            grouped = acc.float().abs().view(m, n // group, group)
            return acc, mx_e8m0_scale(grouped.amax(-1), rounding=rounding)

        def fn(lhs, rhs):
            return F.flex_mm(
                lhs, rhs, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        (actual, scale), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_scale = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(scale.view(torch.uint8), expected_scale.view(torch.uint8))
        self.assertMxScaleCode(code, rounding)
        self.assertIn("FlexGemmRuntimeLocalReducePlan", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("max_value", (4.0, 6.0))
    def test_mm_tuple_aux_nvfp4_scale_rounding(self, max_value):
        m, n, k, group = 128, 128, 16, 16
        maxima = torch.tensor(
            [0.0, 0.09375, 1.0, 4.0, 6.0, 7.0, 448.0, 2688.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        a[:, 0] = 1
        b[0] = maxima.repeat_interleave(group)

        def epilogue_fn(acc):
            grouped = acc.float().abs().view(m, n // group, group)
            return acc, nvfp4_e4m3_scale(grouped.amax(-1), max_value=max_value)

        def fn(lhs, rhs):
            return F.flex_mm(
                lhs, rhs, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        (actual, scale), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_scale = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(scale.view(torch.uint8), expected_scale.view(torch.uint8))
        self.assertNvfp4ScaleCode(code, max_value)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_prepare_softmax_online_local_reduce(self):
        from torch._inductor import inductor_prims

        m = n = k = 64
        group = 16

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            maximum, _ = inductor_prims.prepare_softmax_online(grouped, -1)
            return acc.relu(), maximum.squeeze(-1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        (actual, maximum), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_maximum = epilogue_fn(a @ b)

        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.2)
        torch.testing.assert_close(maximum, expected_maximum, rtol=0.02, atol=0.2)
        self.assertIn("combine='max'", code)
        self.assertNotIn("prepare_softmax_online", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_inline_asm_three_outputs(self):
        m = k = n = 64

        def epilogue_fn(acc):
            first, second, third = inline_asm_elementwise(
                acc.float(),
                asm_str=("mov.f32 $0, $3; add.f32 $1, $3, $3; mul.f32 $2, $3, $3;"),
                constraints="=f,=f,=f,f",
                dtype=(torch.float32, torch.float32, torch.float32),
            )
            return first + second + third

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.ones(k, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected_input = (a @ b).float()
        self.assertEqual(actual, expected_input * 3 + expected_input.square())
        self.assertEqual(code.count("inline_asm_elementwise_intrinsic("), 1)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_inline_asm_pack2_broadcasts_and_repeats_scalar(self):
        from torch._higher_order_ops.inline_asm_elementwise import (
            inline_asm_elementwise,
        )

        m = k = n = 64

        def fn(a, b, row, col, scalar):
            def epilogue_fn(acc):
                return inline_asm_elementwise(
                    row,
                    col,
                    scalar,
                    acc.float(),
                    asm_str=(
                        "add.f32 $0, $2, $4; add.f32 $0, $0, $6; "
                        "add.f32 $0, $0, $8; add.f32 $1, $3, $5; "
                        "add.f32 $1, $1, $7; add.f32 $1, $1, $9;"
                    ),
                    constraints="=f,=f,f,f,f,f,f,f,f,f",
                    dtype=torch.float32,
                    pack=2,
                )

            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        row = torch.randn(1, n, device="cuda", dtype=torch.float32)
        col = torch.randn(m, 1, device="cuda", dtype=torch.float32)
        scalar = torch.randn(1, 1, device="cuda", dtype=torch.float32)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            row,
            col,
            scalar,
        )

        torch.testing.assert_close(actual, row + col + scalar)
        FileCheck().check("pack=2").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        ((torch.float16, "Float16"), (torch.bfloat16, "BFloat16")),
        name_fn=lambda case: str(case[0]).removeprefix("torch."),
    )
    def test_mm_inline_asm_pack2_restores_16bit_inputs(self, case):
        from torch._higher_order_ops.inline_asm_elementwise import (
            inline_asm_elementwise,
        )

        dtype, cute_type = case
        m = k = n = 64

        def fn(a, b, row):
            def epilogue_fn(acc):
                scalar = torch.full((), 0.5, device="cuda", dtype=dtype)
                return inline_asm_elementwise(
                    row,
                    scalar,
                    acc.float(),
                    asm_str="mov.b16 $0, $2; mov.b16 $1, $3;",
                    constraints="=h,=h,h,h,h,h,f,f",
                    dtype=dtype,
                    pack=2,
                )

            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        row = torch.randn(1, n, device="cuda", dtype=dtype)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, row
        )

        self.assertEqual(actual, row.expand(m, n))
        FileCheck().check(f".to(cutlass.{cute_type})").check("pack=2").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("nonpositive_pack", 0, "=f,f", "requires pack >= 1"),
            ("output_count", 2, "=f,f,f", "requires 2 output constraints"),
            ("input_count", 2, "=f,=f,f", "requires 2 input constraints"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_inline_asm_rejects_invalid_pack_contract(self, case):
        from torch._higher_order_ops.inline_asm_elementwise import (
            inline_asm_elementwise,
        )

        _, pack, constraints, error = case

        def fn(a, b):
            def epilogue_fn(acc):
                return inline_asm_elementwise(
                    acc.float(),
                    asm_str="mov.f32 $0, $1;",
                    constraints=constraints,
                    dtype=torch.float32,
                    pack=pack,
                )

            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex((ValueError, InductorError), error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (16, 32, 64))
    def test_mm_tuple_aux_physical_mx_scale_preserves_nan(self, group):
        m, n, k = 16, 128, 16

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), mx_e8m0_scale(x.abs().amax(-1))

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        b[0, 0] = float("nan")
        (_, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        _, expected_aux = epilogue_fn(a @ b)
        self.assertEqual(aux.view(torch.uint8), expected_aux.view(torch.uint8))
        self.assertTrue((aux.view(torch.uint8) == 0).any())
        self.assertTrue((aux.view(torch.uint8) == 255).any())
        self.assertMxScaleCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_aux_scale_via_inline_asm_matches_named_op(self):
        from torch._higher_order_ops.inline_asm_elementwise import (
            inline_asm_elementwise,
        )

        m, n, k, group = 64, 128, 64, 32
        max_value = 448.0

        def named_epilogue(acc):
            grouped = acc.float().view(m, -1, group)
            return acc, mx_e8m0_scale(grouped.abs().amax(-1))

        def asm_epilogue(acc):
            grouped = acc.float().view(m, -1, group)
            encoded = inline_asm_elementwise(
                grouped.abs().amax(-1) / max_value,
                asm_str="cvt.rp.satfinite.ue8m0x2.f32 $0, 0.0, $1;",
                constraints="=h,r",
                dtype=torch.uint16,
            )
            return acc, encoded.to(torch.uint8).float()

        def half_asm_epilogue(acc):
            encoded = inline_asm_elementwise(
                acc.to(torch.bfloat16),
                asm_str="mov.b16 $0, $1;",
                constraints="=h,h",
                dtype=torch.uint16,
            )
            return acc, encoded.float()

        def compile_epilogue(epilogue_fn):
            def fn(a, b):
                return F.flex_mm(
                    a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
                )

            return torch.compile(fn, backend="inductor", fullgraph=True)

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        _, named_scale = compile_epilogue(named_epilogue)(a, b)
        (_, asm_scale), (code,) = run_and_get_code(compile_epilogue(asm_epilogue), a, b)

        self.assertEqual(asm_scale, named_scale.view(torch.uint8).float())
        self.assertIn("inline_asm_elementwise_intrinsic(", code)

        (_, half_bits), (half_code,) = run_and_get_code(
            compile_epilogue(half_asm_epilogue), a, b
        )
        expected_bits = (a @ b).to(torch.bfloat16).view(torch.uint16).float()
        self.assertEqual(half_bits, expected_bits)
        self.assertIn(".to(cutlass.BFloat16)", half_code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_physical_mx_scale_zero_preserves_min_value(self):
        m, n, k, group = 16, 128, 16, 64

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc, mx_e8m0_scale(x.abs().amax(-1)).float() * 2

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        (_, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        _, expected_aux = epilogue_fn(a @ b)
        torch.testing.assert_close(aux, expected_aux, rtol=0, atol=0)
        self.assertEqual(aux, torch.full_like(aux, 2.0**-126))
        self.assertMxScaleCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_physical_nvfp4_scale_rounds_before_pointwise(self):
        m, n, k, group = 16, 128, 64, 64

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc, nvfp4_e4m3_scale(x.abs().amax(-1)).float() * 2

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.ones(k, n, device="cuda", dtype=torch.bfloat16)
        (_, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        _, expected_aux = epilogue_fn(a @ b)
        torch.testing.assert_close(aux, expected_aux, rtol=0, atol=0)
        self.assertNvfp4ScaleCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_tensorSSA_supports_mx_scale_max_value_saturation(self):
        m, n, k, group = 64, 128, 64, 16

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), mx_e8m0_scale(
                x.abs().amax(-1), max_value=2.0**-122, rounding="floor"
            )

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.ones(k, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_aux = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(aux.view(torch.uint8), expected_aux.view(torch.uint8))
        self.assertTrue((aux.view(torch.uint8) == 255).all())
        self.assertMxScaleCode(code, "floor")

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_nvfp4_fragment_scale_feeds_main_with_e4m3_rounding(self):
        m = n = 64
        group = 16

        def epilogue_fn(acc):
            x = (acc.float() + 7.0).view(m, -1, group)
            scale = nvfp4_e4m3_scale(x.abs().amax(-1, keepdim=True))
            return (x * scale.float().reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.zeros(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        torch.testing.assert_close(actual, epilogue_fn(a @ b))
        self.assertNvfp4ScaleCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("rounding", ("floor", "rceil"))
    def test_mm_fragment_group_mx_quant_preserves_nan(self, rounding):
        m = n = k = 32
        group = 32

        def epilogue_fn(acc):
            x = (acc.float() + float("nan")).view(m, -1, group)
            scale = mx_e8m0_scale(x.abs().amax(-1, keepdim=True), rounding=rounding)
            quantized = (x * scale.float().reciprocal()).view(m, n)
            return (
                quantized.clamp(-448.0, 448.0).to(torch.float8_e4m3fn),
                scale.squeeze(-1),
            )

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        quantized, scale = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        self.assertTrue(torch.isnan(quantized.float()).all())
        self.assertTrue((scale.view(torch.uint8) == 255).all())

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("reduction", ("amax", "amin"))
    def test_mm_tuple_aux_physical_extrema_preserve_nan(self, reduction):
        m = 16
        n = 128
        k = 16
        group = 64

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc, getattr(x, reduction)(-1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        b[0, 0] = float("nan")
        (_, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        _, expected_aux = epilogue_fn(a @ b)
        torch.testing.assert_close(aux, expected_aux, equal_nan=True)
        self.assertTrue(torch.isnan(aux[:, 0]).all())
        self.assertEqual(aux[:, 1], torch.zeros_like(aux[:, 1]))
        FileCheck().check(f"combine='{reduction[1:]}'").run(code)
        self.assertLocalReduceAuxCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("case", ("clamp", "clamp_min", "clamp_max"))
    def test_mm_epilogue_clamp_preserves_nan(self, case):
        m = n = k = 16

        def epilogue_fn(acc):
            x = acc.float() + float("nan")
            match case:
                case "clamp":
                    return x.clamp(-1.0, 1.0)
                case "clamp_min":
                    return x.clamp_min(-1.0)
                case "clamp_max":
                    return x.clamp_max(1.0)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(k, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertTrue(torch.isnan(actual).all())
        check = FileCheck()
        match case:
            case "clamp":
                check = check.check("cutlass.max").check("cutlass.min")
            case "clamp_min":
                check = check.check("cutlass.max")
            case "clamp_max":
                check = check.check("cutlass.min")
        check.check_not("operator.ne").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_fragment_group_mx_quant_feed_uses_tensorSSA(self):
        m, n, k, group = 64, 128, 64, 32

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = mx_e8m0_scale(x.abs().amax(-1, keepdim=True))
            return (
                (x * scale.float().reciprocal()).view(m, n).to(torch.float8_e4m3fn),
                scale.squeeze(-1),
            )

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.ones(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.ones(k, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        x = (a @ b).float().view(m, -1, group)
        expected_aux = mx_e8m0_scale(x.abs().amax(-1, keepdim=True))
        expected = (
            (x * expected_aux.float().reciprocal()).view(m, n).to(torch.float8_e4m3fn)
        )
        torch.testing.assert_close(actual.float(), expected.float())
        self.assertEqual(
            aux.view(torch.uint8), expected_aux.squeeze(-1).view(torch.uint8)
        )
        self.assertMxScaleCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (64, 128))
    @parametrize(
        "case",
        (
            ("sum", lambda x: x.sum(1), "combine='add'"),
            ("mean", lambda x: x.mean(1), "finalize='mean'"),
            ("amax", lambda x: x.amax(1), "combine='max'"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_m_reduce_supports_cta_group(self, case, group):
        _, reduce_fn, code_check = case
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), reduce_fn(x)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        FileCheck().check(code_check).run(code)
        self.assertLocalReduceAuxCode(code, group, axis=0)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_local_m_reduce_tuned_matches_reference(self):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), x.sum(1)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        actual, aux = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_local_m_reduce_tuned_internal_transpose(self):
        m = 128
        n = 192
        k = 64
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), x.sum(1)

        def fn(a, b):
            return F.flex_mm(
                a,
                b.mT,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)

        with self.limitEpiModAutotune():
            actual, aux = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

        self.assertLocalReduceAuxMatches(actual, aux, a, b.mT, epilogue_fn)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_contiguous_transpose_rejects_swap(self):
        m = n = group = 128
        config = {
            "tile_m": 256,
            "tile_n": 256,
            "cluster_m": 2,
            "cluster_n": 1,
            "pingpong": False,
            "is_dynamic_persistent": True,
            "swap_ab": True,
        }

        def epilogue_fn(acc):
            reduced = acc.float().view(m, -1, group).sum(-1)
            return acc, reduced.mT.contiguous()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        with self.assertRaisesRegex(
            Exception, "no supported GemmConfig matches config_constraints"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(
                self.makeTensor(m, 64), self.makeTensor(64, n)
            )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_local_m_reduce_supports_tail_m(self):
        m = 96
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), x.sum(1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), _ = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_local_m_reduce_rejects_var_reduction(self):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            return acc.relu(), x.var(1, correction=0)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "unsupported FlexGEMM reduction op"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (2, 32))
    def test_mm_tuple_aux_local_reduce_supports_group_extremes(self, group):
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), x.sum(-1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        FileCheck().check("combine='add'").run(code)
        self.assertLocalReduceAuxCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_local_reduce_supports_tuple_shape_reshape(self):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().reshape((m, -1, group))
            return acc.relu(), x.sum(-1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertLocalReduceAuxCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("sum_group64", 128, 64, lambda x: x.sum(-1), "combine='add'"),
            ("mean_group64", 128, 64, lambda x: x.mean(-1), "finalize='mean'"),
            ("amax_group64", 128, 64, lambda x: x.amax(-1), "combine='max'"),
            ("sum_group128", 256, 128, lambda x: x.sum(-1), "combine='add'"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_n_reduce_supports_cta_subtile_group(self, case):
        _, n, group, reduce_fn, code_check = case
        m = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), reduce_fn(x)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertIn(code_check, code)
        self.assertLocalReduceAuxCode(code, group)
        self.assertNotIn("local_reduce_strategy", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_local_n_reduce_cta_subtile_group_tuned(self):
        m = 128
        n = 256
        group = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), x.sum(-1)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b)[0],
            high_precision_acc.relu(),
            a.shape[1],
        )
        torch.testing.assert_close(
            aux, epilogue_fn(high_precision_acc)[1].float(), atol=1e-3, rtol=1e-3
        )
        FileCheck().check("config=((").run(code)
        self.assertLocalReduceAuxCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            (
                "variance_like",
                lambda x: (
                    ((x - x.mean(-1, keepdim=True)).square()).mean(-1) * 0.5 + 1.0
                ),
                " / 4.0",
                False,
            ),
            (
                "sum_keepdim_squeeze",
                lambda x: x.sum(-1, keepdim=True).squeeze(-1),
                "combine='add'",
                False,
            ),
            (
                "stable_logsumexp",
                lambda x: (
                    (x - x.amax(-1, keepdim=True)).exp().sum(-1, keepdim=True).log()
                    + x.amax(-1, keepdim=True)
                ).view(x.shape[0], -1),
                "cute.math.log",
                True,
            ),
            (
                "logsumexp_method",
                lambda x: x.logsumexp(-1),
                "cute.math.log",
                True,
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_reduce_supports_chained_grouped_expressions(self, case):
        case_name, aux_fn, generated_check, checks_max = case
        m = 128
        n = 96
        group = 4

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), aux_fn(x)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertLocalReduceAuxCode(code, group)
        file_check = FileCheck().check(generated_check)
        if case_name.startswith("variance_like"):
            file_check.check("store_finalize=").check("prepass_combine='add'").check(
                "prepass_finalize='mean'"
            )
        elif checks_max:
            file_check.check("store_finalize=").check("prepass_combine='max'")
        file_check.run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_reduce_result_feeds_main_output(self):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = x.sum(-1, keepdim=True) + 1.0
            return (x * scale).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(high_precision_acc),
            a.shape[1],
        )
        self.assertIn("local_reduce_prepass", code)
        FileCheck().check("local_reduce=FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 1)
        ).check("feeds_main=True").check("combine='add'").check(
            "prepass_combine='add'"
        ).run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("form", ("r_minus_xw", "xw_minus_r", "affine"))
    def test_mm_local_reduce_feeds_main_through_scaled_source(self, form):
        # A 2-point Hadamard per column pair: y0 = (x0 + x1) / sqrt(2) and
        # y1 = (x0 - x1) / sqrt(2) = (r - 2 * x1) / sqrt(2), with r the pair sum.
        m, n, k = 256, 256, 64
        odd = (torch.arange(n, device="cuda") % 2).float()[None, :]
        scale = 2**-0.5

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, 2)
            r = x.sum(-1, keepdim=True)
            w = (2 * odd).view(1, -1, 2)
            if form == "r_minus_xw":
                y = (r - x * w) * scale
            elif form == "xw_minus_r":
                y = (x * w - r) * -scale
            else:
                y = r * scale + x * (-w * scale)
            return y.view(m, n)

        def fn(a, b):
            return flex_gemm(
                torch.mm, (a, b), epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        FileCheck().check("feeds_main=True").check("combine='add'").run(code)

        pairs = (a.double() @ b.double()).view(m, -1, 2)
        hadamard = torch.stack(
            (pairs[..., 0] + pairs[..., 1], pairs[..., 0] - pairs[..., 1]), -1
        ).view(m, n)
        self.assertMatchesLowPrecisionEager(
            actual, epilogue_fn(a @ b), hadamard * scale, k
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feeds_main_through_scaled_source(self):
        m, n, k, group = 256, 128, 64, 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            r = x.sum(1, keepdim=True)
            return (x * 2.0 - r).view(m, n)

        def fn(a, b):
            return flex_gemm(
                torch.mm, (a, b), epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        self.assertPhysicalFeedMainCode(code, group)
        self.assertMatchesLowPrecisionEager(
            actual, epilogue_fn(a @ b), epilogue_fn(a.double() @ b.double()), k
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_reduce_feed_main_rejects_source_mixing_grouped_views(self):
        m, n = 128, 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, 2)
            r = x.sum(-1, keepdim=True)
            # The operand multiplies two grouped views; neither is "the" source.
            return (r - x * acc.float().view(m, -1, 2).exp()).view(m, n)

        def fn(a, b):
            return flex_gemm(
                torch.mm, (a, b), epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            InductorError, "feed the main output through a recognized broadcast"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (2, 4, 8, 16, 32))
    def test_mm_local_m_reduce_result_feeds_main_output(self, group):
        m = 128
        n = 64

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected = epilogue_fn(a @ b)
        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            epilogue_fn(high_precision_acc),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feeds_main_and_returns_scale(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n), scale.squeeze(1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, scale), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected, expected_scale = epilogue_fn(a @ b)
        high_precision_expected, high_precision_scale = epilogue_fn(
            a.double() @ b.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            high_precision_expected,
            a.shape[1],
        )
        torch.testing.assert_close(
            scale,
            high_precision_scale.float(),
            atol=1e-3,
            rtol=1e-3,
        )
        FileCheck().check("local_reduce=FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 0)
        ).check("out=").check("feeds_main=True").check("combine=").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_result_divides_main_output(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True) + 1.0
            return (x / scale).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected = epilogue_fn(a @ b)
        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            epilogue_fn(high_precision_acc),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("consumer", ("main", "aux"))
    def test_mm_local_m_reduce_feed_main_supports_reversed_division(self, consumer):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True) + 1.0
            transformed = (scale / x).view(m, n)
            if consumer == "main":
                return transformed
            return acc.relu(), transformed

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("consumer", ("main", "aux"))
    def test_mm_local_m_reduce_feed_main_supports_post_scale_pointwise(self, consumer):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True) + 1.0
            normalized = (x / scale + 0.5).view(m, n)
            if consumer == "main":
                return normalized
            return acc.relu(), normalized

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("consumer", ("main", "aux"))
    def test_mm_local_m_reduce_feed_main_supports_sibling_views(self, consumer):
        # The grouped view and the reduction's view are separate FX nodes of one shape.
        m, n, group = 128, 64, 8

        def epilogue_fn(acc):
            x = acc.float()
            scaled = x.view(-1, group, n) * (
                x.view(-1, group, n).sum(1, keepdim=True) + 1.0
            )
            if consumer == "main":
                return scaled.view(m, n)
            return acc.relu(), scaled.view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("consumer", ("main", "aux"))
    def test_mm_local_m_reduce_feed_main_supports_centered_mean(self, consumer):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            mean = x.mean(1, keepdim=True)
            centered = (x - mean + 0.5).view(m, n)
            if consumer == "main":
                return centered
            return acc.relu(), centered

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "op",
        (
            "add",
            "sub",
            "method_add",
            "method_sub",
            "method_add_alpha",
            "method_sub_alpha",
            "torch_add_alpha",
            "torch_sub_alpha",
        ),
    )
    @parametrize("consumer", ("main", "aux"))
    def test_mm_local_m_reduce_feed_main_supports_reversed_add_sub(self, op, consumer):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            mean = x.mean(1, keepdim=True)
            if op == "add":
                transformed = (mean + x + 0.5).view(m, n)
            elif op == "sub":
                transformed = (mean - x + 0.5).view(m, n)
            elif op == "method_add":
                transformed = mean.add(x).add(0.5).view(m, n)
            elif op == "method_sub":
                transformed = mean.sub(x).add(0.5).view(m, n)
            elif op == "method_add_alpha":
                transformed = mean.add(x, alpha=0.25).add(0.5).view(m, n)
            elif op == "method_sub_alpha":
                transformed = mean.sub(x, alpha=0.25).add(0.5).view(m, n)
            elif op == "torch_add_alpha":
                transformed = torch.add(mean, x, alpha=0.25).add(0.5).view(m, n)
            else:
                transformed = torch.sub(mean, x, alpha=0.25).add(0.5).view(m, n)
            if consumer == "main":
                return transformed
            return acc.relu(), transformed

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_pointwise_wrapper_rejects_two_values(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            sum_scale = x.sum(1, keepdim=True) + 1.0
            max_scale = x.amax(1, keepdim=True) + 1.0
            return (x / sum_scale + x / max_scale).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "one generated physical reduction"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("cross_warp", 128, 64, "same-warp axis-0 groups <= 32"),
            ("boundary", 136, 17, "fragment width 32"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_local_m_reduce_feed_main_rejects_unsupported_group(self, case):
        _, m, group, error = case
        n = 64

        def epilogue_fn(acc, group=group, m=m, n=n):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_specializes_group_across_functions(self):
        torch._dynamo.reset()
        m, n = 128, 64

        def make_fn(group):
            def epilogue_fn(acc, group=group):
                x = acc.float().view(-1, group, n)
                scale = x.sum(1, keepdim=True) + 1.0
                return (x * scale.reciprocal()).view(m, n)

            def fn(a, b):
                return F.flex_mm(
                    a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
                )

            return fn, epilogue_fn

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        for group in (8, 16):
            fn, epilogue_fn = make_fn(group)
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )
            self.assertMatchesEpilogue(
                actual,
                epilogue_fn(a @ b),
                epilogue_fn(a.double() @ b.double()),
                a.shape[1],
            )
            self.assertPhysicalFeedMainCode(code, group)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("axis", (0, 1))
    def test_mm_local_reduce_specializes_explicit_group_across_functions(self, axis):
        torch._dynamo.reset()
        m = n = 128

        def make_fn(group):
            def epilogue_fn(acc, group=group):
                if axis == 1:
                    x = acc.float().view(m, n // group, group)
                    scale = x.sum(-1, keepdim=True) + 1.0
                else:
                    x = acc.float().view(m // group, group, n)
                    scale = x.sum(1, keepdim=True) + 1.0
                return (x * scale.reciprocal()).view(m, n)

            def fn(a, b):
                return F.flex_mm(
                    a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
                )

            return fn, epilogue_fn

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        for group in (8, 16):
            fn, epilogue_fn = make_fn(group)
            actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
            self.assertMatchesEpilogue(
                actual,
                epilogue_fn(a @ b),
                epilogue_fn(a.double() @ b.double()),
                a.shape[1],
            )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_same_shape_uses_broadcast_local_reduce(self):
        m = 128
        n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            aux = (x * (x.mean(-1, keepdim=True) + 1.0)).view(m, n)
            return acc.relu(), aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            (actual, aux),
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertIn("local_reduce_prepass", code)
        FileCheck().check("local_reduce=FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 1)
        ).check("feeds_main=True").check("prepass_combine='add'").check(
            "prepass_finalize='mean'"
        ).run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_uses_physical_m_broadcast_local_reduce(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            aux = (x * (x.sum(1, keepdim=True) + 1.0).reciprocal()).view(m, n)
            return acc.relu(), aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            (actual, aux),
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_divides_by_physical_m_broadcast_local_reduce(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            aux = (x / (x.sum(1, keepdim=True) + 1.0)).view(m, n)
            return acc.relu(), aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            (actual, aux),
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_outputs_share_physical_m_feed_main_reduce(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            actual = (x * scale.reciprocal()).view(m, n)
            aux = (x * (scale + 1.0)).view(m, n)
            return actual, aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            (actual, aux),
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_rejects_repeated_equivalent_reductions(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x0 = acc.float().view(-1, group, n)
            out = (x0 * x0.sum(1, keepdim=True).reciprocal()).view(m, n)
            x1 = acc.float().view(-1, group, n)
            aux = (x1 * (x1.sum(1, keepdim=True) + 1.0)).view(m, n)
            return out, aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "one generated physical reduction"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_supports_regrouped_reduction_reuse(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x0 = acc.float().view(-1, group, n)
            scale = x0.sum(1, keepdim=True)
            out = (x0 * scale.reciprocal()).view(m, n)
            x1 = x0.view(m, n).view(-1, group, n)
            aux = (x1 * scale.reciprocal()).view(m, n)
            return out, aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected, expected_aux = epilogue_fn(a @ b)
        high_precision_expected, high_precision_aux = epilogue_fn(
            a.double() @ b.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            high_precision_expected,
            a.shape[1],
        )
        self.assertMatchesLowPrecisionEager(
            aux,
            expected_aux,
            high_precision_aux,
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_rejects_mixed_grouped_layouts(self):
        m = 128
        n = 64

        def epilogue_fn(acc):
            x8 = acc.float().view(-1, 8, n)
            out = (x8 * x8.sum(1, keepdim=True).reciprocal()).view(m, n)
            x4 = acc.float().view(-1, 4, n)
            aux = (x4 * x4.sum(1, keepdim=True).reciprocal()).view(m, n)
            return out, aux

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "share one grouped layout"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_rejects_composite_physical_reductions(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True) + x.amax(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "one generated physical reduction"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_rejects_unselected_physical_reduction(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True) + x.square().sum(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "two-phase local-reduce source"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_rejects_hidden_physical_reduction(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            y = acc.float().relu().view(-1, group, n)
            scaled = x / (x.sum(1, keepdim=True) + 1.0)
            return (scaled + y.sum(1, keepdim=True)).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "one generated physical reduction"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        ("rms_main", "rms_aux", "centered"),
    )
    def test_mm_local_m_reduce_feed_main_rejects_source_expression(self, case):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            if case == "centered":
                mean = x.mean(1, keepdim=True)
                rstd = (x.square().mean(1, keepdim=True) + 1e-5).rsqrt()
                return ((x - mean) * rstd).view(m, n)
            rstd = (x.square().mean(1, keepdim=True) + 1e-5).rsqrt()
            normalized = (x * rstd).view(m, n)
            if case == "rms_main":
                return normalized
            return acc.relu(), normalized

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(Exception, "two-phase local-reduce source"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_supports_trailing_fp8_quant(self):
        m = 128
        n = 64
        group = 32

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n).to(torch.float8_e4m3fn)

        def high_precision_fn(acc):
            x = acc.view(-1, group, n)
            return (x * x.sum(1, keepdim=True).reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            high_precision_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)
        FileCheck().check("torch.float8_e4m3fn").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_supports_mx_scale(self):
        m, n, k, group = 128, 64, 64, 32

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = mx_e8m0_scale(x.amax(1, keepdim=True)).float()
            return (x * scale.reciprocal()).view(m, n).to(torch.float8_e4m3fn)

        def high_precision_fn(acc):
            x = acc.view(-1, group, n)
            scale = mx_e8m0_scale(x.amax(1, keepdim=True)).float()
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(k, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            high_precision_fn(a.double() @ b.double()),
            k,
        )
        self.assertMxScaleCode(code)
        self.assertIn("feeds_main=True", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10,
        "packed NVFP4 main outputs are currently validated only on SM100",
    )
    @parametrize("select_lane", (False, True))
    def test_mm_nvfp4_pack_matches_reference(self, select_lane):
        from torch._higher_order_ops.flex_gemm import nvfp4_pack

        m, n, k = 128, 128, 64
        boundaries = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        lower = torch.nextafter(boundaries, torch.full_like(boundaries, float("-inf")))
        upper = torch.nextafter(boundaries, torch.full_like(boundaries, float("inf")))
        values = torch.cat(
            (
                -upper,
                -boundaries,
                -lower,
                torch.tensor(
                    [float("-inf"), -0.0, 0.0, float("inf")],
                    device="cuda",
                    dtype=torch.bfloat16,
                ),
                lower,
                boundaries,
                upper,
            )
        ).repeat(4)[:n]
        a = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.zeros(
            k, n * (2 if select_lane else 1), device="cuda", dtype=torch.bfloat16
        )
        a[:, 0] = 1
        if select_lane:
            b[0, ::2] = values
            b[:, 1::2] = float("nan")
        else:
            b[0] = values

        def epilogue_fn(acc):
            if select_lane:
                acc = acc.view(m, n, 2)[..., 0]
            return nvfp4_pack(acc.float().view(m, -1, 2))

        def fn(lhs, rhs):
            return F.flex_mm(
                lhs, rhs, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        self.assertEqual(actual, epilogue_fn(a @ b))
        self.assertIn("cvt.rn.satfinite.e2m1x2.f32", code)
        self.assertIn("flex_gemm_epilogue(", code)
        self.assertNotIn("extern_kernels.mm", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_supports_trailing_pointwise_chain(self):
        m = 128
        n = 64
        group = 8

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n) * 0.5 + 1.0

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesEpilogue(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertPhysicalFeedMainCode(code, group)
        FileCheck().check("feeds_main=True").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_m_reduce_feed_main_trailing_quant_with_scale_store(self):
        m = 128
        n = 64
        group = 32

        def epilogue_fn(acc):
            x = acc.float().view(-1, group, n)
            scale = x.sum(1, keepdim=True)
            quant = (x * scale.reciprocal()).view(m, n).to(torch.float8_e4m3fn)
            return quant, scale.squeeze(1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        high_precision_acc = a.double() @ b.double()
        high_precision_x = high_precision_acc.view(-1, group, n)
        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b)[0],
            (
                high_precision_x * high_precision_x.sum(1, keepdim=True).reciprocal()
            ).view(m, n),
            a.shape[1],
        )
        torch.testing.assert_close(
            aux,
            high_precision_x.sum(1).float(),
            atol=1e-3,
            rtol=1e-3,
        )
        FileCheck().check("local_reduce=FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 0)
        ).check("out=").check("feeds_main=True").check("combine='add'").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (4, 8, 16, 32))
    def test_mm_local_n_reduce_feed_main_fragment_group_sum(self, group):
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group).square()
            scale = x.sum(-1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertIn("local_reduce_prepass", code)
        FileCheck().check("FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 1)
        ).check("feeds_main=True").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case", (("tile_n64", 64), ("tile_n256", 256)), name_fn=lambda case: case[0]
    )
    def test_mm_fragment_group32_forced_config_extremes_match_reference(self, case):
        from torch._vendor.quack.gemm_config import GemmConfig

        torch._dynamo.reset()
        _, tile_n = case
        m, n, k, group = 128, 256, 64, 32

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return (x * x.sum(-1, keepdim=True).reciprocal()).view(m, n)

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=128,
                tile_n=tile_n,
                pingpong=False,
                cluster_m=2,
                cluster_n=2,
                device_capacity=torch.cuda.get_device_capability()[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.rand(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(k, n, device="cuda", dtype=torch.bfloat16)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        accumulator = a.double() @ b.double()
        grouped = accumulator.view(m, -1, group)
        expected = (grouped * grouped.sum(-1, keepdim=True).reciprocal()).view(m, n)
        wrong_group = accumulator.view(m, -1, group // 2)
        wrong_expected = (
            wrong_group * wrong_group.sum(-1, keepdim=True).reciprocal()
        ).view(m, n)
        torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=1e-4)
        self.assertGreater((actual.double() - wrong_expected).abs().max(), 1e-2)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("tile128", 128, 128, 1, 1),
            ("tile256_clustered", 256, 256, 2, 1),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_physical_feed_main_forced_config_extremes_match_reference(self, case):
        from torch._vendor.quack.gemm_config import GemmConfig

        torch._dynamo.reset()
        _, tile_m, tile_n, cluster_m, cluster_n = case
        m = n = 256
        group = 32

        def epilogue_fn(acc):
            x = acc.float().view(m // group, group, n)
            return (x * x.sum(1, keepdim=True).reciprocal()).view(m, n)

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=tile_m,
                tile_n=tile_n,
                pingpong=False,
                cluster_m=cluster_m,
                cluster_n=cluster_n,
                device_capacity=torch.cuda.get_device_capability()[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16) + 0.5
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16) + 0.5
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        accumulator = a.double() @ b.double()
        grouped = accumulator.view(m // group, group, n)
        expected = (grouped * grouped.sum(1, keepdim=True).reciprocal()).view(m, n)
        torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=1e-4)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (4, 8, 16, 32))
    def test_mm_local_n_reduce_feed_main_fragment_group_fp8_quant(self, group):
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            return (x * scale.reciprocal()).view(m, n).to(torch.float8_e4m3fn)

        def high_precision_fn(acc):
            x = acc.view(m, -1, group)
            scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            high_precision_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertIn("local_reduce_prepass", code)
        FileCheck().check("FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 1)
        ).check("feeds_main=True").check("torch.float8_e4m3fn").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (4, 8, 16, 32))
    def test_mm_local_n_reduce_feed_main_fragment_group_scale_store(self, group):
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            return (x * scale.reciprocal()).view(m, n), scale.squeeze(-1)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected, _ = epilogue_fn(a @ b)
        high_precision_expected, high_precision_aux = epilogue_fn(
            a.double() @ b.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            high_precision_expected,
            a.shape[1],
        )
        torch.testing.assert_close(
            aux,
            high_precision_aux.float(),
            atol=1e-3,
            rtol=1e-3,
        )
        self.assertLocalReduceAuxCode(code, group)
        FileCheck().check("feeds_main=True").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (16, 32))
    def test_mm_local_n_reduce_feed_main_fragment_group_tuned(self, group):
        m = 128
        n = 128

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            return (x * scale.reciprocal()).view(m, n).to(torch.float8_e4m3fn)

        def high_precision_fn(acc):
            x = acc.view(m, -1, group)
            scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertEqual(actual.dtype, torch.float8_e4m3fn)
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            high_precision_fn(a.double() @ b.double()),
            a.shape[1],
        )
        FileCheck().check("config=((").check(
            "local_reduce=FlexGemmRuntimeLocalReducePlan"
        ).check(self.localReduceGeometryPattern(group, 1)).check(
            "feeds_main=True"
        ).check("torch.float8_e4m3fn").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_n_reduce_feed_main_fragment_group_skinny_default_config(self):
        m = 128
        n = 4096
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, n, device="cuda", dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        FileCheck().check("local_reduce=FlexGemmRuntimeLocalReducePlan").check(
            self.localReduceGeometryPattern(group, 1)
        ).check("feeds_main=True").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_local_n_reduce_prepass_rejects_bool_capture(self):
        m, k, n, group = 128, 64, 128, 16

        def epilogue_fn(acc, mask):
            x = acc.float().view(m, -1, group)
            selected = torch.where(mask.view_as(x), x, x * 0.5)
            scale = selected.sum(-1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b, mask):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, mask),
                kernel_options={"backend": "QUACK"},
            )

        a = torch.rand(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(k, n, device="cuda", dtype=torch.bfloat16)
        mask = torch.randint(0, 2, (m, n), device="cuda", dtype=torch.bool)
        with self.assertRaisesRegex(
            Exception, "accumulator prepasses do not support captured bool tensors"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b, mask)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize("group", (64, 128))
    def test_mm_local_n_reduce_feed_main_rejects_multi_fragment_group(self, group):
        torch._dynamo.reset()
        m = 128
        n = 256

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            scale = x.sum(-1, keepdim=True)
            return (x * scale.reciprocal()).view(m, n)

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.rand(m, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.rand(64, n, device="cuda", dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            Exception, "axis-1 groups larger than one TensorSSA fragment"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @xfailIfSM120OrLater
    @parametrize(
        "case",
        (
            ("fragment_group_tuned", 128, 32, True),
            ("multi_chunk_large_group", 256, 128, False),
            ("tile_n_group", 256, 256, False),
            ("wide_m_tile_n_group", 512, 512, False),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_coda_rmsnorm_rewrite_e2e(self, case):
        _, n, group, autotune = case
        m, k, p = 64, 32, 48
        eps = 1e-5

        def fn(a, b1, gamma, b2):
            def first_epilogue(acc):
                x = acc.float().view(m, -1, group)
                h2 = (acc.float() * gamma).to(torch.bfloat16)
                partial_mean_square = x.square().mean(-1)
                return h2, partial_mean_square

            first_options = {"backend": "QUACK", "autotune": autotune}
            if autotune:
                first_options["config"] = {
                    "tile_m": 128,
                    "tile_n": 128,
                    "cluster_m": 1,
                    "cluster_n": 1,
                    "swap_ab": False,
                }
            h2, partial_mean_square = F.flex_mm(
                a, b1, epilogue_fn=first_epilogue, kernel_options=first_options
            )
            rstd = (partial_mean_square.mean(-1, keepdim=True) + eps).rsqrt()

            def second_epilogue(acc):
                return acc.float() * rstd

            return F.flex_mm(
                h2, b2, epilogue_fn=second_epilogue, kernel_options={"backend": "QUACK"}
            )

        a = self.makeTensor(m, k)
        b1 = self.makeTensor(k, n)
        gamma = self.makeTensor(1, n)
        b2 = self.makeTensor(n, p)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b1, gamma, b2
        )

        acc1 = a @ b1
        h2 = (acc1.float() * gamma).to(torch.bfloat16)
        partial_mean_square = acc1.float().view(m, -1, group).square().mean(-1)
        rstd = (partial_mean_square.mean(-1, keepdim=True) + eps).rsqrt()
        expected = (h2 @ b2).float() * rstd

        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        self.assertEqual(code.count("flex_gemm_epilogue("), 2)
        self.assertIn("local_reduce=FlexGemmRuntimeLocalReducePlan", code)
        self.assertIn(
            f"FlexGemmLocalReduceGeometry(group={group}, axis=1)",
            code,
        )
        self.assertIn("combine=", code)
        self.assertIn("epilogue_arg_kinds=('row',)", code)
        self.assertIn("epilogue_arg_kinds=('col',)", code)
        self.assertNotIn("local_reduce_feeds_main=True", code)
        self.assertNotIn("local_reduce_op", code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_coda_rmsnorm_rewrite_rejects_group_above_config_limit(self):
        m, k, n, p = 64, 32, 1024, 48
        group = 1024
        eps = 1e-5

        def fn(a, b1, gamma, b2):
            def first_epilogue(acc):
                x = acc.float().view(m, -1, group)
                h2 = (acc.float() * gamma).to(torch.bfloat16)
                return h2, x.square().mean(-1)

            h2, partial_mean_square = F.flex_mm(
                a, b1, epilogue_fn=first_epilogue, kernel_options={"backend": "QUACK"}
            )
            rstd = (partial_mean_square.mean(-1, keepdim=True) + eps).rsqrt()

            def second_epilogue(acc):
                return acc.float() * rstd

            return F.flex_mm(
                h2, b2, epilogue_fn=second_epilogue, kernel_options={"backend": "QUACK"}
            )

        a = self.makeTensor(m, k)
        b1 = self.makeTensor(k, n)
        gamma = self.makeTensor(1, n)
        b2 = self.makeTensor(n, p)

        error = (
            "grouped N reduce is not supported on SM120"
            if SM120OrLater
            else "requested group=1024, max supported group=512 for axis=1"
        )
        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b1, gamma, b2)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_supports_distinct_output_dtypes(self):
        def epilogue_fn(acc):
            return acc.relu(), acc.float().square() + 2.0

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        actual, aux = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

        expected, expected_aux = epilogue_fn(a @ b)
        high_precision_acc = a.double() @ b.double()
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(aux.dtype, torch.float32)
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            high_precision_acc.relu(),
            a.shape[1],
        )
        self.assertMatchesLowPrecisionEager(
            aux,
            expected_aux,
            high_precision_acc.square() + 2.0,
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_supports_bool_mask_output(self):
        def epilogue_fn(acc):
            return acc.relu(), acc > 0

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        expected, expected_aux = epilogue_fn(a @ b)
        self.assertEqual(aux.dtype, torch.bool)
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            (a.double() @ b.double()).relu(),
            a.shape[1],
        )
        torch.testing.assert_close(aux, expected_aux)
        self.assertFlexGemmGeneratedCode(code, "aux_outs=")

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_epilogue_imports_generated_dependencies(self):
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            abs_acc = torch.abs(acc)
            return torch.where(abs_acc > 0.1, acc, -acc)

        actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
            torch.mm,
            (a, b),
            epilogue_fn,
            kernel_options={"backend": "QUACK"},
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_addmm_compiled_matches_reference(self):
        bias = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.relu()

        def fn(bias, a, b):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue_fn,
                gemm_kwargs={"beta": 0.5, "alpha": 1.5},
                kernel_options={"backend": "QUACK"},
            )

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.addmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.addmm(bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5)
            ),
            a.shape[1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_addmm_column_major_c_matches_reference(self):
        m, n, k = 128, 192, 64
        bias = torch.randn(n, m, device="cuda", dtype=torch.bfloat16).t()
        a = torch.randn(k, m, device="cuda", dtype=torch.bfloat16).t()
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.relu()

        def fn(bias, a, b):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue_fn,
                gemm_kwargs={"beta": 1.25, "alpha": 0.5},
                kernel_options={"backend": "QUACK"},
            )

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.addmm(bias, a, b, beta=1.25, alpha=0.5)),
            epilogue_fn(
                torch.addmm(bias.double(), a.double(), b.double(), beta=1.25, alpha=0.5)
            ),
            k,
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_generated_code_calls_flex_gemm_adapter(self):
        def epilogue_fn(acc):
            return (acc + 1).relu()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": False},
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertFlexGemmGeneratedCode(code)
        FileCheck().check("@cute.jit").check_not("epi_math").run(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            ("tile", (128, 128), lambda acc, w: (acc.float() * w).relu(), "tile"),
            ("row", (1, 128), lambda acc, w: (acc.float() * w).relu(), "row"),
            ("col", (128, 1), lambda acc, w: (acc.float() * w).relu(), "col"),
            ("row_broadcast", (128,), lambda acc, w: acc.float() + w, "row"),
            ("row_unsqueeze", (128,), lambda acc, w: acc.float() * w[None, :], "row"),
            ("col_unsqueeze", (128,), lambda acc, w: acc.float() + w[:, None], "col"),
            ("scalar_1d", (1,), lambda acc, w: acc.float() * w, "scalar"),
            ("scalar_0d", (), lambda acc, w: acc.float() * w, "scalar"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_generated_code_reads_captured_tensor_epilogue_arg(self, case):
        """M == N so plain broadcasting reads [N] as a row while w[:, None] reads it as a column."""
        _, shape, epilogue_fn, kind = case

        def fn(a, b, w):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, w),
                kernel_options={"backend": "QUACK"},
            )

        m, k, n = 128, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(shape, device="cuda", dtype=torch.float32)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, w
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, w),
            epilogue_fn(a.double() @ b.double(), w.double()),
            a.shape[1],
        )
        self.assertFlexGemmGeneratedCode(
            code,
            "epilogue_args=",
            f"epilogue_arg_kinds=('{kind}',)",
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "layout", ("contiguous", "lane_view", "computed", "offset", "input_offset")
    )
    def test_mm_unaligned_n_bf16_tile_capture_matches_reference(self, layout):
        # N=12 is legal for a K-major B and fp32 output, but a bf16 [M, 12] tile
        # has a 24-byte row stride, so QuACK's TMA load needs a padded copy.
        m, k, n = 128, 64, 12
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).t()
        h = torch.randn(m, 2 * n, device="cuda", dtype=torch.bfloat16)
        cap = h.view(m, n, 2)[..., 0]
        if layout == "contiguous":
            cap = h[:, :n].contiguous()
        elif layout in ("offset", "input_offset"):
            cap = torch.randn(m, 16, device="cuda", dtype=torch.bfloat16)
            if layout == "input_offset":
                cap = cap[:, 1 : n + 1]

        def capture(cap):
            if layout == "computed":
                return cap * 2
            if layout == "offset":
                return cap[:, 1 : n + 1]
            return cap

        def fn(a, b, cap):
            tile = capture(cap)
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.float() * tile,
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, cap
        )
        tile = capture(cap)

        self.assertIn("flex_gemm_epilogue(", code)
        self.assertMatchesLowPrecisionEager(
            actual, (a @ b).float() * tile, (a.double() @ b.double()) * tile.double(), k
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_1d_capture_unsqueeze_inside_matches_hoisted(self):
        import re

        def inside(a, b, bias):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: torch.sigmoid(acc.float()) + bias[None, :],
                kernel_options={"backend": "QUACK"},
            )

        def hoisted(a, b, bias):
            bias2 = bias[None, :]
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: torch.sigmoid(acc.float()) + bias2,
                kernel_options={"backend": "QUACK"},
            )

        m, k, n = 128, 64, 64
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.float32)

        inside_actual, (inside_code,) = run_and_get_code(
            torch.compile(inside, backend="inductor", fullgraph=True), a, b, bias
        )
        hoisted_actual, (hoisted_code,) = run_and_get_code(
            torch.compile(hoisted, backend="inductor", fullgraph=True), a, b, bias
        )

        torch.testing.assert_close(inside_actual, hoisted_actual)
        torch.testing.assert_close(
            inside_actual, inside(a, b, bias), atol=2e-2, rtol=2e-2
        )
        epilogue_names = re.compile(r"flex_gemm_epilogue_[0-9a-f]+")
        self.assertEqual(
            set(epilogue_names.findall(inside_code)),
            set(epilogue_names.findall(hoisted_code)),
        )
        self.assertTrue(epilogue_names.findall(inside_code))
        self.assertIn("epilogue_arg_kinds=('row',)", inside_code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_generated_code_reads_multiple_captured_tensor_epilogue_args(self):
        def fn(a, b, col_bias, row_scale, tile_bias):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: (
                    (acc.float() + col_bias) * row_scale + tile_bias
                ).relu(),
                kernel_options={"backend": "QUACK"},
            )

        m, k, n = 128, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        col_bias = torch.randn(m, 1, device="cuda", dtype=torch.float32)
        row_scale = torch.randn(1, n, device="cuda", dtype=torch.float32)
        tile_bias = torch.randn(m, n, device="cuda", dtype=torch.float32)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            col_bias,
            row_scale,
            tile_bias,
        )

        low_precision_expected = fn(a, b, col_bias, row_scale, tile_bias)
        high_precision_expected = (
            ((a.double() @ b.double()) + col_bias.double()) * row_scale.double()
            + tile_bias.double()
        ).relu()
        self.assertMatchesLowPrecisionEager(
            actual, low_precision_expected, high_precision_expected, a.shape[1]
        )
        self.assertFlexGemmGeneratedCode(
            code,
            "epilogue_args=",
            "epilogue_arg_kinds=('col', 'row', 'tile')",
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_generated_code_reads_captured_args_and_writes_tuple_aux(self):
        def fn(a, b, col_bias, row_scale, tile_bias):
            def epilogue_fn(acc):
                biased = (acc.float() + col_bias) * row_scale + tile_bias
                return biased.relu(), acc.float() * row_scale + tile_bias

            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        m, k, n = 128, 64, 128
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
        col_bias = torch.randn(m, 1, device="cuda", dtype=torch.float32)
        row_scale = torch.randn(1, n, device="cuda", dtype=torch.float32)
        tile_bias = torch.randn(m, n, device="cuda", dtype=torch.float32)

        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            col_bias,
            row_scale,
            tile_bias,
        )

        self.assertCapturedTupleAuxMatchesReference(
            actual, aux, a, b, col_bias, row_scale, tile_bias
        )
        self.assertFlexGemmGeneratedCode(
            code,
            "epilogue_args=",
            "epilogue_arg_kinds=('col', 'row', 'tile')",
            "aux_outs=",
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_generated_code_tuned_matches_reference(self):
        def epilogue_fn(acc):
            return (acc + 1).relu()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        with self.limitEpiModAutotune():
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertFlexGemmGeneratedCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_mm_tuple_aux_generated_code_tuned_matches_reference(self):
        def epilogue_fn(acc):
            main = (acc.float() + 1.0) * 0.5
            aux = acc.float().square() + 2.0
            return main, aux

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        with self.limitEpiModAutotune():
            (actual, aux), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        self.assertTupleAuxMatchesReference(actual, aux, a, b, epilogue_fn)
        self.assertFlexGemmGeneratedCode(code, "aux_outs=")

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_bmm_compiled_matches_reference(self):
        a = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.relu()

        actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
            torch.bmm,
            (a, b),
            epilogue_fn,
            kernel_options={"backend": "QUACK"},
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.bmm(a, b)),
            epilogue_fn(torch.bmm(a.double(), b.double())),
            a.shape[-1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_baddbmm_compiled_matches_reference(self):
        bias = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.relu()

        actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
            torch.baddbmm,
            (bias, a, b),
            epilogue_fn,
            gemm_kwargs={"beta": 0.5, "alpha": 1.5},
            kernel_options={"backend": "QUACK"},
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.baddbmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.baddbmm(
                    bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5
                )
            ),
            a.shape[-1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_batched_epilogue_beta_zero_ignores_nan_c(self):
        batch, m, n, k = 2, 128, 128, 64
        bias = torch.full((m, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        a = torch.randn(batch, m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(batch, k, n, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.relu()

        def fn(bias, a, b):
            return flex_gemm(
                torch.baddbmm,
                (bias, a, b),
                epilogue_fn,
                gemm_kwargs={"beta": 0, "alpha": 1.5},
                kernel_options={"backend": "QUACK"},
            )

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

        self.assertFalse(torch.isnan(actual).any())
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.baddbmm(bias, a, b, beta=0, alpha=1.5)),
            epilogue_fn(
                torch.baddbmm(bias.double(), a.double(), b.double(), beta=0, alpha=1.5)
            ),
            k,
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_baddbmm_broadcast_bias_compiled_matches_reference(self):
        bias = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)

        def epilogue_fn(acc):
            return acc.relu()

        actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
            torch.baddbmm,
            (bias, a, b),
            epilogue_fn,
            gemm_kwargs={"beta": 0.5, "alpha": 1.5},
            kernel_options={"backend": "QUACK"},
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.baddbmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.baddbmm(
                    bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5
                )
            ),
            a.shape[-1],
        )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_baddbmm_matrix_dim_broadcast_bias_compiled_matches_reference(self):
        batch, m, n, k = 2, 128, 192, 64
        a = torch.randn(batch, m, k, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(batch, k, n, device="cuda", dtype=torch.bfloat16)
        bias_cases = (
            ("row_1d", torch.randn(n, device="cuda", dtype=torch.bfloat16)),
            ("row_2d", torch.randn(1, n, device="cuda", dtype=torch.bfloat16)),
            ("col_2d", torch.randn(m, 1, device="cuda", dtype=torch.bfloat16)),
        )

        def epilogue_fn(acc):
            return acc.relu()

        for name, bias in bias_cases:
            with self.subTest(name=name):
                actual = torch.compile(flex_gemm, backend="inductor", fullgraph=True)(
                    torch.baddbmm,
                    (bias, a, b),
                    epilogue_fn,
                    gemm_kwargs={"beta": 0.5, "alpha": 1.5},
                    kernel_options={"backend": "QUACK"},
                )

                self.assertMatchesLowPrecisionEager(
                    actual,
                    epilogue_fn(torch.baddbmm(bias, a, b, beta=0.5, alpha=1.5)),
                    epilogue_fn(
                        torch.baddbmm(
                            bias.double(),
                            a.double(),
                            b.double(),
                            beta=0.5,
                            alpha=1.5,
                        )
                    ),
                    k,
                )

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_bmm_generated_code_calls_flex_gemm_adapter(self):
        def epilogue_fn(acc):
            return acc.relu()

        def fn(a, b):
            return F.flex_bmm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.bmm(a, b)),
            epilogue_fn(torch.bmm(a.double(), b.double())),
            a.shape[-1],
        )
        self.assertFlexGemmGeneratedCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_bmm_batch_one_generated_code_calls_flex_gemm_adapter(self):
        def epilogue_fn(acc):
            return acc.relu()

        def fn(a, b):
            return F.flex_bmm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = torch.randn(1, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(1, 64, 128, device="cuda", dtype=torch.bfloat16)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.bmm(a, b)),
            epilogue_fn(torch.bmm(a.double(), b.double())),
            a.shape[-1],
        )
        self.assertFlexGemmGeneratedCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_bmm_generated_code_tuned_matches_reference(self):
        def epilogue_fn(acc):
            return acc.relu()

        def fn(a, b):
            return F.flex_bmm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)

        with self.limitEpiModAutotune():
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.bmm(a, b)),
            epilogue_fn(torch.bmm(a.double(), b.double())),
            a.shape[-1],
        )
        self.assertFlexGemmGeneratedCode(code)

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_baddbmm_generated_code_calls_flex_gemm_adapter(self):
        def epilogue_fn(acc):
            return acc.relu()

        def fn(bias, a, b):
            return flex_gemm(
                torch.baddbmm,
                (bias, a, b),
                epilogue_fn,
                gemm_kwargs={"beta": 0.5, "alpha": 1.5},
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(2, 128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(2, 64, 128, device="cuda", dtype=torch.bfloat16)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), bias, a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.baddbmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.baddbmm(
                    bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5
                )
            ),
            a.shape[-1],
        )
        self.assertFlexGemmGeneratedCode(code, "C=")

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_addmm_generated_code_calls_flex_gemm_adapter(self):
        def epilogue_fn(acc):
            return acc.relu()

        def fn(bias, a, b):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue_fn,
                gemm_kwargs={"beta": 0.5, "alpha": 1.5},
                kernel_options={"backend": "QUACK"},
            )

        bias = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), bias, a, b
        )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.addmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.addmm(bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5)
            ),
            a.shape[1],
        )
        self.assertFlexGemmGeneratedCode(code, "C=")

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    def test_addmm_generated_code_tuned_matches_reference(self):
        def epilogue_fn(acc):
            return acc.relu()

        def fn(bias, a, b):
            return flex_gemm(
                torch.addmm,
                (bias, a, b),
                epilogue_fn,
                gemm_kwargs={"beta": 0.5, "alpha": 1.5},
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        bias = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        with self.limitEpiModAutotune():
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), bias, a, b
            )

        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.addmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.addmm(bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5)
            ),
            a.shape[1],
        )
        self.assertFlexGemmGeneratedCode(code, "C=")

    @skipIfNoCuteDSL
    @unittest.skipIf(not TEST_CUDA, "CUDA required")
    @unittest.skipIf(not SM100OrLater, "SM100+ required")
    @parametrize(
        "case",
        (
            (
                "unsupported_epilogue",
                lambda acc: acc.sum(dim=1, keepdim=True),
                {"backend": "QUACK"},
                "unsupported FlexGEMM epilogue",
            ),
            (
                "unknown_kernel_option",
                lambda acc: acc.relu(),
                {"backend": "QUACK", "tuned": True},
                "unsupported FlexGEMM kernel options",
            ),
            (
                "invalid_fast_math_option",
                lambda acc: acc.relu(),
                {"backend": "QUACK", "fast_math": 1},
                "fast_math kernel option must be bool",
            ),
            (
                "invalid_config_option",
                lambda acc: acc.relu(),
                {"backend": "QUACK", "config": None},
                "config kernel option must be a dict",
            ),
            (
                "unknown_config_field",
                lambda acc: acc.relu(),
                {"backend": "QUACK", "config": {"stages": 4}},
                "unknown GemmConfig constraint",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_generated_code_rejects_unsupported_cases(self, case):
        _, epilogue_fn, kernel_options, error = case

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options=kernel_options
            )

        a = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)

        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_rejects_unsupported_quack_op(self):
        a = torch.randn(8, 16)
        b = torch.randn(16, 12)

        with self.assertRaisesRegex(RuntimeError, "unsupported GEMM op"):
            flex_gemm(
                torch.ops.aten.matmul.default,
                (a, b),
                lambda acc: acc.relu(),
                kernel_options={"backend": "QUACK"},
            )

    def test_rejects_unknown_backend(self):
        a = torch.randn(8, 16)
        b = torch.randn(16, 12)

        with self.assertRaisesRegex(RuntimeError, "unsupported FlexGEMM backend"):
            F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.relu(),
                kernel_options={"backend": "CUTLASS"},
            )


@skipIfNoCuteDSL
@unittest.skipIf(
    not SM100OrLater or SM120OrLater,
    "QuACK block-scaled GEMM requires SM100/SM110",
)
class TestFlexGemmScaledMmDevice(FlexGemmTestCase):
    def blockScaledConfig(self):
        from torch._vendor.quack.gemm_config import GemmConfig

        return dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                device_capacity=torch.cuda.get_device_capability()[0],
            )
        )

    @parametrize(
        "case",
        (
            ("mxfp8_e4m3", False),
            ("nvfp4", False),
            ("mxfp8_e4m3", True),
        ),
        name_fn=lambda case: f"{case[0]}_tuned_{case[1]}",
    )
    def test_scaled_mm_compiled_matches_reference(self, device, case):
        format_name, autotune = case
        n = 256
        a, b, (scale_a,), (scale_b,), gemm_kwargs, base = self.makeBlockScaledMm(
            format_name, 256, n, 256, device=device
        )

        def epilogue_fn(acc, row):
            shifted = (acc + row).relu()
            return shifted, shifted * 0.5

        def fn(a_data, b_data, a_scale, b_scale, row):
            return F.flex_scaled_mm(
                a_data,
                b_data,
                scale_a=a_scale,
                scale_b=b_scale,
                epilogue_fn=lambda acc: epilogue_fn(acc, row),
                kernel_options={"backend": "QUACK", "autotune": autotune},
                **gemm_kwargs,
            )

        row = torch.randn(1, n, device=device, dtype=torch.bfloat16)
        expected = epilogue_fn(base, row)
        tune_context = (
            self.limitEpiModAutotune() if autotune else contextlib.nullcontext()
        )
        inputs = (a, b, scale_a, scale_b, row)
        if not autotune:
            self.assertEqual(fn(*inputs), expected)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        with tune_context:
            actual, (code,) = run_and_get_code(compiled, *inputs)
            warm = compiled(*inputs)

        self.assertEqual(actual, expected, rtol=0.02, atol=0.2)
        self.assertEqual(warm, actual, rtol=0, atol=0)
        self.assertIn(f"blockscaled_format={format_name!r}", code)
        self.assertIn("config=((", code)
        self.assertNotIn("aten._scaled_mm_v2", code)

    @parametrize(
        "case",
        ((False, (1,), True), (True, (), False), (True, (1, 1), True)),
        name_fn=lambda case: f"shared_{case[0]}_rank_{len(case[1])}_tuned_{case[2]}",
    )
    def test_nvfp4_scaled_mm_global_scales(self, device, case):
        from torch._inductor.kernel.flex_gemm.template import FlexGemmEpilogueCaller

        shared_global_scale, shape, autotune = case
        global_a = torch.full(shape, 0.5, device=device, dtype=torch.float32)
        global_b = (
            global_a
            if shared_global_scale
            else torch.full(shape, 1.5, device=device, dtype=torch.float32)
        )
        a, b, scale_a, scale_b, gemm_kwargs, base = self.makeBlockScaledMm(
            "nvfp4", 256, 256, 256, global_scales=(global_a, global_b), device=device
        )

        def epilogue_fn(acc):
            return (acc + 0.125).relu()

        def fn(a_data, b_data, a_scale, b_scale, g, other_g=None):
            # Share one FX node, not just two aliased arguments at the call site.
            b_global = g if shared_global_scale else other_g
            return F.flex_scaled_mm(
                a_data,
                b_data,
                scale_a=[a_scale, g],
                scale_b=[b_scale, b_global],
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": autotune},
                **gemm_kwargs,
            )

        expected = epilogue_fn(base)
        with (
            self.limitEpiModAutotune(),
            inductor_config.patch(autotune_in_subproc=False, force_disable_caches=True),
            mock.patch.object(
                FlexGemmEpilogueCaller,
                "benchmark",
                autospec=True,
                side_effect=FlexGemmEpilogueCaller.benchmark,
            ) as benchmark,
        ):
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True),
                a,
                b,
                scale_a[0],
                scale_b[0],
                *((global_a,) if shared_global_scale else (global_a, global_b)),
            )
        if autotune:
            self.assertGreaterEqual(benchmark.call_count, 2)

        self.assertEqual(actual, expected, rtol=0.03, atol=0.3)
        self.assertIn("(acc * (operand0 * operand1))", code)
        self.assertIn("epilogue_arg_kinds=('scalar', 'scalar')", code)
        self.assertNotIn("operand2", code)
        self.assertNotIn("aten._scaled_mm_v2", code)

    @parametrize(
        "case",
        (("mxfp8_e4m3", False), ("mxfp8_e4m3", True), ("nvfp4", False)),
        name_fn=lambda case: f"{case[0]}_local_reduce_{case[1]}",
    )
    def test_scaled_mm_output_contraction_and_local_reduce(self, device, case):
        format_name, local_reduce = case
        m = 256
        group = 16
        global_scales = (
            tuple(torch.tensor([value], device=device) for value in (0.5, 1.5))
            if format_name == "nvfp4"
            else None
        )
        a, b, scale_a, scale_b, gemm_kwargs, base = self.makeBlockScaledMm(
            format_name, m, 256, 256, global_scales=global_scales, device=device
        )
        config = self.blockScaledConfig()

        def epilogue_fn(acc):
            if local_reduce:
                grouped = acc.float().view(m, -1, group)
                return acc.relu(), nvfp4_e4m3_scale(grouped.abs().amax(-1))
            pairs = acc.float().view(m, -1, 2)
            return (pairs[..., 0] - pairs[..., 1]).to(acc.dtype)

        def fn(a_data, b_data, a_scale, b_scale):
            return F.flex_scaled_mm(
                a_data,
                b_data,
                scale_a=a_scale,
                scale_b=b_scale,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
                **gemm_kwargs,
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            scale_a,
            scale_b,
        )
        expected = epilogue_fn(base)
        if local_reduce:
            self.assertEqual(actual[0], expected[0], rtol=0.03, atol=0.3)
            self.assertEqual(
                actual[1].float(), expected[1].float(), rtol=0.125, atol=0.0625
            )
            self.assertIn("local_reduce=FlexGemmRuntimeLocalReducePlan", code)
        else:
            self.assertEqual(actual, expected, rtol=0.03, atol=0.3)
            self.assertIn("OutputContraction(group=2", code)
        if global_scales is not None:
            self.assertIn("(acc * (operand0 * operand1))", code)
            self.assertIn("epilogue_arg_kinds=('scalar', 'scalar')", code)
            self.assertNotIn("operand2", code)
        self.assertNotIn("aten._scaled_mm_v2", code)

    @parametrize("format_name", ("mxfp8_e4m3", "nvfp4"))
    def test_scaled_mm_rejects_chunked_output_contraction(self, device, format_name):
        a, b, scale_a, scale_b, gemm_kwargs, _ = self.makeBlockScaledMm(
            format_name, 256, 256, 256, device=device
        )

        def epilogue_fn(acc):
            halves = acc.reshape(acc.shape[0], 2, -1)
            return halves[:, 0, :] + halves[:, 1, :]

        def fn(a, b, scale_a, scale_b):
            return F.flex_scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
                **gemm_kwargs,
            )

        with self.assertRaisesRegex(
            torch._inductor.exc.InductorError,
            "block-scaled GEMMs do not yet support chunked output contractions",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(
                a, b, scale_a, scale_b
            )

    def test_nvfp4_scaled_mm_global_scale_product_avoids_overflow(self, device):
        m = n = 128
        k = 256
        a = _float32_to_float4_e2m1fn_x2(
            torch.ones(m, k, device=device, dtype=torch.float32)
        )
        b = _float32_to_float4_e2m1fn_x2(
            torch.ones(n, k, device=device, dtype=torch.float32)
        ).t()
        block_a = to_blocked_reference(
            torch.ones(m, k // 16, device=device, dtype=torch.float8_e4m3fn)
        )
        block_b = to_blocked_reference(
            torch.ones(n, k // 16, device=device, dtype=torch.float8_e4m3fn)
        )
        scale_a = [block_a, torch.tensor([1e37], device=device)]
        scale_b = [block_b, torch.tensor([1e-37], device=device)]
        options = {
            "scale_recipe_a": [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            "scale_recipe_b": [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise],
            "swizzle_a": [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            "swizzle_b": [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE],
            "output_dtype": torch.bfloat16,
        }

        def fn(a, b, scale_a, scale_b):
            return F.flex_scaled_mm(
                a,
                b,
                scale_a=scale_a,
                scale_b=scale_b,
                epilogue_fn=lambda acc: acc,
                kernel_options={"backend": "QUACK"},
                **options,
            )

        expected = F.scaled_mm(a, b, scale_a, scale_b=scale_b, **options)
        self.assertEqual(expected, torch.full_like(expected, k), rtol=0, atol=0)
        actual = torch.compile(fn, backend="inductor", fullgraph=True)(
            a, b, scale_a, scale_b
        )
        self.assertEqual(actual, expected, rtol=0, atol=0)

    def test_scaled_mm_quantized_output(self, device):
        m = n = 256
        group = 32
        a, b, (scale_a,), (scale_b,), gemm_kwargs, base = self.makeBlockScaledMm(
            "mxfp8_e4m3", m, n, 256, device=device
        )
        config = self.blockScaledConfig()

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            scale = mx_e8m0_scale(grouped.abs().amax(-1, keepdim=True))
            quantized = (
                (grouped * scale.float().reciprocal())
                .view_as(acc)
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
            return quantized, to_blocked(scale.squeeze(-1))

        def fn(a_data, b_data, a_scale, b_scale):
            return F.flex_scaled_mm(
                a_data,
                b_data,
                scale_a=a_scale,
                scale_b=b_scale,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
                **gemm_kwargs,
            )

        expected, expected_scale = epilogue_fn(base)
        (actual, actual_scale), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            scale_a,
            scale_b,
        )

        # The shared layout oracle uses scalar indexing, so run it on CPU.
        actual, expected = actual.cpu(), expected.cpu()
        actual_dense_scale = from_blocked(actual, actual_scale.cpu(), group)
        expected_dense_scale = from_blocked(expected, expected_scale.cpu(), group)
        actual_dequant = actual.float() * actual_dense_scale.float().repeat_interleave(
            group, -1
        )
        expected_dequant = (
            expected.float() * expected_dense_scale.float().repeat_interleave(group, -1)
        )

        torch.testing.assert_close(
            actual_dequant, expected_dequant, rtol=0.05, atol=0.5
        )
        self.assertMxScaleCode(code)
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        self.assertNotIn("aten._scaled_mm_v2", code)

    def test_scaled_mm_dynamic_m(self, device):
        n = k = 256
        scale_b, b = to_mxfp(
            torch.randn(n, k, device=device, dtype=torch.bfloat16) / math.sqrt(k)
        )
        b = b.t()
        scale_b = to_blocked_reference(scale_b)
        recipe = F.ScalingType.BlockWise1x32
        swizzle = F.SwizzleType.SWIZZLE_32_4_4
        gemm_kwargs = {
            "scale_recipe_a": recipe,
            "scale_recipe_b": recipe,
            "swizzle_a": swizzle,
            "swizzle_b": swizzle,
            "output_dtype": torch.bfloat16,
        }

        def epilogue_fn(acc):
            return (acc + 0.25).relu()

        def fn(a_data, a_scale):
            return F.flex_scaled_mm(
                a_data,
                b,
                scale_a=a_scale,
                scale_b=scale_b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
                **gemm_kwargs,
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        for index, m in enumerate((128, 256)):
            scale_a, a = to_mxfp(torch.randn(m, k, device=device, dtype=torch.bfloat16))
            scale_a = to_blocked_reference(scale_a)
            if index == 0:
                torch._dynamo.mark_dynamic(a, 0)
                torch._dynamo.mark_dynamic(scale_a, 0)
            actual = compiled(a, scale_a)
            expected = epilogue_fn(
                F.scaled_mm(a, b, scale_a, scale_b=scale_b, **gemm_kwargs)
            )
            torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.2)

    @parametrize(
        "case",
        (
            ("mx", 32, False),
            ("nvfp4", 16, False),
            ("mx", 32, True),
            ("nvfp4", 16, True),
        ),
        name_fn=lambda case: case[0] + ("_paired_swiglu" if case[2] else ""),
    )
    def test_mm_quant_blocked_output_feeds_scaled_mm(self, device, case):
        format_name, group, paired = case
        m = output = k = 256
        hidden = 128 if paired else 256
        scale_fn = mx_e8m0_scale if format_name == "mx" else nvfp4_e4m3_scale
        recipe = (
            F.ScalingType.BlockWise1x32
            if format_name == "mx"
            else F.ScalingType.BlockWise1x16
        )

        def quantize(x):
            grouped = x.float().view(x.shape[0], -1, group)
            scale = scale_fn(grouped.abs().amax(-1, keepdim=True))
            normalized = grouped * scale.float().reciprocal()
            if format_name == "mx":
                quantized = (
                    normalized.view_as(x).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
            else:
                quantized = nvfp4_pack(normalized.view(x.shape[0], -1, 2))
            scale = scale.squeeze(-1)
            return quantized, scale, to_blocked(scale)

        def epilogue_fn(acc):
            if paired:
                gate, up = acc.chunk(2, dim=-1)
                acc = F.silu(gate.float()) * up.float()
            quantized, _, blocked_scale = quantize(acc)
            return quantized, blocked_scale

        def scaled_mm(activation, weight, activation_scale, weight_scale):
            if format_name == "nvfp4":
                activation = activation.view(torch.float4_e2m1fn_x2)
            return F.scaled_mm(
                activation,
                weight.t(),
                scale_a=activation_scale,
                scale_recipe_a=recipe,
                scale_b=weight_scale,
                scale_recipe_b=recipe,
                swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
                swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
                output_dtype=torch.bfloat16,
            )

        config = self.blockScaledConfig()

        def fn(a, b, weight, weight_scale):
            activation, activation_scale = F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )
            return scaled_mm(activation, weight, activation_scale, weight_scale)

        torch.manual_seed(0)
        if paired:
            a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            b = (
                torch.randn(2 * hidden, k, device=device, dtype=torch.bfloat16) / k**0.5
            ).t()
        else:
            a = torch.eye(m, k, device=device, dtype=torch.bfloat16)
            rows = torch.arange(k, device=device)[:, None]
            cols = torch.arange(hidden, device=device)[None, :]
            if format_name == "mx":
                exponent = (rows // 128) * 2 + ((cols // group) // 4) - 2
            else:
                exponent = ((rows + cols) % 7) - 3
            b = (2.0**exponent).to(torch.bfloat16)
        weight_hp = torch.randn(output, hidden, device=device, dtype=torch.bfloat16)
        if paired:
            weight_hp = weight_hp / hidden**0.5
        weight, weight_scale, weight_blocked = quantize(weight_hp)
        if format_name == "nvfp4":
            weight = weight.view(torch.float4_e2m1fn_x2)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True),
            a,
            b,
            weight,
            weight_blocked,
        )
        if paired:
            activation, activation_blocked = epilogue_fn(a.float() @ b.float())
            expected = scaled_mm(activation, weight, activation_blocked, weight_blocked)
            self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
            # The paired producer must not materialize or recompute the dense
            # activation. Follow the producer buffer, not its assigned name.
            self.assertEqual(code.count("flex_gemm_epilogue("), 1)
            self.assertNotIn("_local_reduce_prepass", code)
            self.assertNotIn("extern_kernels.mm", code)
            producer = re.search(r"cutedsl_\w+\.run\([^\n]*, (\w+), stream=", code)
            self.assertIsNotNone(producer)
            payload_buffer = re.escape(producer.group(1))
            # NVFP4 may reinterpret the packed byte buffer without copying it.
            self.assertRegex(
                code,
                rf"torch\.ops\.aten\._scaled_mm_v2\.default\((aten\.view\.dtype\()?{payload_buffer},",
            )
            return
        activation, activation_scale, activation_blocked = quantize(a @ b)
        if format_name == "mx":
            activation_dequant = (
                activation.float()
                * activation_scale.float().repeat_interleave(group, dim=-1)
            )
            weight_dequant = weight.float() * weight_scale.float().repeat_interleave(
                group, dim=-1
            )
            expected = (activation_dequant @ weight_dequant.t()).to(torch.bfloat16)
            self.assertEqual(actual, expected, rtol=0.02, atol=1.0)
        else:
            expected = scaled_mm(activation, weight, activation_blocked, weight_blocked)
            self.assertEqual(actual, expected, rtol=0, atol=0)
            self.assertIn("OutputContraction(group=2", code)
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        self.assertIn("_scaled_mm", code)


instantiate_device_type_tests(TestFlexGemmScaledMmDevice, globals(), only_for="cuda")


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmTransposedOutputDevice(FlexGemmTestCase):
    def test_mm_tuple_aux_local_m_reduce_contiguous_transpose(self, device):
        m, n, k, group = 256, 192, 64, 128
        normalized_input = self.makeTensor(m, n, device=device)
        incoming = self.makeTensor(m, n, device=device)
        row_scale = torch.rand(m, 1, device=device, dtype=torch.float32) + 0.5
        gamma = torch.rand(1, n, device=device, dtype=torch.float32) + 0.5
        zdz = torch.rand(m, 1, device=device, dtype=torch.float32) * 0.1

        def epilogue_fn(acc):
            grad = acc.float()
            normalized = normalized_input.float() * row_scale
            output = incoming.float() + (grad * gamma - normalized * zdz) * row_scale
            partial = (grad * normalized).view(-1, group, n).sum(1)
            return (
                output.to(acc.dtype),
                (normalized * gamma).to(acc.dtype),
                partial.mT.contiguous(),
            )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, n, device=device)
        with self.limitEpiModAutotune():
            (actual, normalized, dw), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )
        expected = epilogue_fn(a @ b)
        high_precision_grad = a.double() @ b.double()
        high_precision_normalized = normalized_input.double() * row_scale.double()
        high_precision_output = (
            incoming.double()
            + (
                high_precision_grad * gamma.double()
                - high_precision_normalized * zdz.double()
            )
            * row_scale.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual, expected[0], high_precision_output, k
        )
        self.assertMatchesLowPrecisionEager(
            normalized,
            expected[1],
            high_precision_normalized * gamma.double(),
            1,
        )
        self.assertEqual(
            dw,
            (high_precision_grad * high_precision_normalized)
            .view(-1, group, n)
            .sum(1)
            .mT.float(),
            atol=5e-3,
            rtol=5e-3,
        )
        self.assertTrue(dw.is_contiguous())
        self.assertEqual(dw.stride(), expected[2].stride())
        self.assertEqual(dw.shape, (n, m // group))
        FileCheck().check("config=((").check(
            "output_layout=flex_gemm_output_layout.TRANSPOSED"
        ).check_not("extern_kernels.mm").run(code)
        self.assertLocalReduceAuxCode(code, group, axis=0)

    @parametrize(
        "case",
        (
            ("axis_m_singleton_t", "t", 0, 128, 192, 128),
            ("axis_n_two_groups", "transpose", 1, 128, 256, 128),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_contiguous_transpose(self, device, case):
        _, form, axis, m, n, group = case
        k = 64
        tile = torch.randn(m, n, device=device, dtype=torch.float32) * 0.02
        config = {
            "tile_m": 256,
            "tile_n": 256,
            "cluster_m": 2,
            "cluster_n": 1,
            "pingpong": False,
            "is_dynamic_persistent": True,
            "swap_ab": False,
        }

        def epilogue_fn(acc):
            value = acc.float() * tile
            reduced = (
                value.view(-1, group, n).sum(1)
                if axis == 0
                else value.view(m, -1, group).sum(-1)
            )
            match form:
                case "t":
                    transposed = reduced.t()
                case "transpose":
                    transposed = reduced.transpose(0, 1)
            return acc.relu(), transposed.contiguous()

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, n, device=device)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected = epilogue_fn(a.double() @ b.double())
        self.assertMatchesLowPrecisionEager(
            actual, epilogue_fn(a @ b)[0], expected[0], k
        )
        self.assertEqual(aux, expected[1].float(), atol=5e-3, rtol=5e-3)
        self.assertTrue(aux.is_contiguous())
        self.assertEqual(aux.stride(), expected[1].stride())
        expected_shape = (n, m // group) if axis == 0 else (n // group, m)
        self.assertEqual(aux.shape, expected_shape)
        FileCheck().check("output_layout=flex_gemm_output_layout.TRANSPOSED").check_not(
            "extern_kernels.mm"
        ).run(code)
        self.assertLocalReduceAuxCode(code, group, axis=axis)


instantiate_device_type_tests(
    TestFlexGemmTransposedOutputDevice, globals(), only_for="cuda"
)


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmFastMathDevice(FlexGemmTestCase):
    @parametrize("dtype", (torch.float32, torch.float16))
    @parametrize("fast_math", (False, True))
    def test_mm_constant_division_keeps_reciprocal_in_range(
        self, device, dtype, fast_math
    ):
        # 1 / divisor overflows dtype, so a reciprocal multiply would turn 0 into NaN.
        divisor = 2.0**-20 if dtype == torch.float16 else 2.0**-128

        def epilogue_fn(acc):
            value = acc.float()
            if dtype == torch.float16:
                # Ordinary casts compute in fp32; inline asm keeps an fp16 value.
                value = inline_asm_elementwise(
                    value,
                    asm_str="cvt.rn.f16.f32 $0, $1;",
                    constraints="=h,f",
                    dtype=torch.float16,
                )
            return value / divisor

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "fast_math": fast_math},
            )

        a = torch.zeros(128, 64, device=device, dtype=torch.bfloat16)
        b = torch.ones(64, 128, device=device, dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        self.assertIn("flex_gemm_epilogue(", code)
        self.assertEqual(actual, torch.zeros_like(actual), atol=0, rtol=0)

    def test_mm_fast_math_kernel_option_controls_cutedsl_math(self, device):
        def epilogue_fn(acc):
            magnitude = acc.abs() + 1.0
            return (
                torch.tanh(acc)
                + torch.sigmoid(acc)
                + torch.exp(-acc.abs())
                + torch.log1p(acc.abs())
                + torch.sqrt(magnitude)
                + torch.rsqrt(magnitude)
            )

        def compile_with_fast_math(a, b, fast_math):
            def fn(a, b):
                return F.flex_mm(
                    a,
                    b,
                    epilogue_fn=epilogue_fn,
                    kernel_options={"backend": "QUACK", "fast_math": fast_math},
                )

            torch._dynamo.reset()
            return run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 128, device=device)
        fast_result, (fast_code,) = compile_with_fast_math(a, b, True)
        precise_result, (precise_code,) = compile_with_fast_math(a, b, False)
        expected = epilogue_fn(a.double() @ b.double())

        torch.testing.assert_close(fast_result.double(), expected, atol=0.2, rtol=0.02)
        torch.testing.assert_close(
            precise_result.double(), expected, atol=0.02, rtol=0.002
        )
        for op_name in ("tanh", "exp2", "log", "sqrt", "rsqrt"):
            self.assertIn(f"cute.math.{op_name}", fast_code)
        self.assertIn("fastmath=True", fast_code)
        self.assertNotIn("fastmath=True", precise_code)

    def test_mm_fast_math_sigmoid_uses_tanh_decomposition(self, device):
        def epilogue_fn(acc):
            return torch.sigmoid(acc)

        def compile_with_fast_math(a, b, fast_math):
            def fn(a, b):
                return F.flex_mm(
                    a,
                    b,
                    epilogue_fn=epilogue_fn,
                    kernel_options={"backend": "QUACK", "fast_math": fast_math},
                )

            torch._dynamo.reset()
            return run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 128, device=device)
        fast_result, (fast_code,) = compile_with_fast_math(a, b, True)
        precise_result, (precise_code,) = compile_with_fast_math(a, b, False)
        expected = epilogue_fn(a.double() @ b.double())

        torch.testing.assert_close(fast_result.double(), expected, atol=0.2, rtol=0.02)
        torch.testing.assert_close(
            precise_result.double(), expected, atol=0.02, rtol=0.002
        )
        self.assertIn("cute.math.tanh", fast_code)
        self.assertIn("fastmath=True", fast_code)
        self.assertNotIn("cute.math.exp2", fast_code)
        self.assertIn("cute.math.exp2", precise_code)
        self.assertNotIn("cute.math.tanh", precise_code)

    def test_mm_fast_math_silu_uses_tanh_decomposition(self, device):
        def epilogue_fn(acc):
            return torch.nn.functional.silu(acc)

        def compile_with_fast_math(a, b, fast_math):
            def fn(a, b):
                return F.flex_mm(
                    a,
                    b,
                    epilogue_fn=epilogue_fn,
                    kernel_options={"backend": "QUACK", "fast_math": fast_math},
                )

            torch._dynamo.reset()
            return run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 128, device=device)
        fast_result, (fast_code,) = compile_with_fast_math(a, b, True)
        precise_result, (precise_code,) = compile_with_fast_math(a, b, False)
        expected = epilogue_fn(a.double() @ b.double())

        torch.testing.assert_close(fast_result.double(), expected, atol=0.2, rtol=0.02)
        torch.testing.assert_close(
            precise_result.double(), expected, atol=0.02, rtol=0.002
        )
        self.assertIn("cute.math.tanh", fast_code)
        self.assertIn("fastmath=True", fast_code)
        self.assertNotIn("cute.math.exp2", fast_code)
        self.assertIn("cute.math.exp2", precise_code)
        self.assertNotIn("cute.math.tanh", precise_code)

    def test_mm_fast_math_gelu_none_uses_tanh_decomposition(self, device):
        def epilogue_fn(acc):
            return torch.nn.functional.gelu(acc, approximate="none")

        def compile_with_fast_math(a, b, fast_math):
            def fn(a, b):
                return F.flex_mm(
                    a,
                    b,
                    epilogue_fn=epilogue_fn,
                    kernel_options={"backend": "QUACK", "fast_math": fast_math},
                )

            torch._dynamo.reset()
            return run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 128, device=device)
        fast_result, (fast_code,) = compile_with_fast_math(a, b, True)
        precise_result, (precise_code,) = compile_with_fast_math(a, b, False)
        expected = epilogue_fn(a.double() @ b.double())

        torch.testing.assert_close(
            fast_result.double(), expected, atol=0.02, rtol=0.002
        )
        torch.testing.assert_close(
            precise_result.double(), expected, atol=0.02, rtol=0.002
        )
        self.assertIn("cute.math.tanh", fast_code)
        self.assertIn("fastmath=True", fast_code)
        self.assertNotIn("cute.math.erf", fast_code)
        self.assertIn("cute.math.erf", precise_code)
        self.assertNotIn("cute.math.tanh", precise_code)

    def test_mm_fast_math_gelu_tanh_preserves_requested_approximation(self, device):
        def epilogue_fn(acc):
            return torch.nn.functional.gelu(acc, approximate="tanh")

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "fast_math": True},
            )

        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 128, device=device)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected = epilogue_fn(a.double() @ b.double())

        torch.testing.assert_close(actual.double(), expected, atol=0.02, rtol=0.002)
        self.assertIn("cute.math.tanh", code)
        self.assertIn("fastmath=True", code)
        self.assertNotIn("cute.math.erf", code)


instantiate_device_type_tests(TestFlexGemmFastMathDevice, globals(), only_for="cuda")


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmGroupedMmDevice(FlexGemmTestCase):
    """MoE-forward ``F.grouped_mm`` through QuACK's varlen-M path."""

    K, N = 256, 384

    def groupedReference(self, x, w_t, offs, epilogue_fn):
        """Per-group fp64 GEMM plus epilogue over the rows ``offs`` covers."""
        starts = [0, *offs.tolist()]
        acc = torch.cat(
            [
                x[start:end].double() @ w_t[group].double()
                for group, (start, end) in enumerate(itertools.pairwise(starts))
            ]
        )
        return epilogue_fn(acc)

    def assertGroupedMmMatches(self, actual, x, w_t, offs, epilogue_fn):
        valid = offs[-1].item()
        expected = self.groupedReference(x, w_t, offs, epilogue_fn)
        eager = epilogue_fn(F.grouped_mm(x, w_t, offs=offs))[:valid]
        self.assertEqual(actual.shape, (x.shape[0], self.N))
        self.assertEqual(actual.dtype, eager.dtype)
        self.assertTrue(actual[:valid].isfinite().all())
        self.assertMatchesLowPrecisionEager(actual[:valid], eager, expected, self.K)

    def assertGroupedMmQuackCode(self, code):
        self.assertIn("flex_gemm_epilogue", code)
        self.assertIn("cu_seqlens_m=", code)
        self.assertNotIn("extern_kernels._grouped_mm(", code)

    @parametrize(
        "case",
        (
            # An empty group and groups that are not tile multiples.
            ("ragged", (200, 0, 130, 182), None),
            # Rows past offs[-1] are ignored by both grouped_mm and QuACK.
            ("tail_rows", (256, 96, 0, 32), 512),
        ),
        name_fn=lambda case: case[0],
    )
    def test_grouped_mm_silu_matches_reference(self, device, case):
        _, seqlens, total_m = case
        x, w_t, offs = self.makeGroupedMm(seqlens, device, total_m=total_m)

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=F.silu,
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), x, w_t, offs
        )

        self.assertGroupedMmQuackCode(code)
        self.assertGroupedMmMatches(actual, x, w_t, offs, F.silu)

    def test_grouped_mm_chunked_glu_saves_pre_activation(self, device):
        x, w_t, offs = self.makeGroupedMm((201, 0, 129, 182), device, total_m=640)

        def epilogue_fn(acc):
            gate, up = acc.float().chunk(2, dim=-1)
            return (F.silu(gate) * up).to(acc.dtype), acc

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, fullgraph=True), x, w_t, offs
        )
        self.assertGroupedMmQuackCode(code)
        self.assertIsNone(re.search(r"'\*(bf16|fp16|fp32)'", code))
        eager = epilogue_fn(F.grouped_mm(x, w_t, offs=offs))
        reference = self.groupedReference(x, w_t, offs, epilogue_fn)
        valid = offs[-1].item()
        for result, low_precision, high_precision in zip(
            actual, eager, reference, strict=True
        ):
            self.assertEqual(result.shape, low_precision.shape)
            self.assertEqual(result.dtype, low_precision.dtype)
            self.assertTrue(result[:valid].isfinite().all())
            self.assertMatchesLowPrecisionEager(
                result[:valid], low_precision[:valid], high_precision, self.K
            )
            self.assertWorstElementMatchesLowPrecisionEager(
                result[:valid], low_precision[:valid], high_precision, self.K
            )

    @parametrize("layout", ("chunked", "interleaved"))
    def test_grouped_mm_strided_tile_captures_match_reference(self, device, layout):
        # Both lanes of a saved [M, 2N] tensor: chunked views have a unit inner
        # stride and load in place; interleaved views have no unit-stride dim, so
        # QuACK's TMA tile load cannot read them and lowering must copy them.
        x, w_t, offs = self.makeGroupedMm((201, 0, 129, 182), device)
        h = torch.randn(x.shape[0], 2 * self.N, device=device, dtype=torch.bfloat16)
        if layout == "chunked":
            gate, up = h.chunk(2, dim=-1)
        else:
            gate, up = h.view(x.shape[0], self.N, 2).unbind(-1)

        def epilogue_fn(acc):
            return (acc * gate + up).to(acc.dtype)

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), x, w_t, offs
        )

        self.assertGroupedMmQuackCode(code)
        self.assertEqual(
            re.search(r"'\*(bf16|fp16|fp32)'", code) is not None,
            layout == "interleaved",
        )
        self.assertGroupedMmMatches(actual, x, w_t, offs, epilogue_fn)

    @parametrize("layout", ("chunked", "interleaved"))
    @parametrize("chunked_output", (False, True))
    def test_grouped_mm_vjp_epilogue_writes_packed_grads(
        self, device, layout, chunked_output
    ):
        # MoE GLU backward in one kernel: dact = dy @ w2[e], then the epilogue
        # applies torch.func.vjp of the GLU to tiles of the saved h, writes the
        # packed dh (interleaved or chunked), and stores the per-token score-gradient
        # partials (dact * act) summed over N groups. Chunked gate/up views of h
        # load in place, and an interleaved h split inside the epilogue loads
        # both lanes in place.
        x, w_t, offs = self.makeGroupedMm((201, 0, 129, 182), device, total_m=640)
        h = torch.randn(x.shape[0], 2 * self.N, device=device, dtype=torch.bfloat16)
        chunked_lanes = h.chunk(2, dim=-1)

        def glu(gate, up):
            return F.silu(gate) * up

        def epilogue_fn(acc):
            rows = acc.shape[0]
            gate, up = (
                chunked_lanes
                if layout == "chunked"
                else h[:rows].view(rows, self.N, 2).unbind(-1)
            )
            act, glu_vjp = torch.func.vjp(glu, gate[:rows].float(), up[:rows].float())
            d_gate, d_up = glu_vjp(acc.float())
            dh = (
                torch.cat([d_gate, d_up], dim=-1)
                if chunked_output
                else torch.stack([d_gate, d_up], dim=-1).view(rows, 2 * self.N)
            )
            return dh.to(acc.dtype), (acc.float() * act).view(rows, -1, 32).sum(-1)

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), x, w_t, offs
        )

        self.assertGroupedMmQuackCode(code)
        # Only the GEMM kernel touches h and dh: a capture copy or a separate
        # interleaving pass would add a Triton kernel over floating-point data.
        self.assertIsNone(re.search(r"'\*(bf16|fp16|fp32)'", code))
        eager = epilogue_fn(F.grouped_mm(x, w_t, offs=offs))
        reference = self.groupedReference(x, w_t, offs, epilogue_fn)
        valid = offs[-1].item()
        for result, low_precision, high_precision in zip(
            actual, eager, reference, strict=True
        ):
            self.assertEqual(result.shape, low_precision.shape)
            self.assertEqual(result.dtype, low_precision.dtype)
            self.assertTrue(result[:valid].isfinite().all())
            self.assertMatchesLowPrecisionEager(
                result[:valid], low_precision[:valid], high_precision, self.K
            )
            self.assertWorstElementMatchesLowPrecisionEager(
                result[:valid], low_precision[:valid], high_precision, self.K
            )

    @parametrize("capture_dtype", (torch.float32, torch.bfloat16, torch.float16))
    def test_grouped_mm_captures_and_aux_match_reference(self, device, capture_dtype):
        x, w_t, offs = self.makeGroupedMm((201, 0, 129, 182), device)
        bias = torch.randn(self.N, device=device, dtype=capture_dtype)
        scale = torch.rand(x.shape[0], device=device, dtype=capture_dtype) + 0.5
        gain = torch.tensor(1.5, device=device, dtype=capture_dtype)

        def epilogue_fn(acc):
            shifted = acc * scale[:, None] + bias[None, :]
            return (F.gelu(shifted) * gain).to(acc.dtype), shifted

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "autotune": capture_dtype is torch.float16,
                },
            )

        with (
            self.limitEpiModAutotune(),
            mock.patch.object(
                lowering,
                "flex_gemm_quack_configs",
                wraps=lowering.flex_gemm_quack_configs,
            ) as select_configs,
        ):
            (actual, aux), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), x, w_t, offs
            )

        self.assertTrue(select_configs.called)
        for call in select_configs.call_args_list:
            config, _, epilogue_inputs = call.args
            column_dtypes = [
                node.get_dtype()
                for kind, node in zip(
                    config.epilogue_arg_kinds, epilogue_inputs, strict=True
                )
                if kind == "col"
            ]
            self.assertEqual(column_dtypes, [capture_dtype])
        self.assertGroupedMmQuackCode(code)
        for kind in ("'row'", "'col'", "'scalar'"):
            self.assertIn(kind, code)
        self.assertIn("aux_outs=(", code)
        self.assertGroupedMmMatches(
            actual, x, w_t, offs, lambda acc: epilogue_fn(acc)[0]
        )
        self.assertGroupedMmMatches(aux, x, w_t, offs, lambda acc: epilogue_fn(acc)[1])

    @parametrize(
        "total_m", (None, 640), name_fn=lambda m: "ragged" if m is None else "tail_rows"
    )
    def test_grouped_mm_full_tile_captures_match_reference(self, device, total_m):
        # SwiGLU-backward shape: gate/up are row-strided halves of one [T, 2N] tensor.
        x, w_t, offs = self.makeGroupedMm((201, 0, 129, 182), device, total_m=total_m)
        h = torch.randn(x.shape[0], 2 * self.N, device=device, dtype=torch.bfloat16)
        gate, up = h[:, : self.N], h[:, self.N :]

        def epilogue_fn(acc):
            # References only see the rows offs covers; the kernel slice is a no-op.
            g, u = gate[: acc.shape[0]].float(), up[: acc.shape[0]].float()
            sig = torch.sigmoid(g)
            d_gate = acc * u * sig * (1 + g * (1 - sig))
            return d_gate.bfloat16(), (acc * g * sig).bfloat16()

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        outputs = torch.compile(fn, backend="inductor", fullgraph=True)(x, w_t, offs)

        for index, actual in enumerate(outputs):
            self.assertGroupedMmMatches(
                actual, x, w_t, offs, lambda acc: epilogue_fn(acc)[index]
            )

    def test_grouped_mm_tuned_matches_reference(self, device):
        x, w_t, offs = self.makeGroupedMm((200, 0, 130, 182), device)

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=lambda acc: acc.relu(),
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        with self.limitEpiModAutotune():
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), x, w_t, offs
            )

        self.assertGroupedMmQuackCode(code)
        self.assertIn("config=", code)
        self.assertGroupedMmMatches(actual, x, w_t, offs, torch.relu)

    def assertGroupedSwigluMatches(self, actual, x, w1, w3, offs):
        """Compare against eager two-GEMM SwiGLU and a per-group fp64 reference."""
        import torch.nn.functional as F

        valid = offs[-1].item()
        starts = [0, *offs.tolist()]
        expected = torch.cat(
            [
                F.silu(x[s:e].double() @ w1[g].double().mT)
                * (x[s:e].double() @ w3[g].double().mT)
                for g, (s, e) in enumerate(itertools.pairwise(starts))
            ]
        )
        eager = F.silu(F.grouped_mm(x, w1.mT, offs=offs)) * F.grouped_mm(
            x, w3.mT, offs=offs
        )
        self.assertEqual(actual.shape, (x.shape[0], w1.shape[1]))
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertTrue(actual[:valid].isfinite().all())
        self.assertMatchesLowPrecisionEager(
            actual[:valid], eager[:valid], expected, self.K
        )

    @parametrize(
        "case",
        (
            ("interleaved_e8", "interleaved", 8, False),
            ("interleaved_e64", "interleaved", 64, False),
            ("chunked_e8", "chunked", 8, False),
            ("chunked_e64", "chunked", 64, False),
            ("interleaved_e8_tuned", "interleaved", 8, True),
        ),
        name_fn=lambda case: case[0],
    )
    def test_grouped_mm_swiglu_matches_reference(self, device, case):
        """MoE expert FFN SwiGLU as one grouped GEMM with the dense SwiGLU epilogues."""
        import torch.nn.functional as F

        _, spelling, experts, autotune = case
        hidden = 96
        if autotune:
            seqlens = (200, 0, 130, 182, 64, 0, 33, 95)
        else:
            # Ragged groups with two empty ones and non-tile-multiple sizes.
            seqlens = [(37 * (g + 1)) % 200 for g in range(experts)]
            seqlens[1] = seqlens[experts // 2] = 0
        offs = torch.tensor(seqlens, device=device).cumsum(0).to(torch.int32)
        total_m = sum(seqlens)
        x = self.makeTensor(total_m, self.K, device=device)
        w1 = self.makeTensor(experts, hidden, self.K, device=device)
        w3 = self.makeTensor(experts, hidden, self.K, device=device)
        if spelling == "interleaved":
            # torchtitan's [E, out, in] weights: rows gate0, up0, gate1, up1, ...
            w13 = torch.stack([w1, w3], dim=2).reshape(experts, 2 * hidden, self.K)

            def epilogue_fn(acc):
                lanes = acc.float().view(total_m, -1, 2)
                return (F.silu(lanes[..., 0]) * lanes[..., 1]).to(acc.dtype)

        else:
            # Rows [w1; w3]; the transpose below gives the column-major B the
            # chunked layout requires.
            w13 = torch.cat([w1, w3], dim=1)

            def epilogue_fn(acc):
                gate, up = acc.float().chunk(2, dim=-1)
                return (F.silu(gate) * up).to(acc.dtype)

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": autotune},
            )

        tune_context = (
            self.limitEpiModAutotune() if autotune else contextlib.nullcontext()
        )
        with tune_context:
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True),
                x,
                w13.transpose(-2, -1),
                offs,
            )

        self.assertGroupedMmQuackCode(code)
        if autotune:
            self.assertIn("config=", code)
        self.assertIn(
            f"FlexGemmOutputContraction(group=2, chunked={spelling == 'chunked'})",
            code,
        )
        self.assertGroupedSwigluMatches(actual, x, w1, w3, offs)

    @parametrize(
        "case",
        (
            # A larger group spanning several epilogue fragments with rows past
            # offs[-1], and a max combine over ragged and empty groups.
            ("sum128_tail", (256, 96, 0, 32), 512, 128, "sum"),
            ("amax16_ragged", (37, 0, 1, 300, 0, 127), None, 16, "amax"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_grouped_mm_stored_n_group_reduction_matches_reference(self, device, case):
        # Varlen-M tiles never share a row across experts, so a per-row N-group
        # reduction is group-safe; the compressed store offsets rows by cu_seqlens.
        _, seqlens, total_m, group, reduction = case
        x, w_t, offs = self.makeGroupedMm(seqlens, device, total_m=total_m)
        if reduction == "amax":
            # Negative values: a zero mistaken for the max identity would show.
            x.abs_()
            w_t.abs_().neg_()

        def epilogue_fn(acc):
            grouped = acc.float().view(acc.shape[0], -1, group)
            return acc.relu(), getattr(grouped, reduction)(-1)

        def fn(x, w_t, offs):
            return F.flex_grouped_mm(
                x,
                w_t,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        (main, partials), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), x, w_t, offs
        )

        self.assertGroupedMmQuackCode(code)
        self.assertGroupedMmMatches(main, x, w_t, offs, lambda acc: epilogue_fn(acc)[0])
        _, reference = self.groupedReference(x, w_t, offs, epilogue_fn)
        _, eager = epilogue_fn(F.grouped_mm(x, w_t, offs=offs))
        # Like the main output, partial rows past offs[-1] are never written.
        valid = offs[-1].item()
        self.assertEqual(partials.shape, (x.shape[0], self.N // group))
        self.assertTrue(partials[:valid].isfinite().all())
        self.assertMatchesLowPrecisionEager(
            partials[:valid], eager[:valid], reference, self.K
        )
        self.assertWorstElementMatchesLowPrecisionEager(
            partials[:valid], eager[:valid], reference, self.K
        )


instantiate_device_type_tests(TestFlexGemmGroupedMmDevice, globals(), only_for="cuda")


@skipIfNoCuteDSL
@unittest.skipIf(
    not SM100OrLater or SM120OrLater,
    "QuACK block-scaled GEMM requires SM100/SM110",
)
class TestFlexGemmScaledGroupedMmDevice(FlexGemmTestCase):
    """MXFP8 ``F.scaled_grouped_mm`` through QuACK's block-scaled varlen-M path."""

    K, N = 256, 384

    def makeScaledGroupedMm(self, seqlens, device, *, total_m=None, scale_rows=None):
        """Quantize MoE-forward operands to MXFP8 with public per-group blocked scales.

        Rows span 2**-6..2**6 so the E8M0 block scales vary across and within
        groups. ``scale_rows`` pads A's scale buffer with unused trailing rows.
        Returns the public operands and their fp64 dequantized values.
        """
        offs = torch.tensor(seqlens, device=device).cumsum(0).to(torch.int32)
        total_m = total_m or sum(seqlens)
        row_gain = torch.exp2(torch.randint(-6, 7, (total_m, 1), device=device))
        x = torch.randn(total_m, self.K, device=device) * row_gain
        w = torch.randn(len(seqlens), self.N, self.K, device=device) / self.K
        x_scale, x_q = to_mxfp(x)
        w_scale, w_q = to_mxfp(w)
        bounds = [0, *offs.tolist()]
        blocks = [
            to_blocked_reference(x_scale[start:end])
            for start, end in itertools.pairwise(bounds)
            if end > start
        ]
        scale_a = (torch.cat(blocks) if blocks else x_scale.new_empty(0)).view(
            -1, self.K // 32
        )
        if scale_rows is not None:
            padding = scale_a.new_zeros(scale_rows - scale_a.shape[0], self.K // 32)
            scale_a = torch.cat([scale_a, padding])
        scale_b = torch.stack([to_blocked_reference(scale) for scale in w_scale])

        def dequantize(q, scale):
            return q.double() * scale.double().repeat_interleave(32, -1)

        return (
            x_q,
            w_q.transpose(-2, -1),
            scale_a,
            scale_b,
            offs,
            dequantize(x_q, x_scale),
            dequantize(w_q, w_scale).transpose(-2, -1),
        )

    def scaledGroupedMm(self, epilogue_fn, kernel_options=None):
        def fn(a, b, scale_a, scale_b, offs):
            return F.flex_scaled_grouped_mm(
                a,
                b,
                scale_a,
                F.ScalingType.BlockWise1x32,
                scale_b,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.SWIZZLE_32_4_4,
                F.SwizzleType.SWIZZLE_32_4_4,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options=kernel_options or {"backend": "QUACK"},
            )

        return fn

    def assertScaledGroupedMmMatches(self, actual, a_dq, b_dq, offs, epilogue_fn):
        """Compare each group's rows with a dequantized fp64 reference.

        The low-precision baseline rounds the reference GEMM to bf16 before the
        epilogue, as eager ``F.scaled_grouped_mm`` does. Groups are compared
        separately so a wrong small group is not averaged away.
        """
        starts = [0, *offs.tolist()]
        valid = starts[-1]
        # Rows past offs[-1] stay zero; only valid rows are compared.
        acc = a_dq.new_zeros(a_dq.shape[0], self.N)
        for group, (start, end) in enumerate(itertools.pairwise(starts)):
            acc[start:end] = a_dq[start:end] @ b_dq[group]
        self.assertEqual(actual.shape, acc.shape)
        self.assertTrue(actual[:valid].isfinite().all())
        low_precision_expected = epilogue_fn(acc.bfloat16())
        high_precision_expected = epilogue_fn(acc)
        for start, end in itertools.pairwise(starts):
            if start < end:
                self.assertMatchesLowPrecisionEager(
                    actual[start:end],
                    low_precision_expected[start:end],
                    high_precision_expected[start:end],
                    self.K,
                )

    @parametrize(
        "case",
        (
            # Empty and non-tile-multiple groups.
            ("ragged", (200, 0, 130, 182), None),
            # Tile-multiple groups, where every later public group start differs
            # from QuACK's offsets-padded one.
            ("tile_multiples", (128, 256, 0, 128), None),
            # Leading empty groups, a tiny group, and rows past offs[-1].
            ("leading_empty_tail_rows", (0, 0, 300, 5), 384),
            ("one_short_group", (64,), None),
            # More than 8 groups, so Inductor keeps the group reductions as
            # reductions instead of unrolling them.
            ("twelve_groups", (1, 3, 17, 129, 0, 255, 64, 2, 0, 128, 300, 77), None),
        ),
        name_fn=lambda case: case[0],
    )
    def test_scaled_grouped_mm_matches_reference(self, device, case):
        _, seqlens, total_m = case
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            seqlens, device, total_m=total_m
        )
        bias = torch.randn(self.N, device=device, dtype=torch.bfloat16)
        row_scale = torch.rand(a.shape[0], device=device, dtype=torch.bfloat16) + 0.5

        def epilogue_fn(acc):
            shifted = acc * row_scale[:, None].to(acc.dtype) + bias.to(acc.dtype)
            return F.silu(shifted), shifted

        fn = self.scaledGroupedMm(epilogue_fn)
        inputs = (a, b, scale_a, scale_b, offs)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), *inputs
        )

        self.assertIn("blockscaled_format='mxfp8_e4m3'", code)
        self.assertIn("cu_seqlens_m=", code)
        self.assertIn("aux_outs=(", code)
        self.assertNotIn("_scaled_grouped_mm_v2", code)
        # Aligned input scales feed the relayout in place, without an E8M0 copy.
        self.assertNotRegex(code, r"empty_strided_cuda\(.*float8_e8m0fnu")
        self.assertNotIn("aten.clone.default", code)
        for output, index in ((actual, 0), (aux, 1)):
            self.assertEqual(output.dtype, torch.bfloat16)
            self.assertScaledGroupedMmMatches(
                output, a_dq, b_dq, offs, lambda acc: epilogue_fn(acc)[index]
            )
        if PLATFORM_SUPPORTS_MXFP8_GROUPED_GEMM:
            valid = offs[-1].item()
            eager, eager_aux = fn(*inputs)
            self.assertEqual(actual[:valid], eager[:valid], rtol=0.02, atol=0.2)
            self.assertEqual(aux[:valid], eager_aux[:valid], rtol=0.02, atol=0.2)

    def test_scaled_grouped_mm_reads_offs_at_runtime(self, device):
        # The scale gather depends on offs, so one compiled graph must follow
        # changing group sizes; the A scale buffer keeps a fixed upper-bound size.
        from torch._dynamo.testing import CompileCounterWithBackend

        total_m, groups = 512, 4
        scale_rows = (math.ceil(total_m / 128) + groups - 1) * 128
        counter = CompileCounterWithBackend("inductor")
        fn = self.scaledGroupedMm(F.relu, {"backend": "QUACK", "autotune": True})
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        with self.limitEpiModAutotune():
            for seqlens in ((128, 128, 128, 128), (1, 300, 0, 211), (0, 0, 0, 512)):
                a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
                    seqlens, device, scale_rows=scale_rows
                )
                actual = compiled(a, b, scale_a, scale_b, offs)
                self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)
        self.assertEqual(counter.frame_count, 1)

    def test_scaled_grouped_mm_k_not_multiple_of_512(self, device):
        # K=384 gives 1536-byte blocked scale tiles (3 atoms), which are not a
        # power of two.
        self.K = 384
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        compiled = torch.compile(self.scaledGroupedMm(F.relu), fullgraph=True)
        actual = compiled(a, b, scale_a, scale_b, offs)
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)

    def test_scaled_grouped_mm_interleaved_swiglu(self, device):
        # MoE up-projection with gate/up weight columns interleaved: the epilogue
        # contracts lane pairs, so the output has N // 2 columns.
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )

        def swiglu(acc):
            lanes = acc.float().unflatten(-1, (-1, 2))
            return (F.silu(lanes[..., 0]) * lanes[..., 1]).to(acc.dtype)

        actual, (code,) = run_and_get_code(
            torch.compile(self.scaledGroupedMm(swiglu), fullgraph=True),
            a,
            b,
            scale_a,
            scale_b,
            offs,
        )
        self.assertIn("OutputContraction(group=2", code)
        self.assertEqual(actual.shape, (a.shape[0], self.N // 2))
        valid = offs[-1].item()
        starts = [0, *offs.tolist()]
        acc = a_dq.new_zeros(a_dq.shape[0], self.N)
        for group, (start, end) in enumerate(itertools.pairwise(starts)):
            acc[start:end] = a_dq[start:end] @ b_dq[group]
        self.assertTrue(actual[:valid].isfinite().all())
        self.assertMatchesLowPrecisionEager(
            actual[:valid],
            swiglu(acc.bfloat16())[:valid],
            swiglu(acc)[:valid],
            self.K,
        )

    def test_scaled_grouped_mm_rejects_chunked_swiglu(self, device):
        # Block-scaled GEMMs cannot store chunked (gate | up halves) contractions yet.
        a, b, scale_a, scale_b, offs, _, _ = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )

        def swiglu(acc):
            gate, up = acc.float().chunk(2, dim=-1)
            return (F.silu(gate) * up).to(acc.dtype)

        with self.assertRaisesRegex(
            InductorError,
            "block-scaled GEMMs do not yet support chunked output contractions",
        ):
            torch.compile(self.scaledGroupedMm(swiglu), fullgraph=True)(
                a, b, scale_a, scale_b, offs
            )

    def test_scaled_grouped_mm_zero_tokens(self, device):
        # An expert-parallel rank can receive no tokens: M=0 with an empty
        # A scale must still compile and produce an empty output.
        a, b, scale_a, scale_b, offs, _, _ = self.makeScaledGroupedMm(
            (0, 0, 0, 0), device
        )
        self.assertEqual(scale_a.shape[0], 0)
        compiled = torch.compile(self.scaledGroupedMm(F.relu), fullgraph=True)
        actual = compiled(a, b, scale_a, scale_b, offs)
        self.assertEqual(actual.shape, (0, self.N))

    def test_scaled_grouped_mm_strided_scale(self, device):
        # The relayout kernel indexes raw bytes, so a column-major scale_a must
        # be read in logical row-major blocked order.
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        scale_a = scale_a.t().contiguous().t()
        compiled = torch.compile(self.scaledGroupedMm(F.relu), fullgraph=True)
        actual = compiled(a, b, scale_a, scale_b, offs)
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)

    def test_scaled_grouped_mm_casts_a_in_graph(self, device):
        # Eager's cast keeps the strides of x, so x.to(fp8).t() is K-major, but
        # Inductor realizes the cast's output in its own layout unless asked.
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        # fp8 values are exact in bfloat16.
        x = a.to(torch.bfloat16).t()
        fn = self.scaledGroupedMm(F.relu)
        actual = torch.compile(
            lambda x, b, scale_a, scale_b, offs: fn(
                x.to(torch.float8_e4m3fn).t(), b, scale_a, scale_b, offs
            ),
            fullgraph=True,
        )(x, b, scale_a, scale_b, offs)
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)

    @parametrize("in_graph", (False, True))
    def test_scaled_grouped_mm_unaligned_scale(self, device, in_graph):
        # Byte-wide scales may start at any byte. The relayout copies 4-byte
        # words, so the lowering must copy a scale that starts 2 bytes in, both
        # as a graph input and as an in-graph slice.
        self.K = 128
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        raw = scale_a.view(torch.uint8).flatten()
        padded = torch.cat([raw.new_zeros(2), raw])

        def unaligned(padded):
            return padded[2:].view(scale_a.shape).view(torch.float8_e8m0fnu)

        fn = self.scaledGroupedMm(F.relu)
        if in_graph:
            compiled = torch.compile(
                lambda a, b, padded, scale_b, offs: fn(
                    a, b, unaligned(padded), scale_b, offs
                ),
                fullgraph=True,
            )
            actual = compiled(a, b, padded, scale_b, offs)
        else:
            actual = torch.compile(fn, fullgraph=True)(
                a, b, unaligned(padded), scale_b, offs
            )
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)

    @inductor_config.patch(reorder_for_locality=False)
    def test_scaled_grouped_mm_scale_inside_concat(self, device):
        # A scale lowered after a cat that consumes it is computed into the cat's
        # buffer, here 2 bytes in, while its own layout reports offset 0.
        self.K = 128
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        fn = self.scaledGroupedMm(F.relu)

        def gemm_and_cat(a, b, masked, scale_b, offs):
            raw = masked ^ 0x5A
            packed = torch.cat([raw.new_zeros(2), raw])
            scale = raw.view(scale_a.shape).view(torch.float8_e8m0fnu)
            return fn(a, b, scale, scale_b, offs), packed

        raw = scale_a.view(torch.uint8).flatten()
        actual, packed = torch.compile(gemm_and_cat, fullgraph=True)(
            a, b, raw ^ 0x5A, scale_b, offs
        )
        self.assertEqual(packed[2:], raw)
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)

    @parametrize("producer", ("extern", "extern_then_pointwise", "pointwise"))
    def test_scaled_grouped_mm_computed_scale(self, device, producer):
        # An extern kernel can return a fresh scale that starts 2 bytes into its
        # own allocation. Neither a copy of that scale nor a scale computed from
        # it may be computed in place over it, while a scale computed from inputs
        # is read in place.
        self.K = 128
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        lib = self.enterContext(
            torch.library._scoped_library("flex_gemm_test", "FRAGMENT")
        )
        lib.define("offset_copy(Tensor x) -> Tensor")

        def offset_copy(x):
            out = x.view(torch.uint8).new_empty(x.numel() + 2)[2:]
            return out.copy_(x.view(torch.uint8).flatten()).view(x.dtype).view(x.shape)

        lib.impl("offset_copy", offset_copy, "CompositeExplicitAutograd")
        lib._register_fake("offset_copy", offset_copy)

        def make_scale(scale_a, keep):
            # Triton computes E8M0 through its bits; keep selects every value.
            if producer == "pointwise":
                bits = torch.where(keep, scale_a.view(torch.uint8), 0)
                return bits.view(torch.float8_e8m0fnu)
            scale = torch.ops.flex_gemm_test.offset_copy(scale_a)
            if producer == "extern_then_pointwise":
                bits = torch.where(
                    keep, scale.view(torch.uint8), scale_a.view(torch.uint8)
                )
                scale = bits.view(torch.float8_e8m0fnu)
            return scale

        fn = self.scaledGroupedMm(F.relu)
        actual, (code,) = run_and_get_code(
            torch.compile(
                lambda a, b, scale_a, scale_b, offs, keep: fn(
                    a, b, make_scale(scale_a, keep), scale_b, offs
                ),
                fullgraph=True,
            ),
            a,
            b,
            scale_a,
            scale_b,
            offs,
            torch.ones_like(scale_a, dtype=torch.bool),
        )
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)
        if producer == "pointwise":
            self.assertNotIn("aten.clone.default", code)

    @parametrize("row_padding", (0, 128))
    @inductor_config.patch(freezing=True)
    def test_scaled_grouped_mm_frozen_unaligned_scale(self, device, row_padding):
        # Freezing turns a module's scale into a constant that keeps its storage
        # offset, here 2 bytes, while the constant's IR layout reports offset 0.
        # Padded rows also make the scale non-contiguous, so it needs a copy.
        self.K = 4096
        a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
            (200, 0, 130, 182), device
        )
        rows, cols = scale_a.shape
        storage = scale_a.new_zeros(2 + rows * (cols + row_padding)).view(torch.uint8)
        unaligned = storage[2:].view(rows, cols + row_padding)[:, :cols]
        unaligned.copy_(scale_a.view(torch.uint8))
        fn = self.scaledGroupedMm(F.relu)

        class Experts(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("scale_a", unaligned.view(torch.float8_e8m0fnu))

            def forward(self, a, b, scale_b, offs):
                return fn(a, b, self.scale_a, scale_b, offs)

        with torch.no_grad():
            actual = torch.compile(Experts(), fullgraph=True)(a, b, scale_b, offs)
        self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)

    def test_scaled_grouped_mm_dynamic_total_m(self, device):
        # MoE token counts vary per step; the scale relayout must not need a
        # static tile count. Eager only requires scale_a rows >= the packed
        # tiles, so the second call adds rows that are not a whole tile.
        from torch._dynamo.testing import CompileCounterWithBackend

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            self.scaledGroupedMm(F.relu), backend=counter, fullgraph=True
        )
        for index, (seqlens, extra_scale_rows) in enumerate(
            (((200, 0, 130, 182), 0), ((77, 301, 5, 0), 7))
        ):
            a, b, scale_a, scale_b, offs, a_dq, b_dq = self.makeScaledGroupedMm(
                seqlens, device
            )
            scale_a = torch.cat(
                [scale_a, scale_a.new_zeros(extra_scale_rows, scale_a.shape[1])]
            )
            if index == 0:
                torch._dynamo.mark_dynamic(a, 0)
                torch._dynamo.mark_dynamic(scale_a, 0)
            actual = compiled(a, b, scale_a, scale_b, offs)
            self.assertScaledGroupedMmMatches(actual, a_dq, b_dq, offs, F.relu)
        self.assertEqual(counter.frame_count, 1)


instantiate_device_type_tests(
    TestFlexGemmScaledGroupedMmDevice, globals(), only_for="cuda"
)


@skipIfNoCuteDSL
@unittest.skipIf(
    not SM90OrLater or SM120OrLater,
    "QuACK fp8 varlen-M GEMM is validated on SM90, SM100, and SM110",
)
class TestFlexGemmFp8ScaledGroupedMmDevice(FlexGemmTestCase):
    """TensorWise and RowWise ``F.scaled_grouped_mm`` through QuACK's plain fp8
    varlen-M GEMM, with the scales applied to the accumulator in the epilogue."""

    K, N = 256, 384
    # Leading and middle empty groups check that each tile reads its own
    # group's scales.
    SEQLENS = (0, 200, 130, 0, 182)

    def setUp(self):
        super().setUp()
        if torch.cuda.get_device_capability()[0] == 9:
            # Hopper fp8 MMA keeps about 14 accumulator mantissa bits (DeepSeek-V3
            # technical report, section 3.3.2).
            self.accumulator_eps = 2.0**-14

    def makeScaledGroupedMm(self, seqlens, device, recipe, scale_shapes=None):
        """Return fp8 operands, float32 scales, offs, and the fp64 scaled GEMM.

        RowWise scales are [total_M] and [groups, N]; ``scale_shapes`` gives
        the TensorWise shapes: () or (1,) for one shared value, (groups,) for
        one value per group.
        """
        groups, total_m = len(seqlens), sum(seqlens)
        offs = torch.tensor(seqlens, device=device).cumsum(0).to(torch.int32)
        a = (torch.randn(total_m, self.K, device=device) * 4).to(torch.float8_e4m3fn)
        b = (torch.randn(groups, self.N, self.K, device=device) * 4).to(
            torch.float8_e4m3fn
        )
        b = b.mT
        if recipe is F.ScalingType.RowWise:
            scale_shapes = ((total_m,), (groups, self.N))
        scale_a, scale_b = (
            torch.rand(shape, device=device) + 0.5 for shape in scale_shapes
        )
        acc = torch.zeros(total_m, self.N, device=device, dtype=torch.float64)
        for group, (start, end) in enumerate(itertools.pairwise([0, *offs.tolist()])):
            if recipe is F.ScalingType.RowWise:
                group_scales = scale_a[start:end, None], scale_b[group]
            else:
                # A one-element scale is shared; a [groups] scale is per group.
                group_scales = (
                    scale_a.flatten()[group % scale_a.numel()],
                    scale_b.flatten()[group % scale_b.numel()],
                )
            acc[start:end] = (a[start:end].double() @ b[group].double()) * math.prod(
                scale.double() for scale in group_scales
            )
        return a, b, scale_a, scale_b, offs, acc

    def scaledGroupedMm(self, recipe, epilogue_fn, **kwargs):
        def fn(a, b, scale_a, scale_b, offs):
            return F.flex_scaled_grouped_mm(
                a,
                b,
                scale_a,
                recipe,
                scale_b,
                recipe,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
                **kwargs,
            )

        return fn

    @parametrize(
        "case",
        (
            ("tensorwise_shared", F.ScalingType.TensorWise, ((), (1,))),
            ("tensorwise_per_group", F.ScalingType.TensorWise, ((5,), (5,))),
            ("tensorwise_mixed", F.ScalingType.TensorWise, ((), (5,))),
            ("rowwise", F.ScalingType.RowWise, None),
        ),
        name_fn=lambda case: case[0],
    )
    def test_matches_reference(self, device, case):
        _, recipe, scale_shapes = case
        a, b, scale_a, scale_b, offs, acc = self.makeScaledGroupedMm(
            self.SEQLENS, device, recipe, scale_shapes
        )
        # Sized like the accumulator so a dropped bias fails the comparison.
        bias = (torch.randn(self.N, device=device) * acc.abs().mean()).bfloat16()
        row_scale = torch.rand(a.shape[0], device=device, dtype=torch.bfloat16) + 0.5

        def epilogue_fn(acc):
            shifted = acc * row_scale[:, None].to(acc.dtype) + bias.to(acc.dtype)
            return F.silu(shifted), shifted

        (actual, aux), (code,) = run_and_get_code(
            torch.compile(self.scaledGroupedMm(recipe, epilogue_fn), fullgraph=True),
            a,
            b,
            scale_a,
            scale_b,
            offs,
        )

        # The plain fp8 varlen-M kernel ran, not the block-scaled one.
        self.assertNotIn("blockscaled_format", code)
        self.assertIn("cu_seqlens_m=", code)
        for output, index in ((actual, 0), (aux, 1)):
            self.assertEqual(output.dtype, torch.bfloat16)
            self.assertTrue(output.isfinite().all())
            self.assertMatchesLowPrecisionEager(
                output,
                epilogue_fn(acc.bfloat16())[index],
                epilogue_fn(acc)[index],
                self.K,
            )

    def test_rowwise_interleaved_swiglu(self, device):
        # RowWise B scales index physical GEMM columns, so unlike [1, N] row
        # captures they must not be widened to the contracted N // 2 lanes.
        a, b, scale_a, scale_b, offs, acc = self.makeScaledGroupedMm(
            self.SEQLENS, device, F.ScalingType.RowWise
        )

        def swiglu(acc):
            lanes = acc.float().view(acc.shape[0], -1, 2)
            return (F.silu(lanes[..., 0]) * lanes[..., 1]).to(acc.dtype)

        actual, (code,) = run_and_get_code(
            torch.compile(
                self.scaledGroupedMm(F.ScalingType.RowWise, swiglu), fullgraph=True
            ),
            a,
            b,
            scale_a,
            scale_b,
            offs,
        )
        self.assertIn("OutputContraction(group=2", code)
        self.assertEqual(actual.shape, (a.shape[0], self.N // 2))
        self.assertMatchesLowPrecisionEager(
            actual, swiglu(acc.bfloat16()), swiglu(acc), self.K
        )

    def test_rowwise_applies_scales_in_turn(self, device):
        # Eager RowWise computes (acc * scale_a) * scale_b. Combining the scales
        # first overflows float32 here although the result fits in bf16.
        offs = torch.tensor([200, 384], device=device, dtype=torch.int32)
        a = torch.zeros(384, self.K, device=device)
        b = torch.zeros(2, self.N, self.K, device=device)
        a[:, 0] = b[:, :, 0] = 0.25
        scale_a = torch.full((384,), 2.0**64, device=device)
        scale_b = torch.full((2, self.N), 2.0**64, device=device)
        actual = torch.compile(
            self.scaledGroupedMm(F.ScalingType.RowWise, lambda acc: acc),
            fullgraph=True,
        )(
            a.to(torch.float8_e4m3fn),
            b.to(torch.float8_e4m3fn).mT,
            scale_a,
            scale_b,
            offs,
        )
        self.assertEqual(actual, torch.full_like(actual, 2.0**124), atol=0, rtol=0)

    def test_rowwise_epilogue_reads_scale_copy(self, device):
        # With total_M == N, an epilogue read of the [total_M] A scale
        # broadcasts along N, unlike the GEMM's per-row use. Reusing the GEMM's
        # scale tensor would bind both uses as one column operand. A zero A
        # makes the output exactly the broadcast scale.
        _, b, scale_a, scale_b, offs, _ = self.makeScaledGroupedMm(
            (0, 200, 0, 184), device, F.ScalingType.RowWise
        )
        a = torch.zeros(self.N, self.K, device=device).to(torch.float8_e4m3fn)
        scale_copy = scale_a.clone()

        def fn(a, b, scale_a, scale_b, offs, epilogue_scale):
            return self.scaledGroupedMm(
                F.ScalingType.RowWise, lambda acc: acc + epilogue_scale
            )(a, b, scale_a, scale_b, offs)

        compiled = torch.compile(fn, fullgraph=True)
        actual = compiled(a, b, scale_a, scale_b, offs, scale_copy)
        self.assertEqual(actual, scale_copy.expand_as(actual), atol=0, rtol=0)
        with self.assertRaisesRegex(
            InductorError, "cannot read a RowWise or per-group TensorWise scale"
        ):
            compiled(a, b, scale_a, scale_b, offs, scale_a)

    def test_chunked_swiglu(self, device):
        # A chunked contraction interleaves B's columns. TensorWise scales are
        # column-independent; RowWise B scales would need the same permutation.
        def swiglu(acc):
            gate, up = acc.float().chunk(2, dim=-1)
            return (F.silu(gate) * up).to(acc.dtype)

        a, b, scale_a, scale_b, offs, acc = self.makeScaledGroupedMm(
            self.SEQLENS, device, F.ScalingType.TensorWise, ((), (5,))
        )
        actual = torch.compile(
            self.scaledGroupedMm(F.ScalingType.TensorWise, swiglu), fullgraph=True
        )(a, b, scale_a, scale_b, offs)
        self.assertEqual(actual.shape, (a.shape[0], self.N // 2))
        self.assertMatchesLowPrecisionEager(
            actual, swiglu(acc.bfloat16()), swiglu(acc), self.K
        )

        a, b, scale_a, scale_b, offs, _ = self.makeScaledGroupedMm(
            self.SEQLENS, device, F.ScalingType.RowWise
        )
        with self.assertRaisesRegex(
            InductorError,
            "RowWise GEMMs do not yet support chunked output contractions",
        ):
            torch.compile(
                self.scaledGroupedMm(F.ScalingType.RowWise, swiglu), fullgraph=True
            )(a, b, scale_a, scale_b, offs)

    @parametrize("output_dtype", (torch.float16, torch.float32))
    def test_tensorwise_output_dtype(self, device, output_dtype):
        a, b, scale_a, scale_b, offs, acc = self.makeScaledGroupedMm(
            self.SEQLENS, device, F.ScalingType.TensorWise, ((), (5,))
        )
        fn = self.scaledGroupedMm(
            F.ScalingType.TensorWise, lambda acc: acc * 2, output_dtype=output_dtype
        )
        actual = torch.compile(fn, fullgraph=True)(a, b, scale_a, scale_b, offs)
        self.assertEqual(actual.dtype, output_dtype)
        self.assertMatchesLowPrecisionEager(
            actual, (acc * 2).to(output_dtype), acc * 2, self.K
        )

    def test_rowwise_zero_tokens(self, device):
        # An expert-parallel rank can receive no tokens: an empty [0] A scale.
        a, b, scale_a, scale_b, offs, _ = self.makeScaledGroupedMm(
            (0, 0, 0, 0), device, F.ScalingType.RowWise
        )
        fn = self.scaledGroupedMm(F.ScalingType.RowWise, F.relu)
        actual = torch.compile(fn, fullgraph=True)(a, b, scale_a, scale_b, offs)
        self.assertEqual(actual.shape, (0, self.N))

    def test_rowwise_dynamic_total_m(self, device):
        # MoE token counts vary per step; the [total_M] A scale is dynamic too.
        from torch._dynamo.testing import CompileCounterWithBackend

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(
            self.scaledGroupedMm(F.ScalingType.RowWise, F.relu),
            backend=counter,
            fullgraph=True,
        )
        for index, seqlens in enumerate(((200, 0, 130, 182), (77, 301, 5, 0))):
            a, b, scale_a, scale_b, offs, acc = self.makeScaledGroupedMm(
                seqlens, device, F.ScalingType.RowWise
            )
            if index == 0:
                torch._dynamo.mark_dynamic(a, 0)
                torch._dynamo.mark_dynamic(scale_a, 0)
            actual = compiled(a, b, scale_a, scale_b, offs)
            self.assertMatchesLowPrecisionEager(
                actual, F.relu(acc.bfloat16()), F.relu(acc), self.K
            )
        self.assertEqual(counter.frame_count, 1)

    def test_rowwise_casts_b_in_graph(self, device):
        # Eager's cast keeps the K-major strides of w.mT, but Inductor realizes the
        # cast's output in its own layout; Hopper's fp8 MMA cannot read N-major B.
        a, b, scale_a, scale_b, offs, acc = self.makeScaledGroupedMm(
            self.SEQLENS, device, F.ScalingType.RowWise
        )
        # Contiguous [groups, N, K]; fp8 values are exact in bfloat16.
        w = b.mT.to(torch.bfloat16)
        fn = self.scaledGroupedMm(F.ScalingType.RowWise, F.relu)
        actual = torch.compile(
            lambda a, w, scale_a, scale_b, offs: fn(
                a, w.mT.to(torch.float8_e4m3fn), scale_a, scale_b, offs
            ),
            fullgraph=True,
        )(a, w, scale_a, scale_b, offs)
        self.assertMatchesLowPrecisionEager(
            actual, F.relu(acc.bfloat16()), F.relu(acc), self.K
        )

    def test_tensorwise_float32_output_is_exact(self, device):
        # Each dot product is 1 + 2**-12, and scaling by 1 + 2**-11 gives
        # 1 + 3 * 2**-12 + 2**-23: exact with a float32 or Hopper 14-bit
        # accumulator, float32 scaling and a float32 output, while a 16-bit
        # accumulator, scale or output rounds part of it away. The random tests'
        # tolerance would allow any of these.
        groups, total_m = len(self.SEQLENS), sum(self.SEQLENS)
        a = torch.zeros(total_m, self.K, device=device)
        b = torch.zeros(groups, self.N, self.K, device=device)
        a[:, :2] = b[:, :, :2] = torch.tensor([1, 2**-6], device=device)
        offs = torch.tensor(self.SEQLENS, device=device).cumsum(0).to(torch.int32)
        fn = self.scaledGroupedMm(
            F.ScalingType.TensorWise, lambda acc: acc, output_dtype=torch.float32
        )
        actual = torch.compile(fn, fullgraph=True)(
            a.to(torch.float8_e4m3fn),
            b.to(torch.float8_e4m3fn).mT,
            torch.tensor(1 + 2**-11, device=device),
            torch.tensor(1.0, device=device),
            offs,
        )
        expected = torch.full(
            (total_m, self.N),
            1 + 3 * 2**-12 + 2**-23,
            device=device,
            dtype=torch.float32,
        )
        self.assertEqual(actual, expected, atol=0, rtol=0)

    @parametrize("row_source", ("aligned", "unaligned_input", "inside_concat"))
    @inductor_config.patch(reorder_for_locality=False)
    def test_rowwise_broadcast_operands(self, device, row_source):
        # A weight shared by all groups, and a row shared by all tokens, can be
        # broadcast with stride 0. Both are already K-major and need no copy,
        # unless the row may start unaligned: an input 2 bytes into its storage,
        # or a row computed into a cat's buffer 2 bytes in.
        a, b, scale_a, scale_b, offs, _ = self.makeScaledGroupedMm(
            self.SEQLENS, device, F.ScalingType.RowWise
        )
        (total_m, _), groups = a.shape, b.shape[0]
        row_offset = 2 if row_source == "unaligned_input" else 0
        row = a.new_empty(row_offset + self.K)[row_offset:].copy_(a[0])
        shared = b[0].unsqueeze(0).expand(groups, -1, -1)
        acc = torch.zeros(total_m, self.N, device=device, dtype=torch.float64)
        for group, (start, end) in enumerate(itertools.pairwise([0, *offs.tolist()])):
            acc[start:end] = (row.double() @ shared[group].double()) * (
                scale_a[start:end, None].double() * scale_b[group].double()
            )
        fn = self.scaledGroupedMm(F.ScalingType.RowWise, F.relu)

        def broadcast_gemm(row, shared, scale_a, scale_b, offs):
            packed = None
            if row_source == "inside_concat":
                bits = row ^ 0x5A
                packed = torch.cat([bits.new_zeros(2), bits])
                row = bits.view(torch.float8_e4m3fn)
            a = row.expand(total_m, -1)
            return fn(a, shared, scale_a, scale_b, offs), packed

        row_input = (
            row.view(torch.uint8) ^ 0x5A if row_source == "inside_concat" else row
        )
        (actual, packed), (code,) = run_and_get_code(
            torch.compile(broadcast_gemm, fullgraph=True),
            row_input,
            shared,
            scale_a,
            scale_b,
            offs,
        )
        if packed is not None:
            self.assertEqual(packed[2:], row.view(torch.uint8))
        self.assertNotIn(f"empty_strided_cuda(({groups}, {self.K}, {self.N})", code)
        if row_source == "aligned":
            self.assertNotIn(f"empty_strided_cuda(({total_m}, {self.K})", code)
        self.assertMatchesLowPrecisionEager(
            actual, F.relu(acc.bfloat16()), F.relu(acc), self.K
        )

    def test_sm90_rejects_mxfp8(self, device):
        # Hopper has no block-scaled MMA, so only TensorWise and RowWise run there.
        if torch.cuda.get_device_capability()[0] != 9:
            self.skipTest("SM90 only")
        groups, total_m = 2, 256
        a = torch.zeros(total_m, self.K, device=device).to(torch.float8_e4m3fn)
        b = torch.zeros(groups, self.N, self.K, device=device).to(torch.float8_e4m3fn)
        # E8M0 byte 127 encodes 1.0.
        scale_a, scale_b = (
            torch.full(shape, 127, device=device, dtype=torch.uint8).view(
                torch.float8_e8m0fnu
            )
            for shape in (
                (total_m, self.K // 32),
                (groups, self.N * self.K // 32),
            )
        )
        offs = torch.tensor([128, total_m], device=device, dtype=torch.int32)
        fn = self.scaledGroupedMm(
            F.ScalingType.BlockWise1x32,
            F.relu,
            swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
            swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        )
        with self.assertRaisesRegex(Exception, "SM90 has no block-scaled MMA"):
            torch.compile(fn, fullgraph=True)(a, b.mT, scale_a, scale_b, offs)


instantiate_device_type_tests(
    TestFlexGemmFp8ScaledGroupedMmDevice, globals(), only_for="cuda"
)


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmBatchedCaptureDevice(FlexGemmTestCase):
    """bmm captures read per batch or shared across batches."""

    B, M, K, N = 3, 201, 64, 256

    def makeCaptures(self, case, device):
        B, M, N = self.B, self.M, self.N
        # Offset each batch so reading another batch's capture is a large error.
        offset = torch.arange(B, device=device).view(B, 1, 1)
        if case == "per_batch":
            # ACE-style gate sliced from modulation[B, 6, N]: batch stride 6N.
            modulation = self.makeTensor(B, 6, N, device=device) + offset
            residual = self.makeTensor(B, M, N, device=device) + offset
            col = torch.rand(B, M, 1, device=device) + offset
            return modulation[:, 5:6, :], residual, col
        row = self.makeTensor(N, device=device) + 1
        col = torch.rand(1, M, 1, device=device)
        scalar = torch.full((1, 1, 1), 0.5, device=device)
        return row, col, scalar

    @parametrize("case", ("per_batch", "shared"))
    def test_bmm_captures_match_reference(self, device, case):
        a = self.makeTensor(self.B, self.M, self.K, device=device)
        b = self.makeTensor(self.B, self.K, self.N, device=device)
        x, y, z = self.makeCaptures(case, device)

        def epilogue_fn(acc, x, y, z):
            if case == "shared":
                x = x.view(1, 1, self.N)
            return (acc.float() * x + y) * z

        def fn(a, b, x, y, z):
            return flex_gemm(
                torch.bmm,
                (a, b),
                lambda acc: epilogue_fn(acc, x, y, z),
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, x, y, z
        )

        self.assertWorstElementMatchesLowPrecisionEager(
            actual,
            epilogue_fn(torch.bmm(a, b), x, y, z),
            (torch.bmm(a.double(), b.double()) * x.double() + y.double()) * z.double(),
            self.K,
        )
        self.assertFlexGemmGeneratedCode(code)
        self.assertNotIn("extern_kernels.bmm(", code)

    def test_bmm_captures_dynamic_batch(self, device):
        def epilogue(acc, gate, residual):
            return (acc.float() * gate.float() + residual.float()).to(acc.dtype)

        def fn(a, weight, gate, residual):
            b = weight.t().unsqueeze(0).expand(a.shape[0], -1, -1)
            return flex_gemm(
                torch.bmm,
                (a, b),
                lambda acc: epilogue(acc, gate, residual),
                kernel_options={"backend": "QUACK"},
            )

        from torch._dynamo.testing import CompileCounterWithBackend

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        weight = self.makeTensor(self.N, self.K, device=device)
        for index, (batch, rows) in enumerate(((2, 125), (4, 201))):
            a = self.makeTensor(batch, rows, self.K, device=device)
            modulation = self.makeTensor(batch, 6, self.N, device=device)
            gate = modulation[:, 5:6, :]
            residual = self.makeTensor(batch, rows, self.N, device=device)
            if index == 0:
                actual, (code,) = run_and_get_code(compiled, a, weight, gate, residual)
                self.assertFlexGemmGeneratedCode(code)
                self.assertNotIn("extern_kernels.bmm(", code)
            else:
                actual = compiled(a, weight, gate, residual)
            self.assertMatchesLowPrecisionEager(
                actual,
                epilogue(a @ weight.t(), gate, residual),
                (a.double() @ weight.double().t()) * gate.double() + residual.double(),
                self.K,
            )
        self.assertEqual(counter.frame_count, 1)

    def test_bmm_capture_terminal_dtype_view(self, device):
        # A terminal storage view of a GEMM-derived value is not a capture view.
        a = self.makeTensor(self.B, self.M, self.K, device=device)
        b = self.makeTensor(self.B, self.K, self.N, device=device)
        row = self.makeTensor(self.B, 1, self.N, device=device)

        def fn(a, b, row):
            return flex_gemm(
                torch.bmm,
                (a, b),
                lambda acc: (acc * row).view(torch.float16),
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b, row
        )
        self.assertFlexGemmGeneratedCode(code)
        self.assertEqual(actual.dtype, torch.float16)
        self.assertMatchesLowPrecisionEager(
            actual.view(torch.bfloat16),
            torch.bmm(a, b) * row,
            torch.bmm(a.double(), b.double()) * row.double(),
            self.K,
        )


instantiate_device_type_tests(
    TestFlexGemmBatchedCaptureDevice, globals(), only_for="cuda"
)


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmPackedSelectDevice(FlexGemmTestCase):
    """A terminal BF16 ``where`` against a scalar selects packed BF16 words."""

    B, M, K, N = 3, 200, 64, 272
    # name: (batched, gate shape, epilogue, uses packed select)
    CASES = {
        "bmm_col_gate": (
            True,
            (B, M, 1),
            lambda acc, gate: torch.where(gate, acc, -1024.0),
            True,
        ),
        "col_gate_nan_fill": (
            False,
            (M, 1),
            lambda acc, gate: torch.where(gate, acc, float("nan")),
            True,
        ),
        "tile_gate_signed_zero": (
            False,
            (M, N),
            lambda acc, gate: torch.where(gate, acc.float(), -0.0).to(torch.bfloat16),
            True,
        ),
        # Neighboring lanes of one packed word take different predicates.
        "tile_gate_true_arm": (
            False,
            (M, N),
            lambda acc, gate: torch.where(gate, float("-inf"), acc),
            True,
        ),
        "compare_cast_chain": (
            False,
            (M, N),
            lambda acc, gate: torch.where(acc > 0, acc.float() * 0.3, 0.1).to(
                torch.bfloat16
            ),
            True,
        ),
        # Exact BF16 halfway tie (1 + 3*2^-8 rounds up to 1 + 2^-6) on the true arm.
        "inexact_true_arm_tie": (
            False,
            (M, N),
            lambda acc, gate: torch.where(gate, 1.0 + 3 * 2**-8, acc.float() * 0.3).to(
                torch.bfloat16
            ),
            True,
        ),
        # Finite FP32 fill above BF16 max overflows to inf on conversion.
        "bf16_overflow_fill": (
            False,
            (M, N),
            lambda acc, gate: torch.where(gate, acc.float() * 0.3, 3.4e38).to(
                torch.bfloat16
            ),
            True,
        ),
        "later_fp32_math": (
            False,
            (M, N),
            lambda acc, gate: (
                torch.where(gate, acc.float() + 2**-8, -1.0) - acc.float()
            ).to(torch.bfloat16),
            False,
        ),
        "fp32_output": (
            False,
            (M, N),
            lambda acc, gate: torch.where(gate, acc.float(), -1.0),
            False,
        ),
        "intervening_fp16_cast": (
            False,
            (M, N),
            lambda acc, gate: torch.where(gate, acc.float(), -1.0)
            .to(torch.float16)
            .to(torch.bfloat16),
            False,
        ),
        "aux_output": (
            False,
            (M, N),
            lambda acc, gate: (torch.where(gate, acc, -1.0), acc.float()),
            False,
        ),
    }

    @parametrize("case", tuple(CASES))
    def test_terminal_bf16_where_matches_exact_reference(self, device, case):
        batched, gate_shape, epilogue, packed = self.CASES[case]
        gemm = torch.bmm if batched else torch.mm
        batch = (self.B,) if batched else ()
        # Integer operands keep every FP32 accumulation order exact.
        a = torch.randint(-4, 5, (*batch, self.M, self.K), device=device).bfloat16()
        b = torch.randint(-4, 5, (*batch, self.K, self.N), device=device).bfloat16()
        gate = torch.rand(gate_shape, device=device) > 0.5

        def fn(a, b, gate):
            return flex_gemm(
                gemm,
                (a, b),
                lambda acc: epilogue(acc, gate),
                kernel_options={"backend": "QUACK"},
            )

        # Keep the intervening FP16 cast visible to exercise the lowering guard.
        with inductor_config.patch(
            emulate_precision_casts=case == "intervening_fp16_cast"
        ):
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b, gate
            )

        # FlexGEMM evaluates the epilogue in FP32 and rounds once when storing.
        expected = epilogue(gemm(a.double(), b.double()).float(), gate)
        if not isinstance(actual, tuple):
            actual, expected = (actual,), (expected,)
        for result, reference in zip(actual, expected, strict=True):
            reference = reference.to(result.dtype)
            self.assertEqual(result, reference, atol=0, rtol=0)
            if result.dtype is torch.bfloat16 and case != "col_gate_nan_fill":
                self.assertEqual(result.view(torch.int16), reference.view(torch.int16))
        self.assertFlexGemmGeneratedCode(code)
        self.assertEqual("flex_gemm_packed_bf16_select(" in code, packed)


instantiate_device_type_tests(
    TestFlexGemmPackedSelectDevice, globals(), only_for="cuda"
)


@skipIfNoCuteDSL
@unittest.skipIf(
    not TEST_CUDA or torch.cuda.get_device_capability() != (9, 0), "SM90 required"
)
@instantiate_parametrized_tests
class TestFlexGemmSm90GroupedMainDevice(FlexGemmTestCase):
    """Paired (SwiGLU-style) grouped-main outputs on Hopper's WGMMA fragments."""

    @parametrize("chunked", (False, True))
    @parametrize("autotune", (False, True))
    def test_paired_output_matches_reference(self, chunked, autotune):
        m, k, n = 333, 256, 1024
        a = self.makeTensor(m, k)
        w = self.makeTensor(n, k)
        b = w.t() if chunked else w.t().contiguous()
        row_scale = self.makeTensor(m, 1, dtype=torch.float32)

        def epilogue_fn(acc, row_scale):
            if chunked:
                gate, up = acc.float().chunk(2, dim=-1)
            else:
                lanes = acc.float().view(acc.shape[0], -1, 2)
                gate, up = lanes[..., 0], lanes[..., 1]
            # Asymmetric in the lanes so a gate/up swap fails; the column
            # capture broadcasts across both lanes.
            return (F.silu(gate) * up * row_scale - 2 * up).to(acc.dtype)

        def fn(a, b, row_scale):
            return flex_gemm(
                torch.mm,
                (a, b),
                lambda acc: epilogue_fn(acc, row_scale),
                kernel_options={"backend": "QUACK", "autotune": autotune},
            )

        tune_context = (
            self.limitEpiModAutotune() if autotune else contextlib.nullcontext()
        )
        with tune_context:
            actual, (code,) = run_and_get_code(
                torch.compile(fn, fullgraph=True), a, b, row_scale
            )
        expected = epilogue_fn(a.double() @ b.double(), row_scale.double())
        self.assertMatchesLowPrecisionEager(
            actual, epilogue_fn(a @ b, row_scale), expected, k
        )
        self.assertIn("flex_gemm_epilogue(", code)

    @recover_orig_fp32_precision
    @parametrize(
        "case",
        (
            (
                "tf32_operands",
                torch.float32,
                torch.bfloat16,
                256,
                r"TF32\) GEMMs are not supported",
            ),
            (
                "paired_small_n",
                torch.bfloat16,
                torch.bfloat16,
                96,
                "need GEMM N >= 128",
            ),
            ("fp32_output", torch.bfloat16, torch.float32, 256, "SM90 must be 16-bit"),
        ),
        name_fn=lambda case: case[0],
    )
    def test_rejects_unsupported_sm90_forms(self, case):
        _, dtype, out_dtype, n, error = case
        torch.set_float32_matmul_precision("high")

        def epilogue_fn(acc):
            lanes = acc.float().view(acc.shape[0], -1, 2)
            return (lanes[..., 0] * lanes[..., 1]).to(out_dtype)

        def fn(a, b):
            return flex_gemm(
                torch.mm, (a, b), epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = self.makeTensor(128, 64, dtype=dtype)
        b = self.makeTensor(64, n, dtype=dtype)
        with self.assertRaisesRegex(Exception, error):
            torch.compile(fn, fullgraph=True)(a, b)

    def test_paired_fragment_reduction_names_sm90_limit(self):
        # Only the paired main store rejects this on SM90, so its message survives.
        m, k, n = 256, 64, 512

        def epilogue_fn(acc):
            lanes = acc.float().view(m, n // 2, 2)
            y = (lanes[..., 0] * lanes[..., 1]).view(m, -1, 2)
            r = y.amax(-1, keepdim=True)
            return (y - r).view(m, n // 2).to(acc.dtype), r.squeeze(-1)

        def fn(a, b):
            return flex_gemm(
                torch.mm, (a, b), epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a, b = self.makeTensor(m, k), self.makeTensor(k, n)
        with self.assertRaisesRegex(Exception, "paired fragment reductions require"):
            torch.compile(fn, fullgraph=True)(a, b)

    @parametrize(
        "case",
        (
            # (name, axis, group, feeds_main, stores, tile_m, tile_n, pingpong)
            ("m_feed_8", 0, 8, True, True, 128, 128, True),
            ("m_store_16", 0, 16, False, True, 128, 128, True),
            # Warp stitch inside a 64-row pingpong / 128-row cooperative subtile.
            ("m_store_64_pingpong", 0, 64, False, True, 128, 128, True),
            ("m_store_128_coop", 0, 128, False, True, 256, 128, False),
            # Interleaved column runs: lane pair, full subtile, subtile combine.
            ("n_store_4", 1, 4, False, True, 128, 128, True),
            ("n_store_32", 1, 32, False, True, 256, 128, False),
            ("n_store_128", 1, 128, False, True, 128, 256, False),
            ("n_feed_store_16", 1, 16, True, True, 128, 128, True),
        ),
        name_fn=lambda case: case[0],
    )
    # amax is idempotent, so it hides a lane combined with itself or twice; sum does not.
    @parametrize("op", ("amax", "sum"))
    def test_grouped_reduce_matches_reference(self, case, op):
        _, axis, group, feeds_main, stores, tile_m, tile_n, pingpong = case
        config = {"tile_m": tile_m, "tile_n": tile_n, "pingpong": pingpong}
        m, k, n = 512, 256, 1024
        a, b = self.makeTensor(m, k), self.makeTensor(k, n)

        def epilogue_fn(acc):
            shape = (m // group, group, n) if axis == 0 else (m, n // group, group)
            x = acc.float().view(shape)
            r = getattr(x, op)(axis + 1, keepdim=True)
            main = (x - r).view(m, n).to(acc.dtype) if feeds_main else acc
            return (main, r.squeeze(axis + 1)) if stores else main

        def fn(a, b):
            options = {"backend": "QUACK", "config": config}
            return flex_gemm(torch.mm, (a, b), epilogue_fn, kernel_options=options)

        def outputs(result):
            return result if stores else (result,)

        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        low = outputs(epilogue_fn(a @ b))
        high = outputs(epilogue_fn(a.double() @ b.double()))
        for out, lo, hi in zip(outputs(actual), low, high, strict=True):
            self.assertMatchesLowPrecisionEager(out, lo, hi, k)
        self.assertIn("flex_gemm_epilogue(", code)

    def test_grouped_reduce_logsumexp_n_matches_reference(self):
        # Exercises GroupedLocalReduceWithFinalizeArg's column-lane butterfly on SM90.
        m, k, n, group = 256, 128, 512, 16
        a, b = self.makeTensor(m, k), self.makeTensor(k, n)

        def epilogue_fn(acc):
            x = acc.float().view(m, n // group, group)
            return acc, torch.logsumexp(x, dim=-1)

        def fn(a, b):
            return flex_gemm(
                torch.mm,
                (a, b),
                epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "config": {"tile_m": 128, "tile_n": 128, "pingpong": True},
                },
            )

        actual, (code,) = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
        low = epilogue_fn(a @ b)
        high = epilogue_fn(a.double() @ b.double())
        for out, lo, hi in zip(actual, low, high, strict=True):
            self.assertMatchesLowPrecisionEager(out, lo, hi, k)
        self.assertIn("flex_gemm_epilogue(", code)

    def test_feed_main_rejects_m_group_spanning_thread_rows(self):
        m, k, n = 256, 64, 256

        def epilogue_fn(acc):
            x = acc.float().view(m // 16, 16, n)
            return (x - x.amax(1, keepdim=True)).view(m, n).to(acc.dtype)

        def fn(a, b):
            return flex_gemm(
                torch.mm, (a, b), epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a, b = self.makeTensor(m, k), self.makeTensor(k, n)
        with self.assertRaisesRegex(Exception, "axis-0 groups <= 8"):
            torch.compile(fn, fullgraph=True)(a, b)


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmInterleavedDevice(FlexGemmTestCase):
    """Dense ``torch.mm`` reading an interleaved ``[M, 2N]`` capture and writing one."""

    M, K, N = 333, 256, 136

    def compileMm(
        self, epilogue_fn, *args, gemm_op=torch.mm, gemm_kwargs=None, **kernel_options
    ):
        def fn(*args):
            return flex_gemm(
                gemm_op,
                args,
                epilogue_fn,
                gemm_kwargs=gemm_kwargs,
                kernel_options={"backend": "QUACK", **kernel_options},
            )

        return run_and_get_code(torch.compile(fn, fullgraph=True), *args)

    @xfailIfSM120OrLater
    @parametrize(
        "case",
        (
            # N-major h loads in place; the fp32 dh skips the trailing dtype cast.
            ("n_major_vjp_fp32_out", False, torch.float32),
            # Interleaved loads pair adjacent columns, so M-major h is copied first.
            # (vjp of M-major lanes traces ones_like as full + permute, unsupported.)
            ("m_major_bf16_out", True, torch.bfloat16),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_interleaved_capture_and_output_match_reference(self, device, case):
        _, m_major, out_dtype = case
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(self.K, self.N, device=device)
        h = torch.randn(self.M, 2 * self.N, device=device, dtype=torch.bfloat16)
        if m_major:
            h = h.t().contiguous().t()

        def glu(gate, up):
            return F.silu(gate) * up

        def epilogue_fn(acc):
            gate, up = h.view(acc.shape[0], self.N, 2).unbind(-1)
            if m_major:
                lanes = (acc * gate, acc * up)
            else:
                _, vjp = torch.func.vjp(glu, gate.float(), up.float())
                lanes = vjp(acc.float())
            dh = torch.stack(lanes, dim=-1).view(acc.shape[0], 2 * self.N)
            return dh if out_dtype is torch.float32 else dh.to(out_dtype)

        actual, (code,) = self.compileMm(epilogue_fn, a, b)

        FileCheck().check("epilogue_arg_kinds=('interleaved',)").check(
            "output_transform=FlexGemmOutputExpansion(chunked=False)"
        ).run(code)
        eager = epilogue_fn(a @ b)
        expected = epilogue_fn(a.double() @ b.double())
        self.assertEqual(actual.dtype, out_dtype)
        self.assertMatchesLowPrecisionEager(actual, eager, expected, self.K)
        self.assertWorstElementMatchesLowPrecisionEager(actual, eager, expected, self.K)

    @xfailIfSM120OrLater
    @parametrize(
        "case",
        (
            ("suffix_add", torch.mm, {}, lambda acc, p: p(acc, acc * 2) + 1),
            (
                "suffix_scaled_cast",
                torch.mm,
                {},
                lambda acc, p: (p(acc.float(), acc.float() * 2) * 0.5).to(acc.dtype),
            ),
            ("aux_acc", torch.mm, {}, lambda acc, p: (p(acc, acc * 2), acc)),
            ("aux_relu", torch.mm, {}, lambda acc, p: (p(acc, acc * 2), acc.relu())),
            # C broadcasts against the accumulator, not the expanded output.
            ("addmm", torch.addmm, {"beta": 0.5}, lambda acc, p: p(acc, acc * 2)),
            ("addmm_beta0", torch.addmm, {"beta": 0.0}, lambda acc, p: p(acc, acc * 2)),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_interleaved_output_composes(self, device, case):
        _, op, kwargs, body = case
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(self.K, self.N, device=device)
        c = self.makeTensor(self.M, self.N, device=device)
        args = (a, b) if op is torch.mm else (c, a, b)

        def epilogue_fn(acc):
            return body(acc, lambda x, y: torch.stack([x, y], -1).view(self.M, -1))

        actual, (code,) = self.compileMm(
            epilogue_fn, *args, gemm_op=op, gemm_kwargs=kwargs
        )

        FileCheck().check(
            "output_transform=FlexGemmOutputExpansion(chunked=False)"
        ).run(code)
        torch.testing.assert_close(actual, epilogue_fn(op(*args, **kwargs)))

    @parametrize(
        "out_dtype,swap_ab,valid_widths",
        (
            (torch.bfloat16, False, (136, 144)),
            (torch.bfloat16, True, (136, 144)),
            (torch.float32, False, (132, 136, 144)),
            (torch.bool, False, (144,)),
        ),
    )
    def test_mm_chunked_output(self, device, out_dtype, swap_ab, valid_widths):
        def epilogue_fn(acc):
            if out_dtype is torch.bool:
                packed = torch.cat([acc > 0, acc <= 0], dim=-1)
            else:
                packed = torch.cat([acc.float(), acc.float() * 2], dim=-1)
                packed = (packed * 0.5 + 1).to(out_dtype)
            if out_dtype is torch.float32:
                packed = packed.view(acc.shape[0], 2 * acc.shape[1])
            return packed, acc.relu().float()

        @torch.compile(fullgraph=True, dynamic=True)
        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": {"swap_ab": swap_ab}},
            )

        a = self.makeTensor(self.M, self.K, device=device)
        if out_dtype is torch.bool:
            # Integer dot products make sign checks independent of reduction order.
            a.sign_()
        # Change N after compilation; column-major B does not itself require aligned N.
        for n in (144, 136, 132):
            b = self.makeTensor(n, self.K, device=device).t()
            if out_dtype is torch.bool:
                b.sign_()
            if n not in valid_widths:
                with self.assertRaisesRegex(InductorError, "16-byte aligned halves"):
                    fn(a, b)
                continue
            if n == 144:
                actual, (code,) = run_and_get_code(fn, a, b)
                self.assertIn("flex_gemm_epilogue(", code)
                self.assertNotIn("extern_kernels.mm", code)
                self.assertIsNone(re.search(r"'\*(bf16|fp16|fp32)'", code))
            else:
                actual = fn(a, b)
            eager = epilogue_fn(a @ b)
            reference = epilogue_fn(a.double() @ b.double())
            for result, low_precision, high_precision in zip(
                actual, eager, reference, strict=True
            ):
                self.assertEqual(result.shape, low_precision.shape)
                self.assertEqual(result.dtype, low_precision.dtype)
                self.assertTrue(result.isfinite().all())
                if result.dtype is torch.bool:
                    self.assertEqual(result, low_precision)
                else:
                    self.assertMatchesLowPrecisionEager(
                        result, low_precision, high_precision, self.K
                    )
                    self.assertWorstElementMatchesLowPrecisionEager(
                        result, low_precision, high_precision, self.K
                    )

    @parametrize("n", [264, subtest(272, decorators=[xfailIfSM120OrLater])])
    def test_mm_chunked_accumulator_aux_alignment(self, device, n):
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(n, self.K, device=device).t()

        def epilogue_fn(acc):
            gate, up = acc.float().chunk(2, dim=-1)
            return (F.silu(gate) * up).to(acc.dtype), acc

        if n == 264:
            with self.assertRaisesRegex(
                InductorError, "auxiliary requires 16-byte aligned halves"
            ):
                self.compileMm(epilogue_fn, a, b)
            return
        actual, _ = self.compileMm(epilogue_fn, a, b)
        self.assertMatchesEpilogue(
            actual, epilogue_fn(a @ b), epilogue_fn(a.double() @ b.double()), self.K
        )

    @xfailIfSM120OrLater
    def test_mm_interleaved_capture_negative_select_index(self, device):
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(self.K, self.N, device=device)
        h = torch.randn(self.M, 2 * self.N, device=device, dtype=torch.bfloat16)

        def epilogue_fn(acc):
            lanes = h.view(acc.shape[0], self.N, 2)
            return acc * lanes.select(-1, -1) + lanes.select(-1, -2)

        actual, _ = self.compileMm(epilogue_fn, a, b)

        eager = epilogue_fn(a @ b)
        expected = epilogue_fn(a.double() @ b.double())
        self.assertMatchesLowPrecisionEager(actual, eager, expected, self.K)
        self.assertWorstElementMatchesLowPrecisionEager(actual, eager, expected, self.K)

    def test_mm_interleaved_rejects_reshaped_capture_output(self, device):
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(self.K, self.N, device=device)
        h = torch.randn(self.M, self.N, 2, device=device, dtype=torch.bfloat16)

        def epilogue_fn(acc):
            # A [M, 2N] main output that is not a stack of lanes.
            return h.reshape(self.M, 2 * self.N) + 1, acc.relu()

        with self.assertRaisesRegex(InductorError, "main output shape"):
            self.compileMm(epilogue_fn, a, b)

    @xfailIfSM120OrLater
    def test_mm_interleaved_output_composes_with_local_reduce(self, device):
        # The grouped partials read the GEMM-shaped lanes before they are packed.
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(self.K, self.N, device=device)
        h = self.makeTensor(self.M, self.N, device=device)
        group = 8

        def epilogue_fn(acc):
            scaled = acc.float() * h.float()
            packed = torch.stack([scaled, acc.float()], -1).view(self.M, -1)
            return packed.to(acc.dtype), scaled.view(self.M, -1, group).sum(-1)

        actual, (code,) = self.compileMm(epilogue_fn, a, b)

        self.assertIn("flex_gemm_epilogue(", code)
        self.assertNotIn("extern_kernels.mm", code)
        eager = epilogue_fn(a @ b)
        reference = epilogue_fn(a.double() @ b.double())
        for result, low_precision, high_precision in zip(
            actual, eager, reference, strict=True
        ):
            self.assertEqual(result.shape, low_precision.shape)
            self.assertTrue(result.isfinite().all())
            self.assertMatchesLowPrecisionEager(
                result, low_precision, high_precision, self.K
            )
            self.assertWorstElementMatchesLowPrecisionEager(
                result, low_precision, high_precision, self.K
            )

    @xfailIfSM120OrLater
    @parametrize(
        "config",
        (
            # tile_m=128 with cluster_m=2 runs 2-CTA MMA with 64-row CTA tiles
            # whose warp_n=2 epilogue N tiles are strided permutations.
            {"tile_m": 128, "cluster_m": 2, "tile_n": 128},
            {"tile_m": 64, "cluster_m": 1, "cluster_n": 1},
            {"tile_m": 128, "cluster_m": 1, "cluster_n": 2},
        ),
        name_fn=lambda config: "_".join(f"{k}{v}" for k, v in config.items()),
    )
    def test_mm_interleaved_output_tile_geometries(self, device, config):
        a = self.makeTensor(self.M, self.K, device=device)
        b = self.makeTensor(self.K, self.N, device=device)
        h = torch.randn(self.M, 2 * self.N, device=device, dtype=torch.bfloat16)

        def epilogue_fn(acc):
            gate, up = h.view(acc.shape[0], self.N, 2).unbind(-1)
            return torch.stack([acc * gate, acc * up], -1).view(self.M, -1)

        actual, (code,) = self.compileMm(epilogue_fn, a, b, config=config)

        self.assertIn("flex_gemm_epilogue(", code)
        self.assertNotIn("extern_kernels.mm", code)
        eager = epilogue_fn(a @ b)
        expected = epilogue_fn(a.double() @ b.double())
        self.assertEqual(actual.shape, eager.shape)
        self.assertTrue(actual.isfinite().all())
        self.assertMatchesLowPrecisionEager(actual, eager, expected, self.K)
        self.assertWorstElementMatchesLowPrecisionEager(actual, eager, expected, self.K)

    @parametrize(
        "case",
        (
            ("minimum_inf", lambda acc, full: torch.minimum(acc, full(float("inf")))),
            (
                "where_nan",
                lambda acc, full: torch.where(acc > 0, acc, full(float("nan"))),
            ),
            ("add_neg_inf", lambda acc, full: acc + full(float("-inf"))),
            ("minimum_finite", lambda acc, full: torch.minimum(acc, full(0.01))),
            ("clamp_scalar", lambda acc, full: acc.clamp(max=0.01)),
            # Both branches are constants: neither may inherit the Boolean dtype.
            (
                "where_two_constants",
                lambda acc, full: torch.where(acc > 0, full(0.25), full(0.5)),
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_full_tile_constant_matches_eager(self, device, case):
        _, combine = case
        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 128, device=device)

        def epilogue_fn(acc):
            full = lambda value: torch.full(acc.shape, value, device=acc.device)  # noqa: E731
            return combine(acc, full).to(acc.dtype)

        actual, (code,) = self.compileMm(epilogue_fn, a, b)

        self.assertIn("flex_gemm_epilogue(", code)
        torch.testing.assert_close(actual, epilogue_fn(a @ b), equal_nan=True)


instantiate_device_type_tests(TestFlexGemmInterleavedDevice, globals(), only_for="cuda")


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmGroupedWgradDevice(FlexGemmTestCase):
    def assertGroupedWgradMatches(self, actual, a, b, offs, epilogue_fn):
        self.assertEqual(actual.shape, (offs.numel(), a.shape[0], b.shape[1]))
        self.assertEqual(actual.dtype, a.dtype)
        self.assertTrue(actual.isfinite().all())
        eager_out = epilogue_fn(F.grouped_mm(a, b, offs=offs))
        for group, (start, end) in enumerate(itertools.pairwise([0, *offs.tolist()])):
            with self.subTest(group=group, start=start, end=end):
                expected = epilogue_fn(a[:, start:end].double() @ b[start:end].double())
                eager, result = eager_out[group], actual[group]
                if start == end:
                    self.assertEqual(result, expected.to(result.dtype), atol=0, rtol=0)
                    continue
                self.assertMatchesLowPrecisionEager(
                    result, eager, expected, end - start
                )
                # Also bound the worst element so a bad expert/tile cannot hide in a mean.
                rounding_eps = (
                    math.sqrt(end - start) * torch.finfo(torch.float32).eps
                    + torch.finfo(result.dtype).eps
                )
                self.assertLessEqual(
                    (result.double() - expected).abs().max().item(),
                    (eager.double() - expected).abs().max().item()
                    + rounding_eps * expected.abs().max().item(),
                )

    @parametrize(
        "case",
        (
            ("bf16_identity", torch.bfloat16, False, False),
            ("fp16_identity_tuned", torch.float16, True, False),
            ("bf16_scalar_tuned", torch.bfloat16, True, True),
            ("fp16_scalar", torch.float16, False, True),
        ),
        name_fn=lambda case: case[0],
    )
    def test_grouped_mm_varlen_k_matches_reference(self, device, case):
        _, dtype, autotune, scalar_epilogue = case
        m, n, total_k = 64, 96, 1088
        lengths = (0, 37, 0, 1000, 5, 0)
        padding = 8 if scalar_epilogue else 0
        x = self.makeTensor(total_k, m + padding, device=device, dtype=dtype)
        dy = self.makeTensor(total_k, n + padding, device=device, dtype=dtype)
        x[sum(lengths) :] = dy[sum(lengths) :] = float("nan")
        if padding:
            x[:, m:] = dy[:, n:] = float("nan")
        a, b = x[:, :m].mT, dy[:, :n]
        offs = torch.tensor(lengths, device=device).cumsum(0).to(torch.int32)

        def epilogue_fn(acc):
            return acc * 0.5 + 0.125 if scalar_epilogue else acc

        def fn(a, b, offs):
            return F.flex_grouped_mm(
                a,
                b,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": autotune},
            )

        prefixes = []
        make_prefix = lowering.flex_gemm_cu_seqlens_benchmark_input

        def record_prefix(*args, **kwargs):
            prefix = make_prefix(*args, **kwargs)
            prefixes.append(prefix)
            return prefix

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        with (
            self.limitEpiModAutotune(),
            inductor_config.patch(autotune_in_subproc=False, force_disable_caches=True),
            mock.patch.object(
                lowering, "flex_gemm_cu_seqlens_benchmark_input", record_prefix
            ),
        ):
            actual, (code,) = run_and_get_code(compiled, a, b, offs)

        self.assertFlexGemmGeneratedCode(code, "cu_seqlens_k=")
        self.assertNotIn("extern_kernels._grouped_mm(", code)
        if autotune:
            self.assertTrue(prefixes)
            prefix = prefixes[0].cpu()
            self.assertEqual(prefix.dtype, torch.int32)
            self.assertEqual(prefix.shape, (len(lengths) + 1,))
            self.assertEqual(prefix[0], 0)
            self.assertEqual(prefix[-1], total_k)
            self.assertTrue((prefix.diff() >= 0).all())
        self.assertGroupedWgradMatches(actual, a, b, offs, epilogue_fn)
        # Reuse both compiled code and the offsets allocation, including all-empty experts.
        for changed_lengths in ((5, 0, 37, 0, 1000, 0), (0,) * len(lengths)):
            with self.subTest(lengths=changed_lengths):
                offs.copy_(torch.tensor(changed_lengths, device=device).cumsum(0))
                self.assertGroupedWgradMatches(
                    compiled(a, b, offs), a, b, offs, epilogue_fn
                )

    @parametrize(
        "case",
        (
            # Per-expert tile captures over a padded M, and strided interleaved
            # captures; both 16-bit dtypes and alignment boundaries are paired.
            ("tile_bf16_padded", False, torch.bfloat16, 65),
            ("interleaved_fp16_strided", True, torch.float16, 72),
        ),
        name_fn=lambda case: case[0],
    )
    def test_grouped_mm_varlen_k_full_shape_captures(self, device, case):
        _, interleaved, dtype, m = case
        n, total_k = 96, 1088
        lengths = (0, 37, 0, 1000, 5, 0)
        x = self.makeTensor(total_k, 72, device=device, dtype=dtype)
        b = self.makeTensor(total_k, n, device=device, dtype=dtype)
        x[sum(lengths) :] = b[sum(lengths) :] = float("nan")
        x[:, m:] = float("nan")
        a = x[:, :m].mT
        offs = torch.tensor(lengths, device=device).cumsum(0).to(torch.int32)
        width = 2 * n if interleaved else n
        capture = self.makeTensor(len(lengths), m, width, device=device, dtype=dtype)
        if interleaved:
            backing = torch.full(
                (len(lengths), m, 2 * width), float("nan"), device=device, dtype=dtype
            )
            backing[..., ::2] = capture
            capture = backing[..., ::2]

        def epilogue(acc, captured):
            if interleaved:
                lanes = captured.reshape(*acc.shape, 2)
                return acc * lanes[..., 0] + lanes[..., 1]
            return acc * captured

        def fn(a, b, offs, capture):
            return F.flex_grouped_mm(
                a,
                b,
                offs=offs,
                epilogue_fn=lambda acc: epilogue(acc, capture),
                kernel_options={"backend": "QUACK"},
            )

        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        # Reuse the compiled code with live offsets and captures, including
        # reordered nonempty experts and all-empty experts.
        for index, current_lengths in enumerate(
            (lengths, (5, 0, 37, 0, 1000, 0), (0,) * len(lengths))
        ):
            offs.copy_(torch.tensor(current_lengths, device=device).cumsum(0))
            capture.add_(0.125)
            if index == 0:
                actual, (code,) = run_and_get_code(compiled, a, b, offs, capture)
                self.assertFlexGemmGeneratedCode(code, "cu_seqlens_k=")
                self.assertNotIn("extern_kernels._grouped_mm(", code)
            else:
                actual = compiled(a, b, offs, capture)
            eager = epilogue(F.grouped_mm(a, b, offs=offs), capture)
            self.assertEqual(actual.shape, (len(lengths), m, n))
            self.assertEqual(actual.dtype, dtype)
            self.assertTrue(actual.isfinite().all())
            intervals = itertools.pairwise([0, *offs.tolist()])
            for group, (start, end) in enumerate(intervals):
                with self.subTest(lengths=current_lengths, group=group):
                    expected = epilogue(
                        a[:, start:end].double() @ b[start:end].double(),
                        capture[group].double(),
                    )
                    if start == end:
                        self.assertEqual(
                            actual[group], expected.to(dtype), atol=0, rtol=0
                        )
                        continue
                    self.assertMatchesLowPrecisionEager(
                        actual[group], eager[group], expected, end - start
                    )
                    self.assertWorstElementMatchesLowPrecisionEager(
                        actual[group], eager[group], expected, end - start
                    )

    def test_grouped_mm_varlen_k_constrains_produced_operand_layouts(self, device):
        # x.mT * 0.5 has m-major FX metadata, but Inductor would realize the
        # pointwise result contiguous (K-major) unless lowering fixes the layout.
        x = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(128, 96, device=device)
        offs = torch.tensor([37, 128], device=device, dtype=torch.int32)

        def fn(x, b, offs):
            return F.flex_grouped_mm(
                x.mT * 0.5,
                b * 2,
                offs=offs,
                epilogue_fn=lambda acc: acc,
                kernel_options={"backend": "QUACK"},
            )

        actual = torch.compile(fn, backend="inductor", fullgraph=True)(x, b, offs)
        self.assertGroupedWgradMatches(actual, x.mT * 0.5, b * 2, offs, lambda acc: acc)

    def test_grouped_mm_varlen_k_dynamic_and_cuda_graph(self, device):
        from torch._dynamo.testing import CompileCounterWithBackend

        scale = torch.tensor(0.5, device=device)

        def fn(a, b, offs):
            return F.flex_grouped_mm(
                a,
                b,
                offs=offs,
                epilogue_fn=lambda acc: (acc, acc * scale),
                kernel_options={"backend": "QUACK"},
            )

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True, dynamic=True)
        for lengths in ((37, 0, 75), (0, 41, 104)):
            total_k = sum(lengths)
            a = self.makeTensor(total_k, 64, device=device).mT
            b = self.makeTensor(total_k, 96, device=device)
            offs = torch.tensor(lengths, device=device).cumsum(0).to(torch.int32)
            actual, aux = compiled(a, b, offs)
            self.assertGroupedWgradMatches(actual, a, b, offs, lambda x: x)
            self.assertGroupedWgradMatches(aux, a, b, offs, lambda x: x * scale)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual, aux = compiled(a, b, offs)
        offs.copy_(torch.tensor([41, 80, 145], device=device, dtype=torch.int32))
        scale.fill_(0.75)
        graph.replay()
        self.assertGroupedWgradMatches(actual, a, b, offs, lambda x: x)
        self.assertGroupedWgradMatches(aux, a, b, offs, lambda x: x * scale)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("scalar_epilogue", (False, True))
    def test_grouped_mm_varlen_k_output_alignment(self, device, scalar_epilogue):
        x = self.makeTensor(64, 72, device=device)
        dy = self.makeTensor(64, 104, device=device)
        x[:, 65:] = dy[:, 97:] = float("nan")
        a, b = x[:, :65].mT, dy[:, :97]
        offs = torch.tensor([17, 64], device=device, dtype=torch.int32)

        def epilogue_fn(acc):
            return acc * 0.5 + 0.125 if scalar_epilogue else acc

        def fn(a, b, offs):
            return F.flex_grouped_mm(
                a,
                b,
                offs=offs,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK"},
            )

        compiled = torch.compile(fn, fullgraph=True)
        if scalar_epilogue:
            with self.assertRaisesRegex(
                InductorError, "16-byte aligned output strides"
            ):
                compiled(a, b, offs)
        else:
            self.assertGroupedWgradMatches(
                compiled(a, b, offs), a, b, offs, epilogue_fn
            )

    @parametrize("total_k,experts", ((0, 2), (16, 0)))
    def test_grouped_mm_varlen_k_empty(self, device, total_k, experts):
        a = self.makeTensor(total_k, 64, device=device).mT
        b = self.makeTensor(total_k, 96, device=device)
        offs = torch.zeros(experts, device=device, dtype=torch.int32)

        def fn(a, b, offs):
            return F.flex_grouped_mm(
                a,
                b,
                offs=offs,
                epilogue_fn=lambda acc: acc * 0.5 + 0.125,
                kernel_options={"backend": "QUACK"},
            )

        result = torch.compile(fn, fullgraph=True)(a, b, offs)
        self.assertEqual(
            result, torch.full((experts, 64, 96), 0.125, device=device, dtype=a.dtype)
        )

    def test_grouped_mm_varlen_k_rejects_swap_ab(self, device):
        a = self.makeTensor(128, 64, device=device).mT
        b = self.makeTensor(128, 96, device=device)
        offs = torch.tensor([37, 128], device=device, dtype=torch.int32)

        def fn(a, b, offs):
            return F.flex_grouped_mm(
                a,
                b,
                offs=offs,
                epilogue_fn=lambda acc: acc,
                kernel_options={"backend": "QUACK", "config": {"swap_ab": True}},
            )

        with self.assertRaisesRegex(InductorError, "no supported GemmConfig matches"):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b, offs)


instantiate_device_type_tests(
    TestFlexGemmGroupedWgradDevice, globals(), only_for="cuda"
)


@skipIfNoCuteDSL
@unittest.skipIf(not SM100OrLater, "SM100+ required")
class TestFlexGemmExplicitConfigDevice(FlexGemmTestCase):
    def test_chunked_glu_automatic_dynamic_width(self, device):
        from torch._dynamo.testing import CompileCounterWithBackend

        def epilogue(acc):
            gate, up = acc.chunk(2, -1)
            return torch.nn.functional.silu(gate) * up

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue, kernel_options={"backend": "QUACK"}
            )

        counter = CompileCounterWithBackend("inductor")
        compiled = torch.compile(fn, backend=counter, fullgraph=True)
        a = self.makeTensor(64, 32, device=device) * 0.1
        for index, n in enumerate((128, 192)):
            b = self.makeTensor(n, 32, device=device).t() * 0.1
            if index == 0:
                actual, (code,) = run_and_get_code(compiled, a, b)
                self.assertIn("flex_gemm_epilogue(", code)
                self.assertNotIn("extern_kernels.mm", code)
            else:
                actual = compiled(a, b)
            eager = epilogue(a @ b)
            reference = epilogue(a.double() @ b.double())
            self.assertMatchesLowPrecisionEager(actual, eager, reference, 32)
            self.assertWorstElementMatchesLowPrecisionEager(
                actual, eager, reference, 32
            )
            self.assertEqual(counter.frame_count, index + 1)

    @parametrize("case", ("a_col", "odd_k", "b_row", "output", "n1"))
    def test_matrix_alignment_rejected_during_lowering(self, device, case):
        m, k, n = 129 if case == "a_col" else 128, 65 if case == "odd_k" else 64, 64
        if case in ("b_row", "output"):
            n = 65
        elif case == "n1":
            n = 1
        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, n, device=device)
        if case == "a_col":
            a = a.t().contiguous().t()
        if case == "output":
            b = b.t().contiguous().t()

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=lambda acc: acc, kernel_options={"backend": "QUACK"}
            )

        with self.assertRaisesRegex(
            InductorError, "FlexGEMM QUACK.*16-byte aligned outer strides"
        ):
            torch.compile(fn, fullgraph=True)(a, b)

    @parametrize("kind", ("row", "col"))
    def test_strided_vector_capture(self, device, kind):
        m, k, n = 128, 64, 64
        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, n, device=device)
        bias = self.makeTensor(
            2 * (n if kind == "row" else m), device=device, dtype=torch.float32
        )[::2]

        def fn(a, b, bias):
            value = bias[None, :] if kind == "row" else bias[:, None]
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.float() + value,
                kernel_options={"backend": "QUACK"},
            )

        actual, (code,) = run_and_get_code(
            torch.compile(fn, fullgraph=True), a, b, bias
        )
        value = bias[None, :] if kind == "row" else bias[:, None]
        self.assertMatchesLowPrecisionEager(
            actual, (a @ b).float() + value, a.double() @ b.double() + value.double(), k
        )
        self.assertIn("flex_gemm_epilogue(", code)

    def test_unsupported_capture_dtype_rejected_during_lowering(self, device):
        a = self.makeTensor(128, 64, device=device)
        b = self.makeTensor(64, 64, device=device)
        bias = self.makeTensor(64, device=device, dtype=torch.float64)

        def fn(a, b, bias):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc.float() + bias.float(),
                kernel_options={"backend": "QUACK"},
            )

        with self.assertRaisesRegex(
            InductorError, "does not support capture dtype torch.float64"
        ):
            torch.compile(fn, fullgraph=True)(a, b, bias)

    @parametrize(
        "case",
        (
            # (name, two-CTA config overrides or None to pin only tile_m,
            #  column-major operand or "", rejected)
            ("invalid", {}, "", True),
            ("swapped", dict(swap_ab=True), "a", True),
            ("partial", None, "", False),
            ("k_major_b", {}, "b", False),
            # Each CTA holds 80 of B's N columns (cta_n * 32 = 2560, not % 1024).
            ("k_major_b_partial_atom", dict(tile_n=160), "b", True),
            ("swapped_k_major_partial_atom", dict(tile_n=160, swap_ab=True), "", True),
            ("k_major_b_whole_atoms", dict(tile_n=128), "b", False),
            ("one_cta", dict(tile_m=128, cluster_m=1), "", False),
            ("bf16", {}, "", False),
        ),
        name_fn=lambda case: case[0],
    )
    @recover_orig_fp32_precision
    def test_tf32_config_respects_mn_smem_atom(self, device, case):
        if torch.cuda.get_device_capability()[0] not in (10, 11):
            self.skipTest("requires the SM100/SM110 TF32 mainloop")
        name, overrides, col_major, rejected = case
        torch.set_float32_matmul_precision("high")
        dtype = torch.bfloat16 if name == "bf16" else torch.float32
        a = self.makeTensor(128, 64, device=device, dtype=dtype).sign_()
        b = self.makeTensor(64, 128, device=device, dtype=dtype).sign_()
        if col_major == "a":
            a = a.t().contiguous().t()
        if col_major == "b":
            b = b.t().contiguous().t()
        config = {"tile_m": 256, "is_dynamic_persistent": False}
        if overrides is not None:
            two_cta = dict(tile_n=32, cluster_m=2, cluster_n=1, swap_ab=False)
            config |= two_cta | overrides

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: acc,
                kernel_options={"backend": "QUACK", "config": config},
            )

        compiled = torch.compile(fn, fullgraph=True)
        if rejected:
            with self.assertRaisesRegex(
                InductorError, "no supported GemmConfig matches"
            ):
                compiled(a, b)
        else:
            actual, (code,) = run_and_get_code(compiled, a, b)
            # Small integer inputs make TF32 and bf16 dot products exact.
            self.assertEqual(actual, (a.double() @ b.double()).to(dtype))
            self.assertIn("flex_gemm_epilogue(", code)
            self.assertNotIn("extern_kernels.mm", code)

    def test_mm_explicit_config_matches_reference(self, device):
        def epilogue_fn(acc):
            return (acc + 1).relu()

        config = next(
            config for config in self.quackGemmConfigs(device) if config.swap_ab
        )
        config_key = self.quackConfigKey(config)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": dict(config_key)},
            )

        a = torch.randn(128, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        actual, (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertIn("gemm_epilogue as flex_gemm_epilogue", code)
        self.assertIn(f"config={tuple(sorted(config_key))!r}", code)

    @parametrize("autotune", (False, True))
    def test_mm_partial_config_matches_reference(self, device, autotune):
        def epilogue_fn(acc):
            return (acc + 1).relu()

        config = next(
            config for config in self.quackGemmConfigs(device) if config.swap_ab
        )
        pinned = {
            name: getattr(config, name)
            for name in ("tile_m", "tile_n", "cluster_m", "cluster_n", "swap_ab")
        }

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "config": pinned,
                    "autotune": autotune,
                },
            )

        a = torch.randn(128, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        with self.limitEpiModAutotune():
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b),
            epilogue_fn(a.double() @ b.double()),
            a.shape[1],
        )
        self.assertIn("gemm_epilogue as flex_gemm_epilogue", code)
        for item in pinned.items():
            self.assertIn(repr(item), code)

    @parametrize(
        "autotune",
        (False, True),
        name_fn=lambda autotune: "autotune" if autotune else "default",
    )
    def test_mm_emits_flex_gemm_debug_report(self, device, autotune):
        import logging

        from torch._inductor.kernel.flex_gemm.debug import flex_gemm_log

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=torch.relu,
                kernel_options={"backend": "QUACK", "autotune": autotune},
            )

        a = torch.randn(128, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
        with (
            self.limitEpiModAutotune(),
            self.assertLogs(flex_gemm_log, level="DEBUG") as records,
        ):
            actual = torch.compile(fn, backend="inductor", fullgraph=True)(a, b)
        self.assertEqual(actual, torch.relu(a @ b))

        concise = "\n".join(
            record.getMessage()
            for record in records.records
            if record.levelno == logging.INFO
        )
        phases = (
            " ===== PROBLEM =====",
            " ===== ANALYSIS =====",
            " ===== LOWERING PLAN =====",
            " ===== CONFIG CANDIDATES =====",
        )
        positions = tuple(concise.index(phase) for phase in phases)
        self.assertEqual(positions, tuple(sorted(positions)))
        self.assertIn("gemm_op: aten.mm.default", concise)
        self.assertIn("outputs:\n  main: relu", concise)
        self.assertIn(f"mode: {'autotune' if autotune else 'default'}", concise)
        self.assertIn(f"candidates: {2 if autotune else 1}", concise)
        self.assertNotIn("GENERATED EPILOGUE", concise)

        verbose = "\n".join(
            record.getMessage()
            for record in records.records
            if record.levelno == logging.DEBUG
        )
        self.assertIn(" ===== ANALYSIS DETAILS =====", verbose)
        self.assertIn(" ===== GENERATED EPILOGUE =====", verbose)
        self.assertIn("@cute.jit", verbose)

    @parametrize("dtype", (torch.bfloat16, torch.float16))
    @parametrize("cluster_n,dynamic", ((1, True), (2, False)))
    def test_mm_tuned_skinny_candidates(self, device, dtype, cluster_n, dynamic):
        if torch.cuda.get_device_capability(device)[0] != 10:
            self.skipTest("SM100-family search configurations")

        def skinny_candidate(legal, **kwargs):
            choices = flex_gemm_search_space(legal, **kwargs)
            wanted = dict(
                tile_m=128,
                tile_n=32,
                cluster_m=2,
                cluster_n=cluster_n,
                swap_ab=True,
                is_dynamic_persistent=dynamic,
            )
            choices = tuple(
                c
                for c in choices
                if all(dict(c)[name] == value for name, value in wanted.items())
            )
            self.assertTrue(choices, "skinny candidate missing from production search")
            return choices

        def epilogue(acc):
            return F.silu(acc.float()).to(acc.dtype)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = self.makeTensor(32, 128, device=device, dtype=dtype)
        b = self.makeTensor(512, 128, device=device, dtype=dtype).t()
        # Exercise each new candidate without bypassing production search/legality.
        with mock.patch.object(lowering, "flex_gemm_search_space", skinny_candidate):
            actual = torch.compile(fn, fullgraph=True)(a, b)
        self.assertMatchesLowPrecisionEager(
            actual, epilogue(a @ b), epilogue(a.double() @ b.double()), a.shape[1]
        )

    def test_addmm_swap_ab_matches_non_swap_and_reference(self, device):
        m, n, k = 128, 192, 64
        bias = self.makeTensor(m, n, device=device)
        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, n, device=device)

        def epilogue_fn(acc):
            return acc.relu()

        def run(swap_ab):
            def fn(bias, a, b):
                return flex_gemm(
                    torch.addmm,
                    (bias, a, b),
                    epilogue_fn,
                    gemm_kwargs={"beta": 0.5, "alpha": 1.5},
                    kernel_options={
                        "backend": "QUACK",
                        "config": {"swap_ab": swap_ab},
                    },
                )

            torch._dynamo.reset()
            return torch.compile(fn, backend="inductor", fullgraph=True)(bias, a, b)

        swapped = run(True)
        non_swapped = run(False)
        self.assertEqual(swapped, non_swapped)
        self.assertMatchesLowPrecisionEager(
            swapped,
            epilogue_fn(torch.addmm(bias, a, b, beta=0.5, alpha=1.5)),
            epilogue_fn(
                torch.addmm(bias.double(), a.double(), b.double(), beta=0.5, alpha=1.5)
            ),
            k,
        )

    def test_mm_swap_ab_captures_and_aux_match_non_swap(self, device):
        m, n, k = 128, 192, 64
        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, n, device=device)
        col_bias = self.makeTensor(m, 1, device=device, dtype=torch.float32)
        row_scale = self.makeTensor(1, n, device=device, dtype=torch.float32)
        tile_bias = self.makeTensor(m, n, device=device, dtype=torch.float32)
        scalar = self.makeTensor(1, 1, device=device, dtype=torch.float32)

        def epilogue_fn(acc):
            biased = ((acc.float() + col_bias) * row_scale + tile_bias) * scalar
            return biased.relu(), acc.float() * row_scale + tile_bias

        def run(swap_ab):
            def fn(a, b, col_bias, row_scale, tile_bias, scalar):
                return F.flex_mm(
                    a,
                    b,
                    epilogue_fn=epilogue_fn,
                    kernel_options={
                        "backend": "QUACK",
                        "config": {"swap_ab": swap_ab},
                    },
                )

            torch._dynamo.reset()
            return torch.compile(fn, backend="inductor", fullgraph=True)(
                a, b, col_bias, row_scale, tile_bias, scalar
            )

        swapped, swapped_aux = run(True)
        non_swapped, non_swapped_aux = run(False)
        self.assertEqual(swapped, non_swapped)
        self.assertEqual(swapped_aux, non_swapped_aux)
        low_precision_acc = a @ b
        high_precision_acc = a.double() @ b.double()
        self.assertMatchesLowPrecisionEager(
            swapped,
            epilogue_fn(low_precision_acc)[0],
            (
                (
                    (high_precision_acc + col_bias.double()) * row_scale.double()
                    + tile_bias.double()
                )
                * scalar.double()
            ).relu(),
            k,
        )
        self.assertMatchesLowPrecisionEager(
            swapped_aux,
            epilogue_fn(low_precision_acc)[1],
            high_precision_acc * row_scale.double() + tile_bias.double(),
            k,
        )

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    def test_mm_tuple_aux_blocked_output_local_n_reduce(self, device):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._vendor.quack.gemm_config import GemmConfig

        m = n = k = 256
        group = 32

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            return acc, to_blocked(grouped.amax(-1))

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.eye(m, k, device=device, dtype=torch.bfloat16)
        rows = torch.arange(k, device=device)[:, None]
        cols = torch.arange(n, device=device)[None, :]
        b = (1 + (rows // 128) * 16 + ((cols // group) // 4) * 4).to(torch.bfloat16)
        (actual, blocked), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_blocked = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(blocked, expected_blocked)
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        self.assertNotIn("flex_gemm.to_blocked", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize("case", (("mx", 32), ("nvfp4", 16)), name_fn=lambda case: case[0])
    def test_mm_tuple_aux_quant_blocked_128x4_local_n_reduce(self, device, case):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._vendor.quack.gemm_config import GemmConfig

        case_name, group = case
        scale_fn = mx_e8m0_scale if case_name == "mx" else nvfp4_e4m3_scale
        m = n = k = 256

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            return acc, to_blocked(scale_fn(grouped.abs().amax(-1)))

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.eye(m, k, device=device, dtype=torch.bfloat16)
        rows = torch.arange(k, device=device)[:, None]
        cols = torch.arange(n, device=device)[None, :]
        b = (2.0 ** ((rows % 4) + ((cols // group) % 4))).to(torch.bfloat16)
        (actual, blocked), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_blocked = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(blocked.view(torch.uint8), expected_blocked.view(torch.uint8))
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        if case_name == "mx":
            self.assertMxScaleCode(code)
        else:
            self.assertNvfp4ScaleCode(code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize("chunked", (False, True))
    @parametrize("lane", (0, 1))
    def test_mm_single_lane_fragment_mean(self, device, chunked, lane):
        m, k, hidden = 129, 128, 160
        group = 16 if lane == 0 else 32

        def epilogue(acc):
            if chunked:
                selected = acc.chunk(2, dim=-1)[lane]
            else:
                selected = acc.reshape(m, hidden, 2)[..., lane]
            grouped = selected.reshape(m, -1, group)
            mean = grouped.mean(-1, keepdim=True)
            main = (grouped * (mean + 1.25)).reshape(m, hidden)
            return (main,) if lane == 0 else (main, mean.squeeze(-1) * 1.75 + 0.25)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue(acc.float()),
                kernel_options={"backend": "QUACK"},
            )

        a = self.makeTensor(m, k, device=device)
        weight = self.makeTensor(2 * hidden, k, device=device)
        unused = 1 - lane
        if chunked:
            weight[unused * hidden : (unused + 1) * hidden].fill_(float("nan"))
        else:
            weight[unused::2].fill_(float("nan"))
        b = weight.t() if chunked else weight.t().contiguous()
        actual = torch.compile(fn, fullgraph=True)(a, b)
        reference = epilogue(a.double() @ b.double())
        eager = epilogue((a @ b).float())
        for result, expected, low in zip(actual, reference, eager, strict=True):
            self.assertTrue(result.isfinite().all())
            self.assertMatchesLowPrecisionEager(result, low, expected, k)
            self.assertEqual(result.double(), expected, atol=1e-5, rtol=5e-4)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize(
        "stage",
        (
            "before_pairing",
            "after_pairing",
            "after_pairing_chunked",
            "after_reduction",
            "typed_where",
            "integer_condition",
        ),
    )
    def test_mm_paired_fragment_scalar_capture(self, device, stage):
        m, k, hidden, group = 129, 128, 160, 32
        chunked = stage == "after_pairing_chunked"

        def epilogue(acc, scalar):
            if stage == "before_pairing":
                acc = acc * scalar
            if chunked:
                left, right = acc.chunk(2, dim=-1)
            else:
                pairs = acc.reshape(m, hidden, 2)
                left, right = pairs[..., 0], pairs[..., 1]
            values = left + right
            if stage.startswith("after_pairing"):
                values = values * scalar
            elif stage == "typed_where":
                values = torch.where(values > 0, scalar, -scalar)
            elif stage == "integer_condition":
                values = torch.where(scalar.bitwise_and(1).bool(), values, -values)
            grouped = values.reshape(m, -1, group)
            partial = grouped.sum(-1, keepdim=True)
            if stage == "after_reduction":
                partial = partial * scalar
            return (grouped * partial).reshape(m, hidden), partial.squeeze(-1)

        def fn(a, b, scalar):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue(acc.float(), scalar),
                kernel_options={"backend": "QUACK"},
            )

        a = self.makeTensor(m, k, device=device)
        weight = self.makeTensor(2 * hidden, k, device=device)
        b = weight.t() if chunked else weight.t().contiguous()
        dtype = (
            torch.int64
            if stage == "integer_condition"
            else torch.bfloat16
            if chunked
            else torch.float32
        )
        scalar = torch.empty(1, device=device, dtype=dtype)
        if stage == "typed_where":
            scalar = scalar.reshape(())
        elif chunked:
            scalar = scalar.reshape(1, 1)
        compiled = torch.compile(fn, fullgraph=True)
        scales = (2**24 + 1, 2**24) if stage == "integer_condition" else (1.625, -2.25)
        for scale in scales:
            scalar.fill_(scale)
            actual = compiled(a, b, scalar)
            reference_scalar = scalar.double() if scalar.is_floating_point() else scalar
            reference = epilogue(a.double() @ b.double(), reference_scalar)
            eager = epilogue((a @ b).float(), scalar)
            for result, expected, low in zip(actual, reference, eager, strict=True):
                self.assertTrue(result.isfinite().all())
                self.assertEqual(result.dtype, torch.float32)
                self.assertMatchesLowPrecisionEager(result, low, expected, k)
                self.assertEqual(result.double(), expected, atol=1e-5, rtol=5e-4)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize(
        "case",
        (("cross_row", 48, 2, 64), ("fragment_tile", 160, 1, 160)),
        name_fn=lambda case: case[0],
    )
    def test_mm_paired_fragment_rejects_unsafe_geometry(self, device, case):
        _, hidden, row_merge, tile_n = case
        m, k, group = 4, 128, 32

        def epilogue(acc):
            pairs = acc.float().view(m, hidden, 2)
            values = pairs[..., 0] + pairs[..., 1]
            rows = m // row_merge
            # Separate row regrouping from reduction grouping to reach the
            # physical-row / complete-fragment checks, not reshape validation.
            grouped = values.reshape(rows, -1).reshape(rows, -1, group)
            return (grouped * grouped.sum(-1, keepdim=True)).reshape(m, hidden)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue,
                kernel_options={"backend": "QUACK", "config": {"tile_n": tile_n}},
            )

        a = self.makeTensor(m, k, device=device)
        b = self.makeTensor(k, 2 * hidden, device=device)
        with self.assertRaisesRegex(InductorError, "no .*GemmConfig"):
            torch.compile(fn, fullgraph=True)(a, b)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize(
        "case",
        (
            ("interleaved", False),
            ("interleaved", True),
            ("chunk", False),
            ("chunk", True),
            ("chunk_view", True),
        ),
        name_fn=lambda case: f"{case[0]}_store_{case[1]}",
    )
    def test_mm_paired_fragment_sum_optional_store(self, device, case):
        spelling, store_partials = case
        chunked = spelling != "interleaved"
        k, hidden, group = 128, 160, 32

        def epilogue(acc):
            m = acc.shape[0]
            if spelling == "chunk_view":
                halves = acc.view(m, 2, hidden)
                left, right = halves.select(1, 0), halves.select(1, 1)
            elif chunked:
                left, right = acc.chunk(2, dim=-1)
            else:
                pairs = acc.reshape(m, hidden, 2)
                left, right = pairs[..., 0], pairs[..., 1]
            values = (left + right).reshape(m, -1, group).tanh()
            # Pointwise work after the view must not require returning the partial.
            # SUM detects double-folding that an idempotent MAX would hide.
            partial = values.sum(-1, keepdim=True)
            main = (values * partial).reshape(m, hidden)
            return (main, partial.squeeze(-1)) if store_partials else (main,)

        options = {"backend": "QUACK", "autotune": spelling == "chunk"}
        if not chunked and not store_partials:
            # Legal counterpart to the no-store tile_n=160 rejection.
            options["config"] = {"tile_n": 128}

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue(acc.float()),
                kernel_options=options,
            )

        weight = self.makeTensor(2 * hidden, k, device=device)
        b = weight.t() if chunked else weight.t().contiguous()
        compiled = torch.compile(fn, fullgraph=True)
        with self.limitEpiModAutotune():
            for m in (129, 145):
                a = self.makeTensor(m, k, device=device)
                torch._dynamo.mark_dynamic(a, 0, min=1, max=256)
                actual = compiled(a, b)
                expected = epilogue(a.double() @ b.double())
                eager = epilogue((a @ b).float())
                for result, reference, eager_result in zip(
                    actual, expected, eager, strict=True
                ):
                    self.assertTrue(result.isfinite().all())
                    self.assertMatchesLowPrecisionEager(
                        result, eager_result, reference, k
                    )
                    self.assertEqual(result.double(), reference, atol=1e-5, rtol=5e-4)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize("format_name", ("mx", "nvfp4"))
    @parametrize("chunked", (False, True))
    def test_mm_nested_tensorssa_quant_scale_matches_reference(
        self, device, format_name, chunked
    ):
        from torch._vendor.quack.blockscaled.quantize import dequant_operand

        hidden, k = 160, 128
        group = 32 if format_name == "mx" else 16
        scale_fn = mx_e8m0_scale if format_name == "mx" else nvfp4_e4m3_scale

        def activation(acc):
            if chunked:
                gate, up = acc.chunk(2, dim=-1)
            else:
                pairs = acc.view(acc.shape[0], hidden, 2)
                gate, up = pairs[..., 0], pairs[..., 1]
            return F.silu(gate.float()) * up.float()

        def epilogue_fn(acc):
            value = activation(acc)
            grouped = value.view(value.shape[0], -1, group)
            scale = scale_fn(grouped.abs().amax(-1, keepdim=True))
            normalized = grouped * scale.float().reciprocal()
            if format_name == "mx":
                payload = (
                    normalized.view_as(value)
                    .clamp(-448.0, 448.0)
                    .to(torch.float8_e4m3fn)
                )
            else:
                payload = nvfp4_pack(normalized.view(value.shape[0], -1, 2))
            return payload, to_blocked(scale.squeeze(-1))

        config = {"tile_m": 128, "tile_n": 256, "cluster_m": 1, "cluster_n": 1}

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        torch.manual_seed(0)
        weight = torch.randn(2 * hidden, k, device=device, dtype=torch.bfloat16)
        weight /= k**0.25
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        # Cross the blocked-scale padding boundary on the same compiled callable.
        for m in (128, 129):
            with self.subTest(m=m):
                a = torch.randn(m, k, device=device, dtype=torch.bfloat16) / k**0.25
                torch._dynamo.mark_dynamic(a, 0, min=1, max=256)
                payload, scale = compiled(a, weight.t())

                reference = activation(a.float() @ weight.float().t())
                reference_scale = scale_fn(
                    reference.view(m, -1, group).abs().amax(-1, keepdim=True)
                )
                # Every blocked byte, including padding, matches the dense reference.
                self.assertEqual(
                    scale.view(torch.uint8),
                    to_blocked(reference_scale.squeeze(-1)).view(torch.uint8),
                )
                normalized = (
                    reference.view(m, -1, group) * reference_scale.float().reciprocal()
                )
                if format_name == "mx":
                    expected_payload = normalized.view(m, hidden).clamp(-448.0, 448.0)
                    self.assertEqual(
                        payload.float(),
                        expected_payload.to(torch.float8_e4m3fn).float(),
                        atol=0.5,
                        rtol=0,
                    )
                repeated_scale = reference_scale.float().expand(-1, -1, group)
                repeated_scale = repeated_scale.reshape(m, hidden)
                values = (
                    payload.float() if format_name == "mx" else dequant_operand(payload)
                )
                half_gap = 16.0 if format_name == "mx" else 1.0
                bound = repeated_scale * half_gap * 1.05 + 1e-2
                if format_name == "nvfp4":
                    bound = bound + 6.0 * 2.0**-10
                self.assertTrue(
                    ((values * repeated_scale - reference).abs() <= bound).all()
                )

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize(
        "case",
        (
            (
                {"swap_ab": True},
                "swap_ab=True",
            ),
            ({"tile_n": 32}, "no .*GemmConfig.*config_constraints"),
            ({"tile_n": 160}, "no .*GemmConfig.*config_constraints"),
        ),
        name_fn=lambda case: str(case[0]),
    )
    def test_mm_nested_tensorssa_quant_rejects_unsafe_config(self, device, case):
        config, error = case
        m = hidden = k = 128

        def epilogue_fn(acc):
            gate, up = acc.chunk(2, dim=-1)
            value = F.silu(gate.float()) * up.float()
            grouped = value.view(m, -1, 16)
            scale = nvfp4_e4m3_scale(grouped.abs().amax(-1, keepdim=True))
            normalized = grouped * scale.float().reciprocal()
            return (
                nvfp4_pack(normalized.view(m, -1, 2)),
                to_blocked(scale.squeeze(-1)),
            )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        weight = torch.randn(2 * hidden, k, device=device, dtype=torch.bfloat16)
        b = weight.t()
        with self.assertRaisesRegex(InductorError, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    def test_mm_tuple_aux_blocked_output_zero_fills_padding(self, device):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._vendor.quack.gemm_config import GemmConfig

        m, n, k, group = 129, 80, 256, 16

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            return acc, to_blocked(grouped.amax(-1))

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.eye(m, k, device=device, dtype=torch.bfloat16)
        rows = torch.arange(k, device=device)[:, None]
        cols = torch.arange(n, device=device)[None, :]
        b = (1 + (rows % 4) + ((cols // group) % 4)).to(torch.bfloat16)
        (actual, blocked), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_blocked = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(blocked, expected_blocked)
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        self.assertNotIn("triton_poi_fused", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize("blocked", (False, True))
    def test_mm_output_contraction_with_local_reduce_output(self, device, blocked):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._vendor.quack.gemm_config import GemmConfig

        m = n = k = 256
        reduce_group = 16

        def epilogue_fn(acc):
            pairs = acc.float().view(m, -1, 2)
            grouped = acc.float().view(m, -1, reduce_group)
            scale = nvfp4_e4m3_scale(grouped.abs().amax(-1))
            return (
                (pairs[..., 0] - pairs[..., 1]).to(acc.dtype),
                to_blocked(scale) if blocked else scale,
            )

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.eye(m, k, device=device, dtype=torch.bfloat16)
        rows = torch.arange(k, device=device)[:, None]
        cols = torch.arange(n, device=device)[None, :]
        b = (2.0 ** (((rows + cols) % 7) - 3)).to(torch.bfloat16)
        (actual, scale), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )
        expected, expected_scale = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.5)
        self.assertEqual(scale.view(torch.uint8), expected_scale.view(torch.uint8))
        self.assertIn("OutputContraction(group=2", code)
        self.assertIn("local_reduce=FlexGemmRuntimeLocalReducePlan", code)
        if blocked:
            self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    def test_mm_tuple_aux_blocked_output_tuned_multitile(self, device):
        from torch._higher_order_ops.flex_gemm import to_blocked

        m = n = 512
        k, group = 64, 32

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            return acc, to_blocked(grouped.amax(-1))

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = torch.zeros(m, k, device=device, dtype=torch.bfloat16)
        a[:k] = torch.eye(k, device=device, dtype=torch.bfloat16)
        rows = torch.arange(k, device=device)[:, None]
        cols = torch.arange(n, device=device)[None, :]
        b = (1 + (rows % 4) + ((cols // group) % 4)).to(torch.bfloat16)
        with self.limitEpiModAutotune():
            (actual, blocked), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )
        expected, expected_blocked = epilogue_fn(a @ b)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(blocked, expected_blocked)
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        self.assertIn("config=((", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    def test_mm_tuple_aux_blocked_output_dynamic_shapes(self, device):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._vendor.quack.gemm_config import GemmConfig

        k, group = 256, 16

        def epilogue_fn(acc):
            grouped = acc.float().view(acc.shape[0], -1, group)
            return acc, to_blocked(grouped.amax(-1))

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                swap_ab=False,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        initial_a = torch.eye(128, k, device=device, dtype=torch.bfloat16)
        initial_b = torch.randn(k, 64, device=device, dtype=torch.bfloat16)
        torch._dynamo.mark_dynamic(initial_a, 0)
        torch._dynamo.mark_dynamic(initial_b, 1)
        compiled = torch.compile(fn, backend="inductor", fullgraph=True)
        for a, b in (
            (initial_a, initial_b),
            (
                torch.eye(129, k, device=device, dtype=torch.bfloat16),
                torch.randn(k, 80, device=device, dtype=torch.bfloat16),
            ),
            (
                torch.eye(256, k, device=device, dtype=torch.bfloat16),
                torch.randn(k, 128, device=device, dtype=torch.bfloat16),
            ),
        ):
            actual, blocked = compiled(a, b)
            expected, expected_blocked = epilogue_fn(a @ b)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(blocked, expected_blocked)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize("quantized", (False, True))
    def test_mm_tuple_aux_blocked_output_supports_swap_ab(self, device, quantized):
        from torch._higher_order_ops.flex_gemm import to_blocked
        from torch._vendor.quack.gemm_config import GemmConfig

        m, n, k = 257, 288, 64
        group = 16 if quantized else 32

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            scale = grouped.amax(-1)
            if quantized:
                scale = nvfp4_e4m3_scale(scale)
            return acc, to_blocked(scale)

        def run(a, b, swap_ab):
            config = dataclasses.asdict(
                GemmConfig(
                    tile_m=256,
                    tile_n=256,
                    pingpong=False,
                    is_dynamic_persistent=True,
                    cluster_m=2,
                    cluster_n=1,
                    swap_ab=swap_ab,
                    device_capacity=torch.cuda.get_device_capability(device)[0],
                )
            )
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        b = torch.randn(k, n, device=device, dtype=torch.bfloat16)
        expected = torch.compile(
            lambda a, b: run(a, b, False), backend="inductor", fullgraph=True
        )(a, b)
        actual, (code,) = run_and_get_code(
            torch.compile(
                lambda a, b: run(a, b, True), backend="inductor", fullgraph=True
            ),
            a,
            b,
        )
        self.assertEqual(actual, expected)
        self.assertIn("flex_gemm_output_layout.BLOCKED_128X4", code)
        self.assertIn("('swap_ab', True)", code)

    def test_mm_tuple_aux_blocked_output_rejects_axis_m(self, device):
        from torch._higher_order_ops.flex_gemm import to_blocked

        m = n = 128
        group = 16

        def epilogue_fn(acc):
            grouped = acc.float().view(-1, group, n)
            return acc, to_blocked(grouped.amax(1))

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = self.makeTensor(m, 64, device=device)
        b = self.makeTensor(64, n, device=device)
        with self.assertRaisesRegex(
            Exception, "blocked local-reduce outputs currently support only axis 1"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_mm_tuple_aux_blocked_output_rejects_intermediate_transform(self, device):
        from torch._higher_order_ops.flex_gemm import to_blocked

        m = n = 128
        group = 16

        def epilogue_fn(acc):
            grouped = acc.float().view(m, -1, group)
            return acc, to_blocked(grouped.amax(-1)) + 1

        def fn(a, b):
            return F.flex_mm(
                a, b, epilogue_fn=epilogue_fn, kernel_options={"backend": "QUACK"}
            )

        a = self.makeTensor(m, 64, device=device)
        b = self.makeTensor(64, n, device=device)
        with self.assertRaisesRegex(
            Exception, "output layout transforms must be returned directly"
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @parametrize("autotune", (False, True))
    def test_mm_swap_ab_supports_local_n_reduce(self, device, autotune):
        m = n = 128
        group = 16

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), x.sum(-1)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "config": {"swap_ab": True},
                    "autotune": autotune,
                },
            )

        a = self.makeTensor(m, 64, device=device)
        b = self.makeTensor(64, n, device=device)
        with self.limitEpiModAutotune():
            (actual, aux), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertIn("('swap_ab', True)", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize(
        "case",
        (
            ("local_n_g16", 16, True),
            ("local_n_g64", 64, True),
            ("local_n_g128_nonpersistent", 128, False),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_n_reduce_supports_swap_ab(self, device, case):
        from torch._vendor.quack.gemm_config import GemmConfig

        _, group, dynamic = case
        m, n = 512, 256

        def epilogue_fn(acc):
            partial = acc.float().view(m, -1, group).mean(-1)
            return acc.relu(), partial

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=256,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=dynamic,
                cluster_m=2,
                cluster_n=1,
                swap_ab=True,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, n, device=device, dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertIn("('swap_ab', True)", code)
        self.assertIn(f"group={group}", code)

    @parametrize(
        "case",
        (
            (
                "unaligned_n",
                293,
                "relu",
                "mat2 requires.*16-byte aligned outer strides",
            ),
            (
                "local_n_reduce_feed_main",
                128,
                "n_feed_main",
                "no .*config_constraints.*swap_ab",
            ),
            (
                "local_m_reduce",
                128,
                "m_reduce",
                "no supported GemmConfig matches config_constraints",
            ),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_swap_ab_rejects_unsupported_epilogue(self, device, case):
        _, n, kind, error = case
        m, group = 128, 16

        def relu(acc):
            return acc.float().relu()

        def n_feed_main(acc):
            x = acc.float().view(m, -1, group)
            return (x * (x.sum(-1, keepdim=True) + 1.0)).view(m, n)

        def m_reduce(acc):
            return acc.relu(), acc.float().view(-1, group, n).sum(1)

        epilogue_fn = {
            "relu": relu,
            "n_feed_main": n_feed_main,
            "m_reduce": m_reduce,
        }[kind]

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={
                    "backend": "QUACK",
                    "config": {"swap_ab": True},
                },
            )

        a = self.makeTensor(m, 64, device=device)
        b = self.makeTensor(64, n, device=device)
        with self.assertRaisesRegex(InductorError, error):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    def test_mm_tuned_swap_candidate_captured_args_matches_reference(self, device):
        import torch._vendor.quack.gemm_runtime.autotune as epi_autotune

        m = n = 256
        swap_config = next(
            config
            for config in self.quackGemmConfigs(device)
            if config.swap_ab
            and config.tile_m == 256
            and config.tile_n == 256
            and config.cluster_m == 2
            and config.cluster_n == 1
        )

        def epilogue_fn(acc, row, col):
            return (acc.float() + row) * col

        def fn(a, b, row, col):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=lambda acc: epilogue_fn(acc, row, col),
                kernel_options={"backend": "QUACK", "autotune": True},
            )

        a = self.makeTensor(m, 64, device=device)
        b = self.makeTensor(64, n, device=device)
        row = self.makeTensor(1, n, device=device, dtype=torch.float32)
        col = self.makeTensor(m, 1, device=device, dtype=torch.float32)
        with mock.patch.object(
            epi_autotune, "_config_space", return_value=(swap_config,)
        ):
            actual, (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True),
                a,
                b,
                row,
                col,
            )
        self.assertMatchesLowPrecisionEager(
            actual,
            epilogue_fn(a @ b, row, col),
            epilogue_fn(a.double() @ b.double(), row.double(), col.double()),
            a.shape[1],
        )
        self.assertIn("config=((", code)
        self.assertIn("('swap_ab', True)", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize("group", (64, 128))
    def test_mm_tuple_aux_local_n_reduce_supports_clustered_tile_m256(
        self, device, group
    ):
        from torch._vendor.quack.gemm_config import GemmConfig

        m = n = 256

        def epilogue_fn(acc):
            x = acc.float().view(m, -1, group)
            return acc.relu(), x.sum(-1)

        expected_config = GemmConfig(
            tile_m=256,
            tile_n=256,
            pingpong=False,
            cluster_m=2,
            cluster_n=1,
            device_capacity=torch.cuda.get_device_capability(device)[0],
        )
        config_key = self.quackConfigKey(expected_config)
        config = dict(config_key)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, n, device=device, dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertLocalReduceAuxCode(code, group)
        self.assertIn(f"config={tuple(sorted(config_key))!r}", code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    def test_mm_tuned_local_reduce_supports_max_autotune(self, device):
        """Keep mutable local-reduce outputs out of deferred template selection."""
        from torch._inductor import config as inductor_config

        m, n, group = 256, 512, 512

        def epilogue_fn(acc):
            partials = acc.float().view(m, -1, group).sum(-1)
            return acc.relu(), partials

        def fn(a, b):
            actual, partials = F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "autotune": True},
            )
            return actual, partials.sum(-1)

        a = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, n, device=device, dtype=torch.bfloat16)
        with inductor_config.patch(max_autotune=True):
            (actual, reduced), (code,) = run_and_get_code(
                torch.compile(fn, backend="inductor", fullgraph=True), a, b
            )

        expected, expected_partials = epilogue_fn(a @ b)
        high_precision_expected, high_precision_partials = epilogue_fn(
            a.double() @ b.double()
        )
        self.assertMatchesLowPrecisionEager(
            actual,
            expected,
            high_precision_expected,
            a.shape[1],
        )
        torch.testing.assert_close(
            reduced,
            high_precision_partials.float().sum(-1),
            atol=1e-3,
            rtol=1e-3,
        )
        FileCheck().check("config=((").check(
            "local_reduce=FlexGemmRuntimeLocalReducePlan"
        ).check(self.localReduceGeometryPattern(group, 1)).run(code)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    def test_mm_full_tile_local_reduce_checks_actual_n_warp_layout(self, device):
        """Reject a host-approved full-N group when the kernel layout splits N."""
        from torch._vendor.quack.gemm_config import GemmConfig

        m = n = group = 256

        def epilogue_fn(acc):
            partials = acc.float().view(m, -1, group).sum(-1)
            return acc.relu(), partials

        config = dataclasses.asdict(
            GemmConfig(
                tile_m=128,
                tile_n=256,
                pingpong=False,
                is_dynamic_persistent=True,
                cluster_m=2,
                cluster_n=1,
                device_capacity=torch.cuda.get_device_capability(device)[0],
            )
        )

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, n, device=device, dtype=torch.bfloat16)
        with self.assertRaisesRegex(
            Exception,
            "no supported GemmConfig matches config_constraints",
        ):
            torch.compile(fn, backend="inductor", fullgraph=True)(a, b)

    @unittest.skipIf(SM120OrLater, "SM100 config required")
    @parametrize(
        "case",
        (
            ("local_n_g32_tile64", 1, 32, 128, 64, 2, 2),
            ("local_n_g16_tile160", 1, 16, 128, 160, 2, 2),
            ("local_n_g32_tile192", 1, 32, 128, 192, 2, 1),
            ("local_n_g32_tile224", 1, 32, 256, 224, 2, 2),
            ("local_n_g32_tile256", 1, 32, 128, 256, 2, 2),
            ("local_n_g64_tile_m128", 1, 64, 128, 256, 2, 1),
            ("local_n_g128_tile_m128", 1, 128, 128, 256, 2, 1),
            ("local_n_full_tile256_tile_m256", 1, 256, 256, 256, 2, 1),
            ("local_n_full_tile512_tile_m256", 1, 512, 256, 512, 2, 1),
            ("local_m_g128_tile160", 0, 128, 128, 160, 1, 1),
            ("local_m_g64_tile_m256", 0, 64, 256, 256, 2, 1),
            ("local_m_g128_tile_m256", 0, 128, 256, 256, 2, 1),
        ),
        name_fn=lambda case: case[0],
    )
    def test_mm_tuple_aux_local_reduce_supports_expanded_configs(self, device, case):
        from torch._vendor.quack.gemm_config import GemmConfig

        _, axis, group, tile_m, tile_n, cluster_m, cluster_n = case
        m = max(tile_m, group, 256)
        n = max(tile_n, group if axis == 1 else 256)

        def epilogue_fn(acc):
            if axis == 1:
                partial = acc.float().view(m, -1, group).sum(-1)
            else:
                partial = acc.float().view(-1, group, n).sum(1)
            return acc.relu(), partial

        expected_config = GemmConfig(
            tile_m=tile_m,
            tile_n=tile_n,
            pingpong=False,
            cluster_m=cluster_m,
            cluster_n=cluster_n,
            device_capacity=torch.cuda.get_device_capability(device)[0],
        )
        config_key = self.quackConfigKey(expected_config)
        config = dict(config_key)

        def fn(a, b):
            return F.flex_mm(
                a,
                b,
                epilogue_fn=epilogue_fn,
                kernel_options={"backend": "QUACK", "config": config},
            )

        a = torch.randn(m, 64, device=device, dtype=torch.bfloat16)
        b = torch.randn(64, n, device=device, dtype=torch.bfloat16)
        (actual, aux), (code,) = run_and_get_code(
            torch.compile(fn, backend="inductor", fullgraph=True), a, b
        )

        self.assertLocalReduceAuxMatches(actual, aux, a, b, epilogue_fn)
        self.assertLocalReduceAuxCode(code, group, axis=axis)
        self.assertIn(f"config={tuple(sorted(config_key))!r}", code)


instantiate_device_type_tests(
    TestFlexGemmExplicitConfigDevice, globals(), only_for="cuda"
)


class TestFlexGemmPublicAPI(TestCase):
    def test_signature_and_option_validation(self):
        a = torch.randn(4, 4)
        b = torch.randn(4, 4)
        offs = torch.tensor([4], dtype=torch.int32)
        with self.assertRaisesRegex(TypeError, "positional argument"):
            F.flex_mm(a, b, torch.relu)
        with self.assertRaisesRegex(TypeError, "positional argument"):
            F.flex_bmm(a.unsqueeze(0), b.unsqueeze(0), torch.relu)
        with self.assertRaisesRegex(TypeError, "positional argument"):
            F.flex_grouped_mm(a, b.unsqueeze(0), torch.relu, offs=offs)

        with self.assertRaisesRegex(RuntimeError, "kernel_options must be a dict"):
            F.flex_mm(a, b, epilogue_fn=torch.relu, kernel_options="QUACK")

        sa = torch.zeros(16, 32, dtype=torch.float8_e4m3fn)
        sb = torch.zeros(32, 16, dtype=torch.float8_e4m3fn)
        scale = torch.ones(16, dtype=torch.float8_e8m0fnu)

        # output_dtype is keyword-only so positional arg #9 cannot silently
        # collide with F.scaled_mm's bias slot.
        with self.assertRaisesRegex(TypeError, "positional argument"):
            F.flex_scaled_mm(
                sa,
                sb,
                scale,
                F.ScalingType.BlockWise1x32,
                scale,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.SWIZZLE_32_4_4,
                F.SwizzleType.SWIZZLE_32_4_4,
                None,
                epilogue_fn=torch.relu,
            )

        with self.assertRaisesRegex(RuntimeError, "kernel_options must be a dict"):
            F.flex_scaled_mm(
                sa,
                sb,
                scale,
                F.ScalingType.BlockWise1x32,
                scale,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.SWIZZLE_32_4_4,
                F.SwizzleType.SWIZZLE_32_4_4,
                epilogue_fn=torch.relu,
                kernel_options="QUACK",
            )

        # Explicit non-QUACK is rejected and caller dicts are never mutated.
        opts = {"backend": "TRITON"}
        with self.assertRaisesRegex(NotImplementedError, "requires backend='QUACK'"):
            F.flex_scaled_mm(
                sa,
                sb,
                scale,
                F.ScalingType.BlockWise1x32,
                scale,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.SWIZZLE_32_4_4,
                F.SwizzleType.SWIZZLE_32_4_4,
                epilogue_fn=torch.relu,
                kernel_options=opts,
            )
        self.assertEqual(opts, {"backend": "TRITON"})

        empty_opts = {}
        with self.assertRaisesRegex(NotImplementedError, "BlockWise1x32 MXFP8"):
            F.flex_scaled_mm(
                sa,
                sb,
                scale,
                F.ScalingType.TensorWise,
                scale,
                F.ScalingType.TensorWise,
                epilogue_fn=torch.relu,
                kernel_options=empty_opts,
            )
        self.assertEqual(empty_opts, {})

    def test_default_backend_selection(self):
        flex_gemm_hop_mod = importlib.import_module("torch._higher_order_ops.flex_gemm")
        from torch._subclasses.fake_tensor import FakeTensorMode

        # Public wrappers default backend to AUTO without querying CUDA
        # capability in eager mode or mutating caller dicts.
        with FakeTensorMode():
            a = torch.empty(8, 16, device="cuda", dtype=torch.bfloat16)
            b = torch.empty(16, 12, device="cuda", dtype=torch.bfloat16)
            caller_opts = {"config": {"tile_m": 128}}
            with (
                mock.patch.object(
                    torch.cuda,
                    "get_device_capability",
                    side_effect=AssertionError("unexpected eager capability query"),
                ),
                mock.patch.object(
                    torch._higher_order_ops,
                    "flex_gemm",
                    wraps=torch._higher_order_ops.flex_gemm,
                ) as spy,
            ):
                out = F.flex_mm(
                    a, b, epilogue_fn=torch.relu, kernel_options=caller_opts
                )
                self.assertEqual(out.shape, (8, 12))
                self.assertEqual(caller_opts, {"config": {"tile_m": 128}})
                self.assertEqual(
                    spy.call_args.kwargs["kernel_options"],
                    {"backend": "AUTO", "config": {"tile_m": 128}},
                )

        # AUTO resolves to QUACK on non-Windows Hopper+ NVIDIA CUDA (and
        # unconditionally for _scaled_mm_v2), and TRITON otherwise.
        for op, dev, win, avail, hip, cap, expected in (
            (torch.ops.aten.mm.default, "cpu", False, True, None, (9, 0), "TRITON"),
            (torch.ops.aten.mm.default, "cuda", False, False, None, None, "TRITON"),
            (
                torch.ops.aten.mm.default,
                "cuda:2",
                False,
                True,
                None,
                AssertionError("Invalid device id"),
                "TRITON",
            ),
            (torch.ops.aten.mm.default, "cuda", False, True, None, (8, 0), "TRITON"),
            (torch.ops.aten.mm.default, "cuda", False, True, None, (9, 0), "QUACK"),
            (torch.ops.aten.mm.default, "cuda", False, True, "6.3", (9, 4), "TRITON"),
            (torch.ops.aten.mm.default, "cuda", True, True, None, (9, 0), "TRITON"),
            (
                torch.ops.aten._scaled_mm_v2.default,
                "cpu",
                False,
                False,
                None,
                None,
                "QUACK",
            ),
        ):
            with self.subTest(op=op, dev=dev, win=win, avail=avail, hip=hip, cap=cap):
                cap_kwargs = (
                    {"side_effect": cap}
                    if isinstance(cap, BaseException)
                    else {"return_value": cap}
                )
                with (
                    mock.patch.object(
                        flex_gemm_hop_mod, "_is_windows", return_value=win
                    ),
                    mock.patch.object(torch.cuda, "is_available", return_value=avail),
                    mock.patch.object(torch.version, "hip", hip),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", **cap_kwargs
                    ) as cap_mock,
                ):
                    with FakeTensorMode():
                        arg0 = torch.empty(8, 16, device=dev, dtype=torch.bfloat16)
                    resolved = flex_gemm_hop_mod.resolve_flex_gemm_backend(
                        op, (arg0,), {"backend": "AUTO"}
                    )
                    self.assertEqual(resolved, expected)
                    if not avail or dev == "cpu":
                        cap_mock.assert_not_called()

        # When AUTO resolves to TRITON (e.g. CPU), QUACK-only fast_math
        # decompositions must not rewrite exact GELU into tanh GELU.
        torch._dynamo.reset()
        ca = torch.randn(16, 16, dtype=torch.float32)
        cb = torch.randn(16, 16, dtype=torch.float32)
        auto_out = torch.compile(
            lambda x, y: F.flex_mm(
                x, y, epilogue_fn=F.gelu, kernel_options={"fast_math": True}
            ),
            backend="inductor",
            fullgraph=True,
        )(ca, cb)
        triton_out = torch.compile(
            lambda x, y: F.flex_mm(
                x,
                y,
                epilogue_fn=F.gelu,
                kernel_options={"backend": "TRITON", "fast_math": True},
            ),
            backend="inductor",
            fullgraph=True,
        )(ca, cb)
        self.assertEqual(auto_out, F.gelu(torch.mm(ca, cb)), rtol=1e-5, atol=1e-5)
        self.assertEqual(auto_out, triton_out, rtol=1e-5, atol=1e-5)

    def test_quack_unavailable_and_windows_errors(self):
        a = torch.randn(32, 32, dtype=torch.bfloat16)
        b = torch.randn(32, 32, dtype=torch.bfloat16)
        s_a = torch.zeros(128, 128, dtype=torch.float8_e4m3fn)
        s_b = torch.zeros(128, 128, dtype=torch.float8_e4m3fn).t()
        scale = torch.ones(512, dtype=torch.float8_e8m0fnu)

        def scaled_fn(x, y, sa, sb):
            return F.flex_scaled_mm(
                x,
                y,
                sa,
                F.ScalingType.BlockWise1x32,
                sb,
                F.ScalingType.BlockWise1x32,
                F.SwizzleType.SWIZZLE_32_4_4,
                F.SwizzleType.SWIZZLE_32_4_4,
                epilogue_fn=torch.relu,
            )

        # Windows rejects QUACK without suggesting install; scaled_mm omits TRITON.
        torch._dynamo.reset()
        with (
            mock.patch.object(lowering, "is_windows", return_value=True),
            torch._inductor.config.patch("fx_graph_cache", False),
        ):
            with self.assertRaisesRegex(
                InductorError, r"not supported on Windows.*backend.*TRITON"
            ):
                torch.compile(
                    lambda x, y: F.flex_mm(
                        x,
                        y,
                        epilogue_fn=torch.relu,
                        kernel_options={"backend": "QUACK"},
                    ),
                    backend="inductor",
                    fullgraph=True,
                )(a, b)
            with self.assertRaisesRegex(
                InductorError, r"not supported on Windows"
            ) as cm:
                torch.compile(scaled_fn, backend="inductor", fullgraph=True)(
                    s_a, s_b, scale, scale
                )
            self.assertNotIn("TRITON", str(cm.exception))

        # Missing CuTeDSL surfaces install/TRITON guidance even with config={...}
        # and gemm_config absent, while epilogue-scope errors fire first.
        torch._dynamo.reset()
        with (
            mock.patch.object(lowering, "is_windows", return_value=False),
            mock.patch.object(lowering, "has_flex_gemm_quack", return_value=False),
            torch._inductor.config.patch("fx_graph_cache", False),
        ):
            with (
                mock.patch.dict(sys.modules, {"torch._vendor.quack.gemm_config": None}),
                self.assertRaisesRegex(
                    InductorError,
                    r"nvidia-cutlass-dsl.*apache-tvm-ffi.*backend.*TRITON",
                ),
            ):
                torch.compile(
                    lambda x, y: F.flex_mm(
                        x,
                        y,
                        epilogue_fn=torch.relu,
                        kernel_options={
                            "backend": "QUACK",
                            "config": {"tile_m": 128},
                        },
                    ),
                    backend="inductor",
                    fullgraph=True,
                )(a, b)
            with self.assertRaisesRegex(
                InductorError, r"nvidia-cutlass-dsl.*apache-tvm-ffi"
            ) as cm:
                torch.compile(scaled_fn, backend="inductor", fullgraph=True)(
                    s_a, s_b, scale, scale
                )
            self.assertNotIn("TRITON", str(cm.exception))
            ba = torch.randn(2, 16, 16, dtype=torch.bfloat16)
            bb = torch.randn(2, 16, 16, dtype=torch.bfloat16)
            with self.assertRaisesRegex(
                InductorError, r"generic aux tuple epilogues currently support only"
            ):
                torch.compile(
                    lambda x, y: F.flex_bmm(
                        x,
                        y,
                        epilogue_fn=lambda acc: (acc.relu(), acc + 1.0),
                        kernel_options={"backend": "QUACK"},
                    ),
                    backend="inductor",
                    fullgraph=True,
                )(ba, bb)


class TestFlexGemmPublicAPIDevice(TestCase):
    @unittest.skipIf(not HAS_CUDA_AND_TRITON, "CUDA and Triton required")
    @recover_orig_fp32_precision
    def test_flex_mm_default_quack_and_triton_override(self, device):
        dtype = torch.bfloat16 if PLATFORM_SUPPORTS_BF16 else torch.float16
        a = torch.randn(128, 64, device=device, dtype=dtype)
        b = torch.randn(64, 128, device=device, dtype=dtype)
        bias = torch.randn(1, 128, device=device, dtype=dtype)

        def epilogue_fn(acc):
            return (acc + bias).relu()

        expects_quack = (
            not lowering.is_windows()
            and torch.version.hip is None
            and torch.cuda.get_device_capability(device) >= (9, 0)
        )
        compiled = torch.compile(
            lambda x, y: F.flex_mm(x, y, epilogue_fn=epilogue_fn),
            backend="inductor",
            fullgraph=True,
        )
        if expects_quack and not lowering.has_flex_gemm_quack():
            with self.assertRaisesRegex(
                InductorError,
                r"nvidia-cutlass-dsl.*backend.*TRITON",
            ):
                compiled(a, b)
        else:
            actual, (code,) = run_and_get_code(compiled, a, b)
            self.assertEqual(actual, epilogue_fn(torch.mm(a, b)), rtol=0.02, atol=0.02)
            if expects_quack:
                self.assertIn("flex_gemm_epilogue(", code)
            else:
                self.assertNotIn("flex_gemm_epilogue(", code)

        if expects_quack:
            triton_out, (triton_code,) = run_and_get_code(
                torch.compile(
                    lambda x, y: F.flex_mm(
                        x,
                        y,
                        epilogue_fn=epilogue_fn,
                        kernel_options={"backend": "TRITON"},
                    ),
                    backend="inductor",
                    fullgraph=True,
                ),
                a,
                b,
            )
            self.assertEqual(
                triton_out, epilogue_fn(torch.mm(a, b)), rtol=0.02, atol=0.02
            )
            self.assertNotIn("flex_gemm_epilogue(", triton_code)

            # Default CUDA FP32 with IEEE precision and missing CuTeDSL still
            # reports install/TRITON guidance before the TF32 precision check.
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch._dynamo.reset()
            with (
                mock.patch.object(lowering, "has_flex_gemm_quack", return_value=False),
                torch._inductor.config.patch("fx_graph_cache", False),
            ):
                with self.assertRaisesRegex(
                    InductorError,
                    r"nvidia-cutlass-dsl.*apache-tvm-ffi.*backend.*TRITON",
                ):
                    torch.compile(
                        lambda x, y: F.flex_mm(x, y, epilogue_fn=torch.relu),
                        backend="inductor",
                        fullgraph=True,
                    )(a.float(), b.float())


instantiate_device_type_tests(TestFlexGemmPublicAPIDevice, globals(), only_for="cuda")


if __name__ == "__main__":
    run_tests()
