# Owner(s): ["module: inductor"]

import contextlib
import functools
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import types
import unittest
from unittest import skipUnless
from unittest.mock import MagicMock, patch, PropertyMock

import sympy

import torch
from torch._dynamo.testing import rand_strided
from torch._inductor.runtime.triton_compat import HAS_WARP_SPEC
from torch._inductor.utils import clone_preserve_strides
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_LINUX,
    IS_WINDOWS,
    parametrize,
    runOnRocm,
    skipIfRocm,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU_AND_TRITON,
    requires_gpu_with_enough_memory,
)


try:
    import triton  # @manual
    import triton.language as tl  # @manual
except ImportError:
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires triton")  # noqa: B904

from torch._inductor import config
from torch._inductor.heuristics.triton_codegen.reduction import (
    _match_target_block_product,
    ReductionHeuristic,
    ROCmReductionHeuristic,
    XPUReductionHeuristic,
)
from torch._inductor.runtime import triton_heuristics
from torch._inductor.runtime.hints import (
    AttrsDescriptorWrapper,
    AutotuneHint,
    DeviceProperties,
    HeuristicType,
    native_matmul_block_numel,
    native_matmul_persistent_rblock,
    ReductionHint,
    TileHint,
    TRITON_MAX_BLOCK,
    TRITON_MAX_TENSOR_NUMEL,
)
from torch._inductor.runtime.runtime_utils import triton_config_to_hashable
from torch._inductor.runtime.tiling import block_to_prefix, get_max_block
from torch._inductor.runtime.triton_helpers import math as tl_math
from torch._inductor.runtime.triton_heuristics import (
    _check_max_grid_x,
    _enforce_native_matmul_config_min_xblock,
    _enforce_reduction_config_block_minimums,
    _find_names,
    _get_nd_pointwise_numels,
    _maybe_filter_configs_for_tma_restrictions,
    _num_warps,
    _persistent_reduction_configs,
    _reduction_configs,
    autotune_hints_to_configs,
    cached_autotune,
    CachingAutotuner,
    CachingAutotunerPlugin,
    check_autotune_cache,
    check_config,
    config_to_dict,
    DebugAutotuner,
    DEFER,
    Grid3D,
    GridExpr,
    GridND,
    make_matmul_triton_config,
    pointwise,
    PrecomputedGrid,
    template,
    triton_config,
    triton_config_reduction,
    triton_config_tiled_reduction,
)
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache, get_code
from torch.utils._debug_mode import DebugMode
from torch.utils._debug_mode._calls import _TritonKernelCall


def _get_raw_stream():
    from torch._dynamo.device_interface import get_interface_for_device

    device_interface = get_interface_for_device(GPU_TYPE)
    return device_interface.get_raw_stream(device_interface.current_device())


class _FindNamesProbe:
    # A gc-tracked stand-in for a CachingAutotuner; object() is untracked, so a
    # dict holding one can itself stay untracked and escape gc.get_referrers.
    pass


@triton.jit
def amd_sqr_kernel(in_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    data = tl.load(in_ptr + offsets, mask=offsets < numel)
    sqr = data * data
    tl.store(out_ptr + offsets, sqr, mask=offsets < numel)


@functools.lru_cache
def get_autotuned_amd_sqr_kernel():
    return triton.autotune(
        configs=[
            triton.Config(
                {
                    "BLOCK_SIZE": 64,
                    "waves_per_eu": 3,
                }
            )
        ],
        key=[],
    )(amd_sqr_kernel)


@instantiate_parametrized_tests
class TestTritonHeuristics(TestCase):
    device_type = GPU_TYPE

    @staticmethod
    def _config_with_extra_options(extra_options):
        from torch._inductor.runtime.triton_compat import Config

        cfg = Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        cfg.extra_options = extra_options
        return cfg

    def test_extra_options_distinguish_configs(self):
        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning
        from torch._inductor.runtime.runtime_utils import triton_config_to_hashable
        from torch._inductor.runtime.triton_heuristics import (
            hash_configs,
            unique_configs,
        )

        first = self._config_with_extra_options({"backend_option": 2})
        second = self._config_with_extra_options({"backend_option": 4})
        self.assertNotEqual(hash_configs([first]), hash_configs([second]))
        self.assertNotEqual(
            triton_config_to_hashable(first), triton_config_to_hashable(second)
        )
        duplicate = self._config_with_extra_options({"backend_option": 2})
        self.assertEqual(unique_configs([first, second, duplicate]), [first, second])

        saved = {
            **first.kwargs,
            "num_warps": first.num_warps,
            "num_stages": first.num_stages,
            "configs_hash": hash_configs([first]),
            "extra_options": first.extra_options,
        }
        self.assertIsNone(
            _load_cached_autotuning(saved, hash_configs([second]), [second], {})
        )

    def test_extra_options_order_and_serialization(self):
        from torch._inductor.runtime.runtime_utils import triton_config_to_hashable
        from torch._inductor.runtime.triton_heuristics import (
            hash_configs,
            unique_configs,
        )

        first = self._config_with_extra_options(
            {"tile": (2, 4), "flags": {"a": True, "b": False}}
        )
        second = self._config_with_extra_options(
            {"flags": {"b": False, "a": True}, "tile": [2, 4]}
        )
        restored = self._config_with_extra_options(
            json.loads(json.dumps(first.extra_options))
        )
        for cfg in (second, restored):
            self.assertEqual(hash_configs([first]), hash_configs([cfg]))
            self.assertEqual(
                triton_config_to_hashable(first), triton_config_to_hashable(cfg)
            )
            self.assertEqual(unique_configs([first, cfg]), [first])

    @parametrize("options", [{"option": {1, 2}}, {1: "a", "option": "b"}])
    def test_invalid_extra_options_error(self, options):
        from torch._inductor.runtime.hints import HeuristicType
        from torch._inductor.runtime.triton_heuristics import (
            cached_autotune,
            hash_configs,
        )

        message = "Config.extra_options cannot be serialized with sorted JSON keys"
        cfg = self._config_with_extra_options(options)
        with self.assertRaisesRegex(TypeError, message):
            hash_configs([cfg])
        with self.assertRaisesRegex(TypeError, message):
            cached_autotune(
                size_hints=None,
                configs=[cfg],
                triton_meta={},
                heuristic_type=HeuristicType.POINTWISE,
                inductor_meta={"force_disable_caches": True},
            )

    def test_empty_extra_options_preserve_identity(self):
        from torch._inductor.runtime.runtime_utils import triton_config_to_hashable
        from torch._inductor.runtime.triton_heuristics import hash_configs

        original = self._config_with_extra_options(None)
        del original.extra_options
        expected_hash = hashlib.sha256(
            f"{sorted(original.kwargs.items())} {original.num_warps} {original.num_stages}\n".encode()
        ).hexdigest()
        for cfg in (
            original,
            self._config_with_extra_options(None),
            self._config_with_extra_options({}),
        ):
            self.assertEqual(hash_configs([cfg]), expected_hash)
            self.assertEqual(
                triton_config_to_hashable(cfg), triton_config_to_hashable(original)
            )

    def test_find_names_ignores_frame_locals(self):
        """
        A kernel held only by frame locals has no name, so DebugAutotuner can
        fall back to inductor_meta["kernel_name"]. The stack walk used to leak
        _find_names' own `obj` and the caller's `self` into the result.
        """
        probe = _FindNamesProbe()
        self.assertEqual(_find_names(probe), [])

    def test_find_names_finds_namespace_binding(self):
        probe = _FindNamesProbe()
        namespace = {"triton_poi_fused_add_0": probe}
        try:
            self.assertIn("triton_poi_fused_add_0", _find_names(probe))
        finally:
            del namespace

    def test_triton_config(self):
        """
        Make sure block size does not exceed the maximum defined in inductor config.
        """
        cfg = triton_config({"x": 2048, "y": 2}, 64, 64)
        for key, block in cfg.kwargs.items():
            if key.endswith("BLOCK"):
                self.assertLessEqual(
                    block, get_max_block(block_to_prefix(key), TRITON_MAX_BLOCK)
                )

    @parametrize("rank", [1, 3, 4])
    @parametrize("reduction_prefix", ["r0_", "r3_"])
    def test_pointwise_config_ignores_reduction_size_hints(
        self, rank, reduction_prefix
    ):
        hints = {"x": 64}
        if rank > 1:
            hints["y"] = 8
        for index in range(rank - 2):
            hints[f"z{index}_"] = 8
        budgets = (16, 16, 16)[: min(rank, 3)]
        expected = triton_config(hints, *budgets)
        actual = triton_config({**hints, reduction_prefix: 32}, *budgets)
        self.assertEqual(
            triton_config_to_hashable(actual), triton_config_to_hashable(expected)
        )

    @parametrize("axis", ["y", "z0_"])
    def test_3d_config_rounded_size_hint(self, axis):
        hints = {"x": 8, "y": 8, "z0_": 8, axis: 1 << 26}
        cfg = triton_config(hints, 16, 16, 16)
        expected_blocks = {"XBLOCK": 8, "YBLOCK": 8, "Z0_BLOCK": 8}
        expected_blocks[f"{axis.upper()}BLOCK"] = 1024
        self.assertEqual(cfg.kwargs, expected_blocks)

        numels = {"x": 8, "y": 8, "z0_": 8, axis: 40_000_000}
        grid = Grid3D(inductor_meta={})
        grid.generate(cfg.kwargs)
        launch = grid.eval_slow({f"{p}numel": n for p, n in numels.items()})
        expected_grid = (1, 39063, 1) if axis == "y" else (1, 1, 39063)
        self.assertEqual(launch, expected_grid)

    @parametrize("rank", [4, 5])
    def test_nd_pointwise_autotune_hint(self, rank):
        hints = {"x": 64, "y": 8, **{f"z{i}_": 8 for i in range(rank - 2)}}
        props = DeviceProperties(
            type="cuda", index=0, multi_processor_count=80, cc=80, warp_size=32
        )
        configs = autotune_hints_to_configs(
            {AutotuneHint.ONE_ELEMENT_PER_THREAD}, hints, 256, props
        )
        self.assertEqual(len(configs), 3)
        for cfg in configs:
            self.assertEqual(set(cfg.kwargs), {f"{p.upper()}BLOCK" for p in hints})
            check_config(cfg.kwargs, size_hints=hints)

    @parametrize(
        "hints",
        [
            {"x": 8, "y": 1 << 20, "z0_": 8},
            {"x": 8, "y": 8, "z0_": 1 << 20},
            {"x": 8, "y": 8, "z0_": 512, "z1_": 512},
        ],
    )
    def test_nd_pointwise_and_reduction_grid_limits(self, hints):
        configs = [
            triton_config(hints, 8, 1, 1),
            triton_config_tiled_reduction({**hints, "r0_": 32}, 8, 1, 32, z=1),
        ]
        for cfg in configs:
            grid = GridND(inductor_meta={"rank": len(hints)})
            grid.generate(cfg.kwargs)
            launch = grid.eval_slow({f"{p}numel": n for p, n in hints.items()})
            self.assertGreater(launch[1], 0)
            self.assertGreater(launch[2], 0)
            self.assertLessEqual(launch[1], 65535)
            self.assertLessEqual(launch[2], 65535)

    @parametrize(
        "z_sizes, expected_z_blocks",
        [
            ((64,), {"Z0_BLOCK": 32}),
            ((4, 8), {"Z0_BLOCK": 4, "Z1_BLOCK": 8}),
            ((4, 2, 16), {"Z0_BLOCK": 4, "Z1_BLOCK": 2, "Z2_BLOCK": 4}),
        ],
    )
    def test_tiled_reduction_z_budget(self, z_sizes, expected_z_blocks):
        cfg = triton_config_tiled_reduction(
            {
                "x": 64,
                "y": 64,
                **{f"z{i}_": n for i, n in enumerate(z_sizes)},
                "r0_": 32,
            },
            4,
            2,
            32,
            z=32,
        )
        self.assertEqual(
            cfg.kwargs,
            {"XBLOCK": 4, "YBLOCK": 2, **expected_z_blocks, "R0_BLOCK": 32},
        )

    def test_persistent_tiling_score_ties_prefer_inner_axes(self):
        configs = _persistent_reduction_configs(
            size_hints={"y": 64, "x": 64, "r0_": 32},
            inductor_meta={},
            triton_meta={
                "device": DeviceProperties(
                    type="cuda", index=0, multi_processor_count=80, cc=80, warp_size=32
                )
            },
        )
        self.assertTrue(configs)
        for cfg in configs:
            self.assertGreaterEqual(cfg.kwargs["XBLOCK"], cfg.kwargs["YBLOCK"])
        self.assertTrue(
            any(cfg.kwargs["XBLOCK"] > cfg.kwargs["YBLOCK"] for cfg in configs)
        )

    @parametrize("axis", ["x", "y", "z1_", "r3_"])
    def test_config_requires_nd_blocks(self, axis):
        with self.assertRaisesRegex(
            AssertionError, f"Missing required block size {axis.upper()}BLOCK"
        ):
            check_config({}, size_hints={axis: 8})

    @parametrize("axis", ["y", "z0_"])
    def test_nd_grid_limit_error(self, axis):
        hints = {"x": 1, "y": 1, "z0_": 1, "z1_": 1, axis: 1 << 27}
        label = "Y" if axis == "y" else "Z"
        with self.assertRaisesRegex(
            AssertionError,
            rf"{label} launch-grid limit: extent=.*limit=65535.*triton.max_tiles",
        ):
            triton_config(hints, 1, 1, 1)

    def test_pointwise_budget_expansion(self):
        hints = {"z1_": 8, "z0_": 8, "y": 8, "x": 64, "r0_": 512}
        cases = [
            ([8, 8, 32], {"x": 8, "y": 8, "z0_": 8, "z1_": 4}),
            ([8, 32], {"x": 8, "y": 8, "z0_": 4, "z1_": 1}),
            ([128], {"x": 64, "y": 2, "z0_": 1, "z1_": 1}),
            ([8, 8, 128], {"x": 8, "y": 8, "z0_": 8, "z1_": 8}),
            ([8, 8, 4, 2], {"x": 8, "y": 8, "z0_": 4, "z1_": 2}),
        ]
        for budgets, expected in cases:
            with self.subTest(budgets=budgets):
                self.assertEqual(_get_nd_pointwise_numels(hints, budgets), expected)
        hints["z0_"] = 1
        self.assertEqual(
            _get_nd_pointwise_numels(hints, [8, 8, 4]),
            {"x": 8, "y": 8, "z0_": 1, "z1_": 4},
        )

    def test_existing_pointwise_config_budgets(self):
        for hints, budgets, expected in [
            ({"x": 4096}, (1024,), {"XBLOCK": 1024}),
            ({"y": 128, "x": 128}, (64, 64), {"XBLOCK": 64, "YBLOCK": 64}),
            (
                {"z0_": 32, "y": 32, "x": 32},
                (16, 16, 16),
                {"XBLOCK": 16, "YBLOCK": 16, "Z0_BLOCK": 16},
            ),
        ]:
            with self.subTest(hints=hints):
                cfg = triton_config(hints, *budgets)
                self.assertEqual(cfg.kwargs, expected)
                self.assertEqual(cfg.num_warps, 4 if len(hints) == 1 else 8)

    @parametrize(
        "hints, budgets",
        [({"x": 128}, (64, 32)), ({"x": 128, "y": 64}, (64, 32, 16))],
    )
    def test_pointwise_config_rejects_extra_budgets(self, hints, budgets):
        with self.assertRaisesRegex(
            AssertionError, "More pointwise budgets than pointwise dimensions"
        ):
            triton_config(hints, *budgets)

    def test_pointwise_budget_expansion_at_block_limit(self):
        max_y = TRITON_MAX_BLOCK["Y"]
        hints = {"x": 8, "y": 2 * max_y, "z0_": 8}
        self.assertEqual(
            _get_nd_pointwise_numels(hints, [8, 8 * max_y]),
            {"x": 8, "y": max_y, "z0_": 8},
        )

    def test_tiled_reduction_pointwise_budget_expansion(self):
        cfg = triton_config_tiled_reduction(
            {"z0_": 8, "y": 8, "x": 64, "r0_": 8, "r1_": 32},
            8,
            32,
            64,
        )
        self.assertEqual(
            cfg.kwargs,
            {"XBLOCK": 8, "YBLOCK": 8, "Z0_BLOCK": 4, "R0_BLOCK": 2, "R1_BLOCK": 32},
        )

    @parametrize(
        "reduction_hints, budget, expected",
        [
            ({"r0_": 32}, 8, {"R0_BLOCK": 8}),
            ({"r0_": 8, "r1_": 32}, 64, {"R0_BLOCK": 2, "R1_BLOCK": 32}),
            ({"r0_": 8, "r1_": 32}, 1024, {"R0_BLOCK": 8, "R1_BLOCK": 32}),
            ({"r0_": 8, "r1_": 1}, 4, {"R0_BLOCK": 4, "R1_BLOCK": 1}),
            (
                {"r0_": 8, "r1_": 4, "r2_": 16},
                128,
                {"R0_BLOCK": 2, "R1_BLOCK": 4, "R2_BLOCK": 16},
            ),
            (
                {"r0_": 8, "r1_": 4, "r2_": 16, "r3_": 32},
                1024,
                {"R0_BLOCK": 1, "R1_BLOCK": 2, "R2_BLOCK": 16, "R3_BLOCK": 32},
            ),
            (
                {"r0_": 8, "r1_": 4, "r2_": 16, "r3_": 8, "r4_": 32},
                1024,
                {
                    "R0_BLOCK": 1,
                    "R1_BLOCK": 1,
                    "R2_BLOCK": 4,
                    "R3_BLOCK": 8,
                    "R4_BLOCK": 32,
                },
            ),
        ],
    )
    def test_reduction_config_budget_expansion(self, reduction_hints, budget, expected):
        cfg = triton_config_reduction({"x": 64, **reduction_hints}, 8, budget)
        self.assertEqual(cfg.kwargs, {"XBLOCK": 8, **expected})
        cfg = triton_config_tiled_reduction(
            {"y": 8, "x": 64, **reduction_hints}, 8, 4, budget
        )
        self.assertEqual(cfg.kwargs, {"XBLOCK": 8, "YBLOCK": 4, **expected})

    def test_tma_filter_keeps_valid_first_config_once(self):
        configs = [
            triton.Config({"XBLOCK": 16}, num_warps=4),
            triton.Config({"XBLOCK": 32}, num_warps=4),
        ]

        result = _maybe_filter_configs_for_tma_restrictions(
            {"tma_min_block_sizes": {"XBLOCK": 16}}, configs
        )

        self.assertEqual(result, configs)

    def test_tma_pointwise_config_uses_wide_two_warp_block(self):
        device = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=1,
            cc=90,
            major=9,
            max_threads_per_block=1024,
            warp_size=32,
        )
        configs = pointwise(
            {"x": 1024 * 1024},
            triton_meta={"device": device},
            inductor_meta={"tma_variant": True},
            return_configs=True,
        )

        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].kwargs["XBLOCK"], 2048)
        self.assertEqual(configs[0].num_warps, 2)

    def test_native_matmul_config_block_numel_limit(self):
        device = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=1,
            cc=80,
            major=8,
            max_threads_per_block=1024,
            warp_size=32,
        )
        triton_meta = {"native_matmul": True, "device": device}

        for size_hints in (
            {"x": 1, "y": 1, "r0_": 1},
            {"x": 1, "y": 1, "z0_": 1, "r0_": 1},
        ):
            cfgs = _reduction_configs(
                size_hints=size_hints,
                inductor_meta={},
                triton_meta=triton_meta,
            )
            self.assertTrue(cfgs)
            for cfg in cfgs:
                self.assertLessEqual(
                    native_matmul_block_numel(cfg.kwargs),
                    TRITON_MAX_TENSOR_NUMEL,
                )

        cfgs = _reduction_configs(
            size_hints={"x": 64, "y": 256, "r0_": 2048},
            inductor_meta={"min_xblock": 64},
            triton_meta=triton_meta,
        )
        self.assertTrue(cfgs)
        for cfg in cfgs:
            self.assertGreaterEqual(cfg.kwargs["XBLOCK"], 64)
            self.assertGreaterEqual(cfg.kwargs["R0_BLOCK"], 16)
            self.assertLessEqual(
                native_matmul_block_numel(cfg.kwargs), TRITON_MAX_TENSOR_NUMEL
            )

        for size_hints, inductor_meta in (
            ({"x": 4096, "y": 4096, "r0_": 1}, {}),
            ({"x": 16384, "y": 2048, "r0_": 2048}, {}),
            (
                {"x": 4096, "y": 4096, "r0_": 64},
                {"native_matmul_persistent_rblock": 1024},
            ),
            ({"x": 4096, "y": 4096, "z0_": 128, "r0_": 1}, {}),
            ({"x": 16384, "y": 2048, "z0_": 128, "r0_": 2048}, {}),
            (
                {"x": 4096, "y": 4096, "z0_": 128, "r0_": 64},
                {"native_matmul_persistent_rblock": 1024},
            ),
        ):
            cfgs = _persistent_reduction_configs(
                size_hints=size_hints,
                inductor_meta=inductor_meta,
                triton_meta=triton_meta,
            )
            rblock = inductor_meta.get(
                "native_matmul_persistent_rblock",
                native_matmul_persistent_rblock(size_hints["r0_"]),
            )
            self.assertTrue(cfgs)
            for cfg in cfgs:
                self.assertLessEqual(
                    native_matmul_block_numel(cfg.kwargs, r0_block=rblock),
                    TRITON_MAX_TENSOR_NUMEL,
                )

        cfgs = _persistent_reduction_configs(
            size_hints={"x": 128, "y": 256, "r0_": 1024},
            inductor_meta={"min_xblock": 128},
            triton_meta=triton_meta,
        )
        rblock = native_matmul_persistent_rblock(1024)
        self.assertTrue(cfgs)
        for cfg in cfgs:
            self.assertGreaterEqual(cfg.kwargs["XBLOCK"], 128)
            self.assertLessEqual(
                native_matmul_block_numel(cfg.kwargs, r0_block=rblock),
                TRITON_MAX_TENSOR_NUMEL,
            )

        with self.assertRaisesRegex(AssertionError, "exceeds Triton maximum"):
            make_matmul_triton_config({"x": 256, "y": 128, "r": 64}, 8, 1)

    @parametrize(
        "xnumel,rnumel,reduction_hint,rsplit_size,expected_max_configs",
        [
            (2048, 128, ReductionHint.INNER, None, [(1, 2), (8, 2), (32, 2)]),
            (2048, 128, ReductionHint.OUTER, None, [(32, 8), (1, 2), (8, 8)]),
            (
                2048,
                128,
                ReductionHint.OUTER_TINY,
                None,
                [(4, 4), (1, 2), (8, 8), (32, 8)],
            ),
            (512, 256, ReductionHint.INNER, None, [(1, 2), (8, 2)]),
            (1024, 256, ReductionHint.INNER, None, [(4, 1), (1, 2), (8, 2)]),
            (2048, 256, ReductionHint.DEFAULT, None, [(1, 2), (8, 8)]),
            (2048, 256, ReductionHint.INNER, None, [(4, 1), (1, 2), (8, 2)]),
            (2048, 256, ReductionHint.INNER, 128, [(1, 2), (8, 2)]),
            (2048, 256, ReductionHint.OUTER, None, [(8, 8), (1, 2)]),
            (
                2048,
                256,
                ReductionHint.OUTER_TINY,
                None,
                [(2, 4), (1, 2), (8, 8)],
            ),
            (2048, 512, ReductionHint.INNER, None, [(2, 1), (1, 4), (8, 4)]),
            (2048, 512, ReductionHint.INNER, 128, [(1, 4), (8, 4)]),
            (2048, 512, ReductionHint.OUTER, None, [(8, 8), (1, 4)]),
            (2048, 512, ReductionHint.OUTER_TINY, None, [(1, 4), (8, 8)]),
            (2048, 1024, ReductionHint.INNER, None, [(1, 1), (1, 8)]),
            (2048, 1024, ReductionHint.INNER, 128, [(1, 8)]),
            (2048, 1024, ReductionHint.OUTER, None, [(1, 8)]),
            (2048, 1024, ReductionHint.OUTER_TINY, None, [(1, 8)]),
            (2048, 2048, ReductionHint.INNER, None, [(1, 8)]),
        ],
    )
    @parametrize(
        "max_autotune_flag",
        ["max_autotune", "max_autotune_pointwise", "max_autotune_reduction"],
    )
    def test_persistent_max_autotune_includes_default_config(
        self,
        xnumel,
        rnumel,
        reduction_hint,
        rsplit_size,
        expected_max_configs,
        max_autotune_flag,
    ):
        size_hints = {"x": xnumel, "r0_": rnumel}
        inductor_meta = {} if rsplit_size is None else {"RSPLIT_SIZE": rsplit_size}
        triton_meta = {"device": self._fake_cuda_device_properties()}

        default_configs = _persistent_reduction_configs(
            size_hints=size_hints,
            reduction_hint=reduction_hint,
            inductor_meta=inductor_meta,
            triton_meta=triton_meta,
        )
        max_autotune_configs = _persistent_reduction_configs(
            size_hints=size_hints,
            reduction_hint=reduction_hint,
            inductor_meta={**inductor_meta, max_autotune_flag: True},
            triton_meta=triton_meta,
        )

        default_keys = [triton_config_to_hashable(c) for c in default_configs]
        max_autotune_keys = [triton_config_to_hashable(c) for c in max_autotune_configs]
        self.assertEqual(max_autotune_keys[: len(default_keys)], default_keys)
        self.assertEqual(len(max_autotune_keys), len(set(max_autotune_keys)))
        self.assertEqual(
            [(c.kwargs["XBLOCK"], c.num_warps) for c in max_autotune_configs],
            expected_max_configs,
        )

    def test_pointwise_atomic_add_offers_four_elements_per_thread(self):
        from torch._inductor.runtime import triton_heuristics

        triton_meta = {"device": self._fake_cuda_device_properties()}

        def configs(meta):
            return [
                (c.kwargs["XBLOCK"], c.num_warps)
                for c in triton_heuristics.pointwise(
                    {"x": 1 << 30},
                    triton_meta,
                    inductor_meta=meta,
                    return_configs=True,
                )
            ]

        plain = configs({})
        atomic = configs({"atomic_add_found": True})
        # 512 elements over 4 warps = 4 contiguous elements per thread.
        self.assertNotIn((512, 4), plain)
        self.assertEqual(atomic, plain + [(512, 4)])

    @parametrize(
        "xnumel,rnumel,reduction_hint,expected_wide",
        [
            (2**24, 8, ReductionHint.DEFAULT, [(64, 2), (128, 2), (256, 2), (512, 4)]),
            (2**24, 8, ReductionHint.OUTER, [(64, 2), (128, 2), (256, 2), (512, 4)]),
            (2**22, 64, ReductionHint.DEFAULT, [(64, 4)]),
            (2**22, 128, ReductionHint.DEFAULT, []),
            (2**24, 8, ReductionHint.INNER, []),
            (256, 8, ReductionHint.DEFAULT, [(64, 2), (128, 2), (256, 2)]),
        ],
    )
    def test_persistent_max_autotune_wide_x_configs_for_short_reductions(
        self, xnumel, rnumel, reduction_hint, expected_wide
    ):
        if torch.version.hip is not None:
            self.skipTest("wide-x persistent candidates are CUDA-only")
        size_hints = {"x": xnumel, "r0_": rnumel}
        triton_meta = {"device": self._fake_cuda_device_properties()}

        def xblock_warps(meta):
            return [
                (c.kwargs["XBLOCK"], c.num_warps)
                for c in _persistent_reduction_configs(
                    size_hints=size_hints,
                    reduction_hint=reduction_hint,
                    inductor_meta=meta,
                    triton_meta=triton_meta,
                )
            ]

        from torch._inductor.heuristics.triton_codegen.reduction import (
            ReductionHeuristic,
        )

        default = xblock_warps({})
        max_autotune = xblock_warps({"max_autotune": True})
        with patch.object(
            ReductionHeuristic, "_persistent_wide_x_configs", return_value=[]
        ):
            without_wide = xblock_warps({"max_autotune": True})
        wide = [c for c in max_autotune if c not in without_wide]
        self.assertEqual(wide, expected_wide)
        self.assertEqual(max_autotune[: len(without_wide)], without_wide)
        for cfg in expected_wide:
            self.assertNotIn(cfg, default)
        self.assertEqual(len(max_autotune), len(set(max_autotune)))

    def test_max_autotune_reduction_false_keeps_default_reduction_configs(self):
        from torch._inductor.runtime import triton_heuristics

        triton_meta = {"device": self._fake_cuda_device_properties()}
        pointwise_only = {
            "max_autotune_pointwise": True,
            "max_autotune_reduction": False,
        }

        def keys(configs):
            return [triton_config_to_hashable(c) for c in configs]

        def persistent(meta):
            return keys(
                _persistent_reduction_configs(
                    size_hints={"x": 2048, "r0_": 256},
                    reduction_hint=ReductionHint.INNER,
                    inductor_meta=meta,
                    triton_meta=triton_meta,
                )
            )

        def looped(meta):
            return keys(
                _reduction_configs(
                    size_hints={"x": 2048, "r0_": 4096},
                    inductor_meta={"reduction_hint": ReductionHint.OUTER, **meta},
                    triton_meta=triton_meta,
                )
            )

        def pointwise_square(meta):
            return keys(
                triton_heuristics.pointwise(
                    {"y": 1024, "x": 1024},
                    triton_meta,
                    tile_hint=TileHint.SQUARE,
                    inductor_meta=meta,
                    return_configs=True,
                )
            )

        for configs in (persistent, looped, pointwise_square):
            self.assertNotEqual(configs({}), configs({"max_autotune_pointwise": True}))
        self.assertEqual(persistent(pointwise_only), persistent({}))
        self.assertEqual(looped(pointwise_only), looped({}))
        self.assertEqual(
            pointwise_square(pointwise_only),
            pointwise_square({"max_autotune_pointwise": True}),
        )
        reduction_only = {"max_autotune_reduction": True}
        self.assertEqual(
            persistent(reduction_only), persistent({"max_autotune_pointwise": True})
        )
        self.assertEqual(pointwise_square(reduction_only), pointwise_square({}))
        self.assertEqual(
            persistent({"max_autotune": True, "max_autotune_reduction": False}),
            persistent({"max_autotune": True}),
        )

    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @parametrize(
        "max_autotune_pointwise,max_autotune_reduction,expected",
        [
            (False, None, False),
            (True, None, True),
            (True, False, False),
            (False, True, True),
        ],
    )
    def test_max_autotune_reduction_inductor_meta(
        self, max_autotune_pointwise, max_autotune_reduction, expected
    ):
        from torch._inductor.codegen.triton import TritonKernel

        with config.patch(
            max_autotune_pointwise=max_autotune_pointwise,
            max_autotune_reduction=max_autotune_reduction,
        ):
            meta = TritonKernel.inductor_meta_common()
        self.assertIs(meta["max_autotune_reduction"], expected)
        self.assertIs(meta["max_autotune_pointwise"], max_autotune_pointwise)

    @parametrize(
        "heuristic_cls,device_type,warp_size,expected_max_configs",
        [
            (
                ROCmReductionHeuristic,
                "hip",
                64,
                [(4, 1), (1, 2), (4, 2), (8, 2), (16, 2), (2, 4)],
            ),
            (XPUReductionHeuristic, "xpu", 32, [(8, 8), (1, 2), (8, 2)]),
        ],
    )
    @parametrize(
        "max_autotune_flag",
        ["max_autotune", "max_autotune_pointwise", "max_autotune_reduction"],
    )
    def test_backend_persistent_max_autotune_retains_candidates(
        self,
        heuristic_cls,
        device_type,
        warp_size,
        expected_max_configs,
        max_autotune_flag,
    ):
        triton_meta = {
            "device": DeviceProperties(
                type=device_type,
                index=0,
                multi_processor_count=1,
                cc=80,
                major=8,
                regs_per_multiprocessor=65536,
                max_threads_per_multi_processor=2048,
                max_threads_per_block=1024,
                warp_size=warp_size,
            )
        }
        heuristic = heuristic_cls()
        kwargs = {
            "size_hints": {"x": 2048, "r0_": 256},
            "reduction_hint": ReductionHint.INNER,
            "triton_meta": triton_meta,
        }
        default_configs = heuristic.get_persistent_configs(**kwargs, inductor_meta={})
        max_autotune_configs = heuristic.get_persistent_configs(
            **kwargs, inductor_meta={max_autotune_flag: True}
        )

        default_keys = [triton_config_to_hashable(c) for c in default_configs]
        max_autotune_keys = [triton_config_to_hashable(c) for c in max_autotune_configs]
        self.assertEqual(max_autotune_keys[: len(default_keys)], default_keys)
        self.assertEqual(len(max_autotune_keys), len(set(max_autotune_keys)))
        self.assertEqual(
            [(c.kwargs["XBLOCK"], c.num_warps) for c in max_autotune_configs],
            expected_max_configs,
        )

    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_max_autotune_foreach_tristate(self):
        from torch._higher_order_ops.invoke_subgraph import (
            _SUPPORTED_NESTED_REGION_INDUCTOR_CONFIG_KEYS,
        )
        from torch._inductor.codegen.triton import TritonKernel
        from torch._inductor.compile_fx import maybe_disable_const_graph_autotune
        from torch._inductor.runtime import triton_heuristics
        from torch._inductor.runtime.triton_compat import triton

        @triton.jit
        def _dummy_foreach(in_ptr0, out_ptr0):
            pass

        triton_meta = {
            "device": self._fake_cuda_device_properties(),
            "signature": {"in_ptr0": "*fp32", "out_ptr0": "*fp32"},
            "constants": {},
            "configs": [],
        }

        def warps_for(meta):
            tuner = triton_heuristics.foreach(
                triton_meta={**triton_meta},
                filename="/tmp/fake_foreach.py",
                inductor_meta={**meta, "force_disable_caches": True},
            )(_dummy_foreach)
            return [c.num_warps for c in tuner.configs]

        self.assertEqual(warps_for({}), [8])
        self.assertEqual(warps_for({"max_autotune_pointwise": True}), [1, 2, 4, 8])
        self.assertEqual(
            warps_for({"max_autotune_pointwise": True, "max_autotune_foreach": False}),
            [8],
        )
        self.assertEqual(warps_for({"max_autotune_foreach": True}), [1, 2, 4, 8])
        self.assertEqual(
            warps_for({"max_autotune": True, "max_autotune_foreach": False}),
            [1, 2, 4, 8],
        )

        for pw, fe, expected in (
            (False, None, False),
            (True, None, True),
            (True, False, False),
            (False, True, True),
        ):
            with config.patch(
                max_autotune=False,
                max_autotune_pointwise=pw,
                max_autotune_foreach=fe,
            ):
                meta = TritonKernel.inductor_meta_common()
                self.assertIs(meta["max_autotune_foreach"], expected)
                self.assertEqual(warps_for(meta), [1, 2, 4, 8] if expected else [8])

        with config.patch(
            {"max_autotune_foreach": True, "aot_inductor.autotune_const_graph": False}
        ):
            with maybe_disable_const_graph_autotune():
                self.assertIs(config.max_autotune_foreach, False)

        self.assertIn(
            "max_autotune_foreach", _SUPPORTED_NESTED_REGION_INDUCTOR_CONFIG_KEYS
        )

    def test_rocm_persistent_tiled_max_autotune_configs_remain_tiled(self):
        size_hints = {"x": 2048, "y": 16, "r0_": 512}
        triton_meta = {"device": self._fake_rocm_device_properties()}
        heuristic = ROCmReductionHeuristic()

        default_configs = heuristic.get_persistent_configs(
            size_hints=size_hints,
            reduction_hint=ReductionHint.INNER,
            inductor_meta={},
            triton_meta=triton_meta,
        )
        max_autotune_configs = heuristic.get_persistent_configs(
            size_hints=size_hints,
            reduction_hint=ReductionHint.INNER,
            inductor_meta={"max_autotune": True},
            triton_meta=triton_meta,
        )

        default_keys = [triton_config_to_hashable(c) for c in default_configs]
        max_autotune_keys = [triton_config_to_hashable(c) for c in max_autotune_configs]
        self.assertTrue(max_autotune_configs)
        self.assertEqual(max_autotune_keys, default_keys)
        self.assertTrue(all("YBLOCK" in c.kwargs for c in max_autotune_configs))

    def test_native_matmul_min_xblock_is_power_of_two(self):
        cfgs = _enforce_native_matmul_config_min_xblock(
            [triton.Config({"XBLOCK": 32, "YBLOCK": 64, "R0_BLOCK": 32})],
            62,
        )
        self.assertEqual(len(cfgs), 1)
        self.assertEqual(cfgs[0].kwargs["XBLOCK"], 64)

        cfgs = _enforce_native_matmul_config_min_xblock(
            [triton.Config({"XBLOCK": 32, "YBLOCK": 32, "R0_BLOCK": 32})],
            128,
        )
        self.assertEqual(len(cfgs), 1)
        self.assertEqual(
            cfgs[0].kwargs,
            {"XBLOCK": 128, "YBLOCK": 8, "R0_BLOCK": 32},
        )

    def test_tiled_outer_reduction_grows_r0_block_once_coalesced(self):
        # Scores of (x * y * rsqrt(s)).sum(0) on bf16 [5247, 96, 128]: the
        # outer reduction dim scores 0, which used to pin R0_BLOCK at 4.
        self.assertEqual(
            _match_target_block_product(
                {"y": 128, "x": 128, "r0_": 8192},
                {"y": 2014848, "x": 257998848, "r0_": 0},
                4096,
            ),
            {"y": 1, "x": 32, "r0_": 128},
        )
        # A reduction already coalesced along r keeps its blocks.
        self.assertEqual(
            _match_target_block_product(
                {"y": 64, "x": 64, "r0_": 4096}, {"y": 1, "x": 1, "r0_": 100}, 4096
            ),
            {"y": 2, "x": 2, "r0_": 1024},
        )

        # 2D (x, r) reductions don't use tiling scores, so they are unchanged.
        def configs(ptr_dtype):
            return [
                c.kwargs
                for c in _reduction_configs(
                    size_hints={"x": 32768, "r0_": 8192},
                    inductor_meta={
                        "max_autotune": True,
                        "reduction_hint": ReductionHint.OUTER,
                    },
                    triton_meta={
                        "device": self._fake_cuda_device_properties(),
                        "signature": {"in_ptr0": ptr_dtype},
                    },
                )
            ]

        self.assertEqual(configs("*bf16"), configs("*fp32"))

    def test_prepare_reduction_autotune_hook_and_strict_options(self):
        from torch._inductor.runtime import triton_heuristics
        from torch.utils._triton import has_triton_reduction_ordering

        if not has_triton_reduction_ordering():
            self.skipTest("Triton does not expose ReductionOrdering")

        fake_dev = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=132,
            cc=90,
            major=9,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
            max_threads_per_block=1024,
            warp_size=32,
        )
        seen = []
        extra_cfg = triton.Config(
            {"XBLOCK": 4, "R0_BLOCK": 64}, num_warps=4, num_stages=1
        )

        class FakePlugin(triton_heuristics.CachingAutotunerPlugin):
            @classmethod
            def prepare_reduction_autotune(
                cls,
                fn,
                *,
                size_hints,
                configs,
                inductor_meta,
                triton_meta,
                heuristic_type,
            ):
                seen.append(
                    (
                        fn.__name__,
                        heuristic_type,
                        len(configs),
                        inductor_meta.get("has_welford"),
                    )
                )
                return [*configs, extra_cfg], {
                    **inductor_meta,
                    "reduction_order_strict": True,
                }

        @triton.jit
        def dummy_red(x_ptr, XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
            pass

        self.addCleanup(dummy_red.fn.__globals__.pop, "REDUCTION_ORDER", None)
        dummy_red.fn.__globals__["REDUCTION_ORDER"] = tl.constexpr(None)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_filename = f"{tmpdir}/dummy_red.py"
            with patch.object(
                triton_heuristics,
                "incremental_autotune_plugin",
                return_value=FakePlugin,
            ):
                dec = triton_heuristics.reduction(
                    size_hints={"x": 1024, "r0_": 64},
                    reduction_hint=ReductionHint.INNER,
                    triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                    filename=tmp_filename,
                    inductor_meta={
                        "per_kernel_reduction_order": True,
                        "has_welford": False,
                    },
                )
                tuner = dec(dummy_red)
                self.assertEqual(
                    seen, [("dummy_red", HeuristicType.REDUCTION, 1, False)]
                )
                self.assertTrue(tuner.inductor_meta.get("reduction_order_strict"))
                self.assertIn(extra_cfg, tuner.configs)
                opts = tuner._create_compile_options(
                    extra_cfg, {"num_warps": 4, "num_stages": 1, "debug": False}
                )
                self.assertFalse(opts["enable_fp_fusion"])

            # Mix-order (RSPLIT_SIZE) skips the hook.
            seen.clear()
            with patch.object(
                triton_heuristics,
                "incremental_autotune_plugin",
                return_value=FakePlugin,
            ):
                dec = triton_heuristics.reduction(
                    size_hints={"x": 1024, "r0_": 64},
                    reduction_hint=ReductionHint.INNER,
                    triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                    filename=tmp_filename,
                    inductor_meta={
                        "per_kernel_reduction_order": True,
                        "RSPLIT_SIZE": 4,
                    },
                )
                tuner = dec(dummy_red)
                self.assertEqual(seen, [])
                self.assertNotIn("reduction_order_strict", tuner.inductor_meta)

            # In-tree determinism filter still reduces hook output to 1 config.
            seen.clear()
            with patch.object(
                triton_heuristics,
                "incremental_autotune_plugin",
                return_value=FakePlugin,
            ):
                dec = triton_heuristics.reduction(
                    size_hints={"x": 1024, "r0_": 64},
                    reduction_hint=ReductionHint.INNER,
                    triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                    filename=tmp_filename,
                    inductor_meta={
                        "per_kernel_reduction_order": True,
                        "deterministic": True,
                    },
                )
                tuner = dec(dummy_red)
                self.assertEqual(len(seen), 1)
                self.assertEqual(len(tuner.configs), 1)

            # strict_reduction_rblock assertion still rejects a mismatched R0_BLOCK.
            class BadRBlockPlugin(triton_heuristics.CachingAutotunerPlugin):
                @classmethod
                def prepare_reduction_autotune(
                    cls, fn, *, configs, inductor_meta, **kw
                ):
                    bad = triton.Config(
                        {"XBLOCK": 4, "R0_BLOCK": 32}, num_warps=4, num_stages=1
                    )
                    return [*configs, bad], inductor_meta

            dummy_red.fn.__globals__["REDUCTION_ORDER"] = tl.constexpr(None)
            with patch.object(
                triton_heuristics,
                "incremental_autotune_plugin",
                return_value=BadRBlockPlugin,
            ):
                dec = triton_heuristics.reduction(
                    size_hints={"x": 1024, "r0_": 64},
                    reduction_hint=ReductionHint.INNER,
                    triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                    filename=tmp_filename,
                    inductor_meta={
                        "per_kernel_reduction_order": True,
                        "strict_reduction_rblock": 64,
                    },
                )
                with self.assertRaisesRegex(
                    AssertionError, "strict reduction requires its planned R0_BLOCK"
                ):
                    dec(dummy_red)

            dummy_red.fn.__globals__["REDUCTION_ORDER"] = tl.constexpr(None)

            # Combo kernels (combo_grid_meta / size_hints=None) skip the hook
            # cleanly even with deterministic=True and XBLOCK_0-keyed configs.
            seen.clear()
            combo_cfgs = [
                triton.Config({"XBLOCK_0": 16, "R0_BLOCK_0": 64}, num_warps=4),
                triton.Config({"XBLOCK_0": 32, "R0_BLOCK_0": 64}, num_warps=4),
            ]
            with patch.object(
                triton_heuristics,
                "incremental_autotune_plugin",
                return_value=FakePlugin,
            ):
                dec = cached_autotune(
                    None,
                    combo_cfgs,
                    triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                    heuristic_type=HeuristicType.REDUCTION,
                    filename=tmp_filename,
                    inductor_meta={
                        "per_kernel_reduction_order": True,
                        "combo_grid_meta": {"num_subkernels": 1},
                        "deterministic": True,
                    },
                )
                tuner = dec(dummy_red)
                self.assertEqual(seen, [])
                self.assertNotIn("reduction_order_strict", tuner.inductor_meta)
                # Also verify combo_grid_meta guard when size_hints is non-None.
                dec_shared = cached_autotune(
                    {"x": 64, "r0_": 4096},
                    [triton.Config({"XBLOCK": 16, "R0_BLOCK": 64}, num_warps=4)],
                    triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                    heuristic_type=HeuristicType.REDUCTION,
                    filename=tmp_filename,
                    inductor_meta={
                        "per_kernel_reduction_order": True,
                        "combo_grid_meta": {"num_subkernels": 1},
                    },
                )
                tuner_shared = dec_shared(dummy_red)
                self.assertEqual(seen, [])
                self.assertNotIn("reduction_order_strict", tuner_shared.inductor_meta)

            # Core keeps input InductorMeta keys intact and blocks unauthorized
            # declared InductorMeta injections while allowing writable/private keys.
            class MaliciousMetaPlugin(CachingAutotunerPlugin):
                @classmethod
                def prepare_reduction_autotune(
                    cls,
                    fn,
                    *,
                    size_hints,
                    configs,
                    inductor_meta,
                    triton_meta,
                    heuristic_type,
                ):
                    return configs, {
                        **inductor_meta,
                        "persistent_reduction": True,
                        "RSPLIT_SIZE": 4,
                        "combo_grid_meta": {"num_subkernels": 2},
                        "dynamic_scale_rblock": False,
                        "reduction_order_strict": True,
                        "plugin_custom_tag": "ok",
                    }

            dummy_meta_fn = types.SimpleNamespace(
                __name__="dummy_meta_fn",
                __globals__={"REDUCTION_ORDER": tl.constexpr(None)},
            )
            _, guarded_meta = triton_heuristics._apply_reduction_autotune_hook(
                MaliciousMetaPlugin,
                dummy_meta_fn,
                size_hints={"x": 64, "r0_": 4096},
                configs=[triton.Config({"XBLOCK": 16, "R0_BLOCK": 64}, num_warps=4)],
                inductor_meta={
                    "per_kernel_reduction_order": True,
                    "persistent_reduction": False,
                    "dynamic_scale_rblock": True,
                },
                triton_meta={"device": fake_dev, "signature": {"x_ptr": "*fp32"}},
                heuristic_type=HeuristicType.REDUCTION,
            )
            self.assertFalse(guarded_meta["persistent_reduction"])
            self.assertNotIn("RSPLIT_SIZE", guarded_meta)
            self.assertNotIn("combo_grid_meta", guarded_meta)
            self.assertFalse(guarded_meta["dynamic_scale_rblock"])
            self.assertTrue(guarded_meta["reduction_order_strict"])
            self.assertEqual(guarded_meta["plugin_custom_tag"], "ok")

            # Core sets a renamed REDUCTION_ORDER_<kernel> global when
            # reduction_order_strict=True, and rejects setting it without the tag.
            fake_fn = types.SimpleNamespace(
                __name__="k0",
                src="tl.sum(x, 0, reduction_ordering=REDUCTION_ORDER_k0)",
                __globals__={"REDUCTION_ORDER_k0": tl.constexpr(None)},
                fn=types.SimpleNamespace(__globals__={}),
            )
            triton_heuristics._sync_strict_reduction_order_global(fake_fn, True)
            self.assertEqual(
                fake_fn.__globals__["REDUCTION_ORDER_k0"].value,
                tl.ReductionOrdering.INNER_TREE,
            )
            with self.assertRaisesRegex(
                AssertionError, "without reduction_order_strict=True"
            ):
                triton_heuristics._sync_strict_reduction_order_global(fake_fn, False)
            missing_fn = types.SimpleNamespace(__name__="k1", __globals__={})
            with self.assertRaisesRegex(AssertionError, "requires REDUCTION_ORDER"):
                triton_heuristics._sync_strict_reduction_order_global(missing_fn, True)

    def test_per_kernel_reduction_order_codegen(self):
        from torch._inductor.codegen import triton as tcg
        from torch._inductor.runtime import triton_helpers
        from torch._inductor.utils import IndentedBuffer

        code = IndentedBuffer()
        with config.patch({"triton.per_kernel_reduction_order": False}):
            self.assertEqual(
                tcg.ordered_reduction_call("triton_helpers.max2", ["tmp0"], 1),
                "triton_helpers.max2(tmp0, 1)",
            )
            self.assertEqual(tcg.reduction_order_twin(), ("", ""))
            tcg.reduction_order_module_default(code)
            self.assertEqual(code.getvalue(), "")
        order = "reduction_ordering=REDUCTION_ORDER"
        cases = [
            ("tl.sum", ["tmp0"], f"tl.sum(tmp0, 1, {order})"),
            (
                "triton_helpers.max_with_index",
                ["v", "i"],
                f"tl.reduce((v, i), 1, triton_helpers.maximum_with_index, {order})",
            ),
            (
                "triton_helpers.welford",
                ["m", "m2", "w"],
                f"tl.reduce((m, m2, w), 1, triton_helpers.welford_combine, {order})",
            ),
            (
                "triton_helpers.min_with_first_index",
                ["v", "i"],
                "triton_helpers.min_with_first_index_ordered(v, i, 1, REDUCTION_ORDER)",
            ),
            ("tl.xor_sum", ["tmp0"], "tl.xor_sum(tmp0, 1)"),
        ]
        with (
            config.patch({"triton.per_kernel_reduction_order": True}),
            patch.object(tcg, "has_triton_reduction_ordering", return_value=True),
        ):
            for fn, args, expected in cases:
                self.assertEqual(tcg.ordered_reduction_call(fn, args, 1), expected)
            tcg.reduction_order_module_default(code)
            self.assertEqual(
                code.getvalue().strip(), "REDUCTION_ORDER = tl.constexpr(None)"
            )
        for name in [
            *tcg._ORDERED_COMBINE.values(),
            *(f"{n}_ordered" for n in tcg._ORDERED_TWINS),
            "triton_helpers.online_softmax_reduce_ordered",
            "triton_helpers.online_softmax_reduce_scalar_combine_ordered",
        ]:
            self.assertTrue(hasattr(triton_helpers, name.split(".", 1)[1]), name)

    def test_per_kernel_reduction_order_covers_float_reductions(self):
        from torch._inductor.codegen import triton as tcg
        from torch._inductor.codegen.triton import get_triton_reduction_function

        for strict_signed_zero in (False, True):
            with config.patch(strict_signed_zero=strict_signed_zero):
                for rtype in ("sum", "prod", "max", "min", "fmax", "any"):
                    fn = get_triton_reduction_function(rtype)
                    self.assertTrue(fn == "tl.sum" or fn in tcg._ORDERED_COMBINE, fn)
        self.assertEqual(get_triton_reduction_function("xor_sum"), "tl.xor_sum")
        for helper in ("max_with_index", "min_with_index", "welford"):
            self.assertIn(f"triton_helpers.{helper}", tcg._ORDERED_COMBINE)

    def test_reduction_order_reaches_triton(self):
        import runpy
        import textwrap

        from torch._inductor.codecache import PyCodeCache
        from torch.utils._triton import has_triton_reduction_ordering

        if not has_triton_reduction_ordering():
            self.skipTest("Triton does not expose ReductionOrdering")
        src = textwrap.dedent(
            """
            import triton
            import triton.language as tl
            from torch._inductor.runtime import triton_helpers
            REDUCTION_ORDER = tl.constexpr(None)


            @triton.jit
            def triton_red_fused_9(in_ptr0, out_ptr0, R0_BLOCK: tl.constexpr):
                i = tl.arange(0, R0_BLOCK)
                x = tl.load(in_ptr0 + i)
                s = tl.sum(x, 0, reduction_ordering=REDUCTION_ORDER)
                m = tl.reduce(x, 0, triton_helpers.maximum, reduction_ordering=REDUCTION_ORDER)
                w0, w1, w2 = tl.reduce(
                    (x, x, x), 0, triton_helpers.welford_combine,
                    reduction_ordering=REDUCTION_ORDER)
                v, j = triton_helpers.max_with_first_index_ordered(x, i, 0, REDUCTION_ORDER)
                a, b = triton_helpers.online_softmax_reduce_ordered(
                    x, x, 0, False, False, REDUCTION_ORDER)
                c, d = triton_helpers.online_softmax_reduce_scalar_combine_ordered(
                    a, b, x, i < R0_BLOCK, 0, False, True, REDUCTION_ORDER)
                tl.store(out_ptr0, s + m + w0 + v + j.to(tl.float32) + c + d)
            """
        )
        mod = PyCodeCache.load(src)
        default = mod.triton_red_fused_9
        strict = runpy.run_path(mod.__file__)["triton_red_fused_9"]
        strict.__globals__["REDUCTION_ORDER"] = tl.constexpr(
            tl.ReductionOrdering.INNER_TREE
        )
        # Identical source and filename: only REDUCTION_ORDER differs in cache_key.
        self.assertNotEqual(default.cache_key, strict.cache_key)
        try:
            from triton._C.libtriton import ir
            from triton.backends.compiler import GPUTarget
            from triton.compiler.compiler import ASTSource, make_backend

            target = GPUTarget("cuda", 100, 32)
            backend = make_backend(target)
            options = backend.parse_options({})
        except (ImportError, RuntimeError) as e:
            self.skipTest(f"no Triton CUDA backend: {e}")

        sig = {"in_ptr0": "*fp32", "out_ptr0": "*fp32", "R0_BLOCK": "constexpr"}
        irs = []
        for fn in (strict, default):
            ctx = ir.context()
            ir.load_dialects(ctx)
            backend.load_dialects(ctx)
            irs.append(
                str(
                    ASTSource(fn, sig, {"R0_BLOCK": 128}).make_ir(
                        target,
                        options,
                        backend.get_codegen_implementation(options),
                        backend.get_module_map(),
                        ctx,
                    )
                )
            )

        # Structural check: every float (f32) tt.reduce in strict IR carries
        # inner_tree (>= 6 unique ops regardless of helper deduplication);
        # integer index reductions stay unordered, and default IR has 0.
        import re

        float_reduces = [
            m.group(0)
            for m in re.finditer(
                r'"tt\.reduce"[^\n]*\n(?:[^\n]*\n)*?[^\n]*tt\.reduce\.return[^\n]*',
                irs[0],
            )
            if "f32" in m.group(0).splitlines()[-1]
        ]
        self.assertGreaterEqual(len(float_reduces), 6, irs[0])
        self.assertTrue(
            all('"inner_tree"' in block.splitlines()[0] for block in float_reduces),
            irs[0],
        )
        self.assertNotIn("inner_tree", irs[1])

    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_per_kernel_reduction_order_compile_matches_eager(self):
        from torch._inductor.runtime import triton_heuristics
        from torch._inductor.runtime.triton_heuristics import CachingAutotunerPlugin
        from torch._inductor.utils import run_and_get_code
        from torch.utils._triton import has_triton_reduction_ordering

        if not has_triton_reduction_ordering():
            self.skipTest("Triton does not expose ReductionOrdering")

        def float_reductions(x, p_in):
            s = x.sum(dim=-1)
            p = p_in.prod(dim=-1)
            mx = x.max(dim=-1).values
            mn = x.min(dim=-1).values
            var, mean = torch.var_mean(x, dim=-1)
            return s, p, mx, mn, var, mean

        # Separate from Welford so R=8192 hits the scalar-accumulator path
        # (online_softmax_reduce_scalar_combine_ordered and scalar argreduce).
        def softmax_and_argreduce(x):
            return torch.softmax(x, dim=-1), x.argmax(dim=-1), x.argmin(dim=-1)

        def any_reduction(b):
            return b.any(dim=-1)

        torch.manual_seed(0)
        all_code = []
        r8192_sm_code = ""
        for r in (64, 4096, 8192):
            x = torch.randn(32, r, device=GPU_TYPE, dtype=torch.float32)
            # Keep product magnitudes O(1) even at R=8192 so prod check is non-trivial.
            p_in = 1.0 + (torch.rand(32, r, device=GPU_TYPE) - 0.5) * (2.0 / r)
            b = torch.zeros(32, r, device=GPU_TYPE, dtype=torch.bool)
            b[::2, r // 2] = True

            expected = float_reductions(x, p_in)
            expected_sm = softmax_and_argreduce(x)
            expected_any = any_reduction(b)
            torch._dynamo.reset()
            with config.patch(
                {
                    "triton.per_kernel_reduction_order": True,
                    "force_disable_caches": True,
                }
            ):
                actual, code = run_and_get_code(
                    torch.compile(float_reductions), x, p_in
                )
                actual_sm, sm_code = run_and_get_code(
                    torch.compile(softmax_and_argreduce), x
                )
                actual_any, any_code = run_and_get_code(torch.compile(any_reduction), b)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual_sm, expected_sm)
            self.assertEqual(actual_any, expected_any)
            if r == 8192:
                r8192_sm_code = "\n".join(sm_code)
            all_code.extend(code + sm_code + any_code)

        joined = "\n".join(all_code)
        self.assertRegex(joined, r"REDUCTION_ORDER\w* = tl\.constexpr\(None\)")
        self.assertIn("_prod_accumulate, reduction_ordering=REDUCTION_ORDER", joined)
        self.assertIn("welford_combine, reduction_ordering=REDUCTION_ORDER", joined)
        self.assertIn("online_softmax_reduce_ordered(", joined)
        if (
            GPU_TYPE == "cuda"
            and torch.version.hip is None
            and config.triton.scalar_accumulators
        ):
            self.assertIn(
                "online_softmax_reduce_scalar_combine_ordered(", r8192_sm_code
            )
            self.assertIn("max_with_first_index_ordered(", r8192_sm_code)
            self.assertIn("min_with_first_index_ordered(", r8192_sm_code)

        # Also compile and execute in strict INNER_TREE mode via the plugin hook
        # (compile_threads=1 so the patch applies in-process during compilation).
        strict_calls = []

        class StrictCompilePlugin(CachingAutotunerPlugin):
            @classmethod
            def prepare_reduction_autotune(
                cls,
                fn,
                *,
                size_hints,
                configs,
                inductor_meta,
                triton_meta,
                heuristic_type,
            ):
                strict_calls.append(fn.__name__)
                return configs, {**inductor_meta, "reduction_order_strict": True}

        for r in (64, 8192):
            x = torch.randn(32, r, device=GPU_TYPE, dtype=torch.float32)
            p_in = 1.0 + (torch.rand(32, r, device=GPU_TYPE) - 0.5) * (2.0 / r)
            b = torch.zeros(32, r, device=GPU_TYPE, dtype=torch.bool)
            b[::2, r // 2] = True
            expected = float_reductions(x, p_in)
            expected_sm = softmax_and_argreduce(x)
            expected_any = any_reduction(b)
            torch._dynamo.reset()
            with (
                config.patch(
                    {
                        "triton.per_kernel_reduction_order": True,
                        "force_disable_caches": True,
                        "compile_threads": 1,
                    }
                ),
                patch.object(
                    triton_heuristics,
                    "incremental_autotune_plugin",
                    return_value=StrictCompilePlugin,
                ),
            ):
                actual = torch.compile(float_reductions)(x, p_in)
                actual_sm = torch.compile(softmax_and_argreduce)(x)
                actual_any = torch.compile(any_reduction)(b)
            self.assertEqual(actual, expected, atol=1e-4, rtol=1e-4)
            self.assertEqual(actual_sm, expected_sm)
            self.assertEqual(actual_any, expected_any)
        self.assertGreater(len(strict_calls), 0)

    def test_reduction_min_block_preserves_tile_product(self):
        cfg = _enforce_reduction_config_block_minimums(
            [triton.Config({"XBLOCK": 64, "R0_BLOCK": 1024})],
            {"x": 4096, "r0_": 4096},
            {"min_xblock": 128},
        )[0]
        self.assertEqual(cfg.kwargs["XBLOCK"], 128)
        self.assertEqual(cfg.kwargs["R0_BLOCK"], 512)

        cfg = _enforce_reduction_config_block_minimums(
            [triton.Config({"XBLOCK": 1024, "R0_BLOCK": 64})],
            {"x": 4096, "r0_": 4096},
            {"min_rblock": 128},
        )[0]
        self.assertEqual(cfg.kwargs["XBLOCK"], 512)
        self.assertEqual(cfg.kwargs["R0_BLOCK"], 128)

    def test_reduction_min_block_rejects_yblock(self):
        with self.assertRaisesRegex(AssertionError, "do not support YBLOCK"):
            _enforce_reduction_config_block_minimums(
                [triton.Config({"YBLOCK": 32, "XBLOCK": 8, "R0_BLOCK": 1024})],
                {"x": 256, "y": 256, "r0_": 4096},
                {"min_xblock": 16},
            )

    @parametrize(
        "knob,num_load,expected",
        [
            (True, 3, (64, 8, 2)),
            (False, 3, (64, 1, 2)),
            (True, 2, (64, 1, 2)),
        ],
    )
    def test_sm100_outer_reduction_r0_block_8(self, knob, num_load, expected):
        inductor_meta = {"reduction_hint": ReductionHint.OUTER, "num_load": num_load}
        if knob:
            inductor_meta["sm100_outer_reduction_r0_block_8"] = True

        configs = _reduction_configs(
            size_hints={"x": 65536, "r0_": 128},
            inductor_meta=inductor_meta,
            triton_meta={"device": self._fake_cuda_device_properties()},
            num_dynamic=1,
        )

        outer = configs[-1]
        self.assertEqual(
            (outer.kwargs["XBLOCK"], outer.kwargs["R0_BLOCK"], outer.num_warps),
            expected,
        )

    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    @parametrize(
        "knob,cc,persistent,expected",
        [
            (True, 100, False, True),
            (False, 100, False, False),
            (True, 90, False, False),
            (True, 100, True, False),
        ],
    )
    def test_sm100_outer_reduction_r0_block_8_in_inductor_meta(
        self, knob, cc, persistent, expected
    ):
        from torch._inductor.codegen import triton as triton_codegen

        real_props = triton_codegen.triton_meta_device_props
        x = torch.randn(64 if persistent else 256, 64, device=GPU_TYPE)
        with (
            config.patch(
                {"triton.sm100_outer_reduction_r0_block_8": knob, "compile_threads": 1}
            ),
            patch.object(
                triton_codegen,
                "triton_meta_device_props",
                lambda device: real_props(device)._replace(cc=cc),
            ),
            fresh_cache(),
        ):
            code = "\n".join(get_code(torch.compile(lambda t: t.sum(0)), x))

        heuristic = "persistent_reduction" if persistent else "reduction"
        self.assertIn(f"@triton_heuristics.{heuristic}(", code)
        self.assertEqual("'sm100_outer_reduction_r0_block_8': True" in code, expected)

    @parametrize(
        "major,cc,expected_baseline_configs,expected_scalar_configs",
        [
            (
                8,
                80,
                [(1, 2048, 16, 1)],
                [(1, 4096, 16, 1), (1, 8192, 4, 1), (1, 16384, 8, 1)],
            ),
            (
                10,
                100,
                [(1, 1024, 8, 1), (8, 128, 8, 1)],
                [(1, 4096, 16, 1), (1, 8192, 4, 1), (1, 16384, 8, 1), (8, 128, 8, 1)],
            ),
            (
                10,
                103,
                [(1, 1024, 8, 1), (1, 4096, 8, 1), (8, 128, 8, 1)],
                [
                    (1, 4096, 16, 1),
                    (1, 8192, 4, 1),
                    (1, 16384, 8, 1),
                    (1, 4096, 8, 1),
                    (8, 128, 8, 1),
                ],
            ),
        ],
    )
    def test_scalar_accumulator_reduction_configs(
        self, major, cc, expected_baseline_configs, expected_scalar_configs
    ):
        device = self._fake_cuda_device_properties()._replace(major=major, cc=cc)
        size_hints = {"x": 128, "r0_": 32768}
        triton_meta = {"device": device}

        def config_values(autotune_hints):
            configs = _reduction_configs(
                size_hints=size_hints,
                inductor_meta={
                    "autotune_hints": autotune_hints,
                    "reduction_hint": ReductionHint.INNER,
                },
                triton_meta=triton_meta,
            )
            return [
                (
                    config.kwargs["XBLOCK"],
                    config.kwargs["R0_BLOCK"],
                    config.num_warps,
                    config.num_stages,
                )
                for config in configs
            ]

        def tiled_block_products(autotune_hints):
            configs = _reduction_configs(
                size_hints={"x": 128, "y": 8, "r0_": 32768},
                inductor_meta={
                    "autotune_hints": autotune_hints,
                    "reduction_hint": ReductionHint.INNER,
                },
                triton_meta=triton_meta,
            )
            return [
                math.prod(
                    value
                    for name, value in config.kwargs.items()
                    if name.endswith("BLOCK")
                )
                for config in configs
            ]

        self.assertEqual(
            config_values(set()),
            expected_baseline_configs,
        )
        self.assertEqual(
            config_values({AutotuneHint.SCALAR_ACCUMULATORS}),
            expected_scalar_configs,
        )
        baseline_rblock = expected_baseline_configs[0][1]
        self.assertEqual(tiled_block_products(set())[0], baseline_rblock)
        scalar_tiled_products = tiled_block_products({AutotuneHint.SCALAR_ACCUMULATORS})
        self.assertEqual(scalar_tiled_products[0], 4096)
        self.assertIn(baseline_rblock, scalar_tiled_products)

    def test_inner_reduction_no_split_threshold_is_nvidia_only(self):
        from torch._inductor.choices import InductorChoices

        choices = InductorChoices()
        props = self._fake_cuda_device_properties()._replace(major=12)
        self.assertEqual(
            choices._inner_reduction_no_split_threshold(
                props._replace(type="hip"), xnumel=1, num_sm=16
            ),
            8192,
        )
        self.assertEqual(
            choices._inner_reduction_no_split_threshold(props, xnumel=1, num_sm=16),
            32768,
        )
        self.assertEqual(
            choices._inner_reduction_no_split_threshold(props, xnumel=64, num_sm=16),
            40960,
        )
        self.assertEqual(
            choices._inner_reduction_no_split_threshold(
                props._replace(major=None), xnumel=1, num_sm=16
            ),
            8192,
        )

    def test_reduction_r0_block_cap_is_nvidia_only(self):
        from torch._inductor.heuristics.triton_codegen.reduction import (
            ReductionHeuristic,
            ROCmReductionHeuristic,
        )

        def first_r0_block(heuristic, major, cc):
            configs = heuristic.get_configs(
                size_hints={"x": 128, "r0_": 2048},
                inductor_meta={"reduction_hint": ReductionHint.INNER},
                triton_meta={
                    "device": self._fake_cuda_device_properties()._replace(
                        major=major, cc=cc
                    )
                },
            )
            return configs[0].kwargs["R0_BLOCK"]

        self.assertEqual(first_r0_block(ReductionHeuristic(), 8, 80), 2048)
        self.assertEqual(first_r0_block(ReductionHeuristic(), 10, 100), 1024)
        self.assertEqual(first_r0_block(ROCmReductionHeuristic(), 12, 120), 2048)
        self.assertEqual(first_r0_block(ROCmReductionHeuristic(), 9, 95), 2048)

    @skipIfRocm
    def test_blackwell_inner_reduction_candidates(self):
        device = self._fake_cuda_device_properties()._replace(major=10, cc=100)
        triton_meta = {"device": device}

        def config_values(
            rnumel,
            num_load,
            num_reduction,
            *,
            xnumel=8192,
            max_autotune=True,
            autotune_hints=(),
        ):
            configs = _reduction_configs(
                size_hints={"x": xnumel, "r0_": rnumel},
                inductor_meta={
                    "autotune_hints": set(autotune_hints),
                    "max_autotune": max_autotune,
                    "reduction_hint": ReductionHint.INNER,
                    "num_load": num_load,
                    "num_reduction": num_reduction,
                },
                triton_meta=triton_meta,
            )
            return {
                (
                    config.kwargs["XBLOCK"],
                    config.kwargs["R0_BLOCK"],
                    config.num_warps,
                )
                for config in configs
            }

        self.assertIn((1, 512, 4), config_values(2048, 13, 4))
        self.assertIn((1, 2048, 8), config_values(32768, 7, 2))
        self.assertIn((1, 2048, 8), config_values(32768, 3, 1))

        # cc 100/103 always add (8, 128, 8) for INNER reductions.
        self.assertEqual(
            config_values(2048, 13, 4, max_autotune=False),
            {(1, 512, 4), (8, 128, 8)},
        )
        self.assertEqual(
            config_values(32768, 7, 2, max_autotune=False),
            {(1, 2048, 8), (8, 128, 8)},
        )
        # The bounded addition does not apply to smaller output grids or to
        # complex deeper reductions where the measured alternative regresses.
        self.assertNotIn(
            (1, 512, 4),
            config_values(2048, 13, 4, xnumel=1024),
        )
        self.assertNotIn((1, 512, 4), config_values(4096, 13, 2))
        self.assertNotIn((1, 512, 4), config_values(4096, 23, 6))
        self.assertNotIn((1, 2048, 8), config_values(4096, 23, 6))
        self.assertNotIn((1, 2048, 8), config_values(16384, 3, 1))
        self.assertNotIn(
            (1, 2048, 8),
            config_values(
                32768,
                3,
                1,
                max_autotune=False,
                autotune_hints={AutotuneHint.SCALAR_ACCUMULATORS},
            ),
        )

    @skipIfRocm
    def test_blackwell_huge_x_persistent_reduction_candidates(self):
        device = self._fake_cuda_device_properties()._replace(major=10, cc=100)
        triton_meta = {"device": device}

        def config_values(
            num_load,
            num_store,
            num_reduction,
            *,
            xnumel=1048576,
            rnumel=128,
            max_autotune=True,
        ):
            configs = _persistent_reduction_configs(
                size_hints={"x": xnumel, "r0_": rnumel},
                reduction_hint=ReductionHint.INNER,
                inductor_meta={
                    "max_autotune": max_autotune,
                    "num_load": num_load,
                    "num_store": num_store,
                    "num_reduction": num_reduction,
                },
                triton_meta=triton_meta,
            )
            return {(config.kwargs["XBLOCK"], config.num_warps) for config in configs}

        self.assertIn((1, 1), config_values(18, 22, 11))
        self.assertIn((4, 8), config_values(13, 2, 1))
        self.assertIn((8, 4), config_values(2, 2, 2))

        # Preserve the ordinary family outside the measured huge-grid bodies.
        # On cc 100/103 we always include (1, 1) as it benefits even smaller kernels
        self.assertNotIn((4, 8), config_values(13, 2, 1, rnumel=256))
        self.assertNotIn((4, 8), config_values(13, 2, 1, max_autotune=False))
        self.assertNotIn((8, 4), config_values(2, 2, 2, max_autotune=False))
        self.assertNotIn((4, 8), config_values(14, 3, 4))

    def test_persistent_reduction_deterministic_config_selection(self):
        # Regression test for https://github.com/pytorch/pytorch/issues/207862:
        # Under deterministic mode, non-INNER persistent reductions on non-HIP
        # devices order XBLOCK before num_warps so clamped num_warps buckets
        # neither collapse to XBLOCK=1 nor select suboptimal narrow tiles.
        cuda_dev = self._fake_cuda_device_properties()
        cuda_triton_meta = {"device": cuda_dev}

        # Behavioral invariant: across non-INNER hints, rnumel values, and
        # max_autotune settings, CUDA persistent reductions select the
        # second-largest distinct XBLOCK (never XBLOCK=1 when >=2 XBLOCK>1
        # candidates exist) and clean up the temporary persistent_reduction key.
        for det_key in ("deterministic", "are_deterministic_algorithms_enabled"):
            for hint in (
                ReductionHint.DEFAULT,
                ReductionHint.OUTER,
                ReductionHint.OUTER_TINY,
            ):
                for max_autotune in (False, True):
                    for rnumel in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
                        with self.subTest(
                            det_key=det_key,
                            hint=hint,
                            max_autotune=max_autotune,
                            rnumel=rnumel,
                        ):
                            size_hints = {"x": 4194304, "r0_": rnumel}
                            base_meta = {
                                "num_load": 1,
                                "num_store": 1,
                                "num_reduction": 1,
                                "max_autotune": max_autotune,
                                "has_loadstore_with_contiguous_rdim": True,
                                det_key: True,
                            }
                            raw_configs = _persistent_reduction_configs(
                                size_hints=size_hints,
                                reduction_hint=hint,
                                inductor_meta=dict(base_meta),
                                triton_meta=cuda_triton_meta,
                            )
                            meta = dict(base_meta)
                            filtered = triton_heuristics.persistent_reduction(
                                size_hints=size_hints,
                                reduction_hint=hint,
                                triton_meta=cuda_triton_meta,
                                inductor_meta=meta,
                                return_configs=True,
                            )
                            self.assertEqual(len(filtered), 1)
                            self.assertNotIn("persistent_reduction", meta)
                            distinct_x = sorted(
                                {c.kwargs["XBLOCK"] for c in raw_configs}
                            )
                            expected_x = (
                                distinct_x[-2]
                                if len(distinct_x) >= 2
                                else distinct_x[0]
                            )
                            self.assertEqual(filtered[0].kwargs["XBLOCK"], expected_x)
                            if sum(1 for x in distinct_x if x > 1) >= 2:
                                self.assertGreater(filtered[0].kwargs["XBLOCK"], 1)

        # Spot-check key CUDA DEFAULT shapes from #207862 (r=8/32/128 improve;
        # {1, 8} two-element list at r=256 keeps second-largest XBLOCK=1).
        for rnumel, expected_xblock, expected_warps in [
            (8, 32, 2),
            (32, 32, 8),
            (128, 8, 8),
            (256, 1, 2),
        ]:
            with self.subTest(spot_check="cuda_default", rnumel=rnumel):
                configs = triton_heuristics.persistent_reduction(
                    size_hints={"x": 4194304, "r0_": rnumel},
                    reduction_hint=ReductionHint.DEFAULT,
                    triton_meta=cuda_triton_meta,
                    inductor_meta={
                        "num_load": 1,
                        "num_store": 1,
                        "num_reduction": 1,
                        "has_loadstore_with_contiguous_rdim": True,
                        "deterministic": True,
                    },
                    return_configs=True,
                )
                self.assertEqual(len(configs), 1)
                self.assertEqual(configs[0].kwargs["XBLOCK"], expected_xblock)
                self.assertEqual(configs[0].num_warps, expected_warps)

        # INNER persistent reductions keep the existing num_warps-first order.
        for rnumel in (32, 128, 256):
            with self.subTest(hint="INNER", rnumel=rnumel):
                size_hints = {"x": 4194304, "r0_": rnumel}
                base_meta = {
                    "reduction_hint": ReductionHint.INNER,
                    "num_load": 1,
                    "num_store": 1,
                    "num_reduction": 1,
                    "has_loadstore_with_contiguous_rdim": True,
                    "deterministic": True,
                }
                raw = _persistent_reduction_configs(
                    size_hints=size_hints,
                    reduction_hint=ReductionHint.INNER,
                    inductor_meta=dict(base_meta),
                    triton_meta=cuda_triton_meta,
                )
                filtered = triton_heuristics.persistent_reduction(
                    size_hints=size_hints,
                    reduction_hint=ReductionHint.INNER,
                    triton_meta=cuda_triton_meta,
                    inductor_meta=dict(base_meta),
                    return_configs=True,
                )
                baseline = triton_heuristics.filter_reduction_configs_for_determinism(
                    {**base_meta, "persistent_reduction": False},
                    raw,
                    device_props=cuda_dev,
                )
                self.assertEqual(filtered[0].kwargs, baseline[0].kwargs)
                self.assertEqual(filtered[0].num_warps, baseline[0].num_warps)

        # ROCm/HIP persistent reductions keep the existing num_warps-first order
        # across DEFAULT and INNER many-load shapes.
        rocm_dev = self._fake_rocm_device_properties()
        rocm_triton_meta = {"device": rocm_dev}
        rocm_heuristic = ROCmReductionHeuristic()
        for hint, num_load, rnumels in [
            (ReductionHint.DEFAULT, 1, (1, 4, 8, 16, 32, 64, 128, 256, 512, 1024)),
            (ReductionHint.INNER, 8, (256, 512)),
        ]:
            for rnumel in rnumels:
                with self.subTest(
                    backend="rocm", hint=hint, num_load=num_load, rnumel=rnumel
                ):
                    base_meta = {
                        "reduction_hint": hint,
                        "num_load": num_load,
                        "has_loadstore_with_contiguous_rdim": True,
                        "deterministic": True,
                    }
                    raw = rocm_heuristic.get_persistent_configs(
                        size_hints={"x": 4194304, "r0_": rnumel},
                        reduction_hint=hint,
                        inductor_meta=base_meta,
                        triton_meta=rocm_triton_meta,
                    )
                    filtered = (
                        triton_heuristics.filter_reduction_configs_for_determinism(
                            {**base_meta, "persistent_reduction": True},
                            raw,
                            device_props=rocm_dev,
                        )
                    )
                    baseline = (
                        triton_heuristics.filter_reduction_configs_for_determinism(
                            {**base_meta, "persistent_reduction": False},
                            raw,
                            device_props=rocm_dev,
                        )
                    )
                    self.assertEqual(len(filtered), 1)
                    self.assertEqual(filtered[0].kwargs, baseline[0].kwargs)
                    self.assertEqual(filtered[0].num_warps, baseline[0].num_warps)

        # Persistent cooperative_reduction with RSPLIT avoids XBLOCK=1 on CUDA
        # while keeping num_warps-first on ROCm.
        cuda_coop_dev = cuda_dev._replace(multi_processor_count=256)
        cuda_coop_meta = {
            "reduction_hint": ReductionHint.DEFAULT,
            "persistent_reduction": True,
            "has_loadstore_with_contiguous_rdim": True,
            "deterministic": True,
        }
        cuda_coop_raw = ReductionHeuristic().get_cooperative_configs(
            size_hints={"x": 64, "r0_": 128},
            reduction_hint=ReductionHint.DEFAULT,
            inductor_meta=cuda_coop_meta,
            triton_meta={"device": cuda_coop_dev},
        )
        cuda_coop_picked = triton_heuristics.filter_reduction_configs_for_determinism(
            cuda_coop_meta, cuda_coop_raw, device_props=cuda_coop_dev
        )
        self.assertEqual(len(cuda_coop_picked), 1)
        self.assertEqual(cuda_coop_picked[0].kwargs["RSPLIT"], 4)
        self.assertEqual(cuda_coop_picked[0].kwargs["XBLOCK"], 8)
        self.assertEqual(cuda_coop_picked[0].num_warps, 2)

        rocm_coop_dev = rocm_dev._replace(multi_processor_count=108)
        rocm_coop_meta = dict(cuda_coop_meta)
        rocm_coop_raw = rocm_heuristic.get_cooperative_configs(
            size_hints={"x": 16, "r0_": 512},
            reduction_hint=ReductionHint.DEFAULT,
            inductor_meta=rocm_coop_meta,
            triton_meta={"device": rocm_coop_dev},
        )
        rocm_coop_picked = triton_heuristics.filter_reduction_configs_for_determinism(
            rocm_coop_meta, rocm_coop_raw, device_props=rocm_coop_dev
        )
        rocm_coop_baseline = triton_heuristics.filter_reduction_configs_for_determinism(
            {**rocm_coop_meta, "persistent_reduction": False},
            rocm_coop_raw,
            device_props=rocm_coop_dev,
        )
        self.assertEqual(rocm_coop_picked[0].kwargs, rocm_coop_baseline[0].kwargs)
        self.assertEqual(rocm_coop_picked[0].num_warps, rocm_coop_baseline[0].num_warps)

    @skipIfRocm
    def test_blackwell_huge_x_inner_deterministic_selection(self):
        # Blackwell huge_x_inner (ReductionHint.INNER) preserves intentional (1, 1).
        bw_dev = self._fake_cuda_device_properties()._replace(major=10, cc=100)
        configs = triton_heuristics.persistent_reduction(
            size_hints={"x": 1048576, "r0_": 128},
            reduction_hint=ReductionHint.INNER,
            triton_meta={"device": bw_dev},
            inductor_meta={
                "max_autotune": True,
                "num_load": 18,
                "num_store": 22,
                "num_reduction": 11,
                "has_loadstore_with_contiguous_rdim": True,
                "deterministic": True,
            },
            return_configs=True,
        )
        self.assertEqual(len(configs), 1)
        self.assertEqual(configs[0].kwargs["XBLOCK"], 1)
        self.assertEqual(configs[0].num_warps, 1)

    def test_filter_reduction_configs_for_determinism_tie_breaking(self):
        cuda_dev = self._fake_cuda_device_properties()
        rocm_dev = self._fake_rocm_device_properties()
        xpu_dev = cuda_dev._replace(type="xpu")

        persistent_meta = {
            "deterministic": True,
            "persistent_reduction": True,
            "reduction_hint": ReductionHint.DEFAULT,
            "has_loadstore_with_contiguous_rdim": True,
        }

        # Candidate lists where XBLOCK-first and num_warps-first disagree:
        # - r32_like: num_warps-first collapses to (1, 2); XBLOCK-first picks (32, 8).
        # - r8_like:  num_warps-first picks (8, 2);        XBLOCK-first picks (32, 2).
        # - tied_x:   XBLOCK-first picks X=8, then 2nd-largest num_warps=2 -> (8, 2).
        r32_like = [
            triton.Config({"XBLOCK": 1}, num_warps=2),
            triton.Config({"XBLOCK": 8}, num_warps=2),
            triton.Config({"XBLOCK": 32}, num_warps=8),
            triton.Config({"XBLOCK": 128}, num_warps=8),
        ]
        r8_like = [
            triton.Config({"XBLOCK": 1}, num_warps=2),
            triton.Config({"XBLOCK": 8}, num_warps=2),
            triton.Config({"XBLOCK": 32}, num_warps=2),
            triton.Config({"XBLOCK": 128}, num_warps=8),
        ]
        tied_x_cfgs = [
            triton.Config({"XBLOCK": 1}, num_warps=2),
            triton.Config({"XBLOCK": 8}, num_warps=2),
            triton.Config({"XBLOCK": 8}, num_warps=8),
            triton.Config({"XBLOCK": 32}, num_warps=8),
        ]

        # Non-INNER persistent reductions on non-HIP devices (CUDA, XPU) order
        # XBLOCK before num_warps.
        for dev in (cuda_dev, xpu_dev):
            for cfgs, exp_x, exp_w in [
                (r32_like, 32, 8),
                (r8_like, 32, 2),
                (tied_x_cfgs, 8, 2),
            ]:
                (picked,) = triton_heuristics.filter_reduction_configs_for_determinism(
                    persistent_meta, cfgs, device_props=dev
                )
                self.assertEqual(
                    (picked.kwargs["XBLOCK"], picked.num_warps), (exp_x, exp_w)
                )

        # Two-element {1, k} list keeps second-largest XBLOCK=1.
        two_elem = [
            triton.Config({"XBLOCK": 1}, num_warps=2),
            triton.Config({"XBLOCK": 8}, num_warps=8),
        ]
        (picked_two,) = triton_heuristics.filter_reduction_configs_for_determinism(
            persistent_meta, two_elem, device_props=cuda_dev
        )
        self.assertEqual((picked_two.kwargs["XBLOCK"], picked_two.num_warps), (1, 2))

        # INNER hint keeps num_warps before XBLOCK.
        inner_meta = {**persistent_meta, "reduction_hint": ReductionHint.INNER}
        for cfgs, exp_x, exp_w in [
            (r32_like, 1, 2),
            (r8_like, 8, 2),
            (
                [
                    triton.Config({"XBLOCK": 1}, num_warps=2),
                    triton.Config({"XBLOCK": 8}, num_warps=2),
                    triton.Config({"XBLOCK": 32}, num_warps=2),
                    triton.Config({"XBLOCK": 1}, num_warps=1),
                ],
                1,
                1,
            ),
        ]:
            (picked_inner,) = (
                triton_heuristics.filter_reduction_configs_for_determinism(
                    inner_meta, cfgs, device_props=cuda_dev
                )
            )
            self.assertEqual(
                (picked_inner.kwargs["XBLOCK"], picked_inner.num_warps), (exp_x, exp_w)
            )

        # Non-persistent reductions keep num_warps before XBLOCK even if
        # configs omit R0_BLOCK (persistence must be explicit via inductor_meta).
        for non_persistent_meta in (
            {
                "deterministic": True,
                "reduction_hint": ReductionHint.DEFAULT,
                "has_loadstore_with_contiguous_rdim": True,
            },
            {**persistent_meta, "persistent_reduction": False},
        ):
            (p_r32,) = triton_heuristics.filter_reduction_configs_for_determinism(
                non_persistent_meta, r32_like, device_props=cuda_dev
            )
            (p_r8,) = triton_heuristics.filter_reduction_configs_for_determinism(
                non_persistent_meta, r8_like, device_props=cuda_dev
            )
            self.assertEqual((p_r32.kwargs["XBLOCK"], p_r32.num_warps), (1, 2))
            self.assertEqual((p_r8.kwargs["XBLOCK"], p_r8.num_warps), (8, 2))

        # HIP/ROCm keeps num_warps before XBLOCK across all HIP detection paths:
        # device_props.type == "hip", inductor_meta["is_hip"], and torch.version.hip.
        for label, meta, dev, hip_patch in [
            ("device_props_hip", persistent_meta, rocm_dev, None),
            ("inductor_meta_is_hip", {**persistent_meta, "is_hip": True}, None, None),
            (
                "inductor_meta_is_hip_with_props",
                {**persistent_meta, "is_hip": True},
                cuda_dev,
                None,
            ),
            ("torch_version_hip", persistent_meta, None, "6.0.0"),
        ]:
            with self.subTest(hip_case=label):
                ctx = (
                    patch.object(torch.version, "hip", hip_patch)
                    if hip_patch is not None
                    else contextlib.nullcontext()
                )
                with ctx:
                    (p_r32,) = (
                        triton_heuristics.filter_reduction_configs_for_determinism(
                            meta, r32_like, device_props=dev
                        )
                    )
                    (p_r8,) = (
                        triton_heuristics.filter_reduction_configs_for_determinism(
                            meta, r8_like, device_props=dev
                        )
                    )
                    self.assertEqual((p_r32.kwargs["XBLOCK"], p_r32.num_warps), (1, 2))
                    self.assertEqual((p_r8.kwargs["XBLOCK"], p_r8.num_warps), (8, 2))

        # Non-persistent configs with R0_BLOCK keep R0_BLOCK -> num_warps -> XBLOCK,
        # and non-contiguous rdim still filters out XBLOCK=1 before tie-breaking.
        non_persistent_cfgs = [
            triton.Config({"XBLOCK": 64, "R0_BLOCK": 4}, num_warps=8),
            triton.Config({"XBLOCK": 1, "R0_BLOCK": 64}, num_warps=2),
            triton.Config({"XBLOCK": 8, "R0_BLOCK": 64}, num_warps=2),
            triton.Config({"XBLOCK": 32, "R0_BLOCK": 64}, num_warps=8),
            triton.Config({"XBLOCK": 64, "R0_BLOCK": 128}, num_warps=8),
        ]
        non_persistent_meta = {
            "deterministic": True,
            "reduction_hint": ReductionHint.DEFAULT,
            "has_loadstore_with_contiguous_rdim": True,
        }
        (picked_non_persistent,) = (
            triton_heuristics.filter_reduction_configs_for_determinism(
                non_persistent_meta, non_persistent_cfgs, device_props=cuda_dev
            )
        )
        self.assertEqual(picked_non_persistent.kwargs["R0_BLOCK"], 64)
        self.assertEqual(picked_non_persistent.num_warps, 2)
        self.assertEqual(picked_non_persistent.kwargs["XBLOCK"], 1)

        non_contig_meta = {
            **non_persistent_meta,
            "has_loadstore_with_contiguous_rdim": False,
        }
        (picked_non_contig,) = (
            triton_heuristics.filter_reduction_configs_for_determinism(
                non_contig_meta, non_persistent_cfgs, device_props=cuda_dev
            )
        )
        self.assertEqual(picked_non_contig.kwargs["R0_BLOCK"], 64)
        self.assertEqual(picked_non_contig.kwargs["XBLOCK"], 8)

    def test_persistent_reduction_deterministic_tiled_config_selection(self):
        cuda_dev = self._fake_cuda_device_properties()
        rocm_dev = self._fake_rocm_device_properties()
        cuda_triton_meta = {"device": cuda_dev}
        persistent_meta = {
            "deterministic": True,
            "persistent_reduction": True,
            "reduction_hint": ReductionHint.DEFAULT,
            "has_loadstore_with_contiguous_rdim": True,
        }

        # Multi-Z tiled list: XBLOCK and YBLOCK are fixed while Z0_BLOCK /
        # Z1_BLOCK grow and R1_BLOCK shrinks, so only the pointwise tile
        # product (X*Y*Z0*Z1, excluding R1_BLOCK) picks tile=32 (cfg 2).
        multi_z_cfgs = [
            triton.Config(
                {
                    "XBLOCK": 2,
                    "YBLOCK": 2,
                    "Z0_BLOCK": z0,
                    "Z1_BLOCK": z1,
                    "R1_BLOCK": r1,
                },
                num_warps=nw,
            )
            for z0, z1, r1, nw in [
                (1, 1, 64, 2),
                (1, 4, 8, 2),
                (2, 4, 2, 8),
                (2, 8, 1, 8),
            ]
        ]
        (picked_z,) = triton_heuristics.filter_reduction_configs_for_determinism(
            persistent_meta, multi_z_cfgs, device_props=cuda_dev
        )
        self.assertEqual(
            (picked_z.kwargs, picked_z.num_warps),
            (multi_z_cfgs[2].kwargs, multi_z_cfgs[2].num_warps),
        )

        # On a list where (_tile_elements, _num_warps), (_num_warps, _xblock),
        # and (_num_warps, _tile_elements) all disagree, non-INNER non-HIP
        # non-native-matmul persistent picks (4, 8, 2) while INNER,
        # non-persistent, native_matmul, and ROCm keep the untouched
        # (_num_warps, _xblock) pick (1, 1, 2).
        branch_probe = [
            triton.Config({"XBLOCK": x, "YBLOCK": y}, num_warps=nw)
            for x, y, nw in [(1, 1, 2), (4, 2, 2), (4, 8, 2), (4, 32, 4)]
        ]
        for label, meta, dev, is_native_matmul, exp in [
            ("persistent", persistent_meta, cuda_dev, False, branch_probe[2]),
            (
                "inner",
                {**persistent_meta, "reduction_hint": ReductionHint.INNER},
                cuda_dev,
                False,
                branch_probe[0],
            ),
            (
                "non_persistent",
                {**persistent_meta, "persistent_reduction": False},
                cuda_dev,
                False,
                branch_probe[0],
            ),
            ("native_matmul", persistent_meta, cuda_dev, True, branch_probe[0]),
            ("rocm", persistent_meta, rocm_dev, False, branch_probe[0]),
        ]:
            with self.subTest(branch=label):
                (p,) = triton_heuristics.filter_reduction_configs_for_determinism(
                    meta,
                    branch_probe,
                    device_props=dev,
                    is_native_matmul=is_native_matmul,
                )
                self.assertEqual((p.kwargs, p.num_warps), (exp.kwargs, exp.num_warps))

        # End-to-end persistent_reduction checks on 3D-tiled and 4D-tiled
        # (Z0_BLOCK) shapes where XBLOCK saturates on a narrow x dimension.
        for label, size_hints, tiling_scores, exp_kwargs, exp_warps in [
            (
                "3d_r32_x8",
                {"y": 65536, "x": 8, "r0_": 32},
                {"y": 1, "x": 1, "r0_": 0},
                {"XBLOCK": 8, "YBLOCK": 4},
                4,
            ),
            (
                "3d_r8_x8",
                {"y": 65536, "x": 8, "r0_": 8},
                {"y": 1, "x": 1, "r0_": 0},
                {"XBLOCK": 8, "YBLOCK": 4},
                2,
            ),
            (
                "4d_z0_dominant",
                {"z0_": 64, "y": 64, "x": 4, "r0_": 32},
                {"z0_": 64, "y": 1, "x": 1, "r0_": 0},
                {"XBLOCK": 1, "YBLOCK": 1, "Z0_BLOCK": 32},
                4,
            ),
        ]:
            with self.subTest(tiled_case=label):
                filtered = triton_heuristics.persistent_reduction(
                    size_hints=size_hints,
                    reduction_hint=ReductionHint.DEFAULT,
                    triton_meta=cuda_triton_meta,
                    inductor_meta={
                        "tiling_scores": tiling_scores,
                        "has_loadstore_with_contiguous_rdim": True,
                        "deterministic": True,
                    },
                    return_configs=True,
                )
                self.assertEqual(len(filtered), 1)
                self.assertEqual(filtered[0].kwargs, exp_kwargs)
                self.assertEqual(filtered[0].num_warps, exp_warps)

        # native_matmul persistent kernels use hand-picked matmul tile tables
        # and keep the untouched (64, 32, num_warps=4) deterministic pick.
        native_mm_filtered = triton_heuristics.persistent_reduction(
            size_hints={"y": 64, "x": 64, "r0_": 64},
            reduction_hint=ReductionHint.DEFAULT,
            triton_meta={"device": cuda_dev, "native_matmul": True},
            inductor_meta={"deterministic": True},
            return_configs=True,
        )
        self.assertEqual(len(native_mm_filtered), 1)
        self.assertEqual(native_mm_filtered[0].kwargs, {"XBLOCK": 64, "YBLOCK": 32})
        self.assertEqual(native_mm_filtered[0].num_warps, 4)

    def test_cached_autotune_enforces_reduction_min_block(self):
        def triton_fn(XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
            pass

        class FakeJitFunction:
            def __init__(self):
                self.fn = triton_fn

        class CaptureAutotuner:
            def __init__(self, *args, configs, **kwargs):
                self.configs = configs

        autotuner = cached_autotune(
            {"x": 4096, "r0_": 4096},
            [triton.Config({"XBLOCK": 64, "R0_BLOCK": 1024})],
            triton_meta={},
            heuristic_type=HeuristicType.REDUCTION,
            inductor_meta={"min_xblock": 128},
            caching_autotuner_cls=CaptureAutotuner,
        )(FakeJitFunction())

        cfg = autotuner.configs[0]
        self.assertEqual(cfg.kwargs["XBLOCK"], 128)
        self.assertEqual(cfg.kwargs["R0_BLOCK"], 512)

    @staticmethod
    def _fake_cuda_device_properties():
        return DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=1,
            cc=80,
            major=8,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
            max_threads_per_block=1024,
            warp_size=32,
        )

    @staticmethod
    def _fake_rocm_device_properties():
        return DeviceProperties(
            type="hip",
            index=0,
            multi_processor_count=1,
            cc=80,
            major=8,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
            max_threads_per_block=1024,
            warp_size=64,
        )

    @staticmethod
    def _run_single_dsr_reduction_cached_autotune(configs, fake_cache):
        def triton_fn(XBLOCK: tl.constexpr, R0_BLOCK: tl.constexpr):
            pass

        class FakeJitFunction:
            def __init__(self):
                self.fn = triton_fn

        class CaptureAutotuner:
            def __init__(
                self, *args, configs, save_cache_hook, autotune_cache_info, **kwargs
            ):
                self.configs = configs
                self.save_cache_hook = save_cache_hook
                self.autotune_cache_info = autotune_cache_info

        with patch(
            "torch._inductor.runtime.triton_heuristics.AutotuneCache.create",
            return_value=fake_cache,
        ) as create:
            autotuner = cached_autotune(
                {"x": 4096, "r0_": 4096},
                configs,
                triton_meta={
                    "device": TestTritonHeuristics._fake_cuda_device_properties()
                },
                heuristic_type=HeuristicType.REDUCTION,
                filename="/tmp/kernel.py",
                inductor_meta={},
                caching_autotuner_cls=CaptureAutotuner,
            )(FakeJitFunction())

        return autotuner, create

    def test_cached_autotune_uses_cache_for_single_dsr_reduction_config(self):
        cfg = triton.Config({"XBLOCK": 1, "R0_BLOCK": 2048}, num_warps=16)
        fake_cache = MagicMock()
        fake_cache.read_best.return_value = None

        autotuner, create = self._run_single_dsr_reduction_cached_autotune(
            [cfg], fake_cache
        )

        create.assert_called_once()
        self.assertIs(autotuner.save_cache_hook, fake_cache.save)
        self.assertEqual(autotuner.autotune_cache_info["autotune_cache_state"], "miss")
        self.assertEqual(autotuner.autotune_cache_info["num_configs"], 1)

    def test_cached_autotune_loads_single_dsr_reduction_cache_hit(self):
        original_cfg = triton.Config({"XBLOCK": 1, "R0_BLOCK": 2048}, num_warps=16)
        dynamic_cfg = triton.Config({"XBLOCK": 1, "R0_BLOCK": 1024}, num_warps=16)

        fake_cache = MagicMock()
        fake_cache.read_best.return_value = dynamic_cfg

        autotuner, _ = self._run_single_dsr_reduction_cached_autotune(
            [original_cfg], fake_cache
        )

        self.assertEqual(autotuner.configs, [dynamic_cfg])
        self.assertEqual(autotuner.autotune_cache_info["autotune_cache_state"], "hit")

    def test_check_autotune_cache_skips_single_config_without_dsr(self):
        cfg = triton.Config({"XBLOCK": 1, "R0_BLOCK": 2048}, num_warps=16)

        with patch(
            "torch._inductor.runtime.triton_heuristics.AutotuneCache.create"
        ) as create:
            configs, autotune_cache, autotune_cache_info = check_autotune_cache(
                [cfg],
                "/tmp/kernel.py",
                {},
                dynamic_scale_rblock_eligible=False,
            )

        create.assert_not_called()
        self.assertEqual(configs, [cfg])
        self.assertIsNone(autotune_cache)
        self.assertEqual(autotune_cache_info["autotune_cache_state"], "only 1 config")

    def _test_artificial_zgrid(self):
        def forward(primals_1, primals_2, primals_5):
            view = torch.ops.aten.reshape.default(primals_5, [-1, 2, 4])
            primals_5 = None
            permute = torch.ops.aten.permute.default(view, [0, 2, 1])
            clone = torch.ops.aten.clone.default(
                permute, memory_format=torch.contiguous_format
            )
            permute = None
            view_1 = torch.ops.aten.reshape.default(clone, [-1, 4])
            clone = None
            permute_1 = torch.ops.aten.permute.default(primals_1, [1, 0])
            primals_1 = None
            addmm = torch.ops.aten.addmm.default(primals_2, view_1, permute_1)
            primals_2 = None
            return addmm

        s0 = 16777472
        s1 = 8

        args = [
            torch.rand([2, 4], device=GPU_TYPE),
            torch.rand([2], device=GPU_TYPE),
            torch.rand([s0, s1], device=GPU_TYPE),
        ]
        torch._dynamo.mark_dynamic(args[-1], 0)
        foo_c = torch.compile(forward)

        self.assertEqual(forward(*args), foo_c(*args))

        args = [
            torch.rand([2, 4], device=GPU_TYPE),
            torch.rand([2], device=GPU_TYPE),
            torch.rand([s0, s1], device=GPU_TYPE),
        ]
        self.assertEqual(forward(*args), foo_c(*args))

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_artificial_zgrid(self):
        self._test_artificial_zgrid()

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @config.patch("cpp_wrapper", True)
    def test_artificial_grid_cpp_wrapper(self):
        self._test_artificial_zgrid()

    @staticmethod
    def _get_cos_kernel_caching_autotuner_args():
        @triton.jit
        def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
            xnumel = 16
            xoffset = tl.program_id(0) * XBLOCK
            xindex = xoffset + tl.arange(0, XBLOCK)[:]
            xmask = xindex < xnumel
            x0 = xindex
            tmp0 = tl.load(in_ptr0 + (x0), xmask)
            tmp1 = tl_math.cos(tmp0)
            tl.store(out_ptr0 + (x0), tmp1, xmask)

        triton_meta = {
            "signature": {
                "in_ptr0": "*fp32",
                "out_ptr0": "*fp32",
                "xnumel": "i32",
                "XBLOCK": "constexpr",
            },
            "device": DeviceProperties.create(torch.device(GPU_TYPE)),
            "constants": {},
            "configs": [
                AttrsDescriptorWrapper(divisible_by_16=(0, 1, 2), equal_to_1=())
            ],
        }

        configs = [
            triton_config({"x": 16}, 64),
            triton_config({"x": 256}, 64),
        ]

        inductor_meta = {}

        return {
            "fn": triton_,
            "triton_meta": triton_meta,
            "configs": configs,
            "save_cache_hook": False,
            "mutated_arg_names": [],
            "reset_to_zero_arg_names": [],
            "optimize_mem": True,
            "heuristic_type": HeuristicType.POINTWISE,
            "inductor_meta": inductor_meta,
        }

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_pre_hook_assert(self):
        # assert if any of the configs passed to the CachingAutotuner have pre-hooks
        args = self._get_cos_kernel_caching_autotuner_args()

        def pre_hook(kwargs):
            if "in_ptr0" in kwargs:
                kwargs["in_ptr0"].zero_()

        for cfg in args["configs"]:
            cfg.pre_hook = pre_hook

        with self.assertRaisesRegex(AssertionError, "pre_hook"):
            CachingAutotuner(**args)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_autotune_hints_to_configs(self):
        device_props = DeviceProperties.create(torch.device(GPU_TYPE))
        device_props = device_props._replace(warp_size=8)

        hints = {AutotuneHint.ONE_ELEMENT_PER_THREAD}
        size_hints = (1024,)
        block_size = 256

        seen_num_elements_per_warp = set()

        def mock_triton_config(
            size_hints,
            x,
            y=None,
            z=None,
            num_stages=None,
            num_elements_per_warp=None,
            min_elem_per_thread=None,
            *,
            warp_size=32,
        ):
            seen_num_elements_per_warp.add(num_elements_per_warp)
            return None

        with unittest.mock.patch(
            "torch._inductor.runtime.triton_heuristics.triton_config",
            mock_triton_config,
        ):
            _ = autotune_hints_to_configs(hints, size_hints, block_size, device_props)

        self.assertTrue(8 in seen_num_elements_per_warp)
        self.assertEqual(
            autotune_hints_to_configs(
                {AutotuneHint.SCALAR_ACCUMULATORS},
                size_hints,
                block_size,
                device_props,
            ),
            [],
        )

    @unittest.skipIf(not HAS_WARP_SPEC, "FBCODE Triton is required for this test")
    def test_template_function_ws(self):
        triton_meta = {"device": MagicMock()}
        num_stages = 2
        num_warps = 4
        num_consumer_groups = 3
        num_buffers_warp_spec = 5

        with patch(
            "torch._inductor.runtime.triton_heuristics.cached_autotune"
        ) as mock_cached_autotune:
            template(
                num_stages=num_stages,
                num_warps=num_warps,
                triton_meta=triton_meta,
                num_consumer_groups=num_consumer_groups,
                num_buffers_warp_spec=num_buffers_warp_spec,
            )
            mock_cached_autotune.assert_called_once()
            configs = mock_cached_autotune.call_args[0][1]
            self.assertEqual(configs[0].num_consumer_groups, num_consumer_groups)
            self.assertEqual(configs[0].num_buffers_warp_spec, num_buffers_warp_spec)

    @parametrize(
        "hip_version, tlx_options, waves_per_eu, expected_kwargs",
        [
            (
                "7.2",
                ("matrix_instr_nonkdim", "waves_per_eu", "kpack", "test_extra_option"),
                0,
                {
                    "matrix_instr_nonkdim": 16,
                    "waves_per_eu": 0,
                    "kpack": 1,
                    "test_extra_option": 7,
                },
            ),
            (
                "7.2",
                (),
                0,
                {
                    "matrix_instr_nonkdim": 16,
                    "waves_per_eu": 0,
                    "kpack": 1,
                },
            ),
            (
                "7.2",
                (),
                2,
                {
                    "matrix_instr_nonkdim": 16,
                    "waves_per_eu": 2,
                    "kpack": 1,
                },
            ),
            (
                None,
                ("matrix_instr_nonkdim", "waves_per_eu", "kpack"),
                0,
                {},
            ),
        ],
    )
    def test_template_function_preserves_hip_options(
        self, hip_version, tlx_options, waves_per_eu, expected_kwargs
    ):
        triton_meta = {
            "device": MagicMock(),
            "matrix_instr_nonkdim": 16,
            "waves_per_eu": waves_per_eu,
            "kpack": 1,
            "test_extra_option": 7,
        }

        def capture_configs(_size_hints, configs, **_kwargs):
            return configs

        with (
            patch.object(torch.version, "hip", hip_version),
            patch(
                "torch._inductor.utils.tlx_only_hip_options",
                return_value=tlx_options,
            ),
            patch(
                "torch._inductor.runtime.triton_heuristics.cached_autotune",
                side_effect=capture_configs,
            ),
        ):
            configs = template(
                num_stages=1,
                num_warps=4,
                triton_meta=triton_meta,
            )

        self.assertEqual(configs[0].kwargs, expected_kwargs)

    @runOnRocm
    def test_amd_special_config_args(self):
        """
        waves_per_eu is an example of a special config arg on AMD; if it is explicitly specified
        in a config, the kwarg will exist in the kwargs but not in the function signature.
        """

        @torch.library.triton_op("test_triton_heuristics::triton_sqr", mutates_args=())
        def triton_sqr(x: torch.Tensor) -> torch.Tensor:
            y = torch.empty_like(x)

            def grid(meta):
                return (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)

            torch.library.wrap_triton(get_autotuned_amd_sqr_kernel())[grid](
                x, y, x.numel()
            )

        def fn(x):
            return triton_sqr(x)

        x = torch.randn(32, device=GPU_TYPE)
        ref = fn(x)
        res = torch.compile(fn)(x)
        self.assertEqual(ref, res)

    @runOnRocm
    def test_rocm_exhaustive_configs_do_not_enumerate_num_stages(self):
        """ROCmConfigHeuristic._filter_configs forces num_stages to
        default_num_stages, so enumerating num_stages in exhaustive_configs would
        only yield duplicates that get deduped again in _finalize_mm_configs.
        """
        from torch._inductor.heuristics.template.triton import (
            GemmConfig,
            ROCmConfigHeuristic,
        )

        heuristic = ROCmConfigHeuristic()
        self.assertEqual(
            {c.num_stages for c in heuristic.exhaustive_configs},
            {heuristic.default_num_stages},
        )

        # the invariant above is only safe because _filter_configs clobbers it
        filtered = heuristic._filter_configs([GemmConfig(32, 32, 32, 1, 4, group_m=8)])
        self.assertEqual(filtered[0].num_stages, heuristic.default_num_stages)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @parametrize("do_pruning", [False, True])
    def test_prune_configs_over_shared_memory_limit(self, do_pruning):
        from torch._inductor.heuristics.template.triton import (
            CUDAConfigHeuristic,
            GemmConfig,
            ROCmConfigHeuristic,
            XPUConfigHeuristic,
        )

        expected_count = 1 if do_pruning else 2
        mm_configs = [
            GemmConfig(32, 32, 32, 1, 8, group_m=8),
            GemmConfig(
                128, 128, 128, 100, 8, group_m=4
            ),  # intentionally large to exceed shared memory limit
        ]
        with config.patch(
            {"max_autotune_prune_choices_based_on_shared_mem": do_pruning}
        ):
            if GPU_TYPE == "xpu":
                config_heuristic = XPUConfigHeuristic()
            elif torch.version.hip:
                config_heuristic = ROCmConfigHeuristic()
            else:
                config_heuristic = CUDAConfigHeuristic()
            config_heuristic.should_scale_configs = False
            config_heuristic.mm_configs = mm_configs
            configs = list(
                config_heuristic.get_mm_configs()(3, 3, 3, dtype_size=4, op_name="mm")
            )
            self.assertEqual(len(configs), expected_count)

    @runOnRocm
    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_flex_default_configs_gated_on_arch_name(self):
        """A gfx target gets tuned flex defaults only if registered for them.

        get_device_capability() on ROCm reports the gfx major/minor, which
        neither orders by capability nor identifies the product line, so gating
        on `>= (9, 5)` also matches gfx1030, gfx1100 and gfx1250/gfx1250-strict
        (MI450) and hands them tables measured on gfx950.
        """
        from torch._inductor.heuristics.template.triton import ROCmConfigHeuristic
        from torch._inductor.utils import rocm_gfx_arch

        heuristic = ROCmConfigHeuristic()
        dtype, head_dim = torch.float16, 128

        # the registries are keyed on the bare target, so the features that
        # gcnArchName carries ("gfx950:sramecc+:xnack-") have to be stripped
        self.assertNotIn(":", rocm_gfx_arch())
        self.assertTrue(
            torch.cuda.get_device_properties(0).gcnArchName.startswith(rocm_gfx_arch())
        )

        # stands in for any target that has no measured values of its own, and
        # gives the fallback to compare against without pinning its values here
        unregistered = "gfx000"
        # RDNA3 is deliberately absent: it has its own branch, keyed by sequence
        # length rather than by target, so it is not part of this dispatch.
        targets = ("gfx942", "gfx950", "gfx1250", unregistered)

        def configs_for(arch, get_configs):
            with (
                patch(
                    "torch._inductor.heuristics.template.triton.rocm_gfx_arch",
                    lambda: arch,
                ),
                patch(
                    "torch._inductor.heuristics.template.triton.using_rocm_rdna3",
                    lambda: False,
                ),
            ):
                return get_configs()

        paths = (
            (
                "forward",
                heuristic.flex_fwd_config_by_arch,
                lambda: heuristic.get_flex_attn_fwd_configs(
                    head_dim, sympy.Integer(1024), dtype
                ),
            ),
            (
                "backward",
                heuristic.flex_bwd_config_by_arch,
                lambda: heuristic.get_flex_attn_bwd_configs(head_dim, dtype),
            ),
        )
        for path, registry, get_configs in paths:
            with self.subTest(path=path):
                self.assertIn("gfx950", registry)
                self.assertNotIn(unregistered, registry)
                fallback = configs_for(unregistered, get_configs)
                for arch in targets:
                    configs = configs_for(arch, get_configs)
                    tuned = registry.get(arch, {}).get((dtype, head_dim))
                    if tuned is None:
                        self.assertEqual(configs, fallback, msg=arch)
                    else:
                        self.assertEqual(configs, [tuned], msg=arch)
                        self.assertNotEqual(configs, fallback, msg=arch)
                # gfx1250-strict is absent from both registries too, so listing
                # it in targets only repeats the fallback. The peer claim is
                # that it returns the same configs as gfx1250.
                self.assertEqual(
                    configs_for("gfx1250-strict", get_configs),
                    configs_for("gfx1250", get_configs),
                )

    @unittest.skipIf(not torch.version.hip, "ROCm-specific MFMA config pruning")
    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @parametrize(
        "arch,f16_count,int8_count,int8_kpack",
        [
            ("gfx908", 0, 1, 2),
            ("gfx90a", 0, 1, 2),
            ("gfx942", 0, 0, 1),
            ("gfx950", 1, 1, 1),
        ],
    )
    def test_rocm_prune_block_k_underfills_mfma(
        self, arch, f16_count, int8_count, int8_kpack
    ):
        if not torch.version.hip:
            self.skipTest("ROCm-specific MFMA config pruning")
        from torch._inductor.heuristics.template.triton import (
            BaseHeuristicSingleton,
            GemmConfig,
            ROCmConfigHeuristic,
            ROCmGemmConfig,
        )
        from torch._inductor.utils import kpack_supported

        with (
            patch("torch._inductor.utils.rocm_gfx_arch", return_value=arch),
            patch.object(BaseHeuristicSingleton, "_instances", {}),
        ):
            heuristic = ROCmConfigHeuristic()
            heuristic.should_scale_configs = False
            self.assertEqual(kpack_supported(), arch != "gfx950")

            def configs_for(mm_configs, dsize):
                heuristic.mm_configs = mm_configs
                return list(
                    heuristic.get_mm_configs()(
                        1, 256, 128, dtype_size=dsize, op_name="mm"
                    )
                )

            underfilled = ROCmGemmConfig(
                16, 64, 16, 2, 4, group_m=8, matrix_instr_nonkdim=16, kpack=2
            )
            valid = ROCmGemmConfig(
                16, 64, 32, 2, 4, group_m=8, matrix_instr_nonkdim=16, kpack=2
            )
            # f16 has kdim=16 on CDNA1/2/3; gfx950 skips underfill pruning.
            self.assertEqual(len(configs_for([underfilled], 2)), f16_count)
            self.assertEqual(len(configs_for([valid], 2)), 1)

            # int8 has kdim=16 on CDNA1/2, but kdim=32 on CDNA3.
            self.assertEqual(len(configs_for([valid], 1)), int8_count)

            # Unknown dtype kdim skips pruning on every target.
            self.assertEqual(len(configs_for([underfilled], 8)), 1)

            # Implicit kpack is clamped on CDNA3, preserving both int8 configs.
            int8_configs = [
                GemmConfig(64, 64, 32, 2, 4),
                GemmConfig(128, 128, 32, 2, 8),
            ]
            configs = configs_for(int8_configs, 1)
            self.assertEqual(len(configs), len(int8_configs))
            self.assertEqual([c.kwargs["kpack"] for c in configs], [int8_kpack] * 2)

    @unittest.skipIf(not torch.version.hip, "ROCm-specific autotune configs")
    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @parametrize(
        "arch,nonkdims,kpacks",
        [
            ("gfx906", {0}, {1}),
            ("gfx908", {0, 16}, {1, 2}),
            ("gfx90a", {0, 16}, {1, 2}),
            ("gfx942", {0, 16}, {1, 2}),
            ("gfx950", {0, 16}, {1}),
            ("gfx1100", {0}, {1}),
            ("gfx1151", {0}, {1}),
            ("gfx1201", {0}, {1}),
            ("gfx1250", {0}, {1}),
        ],
    )
    def test_rocm_autotune_nonkdim_only_on_mfma_archs(self, arch, nonkdims, kpacks):
        if not torch.version.hip:
            self.skipTest("ROCm-specific autotune configs")
        from torch._inductor.heuristics.template.triton import (
            BaseHeuristicSingleton,
            ROCmConfigHeuristic,
        )

        with (
            patch("torch._inductor.utils.rocm_gfx_arch", return_value=arch),
            patch.object(BaseHeuristicSingleton, "_instances", {}),
        ):
            heuristic = ROCmConfigHeuristic()
            for name in (
                "exhaustive_configs",
                "flex_attn_bwd_autotune_configs",
                "exhaustive_flex_attn_fwd_configs",
                "exhaustive_flex_attn_bwd_configs",
                "exhaustive_flex_decode_configs",
            ):
                cfgs = getattr(heuristic, name)
                with self.subTest(name=name):
                    self.assertEqual({c.matrix_instr_nonkdim for c in cfgs}, nonkdims)
                    # Uses a fixed default_kpack, not kpack_choices.
                    if name != "flex_attn_bwd_autotune_configs":
                        self.assertEqual({c.kpack for c in cfgs}, kpacks)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_compile_time_autotune_not_repeated_at_runtime(self):
        def fn(x):
            return (x + 1).sum(dim=1)

        x = torch.randn(2048, 2048, device=GPU_TYPE)
        benchmark_calls = []

        def fake_benchmark_all_configs(autotuner, *args, **kwargs):
            benchmark_calls.append(autotuner.inductor_meta.get("kernel_name"))
            return {
                launcher: float(idx) for idx, launcher in enumerate(autotuner.launchers)
            }

        torch._dynamo.reset()
        with (
            fresh_cache(),
            config.patch(
                {
                    "triton.autotune_at_compile_time": True,
                    "max_autotune_pointwise": True,
                    "compile_threads": 1,
                }
            ),
            patch.object(
                CachingAutotuner,
                "benchmark_all_configs",
                fake_benchmark_all_configs,
            ),
        ):
            compiled = torch.compile(fn, backend="inductor")
            self.assertEqual(compiled(x), fn(x))
            self.assertEqual(len(benchmark_calls), 1)

            self.assertEqual(compiled(x), fn(x))
            self.assertEqual(len(benchmark_calls), 1)


@triton.jit
def debug_cos_kernel(in_ptr0, out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
    xmask = xindex < xnumel
    tmp0 = tl.load(in_ptr0 + xindex, xmask)
    tl.store(out_ptr0 + xindex, tl_math.cos(tmp0), xmask)


@triton.jit
def debug_atomic_add_kernel(in_ptr0, in_out_ptr0, xnumel, XBLOCK: tl.constexpr):
    xindex = tl.program_id(0) * XBLOCK + tl.arange(0, XBLOCK)
    xmask = xindex < xnumel
    tmp0 = tl.load(in_ptr0 + xindex, xmask)
    tl.atomic_add(in_out_ptr0 + xindex, tmp0, xmask)


@instantiate_parametrized_tests
@skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
class TestDebugAutotuner(TestCase):
    numel = 1000

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(triton_heuristics, "collected_calls", []))

    def _make_autotuner(
        self,
        fn,
        *,
        mutated_arg_names=(),
        reset_to_zero_arg_names=(),
        regex_filter="",
        configs=(triton_config({"x": 1024}, 128),),
        **inductor_meta,
    ):
        signature = {
            "in_ptr0": "*fp32",
            fn.arg_names[1]: "*fp32",
            "xnumel": "i32",
            "XBLOCK": "constexpr",
        }
        return DebugAutotuner(
            fn=fn,
            triton_meta={
                "signature": signature,
                "device": DeviceProperties.create(torch.device(GPU_TYPE)),
                "constants": {},
                "configs": [
                    AttrsDescriptorWrapper(divisible_by_16=(0, 1), equal_to_1=())
                ],
            },
            configs=list(configs),
            save_cache_hook=False,
            mutated_arg_names=list(mutated_arg_names),
            reset_to_zero_arg_names=list(reset_to_zero_arg_names),
            optimize_mem=True,
            heuristic_type=HeuristicType.POINTWISE,
            size_hints={"x": 1024},
            regex_filter=regex_filter,
            inductor_meta={
                "grid_type": "Grid1D",
                "kernel_name": fn.__name__,
                **inductor_meta,
            },
        )

    def _run(self, kernel, x, out):
        stream = _get_raw_stream()
        kernel.run(x, out, self.numel, stream=stream)

    def _check_cos_calls(self, kernel, n):
        for i in range(n):
            x = torch.randn(self.numel, device=GPU_TYPE)
            out = torch.full_like(x, float("nan"))
            self._run(kernel, x, out)
            self.assertEqual(out, torch.cos(x), msg=f"call {i}")

    def test_every_call_reports_the_one_timing(self):
        kernel = self._make_autotuner(debug_cos_kernel)
        x = torch.randn(self.numel, device=GPU_TYPE)
        bench_orig = DebugAutotuner.bench
        with patch.object(
            DebugAutotuner, "bench", autospec=True, side_effect=bench_orig
        ) as bench:
            for _ in range(3):
                self._run(kernel, x, torch.empty_like(x))
        bench.assert_called_once()
        self.assertEqual(kernel.cached[-1], "debug_cos_kernel")
        self.assertEqual(triton_heuristics.collected_calls, [kernel.cached] * 3)

    def test_measure_bandwidth_computes_and_caches_tuple(self):
        x = torch.randn(self.numel, device=GPU_TYPE)
        out = torch.empty_like(x)
        ms = 2.0

        kernel = self._make_autotuner(debug_cos_kernel)
        with patch.object(
            DebugAutotuner, "bench", autospec=True, return_value=ms
        ) as bench:
            self._run(kernel, x, out)
        (launcher,) = kernel.launchers
        bench.assert_called_once_with(
            kernel, launcher, x, out, self.numel, with_profiler=False
        )
        expected_gb = (x.nbytes + out.nbytes) / 1e9
        self.assertEqual(
            kernel.cached,
            (ms, expected_gb, expected_gb / (ms / 1e3), "debug_cos_kernel"),
        )

        override_gb = 0.25
        kernel_with_override = self._make_autotuner(debug_cos_kernel)
        kernel_with_override.inductor_meta = {
            **kernel_with_override.inductor_meta,
            "kernel_num_gb": override_gb,
        }
        kernel_with_override.with_profiler = True
        with patch.object(
            DebugAutotuner, "bench", autospec=True, return_value=ms
        ) as bench:
            self._run(kernel_with_override, x, out)
        (launcher,) = kernel_with_override.launchers
        bench.assert_called_once_with(
            kernel_with_override, launcher, x, out, self.numel, with_profiler=True
        )
        self.assertEqual(
            kernel_with_override.cached,
            (ms, override_gb, override_gb / (ms / 1e3), "debug_cos_kernel"),
        )

    def test_every_call_writes_its_outputs(self):
        kernel = self._make_autotuner(debug_cos_kernel)
        self._check_cos_calls(kernel, 3)

    def test_every_call_updates_in_place_once(self):
        kernel = self._make_autotuner(
            debug_atomic_add_kernel, mutated_arg_names=["in_out_ptr0"]
        )
        acc = torch.zeros(self.numel, device=GPU_TYPE)
        expected = acc.clone()
        for i in range(3):
            # Small integers, so that the sums are exact.
            x = torch.randint(-8, 8, (self.numel,), device=GPU_TYPE).float()
            self._run(kernel, x, acc)
            expected += x
            self.assertEqual(acc, expected, msg=f"call {i}")

    @parametrize("num_configs", [1, 2])
    def test_timing_zeroes_reset_to_zero_args_as_autotuning_does(self, num_configs):
        # An output the kernel accumulates into, which bench zeroes and launches into.
        # Like autotuning, the timing leaves it zeroed for the real launch.
        configs = [triton_config({"x": 1024}, b) for b in (128, 256)[:num_configs]]
        kernel = self._make_autotuner(
            debug_atomic_add_kernel,
            reset_to_zero_arg_names=["in_out_ptr0"],
            configs=configs,
        )
        x = torch.arange(self.numel, device=GPU_TYPE).float()
        out = torch.full_like(x, 5.0)
        self._run(kernel, x, out)
        self.assertEqual(out, x)

    def _check_timed_launcher(self, kernel):
        # The launcher timed, by the last call to bench (tuning calls it too), is the
        # one every call launches.
        bench_orig = DebugAutotuner.bench
        with patch.object(
            DebugAutotuner, "bench", autospec=True, side_effect=bench_orig
        ) as bench:
            self._check_cos_calls(kernel, 2)
        (launcher,) = kernel.launchers
        self.assertIs(bench.call_args.args[1], launcher)
        return launcher

    def test_calls_launch_the_timed_config(self):
        # Coordinate descent tuning runs before the timing.
        kernel = self._make_autotuner(debug_cos_kernel, coordinate_descent_tuning=True)
        launcher = self._check_timed_launcher(kernel)
        self.assertTrue(getattr(launcher.config, "found_by_coordesc", False))

    def test_a_plugin_picks_the_config_that_is_timed(self):
        configs = [triton_config({"x": 1024}, 64), triton_config({"x": 1024}, 256)]

        class PickTheLast(CachingAutotunerPlugin):
            def pre_autotune(self, autotuner, *args, stream, **kwargs):
                autotuner.launchers = autotuner.launchers[-1:]
                return DEFER

        with patch(_PLUGIN_FACTORY_PATH, return_value=[PickTheLast()]):
            kernel = self._make_autotuner(debug_cos_kernel, configs=configs)
        launcher = self._check_timed_launcher(kernel)
        self.assertEqual(launcher.config.kwargs, {"XBLOCK": 256})

    def test_the_regex_matches_the_name_the_kernel_is_bound_to(self):
        kernel = self._make_autotuner(
            debug_cos_kernel, regex_filter="triton_poi_fused_cos"
        )
        namespace = {"triton_poi_fused_cos_0": kernel}
        try:
            self._check_cos_calls(kernel, 1)
            self.assertEqual(kernel.cached[-1], "triton_poi_fused_cos_0")
        finally:
            del namespace

    def test_an_unbound_kernel_is_named_from_inductor_meta(self):
        kernel = self._make_autotuner(debug_cos_kernel, regex_filter="triton_poi")
        kernel.inductor_meta = {**kernel.inductor_meta, "kernel_name": "triton_poi_0"}
        self._check_cos_calls(kernel, 1)
        self.assertEqual(kernel.cached[-1], "triton_poi_0")

    @parametrize("regex", ["", "no_such_kernel"])
    def test_the_name_is_looked_up_once(self, regex):
        # Including a call under DebugMode, which takes the slow path again.
        kernel = self._make_autotuner(debug_cos_kernel, regex_filter=regex)
        find_names = patch(
            "torch._inductor.runtime.triton_heuristics._find_names",
            wraps=triton_heuristics._find_names,
        )
        pre_launch_orig = DebugAutotuner._pre_launch
        pre_launch_patch = patch.object(
            DebugAutotuner,
            "_pre_launch",
            autospec=True,
            side_effect=pre_launch_orig,
        )
        with find_names as found, pre_launch_patch as pre_launch:
            self._check_cos_calls(kernel, 2)
            with DebugMode():
                self._check_cos_calls(kernel, 1)
        self.assertEqual(pre_launch.call_count, 2)
        found.assert_called_once()

    def test_a_kernel_the_regex_does_not_select_is_not_timed(self):
        kernel = self._make_autotuner(debug_cos_kernel, regex_filter="no_such_kernel")
        with patch.object(DebugAutotuner, "bench", autospec=True) as bench:
            self._check_cos_calls(kernel, 2)
        bench.assert_not_called()
        self.assertIsNone(kernel.cached)
        self.assertEqual(triton_heuristics.collected_calls, [])

    def test_being_benchmarked_it_only_runs(self):
        # How TritonBenchmarkRequest runs it: no name lookup, no timing.
        kernel = self._make_autotuner(debug_cos_kernel)
        kernel.with_bandwidth_info = False
        find_names = patch(
            "torch._inductor.runtime.triton_heuristics._find_names",
            wraps=triton_heuristics._find_names,
        )
        with (
            find_names as found,
            patch.object(DebugAutotuner, "bench", autospec=True) as bench,
        ):
            self._check_cos_calls(kernel, 2)
        found.assert_not_called()
        bench.assert_not_called()
        self.assertIsNone(kernel.cached)
        self.assertEqual(triton_heuristics.collected_calls, [])

    @parametrize("autotune_at_compile_time", [False, True])
    @parametrize("regex", ["", "no_such_kernel"])
    def test_a_compiled_function_matches_eager(self, autotune_at_compile_time, regex):
        # With compile-time autotuning, the module's call is a kernel's second call.
        def fn(x, y):
            y.add_(1)
            return torch.mm(x, x).relu().cos() + y.sum(), y.clone()

        x = torch.randn(64, 64, device=GPU_TYPE)
        y = torch.randn(64, device=GPU_TYPE)
        y_compiled = y.clone()
        torch._dynamo.reset()
        options = {
            "profile_bandwidth": True,
            "profile_bandwidth_regex": regex,
            "force_disable_caches": True,
            "triton.autotune_at_compile_time": autotune_at_compile_time,
        }
        with config.patch(options):
            compiled = torch.compile(fn)
            for i in range(3):
                self.assertEqual(
                    compiled(x, y_compiled),
                    fn(x, y),
                    atol=1e-3,
                    rtol=1e-3,
                    msg=f"call {i}",
                )

    def test_calls_are_instrumented(self):
        kernel = self._make_autotuner(debug_cos_kernel)
        x = torch.randn(self.numel, device=GPU_TYPE)
        out = torch.full_like(x, float("nan"))
        # The first call: bench's own launches are not DebugMode calls.
        with DebugMode() as debug_mode:
            self._run(kernel, x, out)
        calls = [c for c in debug_mode.operators if isinstance(c, _TritonKernelCall)]
        self.assertEqual([c.kernel_name for c in calls], ["debug_cos_kernel"])

        # Profile a later call, so the first call's bench launches are not in the trace.
        out = torch.full_like(x, float("nan"))
        activities = [torch.profiler.ProfilerActivity.CPU]
        with torch.profiler.profile(activities=activities, record_shapes=True) as prof:
            self._run(kernel, x, out)
        self.assertEqual(out, torch.cos(x))
        (event,) = [e for e in prof.events() if e.name == "debug_cos_kernel"]
        self.assertEqual(event.kwinputs["kernel_backend"], "triton")
        self.assertEqual(event.kwinputs["kernel_name"], "debug_cos_kernel")
        self.assertEqual(event.kwinputs["kernel_kwargs"], "XBLOCK=128")

    @skipUnless(GPU_TYPE == "cuda", "requires CUDA graphs")
    def test_a_call_after_the_first_replays_in_cuda_graph(self):
        # The first call times the kernel, which a capture cannot do.
        kernel = self._make_autotuner(debug_cos_kernel)
        self._check_cos_calls(kernel, 1)
        x = torch.randn(self.numel, device=GPU_TYPE)
        out = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._run(kernel, x, out)
        for _ in range(3):
            x.copy_(torch.randn_like(x))
            out.fill_(float("nan"))
            graph.replay()
            self.assertEqual(out, torch.cos(x))


_PLUGIN_FACTORY_PATH = (
    "torch._inductor.runtime.triton_heuristics.get_caching_autotuner_plugins"
)


class TestCachingAutotunerPrecompileDriverSetup(TestCase):
    @skipIfRocm
    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_warm_cache_only_precompile_skips_driver_setup_in_context(self):
        from torch._inductor.runtime import triton_helpers

        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        num_configs = len(args["configs"])
        self.assertGreaterEqual(num_configs, 2)
        autotuner = CachingAutotuner(**args)

        with (
            triton_helpers.skip_gpu_driver_setup(),
            patch.object(
                type(triton.runtime.driver),
                "active",
                new_callable=PropertyMock,
                side_effect=RuntimeError("driver.active should not be read"),
            ) as mock_driver_active,
        ):
            autotuner.precompile(warm_cache_only=True)

        # Covers every synchronous _precompile_config() iteration.
        mock_driver_active.assert_not_called()
        self.assertEqual(len(autotuner.compile_results), num_configs)


@skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
class TestCachingAutotunerPlugin(TestCase):
    device_type = GPU_TYPE

    @staticmethod
    def _make_kernel_inputs():
        in_ptr = torch.zeros(16, device=GPU_TYPE, dtype=torch.float32)
        out_ptr = torch.zeros(16, device=GPU_TYPE, dtype=torch.float32)
        return (in_ptr, out_ptr, 16)

    def _make_autotuner(self, plugins, configs=None):
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        args["inductor_meta"] = {**args["inductor_meta"], "grid_type": "Grid1D"}
        if configs is not None:
            args["configs"] = configs
        with patch(_PLUGIN_FACTORY_PATH, return_value=list(plugins)):
            return CachingAutotuner(**args)

    def test_pre_dispatch_runs_before_precompile_and_autotune(self):
        sentinel = object()

        class _Plugin(CachingAutotunerPlugin):
            def pre_dispatch(self, autotuner, *args, stream, **kwargs):
                return sentinel

        autotuner = self._make_autotuner([_Plugin()])
        with (
            patch.object(autotuner, "precompile") as mock_precompile,
            patch.object(autotuner, "autotune_to_one_config") as mock_autotune,
        ):
            result = autotuner.run(
                *self._make_kernel_inputs(), stream=_get_raw_stream()
            )

        self.assertIs(result, sentinel)
        mock_precompile.assert_not_called()
        mock_autotune.assert_not_called()

    def test_pre_autotune_runs_before_default_autotune(self):
        sentinel = object()

        class _Plugin(CachingAutotunerPlugin):
            def pre_autotune(self, autotuner, *args, stream, **kwargs):
                return sentinel

        autotuner = self._make_autotuner([_Plugin()])
        with patch.object(autotuner, "autotune_to_one_config") as mock_autotune:
            result = autotuner.run(
                *self._make_kernel_inputs(), stream=_get_raw_stream()
            )

        self.assertIs(result, sentinel)
        mock_autotune.assert_not_called()

    def test_hooks_fire_in_registration_order(self):
        sentinel = object()
        seen = []

        class _Plugin(CachingAutotunerPlugin):
            def __init__(self, name, return_value=DEFER):
                self.name = name
                self.return_value = return_value

            def pre_dispatch(self, autotuner, *args, stream, **kwargs):
                seen.append(self.name)
                return self.return_value

        autotuner = self._make_autotuner(
            [_Plugin("a"), _Plugin("b"), _Plugin("c", sentinel), _Plugin("d")]
        )
        result = autotuner.run(*self._make_kernel_inputs(), stream=_get_raw_stream())

        self.assertIs(result, sentinel)
        self.assertEqual(seen, ["a", "b", "c"])

    def test_defer_falls_through_to_default(self):
        seen = []

        class _Plugin(CachingAutotunerPlugin):
            def pre_dispatch(self, autotuner, *args, stream, **kwargs):
                seen.append("pre_dispatch")
                return DEFER

        # Single config so precompile produces one launcher and the kernel
        # runs to completion without the autotune branch firing.
        full_args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        autotuner = self._make_autotuner([_Plugin()], configs=full_args["configs"][:1])

        autotuner.run(*self._make_kernel_inputs(), stream=_get_raw_stream())

        self.assertEqual(seen, ["pre_dispatch"])
        self.assertEqual(len(autotuner.launchers), 1)

    def test_pre_compile_defer_runs_default_precompile_flow(self):
        """``DEFER`` from pre_compile lets the standard precompile flow
        run (``_precompile_worker`` → ``_make_launchers`` →
        ``_dynamic_scale_rblock``)."""

        class _Plugin(CachingAutotunerPlugin):
            def pre_compile(self, autotuner):
                return DEFER

        full_args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        autotuner = self._make_autotuner([_Plugin()], configs=full_args["configs"][:1])
        with (
            patch.object(autotuner, "_precompile_worker") as mock_pcw,
            patch.object(autotuner, "_make_launchers") as mock_mkl,
            patch.object(autotuner, "_dynamic_scale_rblock") as mock_dsr,
        ):
            autotuner.precompile()
        mock_pcw.assert_called_once()
        mock_mkl.assert_called_once()
        mock_dsr.assert_called_once()

    def test_pre_compile_non_defer_short_circuits_precompile(self):
        """A non-``DEFER`` return from pre_compile means the plugin
        owns the entire compile pipeline; ``precompile`` returns early
        without running ``_precompile_worker`` / ``_make_launchers`` /
        ``_dynamic_scale_rblock``."""

        class _Plugin(CachingAutotunerPlugin):
            def pre_compile(self, autotuner):
                return object()  # any non-DEFER value

        full_args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        autotuner = self._make_autotuner([_Plugin()], configs=full_args["configs"][:1])
        with (
            patch.object(autotuner, "_precompile_worker") as mock_pcw,
            patch.object(autotuner, "_make_launchers") as mock_mkl,
            patch.object(autotuner, "_dynamic_scale_rblock") as mock_dsr,
        ):
            autotuner.precompile()
        mock_pcw.assert_not_called()
        mock_mkl.assert_not_called()
        mock_dsr.assert_not_called()

    def test_getstate_clears_plugins_setstate_invokes_factory(self):
        """``__getstate__`` drops the live plugin instances so they
        don't pickle into workers; ``__setstate__`` re-runs
        ``get_caching_autotuner_plugins`` so the revived autotuner
        gets a fresh, factory-driven list (whose contents reflect the
        unpickling process's config flags, not the pickling process's)."""

        class _PluginA(CachingAutotunerPlugin):
            pass

        class _PluginB(CachingAutotunerPlugin):
            pass

        autotuner = self._make_autotuner([_PluginA(), _PluginB()])
        self.assertEqual(len(autotuner._plugins), 2)

        # State excludes the live plugin instances.
        state = autotuner.__getstate__()
        self.assertEqual(state["_plugins"], [])

        # __setstate__ re-invokes the factory; with no patch active the
        # default factory returns an empty list.
        revived = CachingAutotuner.__new__(CachingAutotuner)
        revived.__setstate__(state)
        self.assertEqual(revived._plugins, [])


class TestArgumentCloneAndRestore(TestCase):
    # Our tensor is large enough. If a unexpected copy happens, the
    # peak memory increase should be larger than tolerance and the test
    # will fail.
    MEM_TOLERANCE = int(256 * 1e6)

    def _create_caching_autotuner(self):
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        args["optimize_mem"] = True
        args["mutated_arg_names"] = ["in_ptr0"]
        autotuner = CachingAutotuner(**args)
        return autotuner

    def _create_tensor(self, pad=1, with_offset=False):
        """
        Create a GPU tensor of about 1GB size.
        """
        M = 2
        N = 2**29 // 4
        out = rand_strided((M, N), (N + pad, 1), device=GPU_TYPE)
        if with_offset:
            out = out[:, 1:]
        return out

    def _do_test(self, gpu_tensor):
        torch.get_device_module(GPU_TYPE).reset_peak_memory_stats()
        autotuner = self._create_caching_autotuner()

        old_storage_offset = gpu_tensor.storage_offset()
        gpu_tensor_clone = clone_preserve_strides(gpu_tensor)

        peak_mem_before = torch.get_device_module(GPU_TYPE).max_memory_allocated()
        cpu_copies = autotuner.copy_args_to_cpu_if_needed(gpu_tensor)
        self.assertTrue(len(cpu_copies) == 1)

        # Mutate the arg
        gpu_tensor.add_(1)

        # will restore gpu_tensor
        autotuner.restore_args_from_cpu(cpu_copies)
        self.assertTrue(gpu_tensor is not gpu_tensor_clone)
        self.assertEqual(gpu_tensor.size(), gpu_tensor_clone.size())
        self.assertEqual(gpu_tensor.stride(), gpu_tensor_clone.stride())
        self.assertEqual(gpu_tensor.storage_offset(), old_storage_offset)

        # Note: torch.allclose somehow allocates large amount of extra memory.
        # Record peak memory before that.
        peak_mem_after = torch.get_device_module(GPU_TYPE).max_memory_allocated()

        self.assertTrue(torch.allclose(gpu_tensor, gpu_tensor_clone))
        self.assertTrue(
            peak_mem_after <= peak_mem_before + self.MEM_TOLERANCE,
            lambda msg: f"{msg}\n{peak_mem_before=} v.s. {peak_mem_after=}",
        )

        # Avoid OOM in CI
        self.assertTrue(peak_mem_after < 1e10)

    @requires_gpu_with_enough_memory(1e10)
    def test_clone_contiguous_args(self):
        arg = self._create_tensor(pad=0)
        self.assertTrue(arg.is_contiguous())
        self.assertTrue(arg.storage_offset() == 0)
        self._do_test(arg)

    @requires_gpu_with_enough_memory(1e10)
    def test_clone_non_contiguous_args(self):
        arg = self._create_tensor(pad=1)
        self.assertFalse(arg.is_contiguous())
        self.assertTrue(arg.storage_offset() == 0)
        self._do_test(arg)

    @requires_gpu_with_enough_memory(1e10)
    def test_clone_args_with_non_zero_offset(self):
        arg = self._create_tensor(pad=1, with_offset=True)
        self.assertFalse(arg.is_contiguous())
        self.assertTrue(arg.storage_offset() > 0)

        self._do_test(arg)


class TestDumpLaunchTensors(TestCase):
    """Test the _dump_launch_tensors functionality"""

    def setUp(self):
        super().setUp()
        # Create a temporary directory for test dumps
        self.test_dir = tempfile.mkdtemp()

    def tearDown(self):
        # Clean up temporary directory
        import shutil

        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)
        super().tearDown()

    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_dump_launch_tensors(self):
        """
        Test that dump_launch_tensors functions correctly:
        1. Creates the dump directory when torch.compile() runs
        2. Saves tensor files that can be loaded
        3. Loads tensors to match the original values
        4. Properly rotates when max_kernel_dump_occurrences is reached
        """
        from torch._inductor.config import triton as inductor_triton_config
        from torch._inductor.runtime.runtime_utils import cache_dir

        # Clear any existing state
        inductor_triton_config.debug_dump_kernel_inputs.clear()

        # Define a simple function that will generate Triton kernels
        def simple_model(x):
            y = x * 2.0
            z = y + 1.0
            return z.sum()

        old_dump_env = os.environ.get("TORCHINDUCTOR_DUMP_LAUNCH_TENSORS")
        os.environ["TORCHINDUCTOR_DUMP_LAUNCH_TENSORS"] = "1"

        try:
            compiled_fn = torch.compile(simple_model)

            # Run the compiled function multiple times to test rotation
            max_runs = inductor_triton_config.max_kernel_dump_occurrences

            for i in range(max_runs + 2):
                test_input = torch.randn(100, 100, device=GPU_TYPE) * (i + 1)
                _ = compiled_fn(test_input)

            # After multiple runs, verify rotation and tensor correctness
            kernel_bases = {}
            verified_tensor_load = False

            for root, dirs, files in os.walk(cache_dir()):
                for d in dirs:
                    if "_run_" in d:
                        full_path = os.path.join(root, d)
                        tensor_files = [
                            f
                            for f in os.listdir(full_path)
                            if f.startswith("tensor_") and f.endswith(".pt")
                        ]
                        if not tensor_files:
                            continue

                        dir_name = os.path.basename(full_path)
                        base_name = dir_name.rsplit("_run_", 1)[0]
                        run_idx = int(dir_name.rsplit("_run_", 1)[1])

                        # Track run indices per kernel
                        if base_name not in kernel_bases:
                            kernel_bases[base_name] = []
                        kernel_bases[base_name].append(run_idx)

                        # Verify we can successfully load at least one saved tensor
                        if not verified_tensor_load:
                            first_tensor_file = os.path.join(full_path, tensor_files[0])
                            loaded_tensor = torch.load(first_tensor_file)

                            # Verify it's a valid tensor with expected properties
                            self.assertIsInstance(loaded_tensor, torch.Tensor)
                            self.assertEqual(loaded_tensor.device.type, GPU_TYPE)
                            verified_tensor_load = True

            # Verify rotation constraints
            if kernel_bases:
                for base_name, indices in kernel_bases.items():
                    self.assertLessEqual(
                        len(indices),
                        max_runs,
                        lambda msg: f"{msg}\nKernel {base_name} has more runs ({len(indices)}) than max ({max_runs})",
                    )

                    # Verify the indices are within [0, max_runs)
                    for idx in indices:
                        self.assertLess(
                            idx,
                            max_runs,
                            lambda msg: f"{msg}\nRun index {idx} exceeds max_runs-1 ({max_runs - 1})",
                        )

        finally:
            # Restore environment variable
            if old_dump_env is None:
                os.environ.pop("TORCHINDUCTOR_DUMP_LAUNCH_TENSORS", None)
            else:
                os.environ["TORCHINDUCTOR_DUMP_LAUNCH_TENSORS"] = old_dump_env


@instantiate_parametrized_tests
class TestRecheckAutotuneCache(TestCase):
    """Tests for CachingAutotuner.recheck_autotune_cache"""

    @parametrize("tuned_options", [False, True])
    def test_static_restore_selects_extra_options_winner(self, tuned_options):
        from torch._inductor.runtime.autotune_cache import AutotuneCache
        from torch._inductor.runtime.hints import DeviceProperties, HeuristicType
        from torch._inductor.runtime.triton_heuristics import hash_configs

        @triton.jit
        def kernel(XBLOCK: tl.constexpr):
            pass

        configs = []
        for value in (2, 4):
            cfg = triton.Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
            cfg.extra_options = {"backend_option": value}
            configs.append(cfg)
        results = [self._make_compile_result(cfg) for cfg in configs]
        winner = triton.Config({"XBLOCK": 128}, num_warps=4, num_stages=1)
        winner.extra_options = {"backend_option": 5 if tuned_options else 4}
        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "coordinate_descent_tuning": False,
            "is_fbcode": False,
        }
        reload_source = MagicMock(side_effect=AssertionError("unexpected compilation"))
        with tempfile.TemporaryDirectory() as directory:
            # Synthetic device properties avoid querying a GPU.
            tuner = CachingAutotuner(
                fn=kernel,
                triton_meta={
                    "device": DeviceProperties(
                        type="cuda",
                        index=0,
                        multi_processor_count=1,
                        cc=80,
                        warp_size=32,
                        max_threads_per_block=1024,
                    ),
                    "signature": {},
                    "constants": {},
                },
                configs=configs,
                save_cache_hook=None,
                mutated_arg_names=[],
                optimize_mem=True,
                heuristic_type=HeuristicType.POINTWISE,
                inductor_meta=inductor_meta,
                filename=os.path.join(directory, "kernel.py"),
            )
            tuner.compile_results = results
            cache = AutotuneCache.create(
                tuner.inductor_meta, tuner.filename, hash_configs(configs)
            )
            self.assertIsNotNone(cache)
            cache.save(winner, 1000)
            compiled_winner = self._make_compile_result(winner)
            with patch.object(
                tuner, "_precompile_config", return_value=compiled_winner
            ) as precompile:
                tuner.recheck_autotune_cache(reload_source)
        self.assertEqual(tuner.autotune_cache_info["autotune_cache_state"], "hit")
        self.assertEqual(len(tuner.compile_results), 1)
        if tuned_options:
            precompile.assert_called_once()
            self.assertEqual(
                precompile.call_args.args[0].extra_options, winner.extra_options
            )
            self.assertIs(tuner.compile_results[0], compiled_winner)
        else:
            precompile.assert_not_called()
            self.assertIs(tuner.compile_results[0], results[1])
        self.assertEqual(
            [cfg.extra_options for cfg in configs],
            [{"backend_option": 2}, {"backend_option": 4}],
        )
        reload_source.assert_not_called()

    def test_static_restore_reads_local_cache_dir(self):
        from torch._inductor.runtime.autotune_cache import AutotuneCache
        from torch._inductor.runtime.hints import DeviceProperties, HeuristicType
        from torch._inductor.runtime.runtime_utils import cache_dir
        from torch._inductor.runtime.triton_heuristics import hash_configs

        @triton.jit
        def kernel(XBLOCK: tl.constexpr):
            pass

        configs = [
            triton.Config({"XBLOCK": xblock}, num_warps=4, num_stages=1)
            for xblock in (64, 128)
        ]
        inductor_meta = {
            "autotune_local_cache": True,
            "autotune_remote_cache": False,
            "coordinate_descent_tuning": False,
            "is_fbcode": False,
        }
        # Pickled on a host whose cache dir does not exist on this one.
        with tempfile.TemporaryDirectory() as other_cache_dir:
            tuner = CachingAutotuner(
                fn=kernel,
                triton_meta={
                    "device": DeviceProperties(
                        type="cuda",
                        index=0,
                        multi_processor_count=1,
                        cc=80,
                        warp_size=32,
                        max_threads_per_block=1024,
                    ),
                    "signature": {},
                    "constants": {},
                },
                configs=configs,
                save_cache_hook=None,
                mutated_arg_names=[],
                optimize_mem=True,
                heuristic_type=HeuristicType.POINTWISE,
                inductor_meta=inductor_meta,
                filename=os.path.join(other_cache_dir, "aa", "kernel.py"),
            )
            tuner.prepare_for_pickle()
            payload = pickle.dumps(tuner)

        # The best config this host saved for the same kernel.
        filename = os.path.join(cache_dir(), "aa", "kernel.py")
        cache = AutotuneCache.create(inductor_meta, filename, hash_configs(configs))
        self.assertIsNotNone(cache)
        cache.save(configs[1], 1000)

        restored = pickle.loads(payload)
        restored.restore_after_unpickle(old_values=None)
        results = [self._make_compile_result(cfg) for cfg in configs]
        restored.compile_results = results
        restored.recheck_autotune_cache(
            MagicMock(side_effect=AssertionError("unexpected compilation"))
        )
        self.assertEqual(restored.filename, filename)
        self.assertEqual(restored.autotune_cache_info["autotune_cache_state"], "hit")
        self.assertEqual(restored.compile_results, [results[1]])

    @staticmethod
    def _make_compile_result(cfg):
        """Create a mock StaticTritonCompileResult with the given config."""
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult

        result = MagicMock(spec=StaticTritonCompileResult)
        result.config = cfg
        return result

    @staticmethod
    def _make_autotuner_with_results(configs, compile_results):
        """
        Create a CachingAutotuner and inject compile_results directly,
        bypassing actual Triton compilation.
        """
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        args["configs"] = configs
        autotuner = CachingAutotuner(**args)
        autotuner.compile_results = compile_results
        return autotuner

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_recheck_single_config_enters_cache_hit_block(self):
        """
        When there is exactly 1 config and the autotune cache returns a hit,
        recheck_autotune_cache should narrow compile_results to that single
        matching result (not skip the block due to len(configs) == 1).
        """
        cfg = triton_config({"x": 16}, 64)
        cfg.found_by_coordesc = False
        compile_result = self._make_compile_result(cfg)

        autotuner = self._make_autotuner_with_results([cfg], [compile_result])

        # Cache returns the same config as the best
        cached_cfg = triton_config({"x": 16}, 64)
        cached_cfg.found_by_coordesc = True

        with patch(
            "torch._inductor.runtime.triton_heuristics.check_autotune_cache",
            return_value=([cached_cfg], None, {"autotune_cache_state": "hit"}),
        ):
            autotuner.recheck_autotune_cache(reload_kernel_from_src=MagicMock())

        # The compile_results should be narrowed to just the matching one
        self.assertEqual(len(autotuner.compile_results), 1)
        self.assertIs(autotuner.compile_results[0], compile_result)
        # And found_by_coordesc must be propagated
        self.assertTrue(autotuner.compile_results[0].config.found_by_coordesc)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_recheck_propagates_found_by_coordesc_true(self):
        """
        When the cached best config has found_by_coordesc=True,
        it must be propagated to the compile result's config.
        """
        cfg_a = triton_config({"x": 16}, 64)
        cfg_b = triton_config({"x": 256}, 64)
        cfg_a.found_by_coordesc = False
        cfg_b.found_by_coordesc = False
        result_a = self._make_compile_result(cfg_a)
        result_b = self._make_compile_result(cfg_b)

        autotuner = self._make_autotuner_with_results(
            [cfg_a, cfg_b], [result_a, result_b]
        )

        # Cache says cfg_b is the best, found via coordesc
        cached_cfg = triton_config({"x": 256}, 64)
        cached_cfg.found_by_coordesc = True

        with patch(
            "torch._inductor.runtime.triton_heuristics.check_autotune_cache",
            return_value=([cached_cfg], None, {"autotune_cache_state": "hit"}),
        ):
            autotuner.recheck_autotune_cache(reload_kernel_from_src=MagicMock())

        self.assertEqual(len(autotuner.compile_results), 1)
        self.assertIs(autotuner.compile_results[0], result_b)
        # The flag must be propagated from the cached config
        self.assertTrue(autotuner.compile_results[0].config.found_by_coordesc)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_recheck_propagates_found_by_coordesc_false(self):
        """
        When the cached best config has found_by_coordesc=False, it must be
        propagated so that coordinate descent can still run if enabled.
        """
        cfg = triton_config({"x": 16}, 64)
        cfg.found_by_coordesc = True
        compile_result = self._make_compile_result(cfg)

        autotuner = self._make_autotuner_with_results([cfg], [compile_result])

        cached_cfg = triton_config({"x": 16}, 64)
        cached_cfg.found_by_coordesc = False

        with patch(
            "torch._inductor.runtime.triton_heuristics.check_autotune_cache",
            return_value=([cached_cfg], None, {"autotune_cache_state": "hit"}),
        ):
            autotuner.recheck_autotune_cache(reload_kernel_from_src=MagicMock())

        self.assertEqual(len(autotuner.compile_results), 1)
        self.assertFalse(autotuner.compile_results[0].config.found_by_coordesc)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_recheck_no_cache_hit_leaves_results_unchanged(self):
        """
        When there's no autotune cache hit, compile_results should not change.
        """
        cfg_a = triton_config({"x": 16}, 64)
        cfg_a.found_by_coordesc = True
        cfg_b = triton_config({"x": 256}, 64)
        result_a = self._make_compile_result(cfg_a)
        result_b = self._make_compile_result(cfg_b)

        autotuner = self._make_autotuner_with_results(
            [cfg_a, cfg_b], [result_a, result_b]
        )

        # A real miss returns the configs it was given.
        with patch(
            "torch._inductor.runtime.triton_heuristics.check_autotune_cache",
            side_effect=lambda configs, *args, **kwargs: (
                configs,
                None,
                {"autotune_cache_state": "miss"},
            ),
        ):
            autotuner.recheck_autotune_cache(reload_kernel_from_src=MagicMock())

        # Nothing should change
        self.assertEqual(autotuner.compile_results, [result_a, result_b])
        self.assertTrue(result_a.config.found_by_coordesc)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_dynamic_scale_rblock_skips_only_cached_coordesc_winner(self):
        """
        A static autotuner that holds only a cached coordesc winner records a
        recheck miss. Its halved-rblock copies would be unmarked, so it must
        not scale rblock. An unmarked config still scales.
        """
        for found_by_coordesc in (True, False):
            with self.subTest(found_by_coordesc=found_by_coordesc):
                cfg = triton_config({"x": 16}, 64)
                cfg.found_by_coordesc = found_by_coordesc
                compile_result = self._make_compile_result(cfg)
                autotuner = self._make_autotuner_with_results([cfg], [compile_result])
                autotuner.configs = None
                autotuner.autotune_cache_info = {"autotune_cache_state": "miss"}
                autotuner.__dict__["_could_rblock_scale"] = True
                candidate = triton_config({"x": 16}, 32)
                candidate_result = self._make_compile_result(candidate)
                with (
                    patch.object(
                        autotuner,
                        "_iter_rblock_scale_candidates",
                        return_value=[candidate],
                    ),
                    patch.object(
                        autotuner, "_precompile_config", return_value=candidate_result
                    ),
                    patch.object(autotuner, "_make_launchers"),
                ):
                    autotuner._dynamic_scale_rblock()
                expected = [compile_result]
                if not found_by_coordesc:
                    expected.append(candidate_result)
                self.assertEqual(autotuner.compile_results, expected)


@triton.jit
def hip_autotune_kernel(
    in_ptr,
    out_ptr,
    numel,
    XBLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * XBLOCK + tl.arange(0, XBLOCK)
    mask = offsets < numel
    data = tl.load(in_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, data * 2.0, mask=mask)


@functools.lru_cache
def get_hip_autotune_kernel_with_invalid_config():
    # num_warps=32 with HIP warp_size=64 = 2048 threads, exceeds 1024 limit
    return triton.autotune(
        configs=[
            triton.Config({"XBLOCK": 128}, num_warps=32, num_stages=1),  # invalid
            triton.Config({"XBLOCK": 256}, num_warps=1, num_stages=1),  # valid
        ],
        key=["numel"],
    )(hip_autotune_kernel)


class TestCoordescCacheHitAcrossPickle(TestCase):
    """A coordinate descent winner read from the autotune cache must not be
    re-tuned after the autotuner is pickled (compile worker -> parent, FX
    graph cache bundle). triton.Config.__setstate__ drops the
    ``found_by_coordesc`` attribute, so the autotuner has to carry it."""

    _FILENAME = "/tmp/fake_kernel.py"

    @staticmethod
    def _inputs():
        from torch._dynamo.device_interface import get_interface_for_device

        device_interface = get_interface_for_device(GPU_TYPE)
        stream = device_interface.get_raw_stream(device_interface.current_device())
        in_ptr = torch.zeros(16, device=GPU_TYPE, dtype=torch.float32)
        out_ptr = torch.zeros(16, device=GPU_TYPE, dtype=torch.float32)
        return (in_ptr, out_ptr, 16), stream

    @staticmethod
    def _cache_hit_autotuner(found_by_coordesc):
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        winner = triton_config({"x": 16}, 64)
        winner.found_by_coordesc = found_by_coordesc
        args["configs"] = [winner]
        args["inductor_meta"] = {
            **args["inductor_meta"],
            "grid_type": "Grid1D",
            "coordinate_descent_tuning": True,
        }
        args["filename"] = TestCoordescCacheHitAcrossPickle._FILENAME
        cache = MagicMock()
        cache.read_best.return_value = winner
        with patch(
            "torch._inductor.runtime.triton_heuristics.AutotuneCache.create",
            return_value=cache,
        ):
            configs, _, info = check_autotune_cache(
                args["configs"], args["filename"], args["inductor_meta"]
            )
        args["configs"] = configs
        args["autotune_cache_info"] = info
        return CachingAutotuner(**args)

    @staticmethod
    def _to_parent(autotuner):
        """Precompile in a "worker" and unpickle the result in the parent."""
        autotuner.precompile(warm_cache_only=True)
        old_values = autotuner.prepare_for_pickle()
        payload = pickle.dumps(autotuner)
        autotuner.restore_after_unpickle(old_values)
        parent = pickle.loads(payload)
        parent.restore_after_unpickle(old_values)
        return parent

    @classmethod
    def _round_trip(cls, autotuner):
        parent = cls._to_parent(autotuner)
        parent.precompile()
        return parent

    def _run_without_coordesc(self, autotuner):
        args, stream = self._inputs()
        with patch.object(
            CachingAutotuner,
            "coordinate_descent_tuning",
            side_effect=AssertionError("re-tuned a cached coordesc winner"),
        ) as coordesc:
            autotuner.run(*args, stream=stream)
        coordesc.assert_not_called()
        torch.testing.assert_close(args[1], torch.ones_like(args[1]))

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @config.patch(use_static_cuda_launcher=True)
    def test_cached_coordesc_winner_not_retuned_after_pickle(self):
        """A worker-compiled kernel whose coordesc winner came from the cache
        is not tuned again in the parent, and precompile export accepts it."""
        from torch.compiler._runtime_cache import _triton_export_rejection

        autotuner = self._cache_hit_autotuner(found_by_coordesc=True)
        self.assertEqual(autotuner.autotune_cache_info["autotune_cache_state"], "hit")
        self.assertTrue(autotuner.autotune_cache_info["found_by_coordesc"])
        parent = self._round_trip(autotuner)
        self._run_without_coordesc(parent)
        self.assertIsNone(_triton_export_rejection(parent))

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @config.patch(use_static_cuda_launcher=True)
    def test_static_autotuner_winner_not_retuned_after_recheck_miss(self):
        """FX graph cache hit: the bundled static autotuner (deep-copied, then
        pickled) holds only the cached winner, so recheck_autotune_cache hashes
        [winner] and misses. The winner must still not be re-tuned."""
        from torch._inductor.triton_bundler import TritonBundler

        parent = self._to_parent(self._cache_hit_autotuner(found_by_coordesc=True))
        with patch.object(TritonBundler, "_static_autotuners", []) as entries:
            parent.precompile(static_triton_bundle_key="fx_graph_cache_key")
        (entry,) = entries
        static = pickle.loads(pickle.dumps(entry.kernel))
        self.assertTrue(static.is_statically_launchable())

        miss = MagicMock()
        miss.read_best.return_value = None
        reload_kernel = MagicMock(side_effect=AssertionError("unexpected reload"))
        with patch(
            "torch._inductor.runtime.triton_heuristics.AutotuneCache.create",
            return_value=miss,
        ):
            static.recheck_autotune_cache(reload_kernel_from_src=reload_kernel)
        self.assertEqual(static.autotune_cache_info["autotune_cache_state"], "miss")
        static.precompile(reload_kernel=reload_kernel)
        self._run_without_coordesc(static)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @config.patch(use_static_cuda_launcher=True)
    def test_extra_options_kept_after_pickle(self):
        """extra_options is part of triton_config_to_hashable, so the bundled
        static autotuner's compile results must keep it for a recheck hit to
        match the compiled winner."""
        from torch._inductor.triton_bundler import TritonBundler

        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        configs = []
        for value in (2, 4):
            cfg = triton_config({"x": 16}, 64)
            cfg.extra_options = {"backend_option": value}
            configs.append(cfg)
        args["configs"] = configs
        args["inductor_meta"] = {**args["inductor_meta"], "grid_type": "Grid1D"}
        args["filename"] = self._FILENAME
        parent = self._to_parent(CachingAutotuner(**args))
        with patch.object(TritonBundler, "_static_autotuners", []) as entries:
            parent.precompile(static_triton_bundle_key="fx_graph_cache_key")
        (entry,) = entries
        static = pickle.loads(pickle.dumps(entry.kernel))
        self.assertEqual(
            [result.config.extra_options for result in static.compile_results],
            [{"backend_option": 2}, {"backend_option": 4}],
        )

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_combo_autotune_winner_not_retuned_after_pickle(self):
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        winner = triton_config({"x": 16}, 64)
        winner.found_by_combo_autotune = True
        args["configs"] = [winner]
        args["inductor_meta"] = {
            **args["inductor_meta"],
            "grid_type": "Grid1D",
            "combo_tuning_groups": [{"name": "g0"}],
        }
        args["filename"] = self._FILENAME
        parent = self._round_trip(CachingAutotuner(**args))
        self.assertTrue(parent.launchers[0].config.found_by_combo_autotune)
        inputs, stream = self._inputs()
        with patch.object(
            CachingAutotuner,
            "_combo_sequential_autotune",
            side_effect=AssertionError("re-tuned a combo autotune winner"),
        ) as combo:
            parent.run(*inputs, stream=stream)
        combo.assert_not_called()
        torch.testing.assert_close(inputs[1], torch.ones_like(inputs[1]))

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_cached_heuristic_config_still_tuned_after_pickle(self):
        parent = self._round_trip(self._cache_hit_autotuner(found_by_coordesc=False))
        args, stream = self._inputs()
        with patch.object(
            CachingAutotuner,
            "coordinate_descent_tuning",
            side_effect=lambda launcher, *a, **k: launcher,
        ) as coordesc:
            parent.run(*args, stream=stream)
        coordesc.assert_called_once()


class TestHIPInvalidConfigHandling(TestCase):
    @runOnRocm
    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_benchmark_returns_inf_on_invalid_config(self):
        from torch._inductor.runtime.benchmarking import TritonBenchmarker

        benchmarker = TritonBenchmarker()

        def failing_callable():
            raise RuntimeError(
                "Triton Error [HIP]: Code: 9, Message: invalid configuration argument"
            )

        result = benchmarker.benchmark(
            fn=failing_callable,
            device=GPU_TYPE,
            is_vetted_benchmarking=True,
        )
        self.assertEqual(result, float("inf"))

    @runOnRocm
    @skipUnless(HAS_GPU_AND_TRITON, "requires GPU and Triton")
    def test_autotune_skips_invalid_hip_config_and_succeeds(self):
        numel = 1024 * 1024
        x = torch.randn(numel, device=GPU_TYPE, dtype=torch.float32)
        y = torch.empty_like(x)

        kernel = get_hip_autotune_kernel_with_invalid_config()

        def grid(meta):
            return (triton.cdiv(numel, meta["XBLOCK"]),)

        kernel[grid](x, y, numel)

        expected = x * 2.0
        torch.testing.assert_close(y, expected)


class TestGridExprMaximum(TestCase):
    def test_maximum_cpp_mode_casts_int_constants_to_long(self):
        from torch._inductor.runtime.triton_heuristics import Grid1D

        grid = Grid1D(inductor_meta={}, mode="cpp")
        # Mixed str/int: int constants must be cast to (int64_t) for std::max
        result = grid.maximum(["ynumel_0", "ynumel_1", 4480])
        self.assertIn("(int64_t)4480", result)
        self.assertIn("std::max", result)
        # All strings: no cast needed
        result = grid.maximum(["xnumel", "ynumel"])
        self.assertNotIn("(int64_t)", result)
        # All ints: constant-folds
        self.assertEqual(grid.maximum([10, 20, 5]), 20)


@instantiate_parametrized_tests
class TestPrecomputedGridConfigMatching(TestCase):
    # The default candidates differ only in BLOCK, and each grid string is
    # its BLOCK value, so a grid assertion records which one was selected.
    _GRID_BY_BLOCK = {64: "64", 128: "128"}

    @staticmethod
    def _cand(config, grid):
        return {
            "config": config,
            "python": [grid, "1", "1"],
            "cpp": [f"{grid}L", "1L", "1L"],
            "python_slow": [grid, "1", "1"],
        }

    def _candidates(self, block_order=(64, 128)):
        return [
            self._cand(
                {"BLOCK": block, "num_warps": 8, "num_stages": 2},
                self._GRID_BY_BLOCK[block],
            )
            for block in block_order
        ]

    def _meta(self, candidates=None, declared_constexpr_names=()):
        return {
            "precomputed_grids": (
                self._candidates() if candidates is None else candidates
            ),
            "declared_constexpr_names": list(declared_constexpr_names),
        }

    def _make_grid(self, declared_constexpr_names=()):
        return PrecomputedGrid(
            inductor_meta=self._meta(declared_constexpr_names=declared_constexpr_names),
            mode="python",
        )

    @parametrize("block", [64, 128])
    def test_exact_match_selects_by_kernel_kwargs(self, block):
        grid = self._make_grid()
        grid.generate({"BLOCK": block, "num_warps": 8, "num_stages": 2})
        self.assertEqual(
            (grid.x_grid, grid.y_grid, grid.z_grid),
            (self._GRID_BY_BLOCK[block], "1", "1"),
        )

    def test_matches_pipelining_disabled_retry_config(self):
        # compile_by_disabling_pipelining retries with num_stages=1 when
        # the chosen config exceeds shared memory; the retry still
        # selects the chosen config's candidate.
        self.assertEqual(
            PrecomputedGrid.find_candidate_index(
                self._meta(), {"BLOCK": 128, "num_warps": 8, "num_stages": 1}
            ),
            1,
        )
        grid = self._make_grid()
        grid.generate({"BLOCK": 128, "num_warps": 8, "num_stages": 1})
        self.assertEqual((grid.x_grid, grid.y_grid, grid.z_grid), ("128", "1", "1"))

    def test_configs_differing_only_in_num_stages_share_a_candidate(self):
        # An undeclared num_stages cannot reach the grid, so candidates
        # differing only in it carry the same grid and the first one wins.
        candidates = [
            self._cand({"BLOCK": 128, "num_warps": 8, "num_stages": 3}, "128"),
            self._cand({"BLOCK": 128, "num_warps": 8, "num_stages": 2}, "128"),
        ]
        self.assertEqual(
            PrecomputedGrid.find_candidate_index(
                self._meta(candidates),
                {"BLOCK": 128, "num_warps": 8, "num_stages": 2},
            ),
            0,
        )

    @parametrize("declared", [False, True])
    def test_num_warps_must_match(self, declared):
        # A kernel that declares num_warps can read it in its grid, so the
        # key keeps num_warps, declared or not: the retry picks the candidate
        # with its num_warps, not the first one with its BLOCK.
        candidates = [
            self._cand({"BLOCK": 128, "num_warps": 8, "num_stages": 2}, "8"),
            self._cand({"BLOCK": 128, "num_warps": 4, "num_stages": 2}, "4"),
        ]
        meta = self._meta(candidates, ["num_warps"] if declared else [])
        grid = PrecomputedGrid(inductor_meta=meta, mode="python")
        grid.generate({"BLOCK": 128, "num_warps": 4, "num_stages": 1})
        self.assertEqual((grid.x_grid, grid.y_grid, grid.z_grid), ("4", "1", "1"))
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            PrecomputedGrid.find_candidate_index(
                meta, {"BLOCK": 128, "num_warps": 2, "num_stages": 2}
            )

    def test_NUM_STAGES_kwarg_must_match(self):
        # NUM_STAGES is a kernel kwarg a grid can read, so it stays in
        # the match key: a retried lookup (both stage values lowered to
        # 1 by compile_by_disabling_pipelining) matches nothing.
        candidates = [
            self._cand(
                {
                    "BLOCK": 128,
                    "NUM_STAGES": 3,
                    "num_warps": 8,
                    "num_stages": 3,
                },
                "128",
            )
        ]
        meta = self._meta(candidates)
        self.assertEqual(
            PrecomputedGrid.find_candidate_index(
                meta, {"BLOCK": 128, "NUM_STAGES": 3, "num_warps": 8, "num_stages": 3}
            ),
            0,
        )
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            PrecomputedGrid.find_candidate_index(
                meta, {"BLOCK": 128, "NUM_STAGES": 1, "num_warps": 8, "num_stages": 1}
            )

    def test_match_requires_equal_kernel_kwarg_keys(self):
        # A candidate that omits a kernel kwarg the lookup carries (or
        # vice versa) must not match, even when every shared kwarg
        # agrees: key sets must be equal.
        without_stages = self._meta(
            [self._cand({"BLOCK": 128, "num_warps": 8, "num_stages": 3}, "128")]
        )
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            PrecomputedGrid.find_candidate_index(
                without_stages,
                {"BLOCK": 128, "NUM_STAGES": 1, "num_warps": 8, "num_stages": 1},
            )
        with_stages = self._meta(
            [
                self._cand(
                    {"BLOCK": 128, "NUM_STAGES": 3, "num_warps": 8, "num_stages": 3},
                    "128",
                )
            ]
        )
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            PrecomputedGrid.find_candidate_index(
                with_stages, {"BLOCK": 128, "num_warps": 8, "num_stages": 3}
            )

    def test_make_launchers_retries_with_precomputed_grid(self):
        # Drive _make_launchers -> compile_by_disabling_pipelining with
        # a fake compile result whose make_launcher goes through
        # GridExpr.from_meta (with a real triton.Config, so the
        # config_to_dict conversion in from_meta runs).
        from torch._inductor.runtime.triton_compat import OutOfResources

        chosen = triton.Config({"BLOCK": 128}, num_warps=8, num_stages=3)
        other = triton.Config({"BLOCK": 64}, num_warps=4, num_stages=3)
        inductor_meta = {
            "grid_type": "PrecomputedGrid",
            "precomputed_grids": [
                self._cand(config_to_dict(other), "64"),
                self._cand(config_to_dict(chosen), "128"),
            ],
        }

        class FakeResult:
            def __init__(self, cfg):
                self.config = cfg

            def make_launcher(self):
                if self.config.num_stages > 1:
                    raise OutOfResources(999, 1, "shared memory")
                grid = GridExpr.from_meta(inductor_meta, self.config)
                return (grid.x_grid, grid.y_grid, grid.z_grid)

        autotuner = object.__new__(CachingAutotuner)
        autotuner.configs = [chosen]
        autotuner.compile_results = [FakeResult(chosen)]
        autotuner.launchers = []
        autotuner.inductor_meta = inductor_meta
        autotuner.device_props = types.SimpleNamespace(type="cuda", index=0)
        autotuner._ensure_kernel_loaded = MagicMock()
        autotuner.get_device_interface = MagicMock()
        autotuner._precompile_config = MagicMock(
            side_effect=lambda cfg: FakeResult(cfg)
        )
        with patch(
            "torch._dynamo.device_interface.DeviceGuard",
            return_value=contextlib.nullcontext(),
        ):
            autotuner._make_launchers()
        self.assertEqual(autotuner.launchers, [("128", "1", "1")])
        retried = autotuner._precompile_config.call_args.args[0]
        self.assertEqual(retried.num_stages, 1)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_pipelining_disabled_retry_runs_autotuned_kernel(self):
        self._run_autotuned_kernel_with_pipelining_retry()

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    @config.patch({"cpp_wrapper": True, "triton.autotune_at_compile_time": False})
    def test_pipelining_disabled_retry_runs_autotuned_kernel_cpp_wrapper(self):
        # Compiling the generated C++ also compiles the lazy-grid
        # switch, including its `default: throw` case.
        self._run_autotuned_kernel_with_pipelining_retry()

    def _run_autotuned_kernel_with_pipelining_retry(self):
        # A user @triton.autotune kernel whose grid reads BLOCK_SIZE,
        # run through torch.compile with every pipelined config made to
        # fail launcher creation, so the real _make_launchers retry
        # (compile_by_disabling_pipelining -> launcher codegen) runs.
        from torch._inductor.runtime.triton_compat import OutOfResources
        from torch._inductor.runtime.triton_heuristics import (
            StaticTritonCompileResult,
            TritonCompileResult,
        )
        from torch.testing._internal.triton_utils import add_kernel_autotuned

        def add(x, y):
            output = torch.empty_like(x)
            n_elements = output.numel()

            def grid(meta):
                return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

            add_kernel_autotuned[grid](x, y, output, n_elements)
            return output

        def does_not_fit(cls, error):
            orig = cls.make_launcher

            def make_launcher(self):
                if self.config.num_stages > 1:
                    raise error
                return orig(self)

            return patch.object(cls, "make_launcher", make_launcher)

        x = torch.randn(4096, device=GPU_TYPE)
        y = torch.randn(4096, device=GPU_TYPE)
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                does_not_fit(
                    TritonCompileResult, OutOfResources(1 << 20, 1 << 16, "shared")
                )
            )
            stack.enter_context(
                does_not_fit(
                    StaticTritonCompileResult,
                    torch.cuda.OutOfMemoryError("out of shared memory"),
                )
            )
            actual = torch.compile(add)(x, y)
        self.assertEqual(actual, x + y)

    def test_generate_keeps_declared_num_stages_in_match_key(self):
        # generate passes its inductor_meta to find_candidate_index, which
        # reads declared_constexpr_names from it.
        grid = self._make_grid(declared_constexpr_names=["num_stages"])
        grid.generate({"BLOCK": 128, "num_warps": 8, "num_stages": 2})
        self.assertEqual((grid.x_grid, grid.y_grid, grid.z_grid), ("128", "1", "1"))
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            grid.generate({"BLOCK": 128, "num_warps": 8, "num_stages": 1})

    def test_aoti_header_keeps_declared_num_stages_in_match_key(self):
        # generate_aoti_kernel_config_header passes its inductor_meta to
        # find_candidate_index, which reads declared_constexpr_names from it.
        from torch._inductor.codecache import CudaKernelParamCache
        from torch._inductor.codegen.cpp_wrapper_gpu import (
            generate_aoti_kernel_config_header,
        )

        def header(num_stages):
            params = self._aoti_params(
                {"BLOCK": 128, "num_warps": 8, "num_stages": num_stages}
            )
            params["inductor_meta"]["declared_constexpr_names"] = ["num_stages"]
            with patch.object(CudaKernelParamCache, "get", return_value=params):
                return generate_aoti_kernel_config_header(["fake_kernel"])

        self.assertIn("#define FAKE_KERNEL_CONFIG_INDEX 1", header(2))
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            header(1)

    def test_declared_num_stages_constexpr_stays_in_match_key(self):
        # A declared num_stages constexpr can reach the grid, so it stays
        # in the key: only an equal num_stages matches.
        meta = self._meta(declared_constexpr_names=["num_stages"])
        self.assertEqual(
            PrecomputedGrid.find_candidate_index(
                meta, {"BLOCK": 128, "num_warps": 8, "num_stages": 2}
            ),
            1,
        )
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            PrecomputedGrid.find_candidate_index(
                meta, {"BLOCK": 128, "num_warps": 8, "num_stages": 1}
            )

    def _fake_lazy_autotuner(self, config, candidates, declared_constexpr_names=()):
        autotuner = object.__new__(CachingAutotuner)
        autotuner.triton_meta = {}
        autotuner.inductor_meta = {
            "grid_type": "PrecomputedGrid",
            **self._meta(candidates, declared_constexpr_names),
        }
        autotuner.launchers = [types.SimpleNamespace(config=config)]
        autotuner.run = MagicMock()
        return autotuner

    @staticmethod
    def _lazy_cached_params():
        from torch._inductor.codecache import get_cpp_wrapper_cubin_path_name

        return {
            get_cpp_wrapper_cubin_path_name(): "/tmp/fake.cubin",
            "mangled_name": "fake_mangled",
            "num_warps": 8,
            "shared_mem": 0,
        }

    def test_lazy_autotune_selects_matching_candidate(self):
        from torch._inductor.codecache import CudaKernelParamCache
        from torch._inductor.runtime.triton_lazy_compile import (
            run_triton_kernel_with_autotune,
        )

        autotuner = self._fake_lazy_autotuner(
            triton.Config({"BLOCK": 128}, num_warps=8, num_stages=1),
            self._candidates(),
        )
        with patch.object(
            CudaKernelParamCache, "get", return_value=self._lazy_cached_params()
        ):
            result = run_triton_kernel_with_autotune(
                {"fake_kernel": autotuner}, "fake_kernel", None, []
            )
        self.assertEqual(result.config_index, 1)

    def test_lazy_autotune_raises_on_unmatched_config(self):
        from torch._inductor.codecache import CudaKernelParamCache
        from torch._inductor.runtime.triton_lazy_compile import (
            run_triton_kernel_with_autotune,
        )

        autotuner = self._fake_lazy_autotuner(
            triton.Config({"BLOCK": 32}, num_warps=8, num_stages=1),
            self._candidates(),
        )
        with (
            patch.object(
                CudaKernelParamCache, "get", return_value=self._lazy_cached_params()
            ),
            self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"),
        ):
            run_triton_kernel_with_autotune(
                {"fake_kernel": autotuner}, "fake_kernel", None, []
            )

    def test_lazy_autotune_keeps_declared_num_stages_in_match_key(self):
        # run_triton_kernel_with_autotune passes its inductor_meta to
        # find_candidate_index, which reads declared_constexpr_names from it.
        from torch._inductor.codecache import CudaKernelParamCache
        from torch._inductor.runtime.triton_lazy_compile import (
            run_triton_kernel_with_autotune,
        )

        def run(num_stages):
            autotuner = self._fake_lazy_autotuner(
                triton.Config({"BLOCK": 128}, num_warps=8, num_stages=num_stages),
                self._candidates(),
                declared_constexpr_names=["num_stages"],
            )
            with patch.object(
                CudaKernelParamCache, "get", return_value=self._lazy_cached_params()
            ):
                return run_triton_kernel_with_autotune(
                    {"fake_kernel": autotuner}, "fake_kernel", None, []
                )

        self.assertEqual(run(2).config_index, 1)
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            run(1)

    def test_lazy_grid_default_throws(self):
        from torch._inductor.codegen.cpp_wrapper_gpu import DeferredTritonCallWrapper
        from torch._inductor.utils import IndentedBuffer

        wrapper = object.__new__(DeferredTritonCallWrapper)
        wrapper.kernel_name = "fake_kernel"
        wrapper.inductor_meta = {
            "grid_type": "PrecomputedGrid",
            "precomputed_grids": self._candidates(),
            "extra_launcher_args": [],
        }
        prefix = IndentedBuffer()
        wrapper._generate_lazy_grid(prefix)
        code = prefix.getvalue()
        self.assertIn("case 0:", code)
        self.assertIn("case 1:", code)
        self.assertIn(
            'default: throw std::runtime_error("Invalid config_index " + std::to_string(fake_kernel_result.config_index) + " for kernel fake_kernel");',
            code,
        )

    def test_still_rejects_different_block_sizes(self):
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            PrecomputedGrid.find_candidate_index(
                self._meta(), {"BLOCK": 32, "num_warps": 8, "num_stages": 2}
            )
        grid = self._make_grid()
        with self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"):
            grid.generate({"BLOCK": 32, "num_warps": 8, "num_stages": 2})

    def _aoti_params(self, config):
        from torch._inductor.codecache import get_cpp_wrapper_cubin_path_name

        return {
            get_cpp_wrapper_cubin_path_name(): "/tmp/fake_kernel.cubin",
            "mangled_name": "fake_kernel_mangled",
            "num_warps": 8,
            "shared_mem": 1024,
            "config": config,
            "inductor_meta": {
                "grid_type": "PrecomputedGrid",
                "precomputed_grids": self._candidates(),
            },
        }

    def test_aoti_config_header_matches_pipelining_disabled_config(self):
        # The AOTI lazy path must select the BLOCK=128 candidate (index
        # 1) for a num_stages=1 retry config instead of CONFIG_INDEX=-1.
        from torch._inductor.codecache import CudaKernelParamCache
        from torch._inductor.codegen.cpp_wrapper_gpu import (
            generate_aoti_kernel_config_header,
        )

        params = self._aoti_params({"BLOCK": 128, "num_warps": 8, "num_stages": 1})
        with patch.object(CudaKernelParamCache, "get", return_value=params):
            header = generate_aoti_kernel_config_header(["fake_kernel"])
        self.assertIn("#define FAKE_KERNEL_CONFIG_INDEX 1", header)

    def test_aoti_config_header_rejects_unmatched_config(self):
        from torch._inductor.codecache import CudaKernelParamCache
        from torch._inductor.codegen.cpp_wrapper_gpu import (
            generate_aoti_kernel_config_header,
        )

        params = self._aoti_params({"BLOCK": 32, "num_warps": 8, "num_stages": 2})
        with (
            patch.object(CudaKernelParamCache, "get", return_value=params),
            self.assertRaisesRegex(RuntimeError, "Precomputed grid not found"),
        ):
            generate_aoti_kernel_config_header(["fake_kernel"])


class TestGrid2DWithYZOverflowZeroYnumel(TestCase):
    """Regression test for https://github.com/pytorch/pytorch/issues/178530"""

    def test_grid2d_yz_overflow_zero_ynumel_python(self):
        from torch._inductor.runtime.triton_heuristics import Grid2DWithYZOverflow

        grid = Grid2DWithYZOverflow(inductor_meta={}, mode="python")
        grid.generate({"XBLOCK": 128, "YBLOCK": 128})
        # ynumel=0 must not raise ZeroDivisionError
        x, y, z = grid.eval_slow(
            {"xnumel": 256, "ynumel": 0, "XBLOCK": 128, "YBLOCK": 128}
        )
        self.assertEqual(y, 0)
        self.assertEqual(z, 0)

    def test_grid2d_yz_overflow_zero_ynumel_cpp(self):
        from torch._inductor.runtime.triton_heuristics import Grid2DWithYZOverflow

        grid = Grid2DWithYZOverflow(inductor_meta={}, mode="cpp")
        grid.generate({"XBLOCK": 128, "YBLOCK": 128})
        # cpp mode: the generated expression should contain a zero-guard
        self.assertIn("== 0", str(grid.y_grid))

    def test_grid2d_yz_overflow_nonzero_ynumel_unchanged(self):
        from torch._inductor.runtime.triton_heuristics import Grid2DWithYZOverflow

        grid = Grid2DWithYZOverflow(inductor_meta={}, mode="python")
        grid.generate({"XBLOCK": 128, "YBLOCK": 128})
        # Normal case: ynumel > 0 still works correctly
        x, y, z = grid.eval_slow(
            {"xnumel": 256, "ynumel": 256, "XBLOCK": 128, "YBLOCK": 128}
        )
        self.assertEqual(x, 2)
        self.assertEqual(y, 2)
        self.assertEqual(z, 1)

    def test_grid2d_yz_overflow_large_ynumel(self):
        from torch._inductor.runtime.triton_heuristics import Grid2DWithYZOverflow

        grid = Grid2DWithYZOverflow(inductor_meta={}, mode="python")
        grid.generate({"XBLOCK": 128, "YBLOCK": 128})
        # Large ynumel that requires overflow splitting across y and z
        x, y, z = grid.eval_slow(
            {"xnumel": 128, "ynumel": 128 * 131070, "XBLOCK": 128, "YBLOCK": 128}
        )
        self.assertEqual(x, 1)
        # y * z must cover all y blocks
        self.assertGreaterEqual(y * z, 131070)


class TestDynamicScaleRblockCacheInteraction(TestCase):
    """Tests for _dynamic_scale_rblock + autotune cache interaction.

    _dynamic_scale_rblock can add configs that aren't in the original
    config list. When such a config wins autotuning and gets cached,
    the warm-start path must still be able to load it from the cache
    and skip re-autotuning.
    """

    @staticmethod
    def _make_compile_result(cfg):
        from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult

        result = MagicMock(spec=StaticTritonCompileResult)
        result.config = cfg
        return result

    @staticmethod
    def _make_autotuner_with_results(configs, compile_results):
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        args["configs"] = configs
        autotuner = CachingAutotuner(**args)
        autotuner.compile_results = compile_results
        return autotuner

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_dynamic_scale_rblock_skipped_on_cache_hit(self):
        """
        _dynamic_scale_rblock must be a no-op when the autotune cache
        already determined the best config (cache_state == 'hit').
        """
        cfg = triton_config({"x": 16}, 64)
        result = self._make_compile_result(cfg)
        autotuner = self._make_autotuner_with_results([cfg], [result])
        autotuner.autotune_cache_info = {"autotune_cache_state": "hit"}

        n_before = len(autotuner.compile_results)
        autotuner._dynamic_scale_rblock()
        n_after = len(autotuner.compile_results)

        self.assertEqual(n_before, n_after)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_dynamic_scale_rblock_runs_on_cache_miss(self):
        """
        _dynamic_scale_rblock should not be skipped when the autotune
        cache missed — this is a cold-start scenario.
        """
        cfg = triton_config({"x": 16}, 64)
        result = self._make_compile_result(cfg)
        autotuner = self._make_autotuner_with_results([cfg], [result])
        autotuner.autotune_cache_info = {"autotune_cache_state": "miss"}

        autotuner._dynamic_scale_rblock()

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_dynamic_scale_rblock_runs_when_cache_info_none(self):
        """
        _dynamic_scale_rblock should not be skipped when
        autotune_cache_info is None (e.g. loaded from old pickle).
        """
        cfg = triton_config({"x": 16}, 64)
        result = self._make_compile_result(cfg)
        autotuner = self._make_autotuner_with_results([cfg], [result])
        autotuner.autotune_cache_info = None

        autotuner._dynamic_scale_rblock()

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_load_cached_autotuning_reconstructs_unknown_config(self):
        """
        When the cached best config is not in the original configs list
        (e.g. it was added by _dynamic_scale_rblock), _load_cached_autotuning
        must reconstruct it from the cached data instead of returning None.
        """
        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning
        from torch._inductor.runtime.triton_heuristics import hash_configs

        original_configs = [
            triton_config({"x": 1}, 16, num_stages=1),
            triton_config({"x": 8}, 4, num_stages=1),
        ]
        configs_hash = hash_configs(original_configs)

        best_config_data = {
            "XBLOCK": 1,
            "R0_BLOCK": 1024,
            "num_warps": 8,
            "num_stages": 1,
            "configs_hash": configs_hash,
            "found_by_coordesc": False,
            "time_taken_ms": 42,
        }

        result = _load_cached_autotuning(
            best_config_data, configs_hash, original_configs, {}
        )

        self.assertIsNotNone(result)
        self.assertEqual(result.kwargs["XBLOCK"], 1)
        self.assertEqual(result.kwargs["R0_BLOCK"], 1024)
        self.assertEqual(result.num_warps, 8)
        self.assertEqual(result.num_stages, 1)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_load_cached_autotuning_still_matches_known_config(self):
        """
        When the cached best config IS in the original configs list,
        _load_cached_autotuning must return that same config object.
        """
        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning
        from torch._inductor.runtime.triton_heuristics import hash_configs

        cfg_a = triton_config({"x": 1}, 16, num_stages=1)
        cfg_b = triton_config({"x": 8}, 4, num_stages=1)
        original_configs = [cfg_a, cfg_b]
        configs_hash = hash_configs(original_configs)

        best_config_data = {
            **cfg_b.kwargs,
            "num_warps": cfg_b.num_warps,
            "num_stages": cfg_b.num_stages,
            "configs_hash": configs_hash,
            "found_by_coordesc": False,
            "time_taken_ms": 42,
        }

        result = _load_cached_autotuning(
            best_config_data, configs_hash, original_configs, {}
        )

        self.assertIsNotNone(result)
        self.assertIs(result, cfg_b)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_autotune_cache_round_trips_maxnreg(self):
        """
        Two configs that differ only in maxnreg must survive save + load as
        themselves: the cached winner must come back capped, not as the
        uncapped config with the same warps/stages.
        """
        from torch._inductor.runtime.autotune_cache import (
            _load_cached_autotuning,
            AutotuneCache,
            AutotuneCacheBundler,
        )
        from torch._inductor.runtime.triton_heuristics import hash_configs

        uncapped = triton.Config({"x": 1}, num_warps=4, num_stages=2)
        capped = triton.Config({"x": 1}, num_warps=4, num_stages=2, maxnreg=64)
        original_configs = [uncapped, capped]
        configs_hash = hash_configs(original_configs)

        cache = AutotuneCache(configs_hash)
        local = MagicMock()
        cache.local_cache = (local, "key")
        with patch.object(AutotuneCacheBundler, "put"):
            cache.save(capped, time_taken_ns=1_000_000)
        saved = dict(local.put.call_args[0][1])
        self.assertEqual(saved.get("maxnreg"), 64)

        result = _load_cached_autotuning(saved, configs_hash, original_configs, {})
        self.assertIs(result, capped)
        self.assertNotIn("maxnreg", result.kwargs)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_load_cached_autotuning_rejects_hash_mismatch(self):
        """
        When configs_hash doesn't match, _load_cached_autotuning must
        return None regardless of whether the config matches.
        """
        from torch._inductor.runtime.autotune_cache import _load_cached_autotuning

        original_configs = [triton_config({"x": 1}, 16, num_stages=1)]

        best_config_data = {
            "XBLOCK": 1,
            "num_warps": 1,
            "num_stages": 1,
            "configs_hash": "wrong_hash",
            "found_by_coordesc": False,
        }

        result = _load_cached_autotuning(
            best_config_data, "correct_hash", original_configs, {}
        )

        self.assertIsNone(result)

    @skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
    def test_recheck_autotune_cache_compiles_dynamic_config(self):
        """
        When the cached best config was added by _dynamic_scale_rblock
        and isn't in compile_results, recheck_autotune_cache must compile
        it (not silently drop it, leaving all original configs active).
        """
        from triton import Config

        cfg_a = Config({"XBLOCK": 1, "R0_BLOCK": 2048}, num_warps=16, num_stages=1)
        cfg_b = Config({"XBLOCK": 8, "R0_BLOCK": 512}, num_warps=4, num_stages=1)
        result_a = self._make_compile_result(cfg_a)
        result_b = self._make_compile_result(cfg_b)

        autotuner = self._make_autotuner_with_results(
            [cfg_a, cfg_b], [result_a, result_b]
        )

        dynamic_cfg = Config(
            {"XBLOCK": 1, "R0_BLOCK": 1024}, num_warps=16, num_stages=1
        )

        mock_precompile = MagicMock(return_value=self._make_compile_result(dynamic_cfg))
        autotuner._precompile_config = mock_precompile

        reload_fn = MagicMock()
        reload_fn.return_value.fn = MagicMock()

        with patch(
            "torch._inductor.runtime.triton_heuristics.check_autotune_cache",
            return_value=([dynamic_cfg], None, {"autotune_cache_state": "hit"}),
        ):
            autotuner.recheck_autotune_cache(reload_kernel_from_src=reload_fn)

        self.assertEqual(len(autotuner.compile_results), 1)
        mock_precompile.assert_called_once_with(dynamic_cfg)


@skipUnless(HAS_GPU_AND_TRITON, "requires gpu and triton")
class TestCheckLauncherCallArgs(TestCase):
    """Unit tests for CachingAutotuner._check_launcher_call_args.

    These exercise the arg-mismatch error path without Triton compilation,
    but the shared cos-kernel fixture still builds a CachingAutotuner (which
    resolves DeviceProperties for GPU_TYPE), so they require a GPU.
    """

    def _make_autotuner(self):
        """Return a CachingAutotuner configured with the cos kernel fixture."""
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        return CachingAutotuner(**args)

    def _make_launcher(self, n_positional: int):
        """Return a minimal callable that looks like a generated launcher.

        The only attribute _check_launcher_call_args inspects is
        ``_expected_positional_count``, so we don't need real Triton machinery.
        """

        def launcher(*args, stream=None):
            pass

        launcher._expected_positional_count = n_positional
        return launcher

    def test_correct_arg_count_passes_silently(self):
        """No exception when args exactly matches _expected_positional_count."""
        autotuner = self._make_autotuner()
        launcher = self._make_launcher(n_positional=3)
        # Pass exactly 3 positional args - should be a no-op.
        autotuner._check_launcher_call_args(launcher, (1, 2, 3))

    def test_too_many_args_raises_type_error(self):
        """TypeError with a helpful message when too many positional args are passed."""
        autotuner = self._make_autotuner()
        launcher = self._make_launcher(n_positional=3)
        # Simulate the 'stream' being passed positionally (4 args, expected 3).
        with self.assertRaises(TypeError) as cm:
            autotuner._check_launcher_call_args(launcher, (1, 2, 3, 4))
        self.assertIn("stream", str(cm.exception).lower())
        self.assertIn("keyword", str(cm.exception).lower())

    def test_error_message_includes_kernel_name(self):
        """The TypeError message should include the kernel name from inductor_meta."""
        args = TestTritonHeuristics._get_cos_kernel_caching_autotuner_args()
        args["inductor_meta"] = {
            "kernel_name": "my_custom_kernel",
            "grid_type": "Grid1D",
        }
        autotuner = CachingAutotuner(**args)
        launcher = self._make_launcher(n_positional=2)
        with self.assertRaises(TypeError) as cm:
            autotuner._check_launcher_call_args(launcher, (1, 2, 3))
        self.assertIn("my_custom_kernel", str(cm.exception))

    def test_launcher_without_expected_count_is_skipped(self):
        """Launchers without the generated metadata are skipped gracefully."""

        def raw_launcher(*args, stream=None):
            pass

        # No _expected_positional_count attribute set.
        autotuner = self._make_autotuner()
        # Should not raise, even with many args.
        autotuner._check_launcher_call_args(raw_launcher, (1, 2, 3, 4, 5))


class TestWarpSizeUnification(TestCase):
    """Tests for the unified warp_size threading through config helpers."""

    def test_warp_size_or_default(self):
        none_props = DeviceProperties(
            type="cuda", index=0, multi_processor_count=80, cc=80, warp_size=None
        )
        with self.assertRaisesRegex(
            RuntimeError, "cuda device properties must report warp_size"
        ):
            none_props.warp_size_or_default

        cpu_props = DeviceProperties(
            type="cpu", index=0, multi_processor_count=80, cc=80, warp_size=None
        )
        self.assertEqual(cpu_props.warp_size_or_default, 32)

        w32 = DeviceProperties(
            type="cuda", index=0, multi_processor_count=80, cc=80, warp_size=32
        )
        self.assertEqual(w32.warp_size_or_default, 32)

        w64 = DeviceProperties(
            type="hip", index=0, multi_processor_count=80, cc=80, warp_size=64
        )
        self.assertEqual(w64.warp_size_or_default, 64)

    def test_num_warps_halves_on_wave64(self):
        # wave64 (AMD CDNA/gfx9) halves the range so total threads match wave32.
        self.assertEqual(_num_warps(8, max_num_warps=8, warp_size=64), 4)

    def test_num_warps_does_not_halve_on_wave32(self):
        # wave32 (NVIDIA and AMD RDNA) must not halve.
        self.assertEqual(_num_warps(8, max_num_warps=8, warp_size=32), 8)
        # Default warp_size is 32; confirm the default path matches wave32.
        self.assertEqual(_num_warps(8, max_num_warps=8), 8)

    def test_check_max_grid_x_respects_warp_size_hip(self):
        # _check_max_grid_x only uses warp_size on the HIP path, where the
        # bound is on total threads (num_blocks * num_warps * warp_size).
        # Force the HIP branch so the assertion exercises that path even on
        # a non-HIP build.
        size_hints = {"x": 2**32}
        with patch.object(torch.version, "hip", "6.0.0"):
            x32, _ = _check_max_grid_x(size_hints, x=1, num_warps=8, warp_size=32)
            x64, _ = _check_max_grid_x(size_hints, x=1, num_warps=8, warp_size=64)
        # Doubling warp_size halves the per-block thread budget, so x must
        # double to keep total threads under 2**31 - 1.
        self.assertEqual(x64, 2 * x32)
        self.assertLessEqual(x32, TRITON_MAX_BLOCK["X"])
        self.assertLessEqual(x64, TRITON_MAX_BLOCK["X"])

    def test_check_max_grid_x_ignores_warp_size_on_nvidia(self):
        # NVIDIA bounds num_blocks directly, so warp_size must not change x.
        size_hints = {"x": 2**32}
        with patch.object(torch.version, "hip", None):
            x32, _ = _check_max_grid_x(size_hints, x=1, num_warps=8, warp_size=32)
            x64, _ = _check_max_grid_x(size_hints, x=1, num_warps=8, warp_size=64)
        self.assertEqual(x32, x64)

    def test_triton_config_uses_warp_size_for_min_elem(self):
        # min_elem_per_thread * warp_size * num_warps drives the floor for
        # block_size; doubling warp_size should at least double the XBLOCK.
        size_hints = {"x": 4096}
        cfg32 = triton_config(
            size_hints, 128, num_warps=1, min_elem_per_thread=4, warp_size=32
        )
        cfg64 = triton_config(
            size_hints, 128, num_warps=1, min_elem_per_thread=4, warp_size=64
        )
        self.assertEqual(cfg64.kwargs["XBLOCK"], 2 * cfg32.kwargs["XBLOCK"])

    def test_reduction_configs_cap_num_warps_to_tile(self):
        """Ensure reduction configs cap num_warps only for non-workspace mutated args.

        Regression test for https://github.com/pytorch/pytorch/issues/210212.
        Plain and workspace-only (``ws_ptr``) reduction/split-scan configs remain
        unchanged; kernels with non-workspace mutated args clamp to
        ``num_warps * warp_size <= tile_numel`` (min 1) on the final launched tile.
        """
        from torch._inductor.runtime.triton_heuristics import _filter_reduction_configs

        cuda_dev = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=80,
            cc=80,
            major=8,
            max_threads_per_block=1024,
            warp_size=32,
        )
        rocm_dev = DeviceProperties(
            type="hip",
            index=0,
            multi_processor_count=256,
            cc="gfx950",
            major=9,
            max_threads_per_block=1024,
            warp_size=64,
        )
        mutated_meta = {
            "reduction_hint": ReductionHint.DEFAULT,
            "mutated_arg_names": ["in_out_ptr0"],
        }
        ws_only_meta = {
            "reduction_hint": ReductionHint.DEFAULT,
            "mutated_arg_names": ["ws_ptr"],
        }
        plain_meta = {"reduction_hint": ReductionHint.DEFAULT}

        # Exact ROCm wave64 case: make_config(64, 4, num_warps=8) has 256
        # elements; with a mutated buffer wave64 caps to 4 warps (4*64 == 256),
        # while plain and workspace-only configs remain untouched.
        rocm_mutated = _filter_reduction_configs(
            ROCmReductionHeuristic().get_configs(
                size_hints={"x": 4096, "r0_": 4096},
                inductor_meta=mutated_meta,
                triton_meta={"device": rocm_dev},
            ),
            inductor_meta=mutated_meta,
            heuristic_type=HeuristicType.REDUCTION,
            triton_meta={"device": rocm_dev},
        )
        rocm_plain = _filter_reduction_configs(
            ROCmReductionHeuristic().get_configs(
                size_hints={"x": 4096, "r0_": 4096},
                inductor_meta=plain_meta,
                triton_meta={"device": rocm_dev},
            ),
            inductor_meta=plain_meta,
            heuristic_type=HeuristicType.REDUCTION,
            triton_meta={"device": rocm_dev},
        )
        rocm_ws = _filter_reduction_configs(
            ROCmReductionHeuristic().get_configs(
                size_hints={"x": 4096, "r0_": 4096},
                inductor_meta=ws_only_meta,
                triton_meta={"device": rocm_dev},
            ),
            inductor_meta=ws_only_meta,
            heuristic_type=HeuristicType.REDUCTION,
            triton_meta={"device": rocm_dev},
        )
        self.assertIn(
            (64, 4, 4),
            [
                (c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps)
                for c in rocm_mutated
            ],
        )
        for unmutated in (rocm_plain, rocm_ws):
            self.assertIn(
                (64, 4, 8),
                [
                    (c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps)
                    for c in unmutated
                ],
            )

        # Every candidate from ReductionHeuristic / ROCmReductionHeuristic
        # (including shrunk tiles, < warp_size tiles, and tiled y-dim configs)
        # obeys the cap after _filter_reduction_configs when mutating a buffer.
        for heuristic, dev, hints in (
            (ROCmReductionHeuristic(), rocm_dev, {"x": 4096, "r0_": 4096}),
            (ROCmReductionHeuristic(), rocm_dev, {"x": 16, "r0_": 4}),
            (ROCmReductionHeuristic(), rocm_dev, {"x": 4, "r0_": 4}),
            (ReductionHeuristic(), cuda_dev, {"x": 16, "r0_": 4}),
            (ReductionHeuristic(), cuda_dev, {"x": 4, "r0_": 4}),
            (ReductionHeuristic(), cuda_dev, {"y": 4, "x": 4, "r0_": 2}),
        ):
            cfgs = _filter_reduction_configs(
                heuristic.get_configs(
                    size_hints=hints,
                    inductor_meta=mutated_meta,
                    triton_meta={"device": dev},
                ),
                inductor_meta=mutated_meta,
                heuristic_type=HeuristicType.REDUCTION,
                triton_meta={"device": dev},
            )
            self.assertTrue(cfgs)
            for cfg in cfgs:
                tile_numel = math.prod(
                    v for k, v in cfg.kwargs.items() if k.endswith("BLOCK")
                )
                self.assertGreaterEqual(cfg.num_warps, 1)
                if cfg.num_warps > 1:
                    self.assertLessEqual(cfg.num_warps * dev.warp_size, tile_numel)

        # Non-mutated tiled tiny reduction keeps its existing num_warps=2 on wave32.
        tiled_plain = triton_heuristics.reduction(
            size_hints={"y": 4, "x": 4, "r0_": 2},
            reduction_hint=ReductionHint.DEFAULT,
            inductor_meta=dict(plain_meta),
            triton_meta={"device": cuda_dev, "signature": {}},
            return_configs=True,
        )
        self.assertTrue(any(c.num_warps == 2 for c in tiled_plain))

        # strict_reduction_rblock caps num_warps via reduction() when mutating a buffer.
        strict_cfgs = triton_heuristics.reduction(
            size_hints={"x": 16, "r0_": 4096},
            reduction_hint=ReductionHint.INNER,
            inductor_meta={
                "strict_reduction_rblock": 16,
                "mutated_arg_names": ["in_out_ptr0"],
            },
            triton_meta={"device": cuda_dev, "signature": {}},
            return_configs=True,
        )
        self.assertTrue(strict_cfgs)
        for cfg in strict_cfgs:
            tile_numel = cfg.kwargs["XBLOCK"] * cfg.kwargs["R0_BLOCK"]
            self.assertGreaterEqual(cfg.num_warps, 1)
            if cfg.num_warps > 1:
                self.assertLessEqual(cfg.num_warps * cuda_dev.warp_size, tile_numel)

        # Split-scan kernels only allocate a ZERO_ON_CALL ws_ptr workspace and
        # raise R0_BLOCK to min_split_scan_rblock (256) after get_configs().
        # Verify workspace-only split-scan configs are untouched, and even with
        # a mutated buffer the cap runs after the min_split_scan_rblock raise.
        captured_scan = {}

        def _capture_scan(size_hints, configs, **kwargs):
            captured_scan["configs"] = configs
            return configs

        with patch.object(triton_heuristics, "cached_autotune", _capture_scan):
            ws_scan = triton_heuristics.split_scan(
                size_hints={"x": 1, "r0_": 4096},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta={"mutated_arg_names": ["ws_ptr"]},
                triton_meta={"device": cuda_dev, "signature": {}},
            )
            plain_scan = triton_heuristics.split_scan(
                size_hints={"x": 1, "r0_": 4096},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta={},
                triton_meta={"device": cuda_dev, "signature": {}},
            )
            self.assertEqual(
                [
                    (c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps)
                    for c in ws_scan
                ],
                [
                    (c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps)
                    for c in plain_scan
                ],
            )
            self.assertIn(8, [c.num_warps for c in ws_scan])

            # With an actual mutated buffer alongside ws_ptr, R0_BLOCK=256 on
            # warp32 still allows num_warps=8 (8*32 == 256), whereas a smaller
            # min_split_scan_rblock=64 caps num_warps to 2 (2*32 == 64).
            mut_scan_256 = triton_heuristics.split_scan(
                size_hints={"x": 1, "r0_": 4096},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta={"mutated_arg_names": ["in_out_ptr0", "ws_ptr"]},
                triton_meta={"device": cuda_dev, "signature": {}},
            )
            self.assertIn(8, [c.num_warps for c in mut_scan_256])

            mut_scan_64 = triton_heuristics.split_scan(
                size_hints={"x": 1, "r0_": 4096},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta={
                    "min_split_scan_rblock": 64,
                    "mutated_arg_names": ["in_out_ptr0", "ws_ptr"],
                },
                triton_meta={"device": cuda_dev, "signature": {}},
            )
            for cfg in mut_scan_64:
                tile_numel = cfg.kwargs["XBLOCK"] * cfg.kwargs["R0_BLOCK"]
                if cfg.num_warps > 1:
                    self.assertLessEqual(cfg.num_warps * cuda_dev.warp_size, tile_numel)

    def test_persistent_and_post_hoc_reduction_configs_cap_num_warps(self):
        """Cap num_warps on mutated persistent, cooperative, RSPLIT_SIZE, and dynamic RBLOCK configs."""
        from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
        from torch._inductor.runtime.triton_heuristics import _filter_reduction_configs

        cuda_dev = DeviceProperties(
            type="cuda",
            index=0,
            multi_processor_count=80,
            cc=80,
            major=8,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
            max_threads_per_block=1024,
            warp_size=32,
        )
        rocm_dev = DeviceProperties(
            type="hip",
            index=0,
            multi_processor_count=256,
            cc="gfx950",
            major=9,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
            max_threads_per_block=1024,
            warp_size=64,
        )

        # Persistent reductions with tiny r0_ cap num_warps when mutating a
        # buffer, and stay unchanged for plain or workspace-only configs.
        for heuristic, dev in (
            (ReductionHeuristic(), cuda_dev),
            (ROCmReductionHeuristic(), rocm_dev),
        ):
            for r0 in (1, 4, 8):
                meta = {"mutated_arg_names": ["in_out_ptr0"]}
                cfgs = _filter_reduction_configs(
                    heuristic.get_persistent_configs(
                        size_hints={"x": 4096, "r0_": r0},
                        reduction_hint=ReductionHint.DEFAULT,
                        inductor_meta=meta,
                        triton_meta={"device": dev},
                    ),
                    inductor_meta=meta,
                    heuristic_type=HeuristicType.PERSISTENT_REDUCTION,
                    size_hints={"x": 4096, "r0_": r0},
                    triton_meta={"device": dev},
                )
                self.assertTrue(cfgs)
                for cfg in cfgs:
                    tile_numel = cfg.kwargs["XBLOCK"] * r0
                    self.assertGreaterEqual(cfg.num_warps, 1)
                    if cfg.num_warps > 1:
                        self.assertLessEqual(cfg.num_warps * dev.warp_size, tile_numel)

        for meta in ({}, {"mutated_arg_names": ["ws_ptr"]}):
            plain_persistent = triton_heuristics.persistent_reduction(
                size_hints={"x": 4096, "r0_": 8},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta=dict(meta),
                triton_meta={"device": cuda_dev, "signature": {}},
                return_configs=True,
            )
            self.assertIn(
                (1, 2), [(c.kwargs["XBLOCK"], c.num_warps) for c in plain_persistent]
            )

        # _filter_reduction_configs(..., apply_rsplit=True) caps max_autotune /
        # row-group warps for mutated kernels and leaves plain kernels untouched.
        with patch(
            "torch._inductor.heuristics.registry.get_codegen_heuristic",
            return_value=ROCmReductionHeuristic(),
        ):
            rsplit_rocm = _filter_reduction_configs(
                [triton.Config({"XBLOCK": 1}, num_warps=4)],
                size_hints={"x": 1024, "r0_": 16},
                inductor_meta={
                    "RSPLIT_SIZE": 16,
                    "max_autotune": True,
                    "mutated_arg_names": ["in_out_ptr0"],
                },
                heuristic_type=HeuristicType.PERSISTENT_REDUCTION,
                apply_rsplit=True,
                triton_meta={"device": rocm_dev},
            )
            self.assertTrue(rsplit_rocm)
            for cfg in rsplit_rocm:
                self.assertEqual(cfg.kwargs["XBLOCK"], 4)
                self.assertEqual(cfg.num_warps, 1)

            rsplit_rocm_plain = _filter_reduction_configs(
                [triton.Config({"XBLOCK": 1}, num_warps=4)],
                size_hints={"x": 1024, "r0_": 16},
                inductor_meta={"RSPLIT_SIZE": 16, "max_autotune": True},
                heuristic_type=HeuristicType.PERSISTENT_REDUCTION,
                apply_rsplit=True,
                triton_meta={"device": rocm_dev},
            )
            self.assertIn(2, [c.num_warps for c in rsplit_rocm_plain])

        # cooperative_reduction caps persistent configs using rnumel // RSPLIT
        # only when a non-workspace buffer is mutated (ws_ptr alone is untouched).
        with patch.object(
            triton_heuristics,
            "cached_autotune",
            lambda size_hints, configs, **kwargs: configs,
        ):
            coop_ws = triton_heuristics.cooperative_reduction(
                size_hints={"x": 1, "r0_": 128},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta={
                    "persistent_reduction": True,
                    "mutated_arg_names": ["ws_ptr"],
                },
                triton_meta={"device": cuda_dev, "signature": {}},
                filename="test",
            )
            coop_mut = triton_heuristics.cooperative_reduction(
                size_hints={"x": 1, "r0_": 128},
                reduction_hint=ReductionHint.DEFAULT,
                inductor_meta={
                    "persistent_reduction": True,
                    "mutated_arg_names": ["in_out_ptr0", "ws_ptr"],
                },
                triton_meta={"device": cuda_dev, "signature": {}},
                filename="test",
            )
            self.assertTrue(coop_ws)
            self.assertTrue(coop_mut)
            self.assertTrue(any(c.num_warps > 1 for c in coop_ws))
            for cfg in coop_mut:
                tile_numel = cfg.kwargs["XBLOCK"] * (128 // cfg.kwargs["RSPLIT"])
                if cfg.num_warps > 1:
                    self.assertLessEqual(cfg.num_warps * cuda_dev.warp_size, tile_numel)

        # _iter_rblock_scale_candidates caps num_warps for non-workspace mutated kernels only.
        for dev, r0_init in ((cuda_dev, 128), (rocm_dev, 256)):
            for mutated_args, expected_warps in (
                (["in_out_ptr0"], 2),
                (["ws_ptr"], 4),
                ([], 4),
            ):
                autotuner = object.__new__(CachingAutotuner)
                autotuner.device_props = dev
                autotuner.size_hints = {"x": 65536, "r0_": r0_init}
                autotuner.inductor_meta = {}
                autotuner.mutated_arg_names = mutated_args
                autotuner._ensure_kernel_loaded = lambda: None
                autotuner.compile_results = [
                    types.SimpleNamespace(
                        config=triton.Config(
                            {"XBLOCK": 1, "R0_BLOCK": r0_init}, num_warps=4
                        ),
                        kernel=types.SimpleNamespace(n_regs=128),
                    )
                ]
                scaled = list(autotuner._iter_rblock_scale_candidates())
                self.assertEqual(len(scaled), 1)
                self.assertEqual(scaled[0].kwargs["R0_BLOCK"], r0_init // 2)
                self.assertEqual(scaled[0].num_warps, expected_warps)

        # compile_with_smaller_rblock caps num_warps for non-workspace mutated
        # single kernels and skips workspace-only / plain / suffixed combo kwargs.
        for mutated_args, cfg_kwargs, expected_warps in (
            (["in_out_ptr0"], {"XBLOCK": 1, "R0_BLOCK": 128}, 2),
            (["ws_ptr"], {"XBLOCK": 1, "R0_BLOCK": 128}, 4),
            ([], {"XBLOCK": 1, "R0_BLOCK": 128}, 4),
            (["in_out_ptr0"], {"XBLOCK_0": 1, "R0_BLOCK_0": 128}, 4),
        ):
            fallback = object.__new__(CachingAutotuner)
            fallback.heuristic_type = HeuristicType.REDUCTION
            fallback.deterministic_mode = False
            fallback.inductor_meta = {}
            fallback.mutated_arg_names = mutated_args
            fallback.device_props = cuda_dev
            fallback.coordesc_tuner = CoordescTuner(inductor_meta={})
            fallback.fn = types.SimpleNamespace(fn=object())
            fallback.compile_results = []
            fallback._ensure_kernel_loaded = lambda: None
            fallback._precompile_config = lambda cfg: types.SimpleNamespace(
                config=cfg, make_launcher=lambda: cfg
            )
            launcher = fallback.compile_with_smaller_rblock(
                triton.Config(cfg_kwargs, num_warps=4)
            )
            self.assertIsNotNone(launcher)
            self.assertEqual(launcher.num_warps, expected_warps)


@instantiate_parametrized_tests
class TestCompileWithSmallerRblock(TestCase):
    """When every config of a looped reduction runs out of a resource, such as
    tensor descriptor tiles staged in shared memory, the kernel is recompiled
    with its largest reduction block that can still shrink halved."""

    @staticmethod
    def _autotuner(
        inductor_meta=None,
        heuristic_type=HeuristicType.REDUCTION,
        max_rnumel=512,
        compile_error_above=None,
        launch_error=None,
    ):
        # A compiled config launches once its reduction blocks cover at most
        # max_rnumel elements and otherwise runs out of a resource; compiling
        # needs the kernel's function and raises OutOfResources while R0_BLOCK
        # exceeds compile_error_above. A launcher is represented by its config.
        from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner
        from torch._inductor.runtime.triton_compat import OutOfResources

        class FakeResult:
            def __init__(self, cfg):
                self.config = cfg

            def make_launcher(self):
                if launch_error is not None:
                    raise launch_error
                rblocks = [v for k, v in self.config.kwargs.items() if k[0] == "R"]
                if math.prod(rblocks) > max_rnumel:
                    raise torch.cuda.OutOfMemoryError("out of resource")
                return self.config

        def precompile(cfg):
            if autotuner.fn.fn is None:
                raise AssertionError("the kernel was not reloaded")
            if compile_error_above and cfg.kwargs["R0_BLOCK"] > compile_error_above:
                raise OutOfResources(1, 0, "shared memory")
            return FakeResult(cfg)

        inductor_meta = inductor_meta or {}
        autotuner = object.__new__(CachingAutotuner)
        autotuner.heuristic_type = heuristic_type
        autotuner.inductor_meta = inductor_meta
        autotuner.mutated_arg_names = inductor_meta.get("mutated_arg_names", [])
        autotuner.deterministic_mode = inductor_meta.get("deterministic", False)
        autotuner.coordesc_tuner = CoordescTuner(inductor_meta=inductor_meta)
        autotuner.fn = types.SimpleNamespace(fn=object())
        autotuner.compile_results = []
        autotuner._precompile_config = MagicMock(side_effect=precompile)
        return autotuner

    @staticmethod
    def _config(**rblocks):
        return triton.Config(
            {"XBLOCK": 32, **(rblocks or {"R0_BLOCK": 1024})}, num_warps=8, num_stages=1
        )

    @staticmethod
    def _compiled_rblocks(autotuner):
        return [
            call.args[0].kwargs["R0_BLOCK"]
            for call in autotuner._precompile_config.call_args_list
        ]

    @parametrize("max_rnumel,compiled", [(512, [512]), (128, [512, 256, 128])])
    def test_halves_rblock_until_launch_succeeds(self, max_rnumel, compiled):
        autotuner = self._autotuner(max_rnumel=max_rnumel)
        config = self._config()
        launcher = autotuner.compile_with_smaller_rblock(config)
        self.assertEqual(launcher.kwargs, {"XBLOCK": 32, "R0_BLOCK": max_rnumel})
        self.assertEqual(launcher.num_warps, 8)
        self.assertEqual(self._compiled_rblocks(autotuner), compiled)
        self.assertEqual([r.config for r in autotuner.compile_results], [launcher])
        self.assertEqual(config.kwargs["R0_BLOCK"], 1024)

    @parametrize(
        "inductor_meta,compiled",
        [
            (
                {"uses_tma": True, "tma_min_block_sizes": {"R0_BLOCK": 256}},
                [512, 256],
            ),
            ({"min_rblock": 512}, [512]),
        ],
    )
    def test_stops_at_minimum_rblock(self, inductor_meta, compiled):
        autotuner = self._autotuner(inductor_meta, max_rnumel=128)
        self.assertIsNone(autotuner.compile_with_smaller_rblock(self._config()))
        self.assertEqual(self._compiled_rblocks(autotuner), compiled)

    @parametrize(
        "inductor_meta,rblocks,expected",
        [
            ({}, {"R0_BLOCK": 1024, "R1_BLOCK": 64}, {"R0_BLOCK": 512, "R1_BLOCK": 64}),
            ({}, {"R0_BLOCK": 64, "R1_BLOCK": 1024}, {"R0_BLOCK": 64, "R1_BLOCK": 512}),
            # R0_BLOCK is at its minimum, so R1_BLOCK is halved instead.
            (
                {"uses_tma": True, "tma_min_block_sizes": {"R0_BLOCK": 256}},
                {"R0_BLOCK": 256, "R1_BLOCK": 64},
                {"R0_BLOCK": 256, "R1_BLOCK": 32},
            ),
        ],
    )
    def test_halves_largest_rblock_that_can_shrink(
        self, inductor_meta, rblocks, expected
    ):
        max_rnumel = math.prod(expected.values())
        autotuner = self._autotuner(inductor_meta, max_rnumel=max_rnumel)
        launcher = autotuner.compile_with_smaller_rblock(self._config(**rblocks))
        self.assertEqual(launcher.kwargs, {"XBLOCK": 32, **expected})

    def test_compile_out_of_resources_keeps_halving(self):
        autotuner = self._autotuner(max_rnumel=256, compile_error_above=256)
        launcher = autotuner.compile_with_smaller_rblock(self._config())
        self.assertEqual(launcher.kwargs["R0_BLOCK"], 256)
        self.assertEqual(self._compiled_rblocks(autotuner), [512, 256])

    def test_other_launch_error_stops_retry(self):
        from torch._inductor.runtime.triton_compat import PTXASError

        autotuner = self._autotuner(launch_error=PTXASError("ptxas failed"))
        self.assertIsNone(autotuner.compile_with_smaller_rblock(self._config()))
        self.assertEqual(self._compiled_rblocks(autotuner), [512])

    @parametrize(
        "heuristic_type,inductor_meta",
        [
            (HeuristicType.PERSISTENT_REDUCTION, {}),
            (HeuristicType.REDUCTION, {"strict_reduction_rblock": 1024}),
            (HeuristicType.REDUCTION, {"deterministic": True}),
        ],
    )
    def test_skipped_when_rblock_is_fixed(self, heuristic_type, inductor_meta):
        autotuner = self._autotuner(inductor_meta, heuristic_type)
        self.assertIsNone(autotuner.compile_with_smaller_rblock(self._config()))
        autotuner._precompile_config.assert_not_called()

    def test_reloads_kernel_compiled_in_worker(self):
        # A worker process drops the kernel's function before handing it back.
        autotuner = self._autotuner()
        reloaded = types.SimpleNamespace(fn=types.SimpleNamespace(fn=object()))
        autotuner.fn = types.SimpleNamespace(fn=None)
        autotuner._reload_kernel = lambda: reloaded
        self.assertIsNotNone(autotuner.compile_with_smaller_rblock(self._config()))
        self.assertIs(autotuner.fn, reloaded.fn)

    def test_skipped_for_frozen_kernel(self):
        # Precompile serving freezes kernels without a way to reload them.
        autotuner = self._autotuner()
        autotuner.fn = types.SimpleNamespace(fn=None)
        autotuner._reload_kernel = None
        self.assertIsNone(autotuner.compile_with_smaller_rblock(self._config()))
        autotuner._precompile_config.assert_not_called()

    def test_skipped_when_compilation_is_forbidden(self):
        autotuner = self._autotuner()
        with torch.compiler.precompile.no_compilation():
            self.assertIsNone(autotuner.compile_with_smaller_rblock(self._config()))
        autotuner._precompile_config.assert_not_called()

    def test_make_launchers_retries_with_smaller_rblock(self):
        # No config launches and there is no pipelining to disable, so
        # _make_launchers falls back to halving the reduction block.
        autotuner = self._autotuner(max_rnumel=512)
        config = self._config()
        autotuner.compile_results = [autotuner._precompile_config.side_effect(config)]
        autotuner.launchers = []
        autotuner.device_props = types.SimpleNamespace(type="cuda", index=0)
        autotuner.get_device_interface = MagicMock()
        with patch(
            "torch._dynamo.device_interface.DeviceGuard",
            return_value=contextlib.nullcontext(),
        ):
            autotuner._make_launchers()
        (launcher,) = autotuner.launchers
        self.assertEqual(launcher.kwargs["R0_BLOCK"], 512)
        self.assertEqual([r.config for r in autotuner.compile_results], [launcher])


class TestMakeLaunchersMemory(TestCase):
    def test_failed_config_exception_not_retained(self):
        """Regression (D107597017 / PR #184285): CachingAutotuner._make_launchers
        must not retain the failed-config build exception past its return. That
        exception's traceback pins its frame chain -- and via those frames' f_back
        the benchmarking callers up to do_bench, whose 256MB Triton L2-flush buffer
        then leaks one-per-autotuned-kernel until cyclic GC (which never runs under
        gc.disable(), as APS training does). Pure reference-cycle check, no GPU: a
        sentinel standing in for the L2 buffer, held only by a frame that calls
        _make_launchers, must be freed by refcount once _make_launchers returns.
        """
        import contextlib
        import gc
        import types
        import weakref

        class _Result:
            config = types.SimpleNamespace(num_stages=1, kwargs={})

        results = [_Result(), _Result()]

        def fake_make_launcher(result):
            # First config builds; the last fails, returning a live exception whose
            # traceback references this call stack -- as the real _make_launcher does
            # for OutOfResources / OutOfMemoryError.
            if result is results[0]:
                return object(), None
            try:
                raise RuntimeError("out of resource (test)")
            except RuntimeError as e:
                return None, e

        fake_self = types.SimpleNamespace(
            launchers=[],
            compile_results=results,
            triton_meta={"device": 0},
            device_props=types.SimpleNamespace(type="cuda", index=0),
            inductor_meta={},
            get_device_interface=lambda: None,
            _make_launcher=fake_make_launcher,
        )

        class _Sentinel:
            pass

        def run():
            l2_buffer = _Sentinel()  # stands in for do_bench's L2-flush buffer
            ref = weakref.ref(l2_buffer)
            with patch(
                "torch._dynamo.device_interface.DeviceGuard",
                lambda *args, **kwargs: contextlib.nullcontext(),
            ):
                CachingAutotuner._make_launchers(fake_self)
            return ref

        gc.disable()
        try:
            ref = run()
            self.assertIsNone(
                ref(),
                "_make_launchers retained the failed-config exception; its traceback "
                "pins caller frames (do_bench's L2-flush buffer) until cyclic GC.",
            )
        finally:
            gc.enable()

        self.assertEqual(len(fake_self.launchers), 1)


class TestROCmReductionHeuristic(TestCase):
    @staticmethod
    def _hip_device():
        return DeviceProperties(
            type="hip",
            index=0,
            multi_processor_count=256,
            cc="gfx950",
            major=9,
            regs_per_multiprocessor=65536,
            max_threads_per_multi_processor=2048,
            max_threads_per_block=1024,
            warp_size=64,
        )

    def _outer(self, x, r, num_load=1):
        from torch._inductor.heuristics.triton_codegen.reduction import (
            ROCmReductionHeuristic,
        )
        from torch._inductor.runtime.hints import ReductionHint

        cfgs = ROCmReductionHeuristic().get_configs(
            size_hints={"x": x, "r0_": r},
            inductor_meta={
                "reduction_hint": ReductionHint.OUTER,
                "num_load": num_load,
            },
            triton_meta={"device": self._hip_device()},
        )
        self.assertEqual(len(cfgs), 1)
        c = cfgs[0]
        return c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps

    def test_outer_config(self):
        # single-load, large x: wide x / short r tile
        self.assertEqual(self._outer(1048576, 2048), (512, 8, 2))
        # single-load, mid-size x: too few programs at 512 wide, keep XBLOCK=64
        self.assertEqual(self._outer(16384, 256), (64, 8, 4))
        self.assertEqual(self._outer(524288, 2048), (64, 8, 4))
        # small x: shrink XBLOCK to keep >= 256 programs, grow RBLOCK
        self.assertEqual(self._outer(2048, 256), (8, 256, 8))
        self.assertEqual(self._outer(256, 4096), (1, 2048, 8))
        # multi-load: tile scales down with the number of loads
        self.assertEqual(self._outer(1048576, 2048, num_load=2), (64, 32, 4))
        self.assertEqual(self._outer(1048576, 2048, num_load=5), (64, 8, 4))

    def test_persistent_inner_many_loads(self):
        from torch._inductor.heuristics.triton_codegen.reduction import (
            ROCmReductionHeuristic,
        )
        from torch._inductor.runtime.hints import ReductionHint

        def cfg(num_load):
            cfgs = ROCmReductionHeuristic().get_persistent_configs(
                size_hints={"x": 8388608, "r0_": 256},
                reduction_hint=ReductionHint.INNER,
                inductor_meta={"num_load": num_load},
                triton_meta={"device": self._hip_device()},
            )
            return [(c.kwargs["XBLOCK"], c.num_warps) for c in cfgs]

        # many loads: default plus one row per program with two warps, autotuned
        self.assertEqual(cfg(11), cfg(4) + [(1, 2)])
        self.assertEqual(len(cfg(4)), 1)

    @unittest.skipIf(not (torch.version.hip and HAS_GPU_AND_TRITON), "ROCm only")
    def test_column_sum_dynamic_matches_eager(self):
        for dtype in (torch.bfloat16, torch.float32):
            for m in (1000, 65537, 1048573):
                x = torch.randn(m, 256, device=GPU_TYPE, dtype=dtype)
                y = torch.randn(m, 256, device=GPU_TYPE, dtype=dtype)
                fn = torch.compile(
                    lambda a, b: ((a.float() * b.float()).sum(0), a.float().sum(0)),
                    dynamic=True,
                )
                ref = (
                    (x.double() * y.double()).sum(0).float(),
                    x.double().sum(0).float(),
                )
                # fp32 accumulation over up to 1M rows: reorder error ~1e-6 of sqrt(m)
                torch.testing.assert_close(fn(x, y), ref, rtol=1e-3, atol=1e-2)


if __name__ == "__main__":
    if IS_LINUX or IS_WINDOWS:
        run_tests()
