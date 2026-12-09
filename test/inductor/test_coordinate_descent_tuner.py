# Owner(s): ["module: inductor"]

import sys
import unittest
from unittest import mock

import torch
from torch._inductor.runtime import triton_heuristics
from torch._inductor.runtime.hints import (
    native_matmul_block_numel,
    native_matmul_persistent_rblock,
    TRITON_MAX_BLOCK,
    TRITON_MAX_TENSOR_NUMEL,
)
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


try:
    import triton  # @manual
except ImportError:
    if __name__ == "__main__":
        sys.exit(0)
    raise unittest.SkipTest("requires triton")  # noqa: B904

from torch._inductor import config
from torch._inductor.runtime.coordinate_descent_tuner import CoordescTuner


config.benchmark_kernel = True
config.coordinate_descent_tuning = True

orig_compare_config = CoordescTuner.compare_config


def mock_compare_config_prefer_larger_XBLOCK(
    self, func, candidate_config, best_config, best_timing
):
    """
    self is the CoordescTuner object
    """
    if "XBLOCK" in candidate_config.kwargs:
        if "XBLOCK" not in best_config.kwargs:
            raise AssertionError
        if candidate_config.kwargs["XBLOCK"] < best_config.kwargs["XBLOCK"]:
            func(candidate_config)  # run func so the launcher will be created
            return False, best_timing * 1.1
        elif candidate_config.kwargs["XBLOCK"] > best_config.kwargs["XBLOCK"]:
            func(candidate_config)
            return True, best_timing * 0.9

    return orig_compare_config(self, func, candidate_config, best_config, best_timing)


@instantiate_parametrized_tests
class TestCoordinateDescentTuner(TestCase):
    @parametrize(
        "max_tiles,expected",
        [
            (1, ["XBLOCK", "R0_BLOCK"]),
            (2, ["XBLOCK", "YBLOCK", "R0_BLOCK", "R1_BLOCK"]),
            (3, ["XBLOCK", "YBLOCK", "Z0_BLOCK", "R0_BLOCK", "R1_BLOCK", "R2_BLOCK"]),
            (
                None,
                ["XBLOCK", "YBLOCK", "Z0_BLOCK", "R0_BLOCK", "R1_BLOCK", "R2_BLOCK"],
            ),
            (
                4,
                [
                    "XBLOCK",
                    "YBLOCK",
                    "Z0_BLOCK",
                    "Z1_BLOCK",
                    "R0_BLOCK",
                    "R1_BLOCK",
                    "R2_BLOCK",
                    "R3_BLOCK",
                ],
            ),
            (
                5,
                [
                    "XBLOCK",
                    "YBLOCK",
                    "Z0_BLOCK",
                    "Z1_BLOCK",
                    "Z2_BLOCK",
                    "R0_BLOCK",
                    "R1_BLOCK",
                    "R2_BLOCK",
                    "R3_BLOCK",
                    "R4_BLOCK",
                ],
            ),
        ],
    )
    def test_tunable_fields_follow_max_tiles(self, max_tiles, expected):
        with config.patch({"triton.max_tiles": max_tiles}):
            self.assertEqual(
                CoordescTuner().tunable_fields,
                expected + ["BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps"],
            )

    @config.patch("triton.max_tiles", 1)
    def test_tunable_fields_use_size_hints(self):
        self.assertEqual(
            CoordescTuner(size_hints={"z10_": 32, "x": 64, "r10_": 128}).tunable_fields,
            [
                "XBLOCK",
                "Z10_BLOCK",
                "R10_BLOCK",
                "BLOCK_M",
                "BLOCK_N",
                "BLOCK_K",
                "num_warps",
            ],
        )

    @parametrize("axis", ["y", "z0_", "z1_"])
    def test_nd_grid_overflow_neighbors(self, axis):
        hints = {"x": 16, "y": 1, "z0_": 1, "z1_": 1}
        hints[axis] = 65536 if axis == "y" else 65534
        if axis != "y":
            hints["z1_" if axis == "z0_" else "z0_"] = 2
        tuner = CoordescTuner(size_hints=hints)
        blocks = {f"{p.upper()}BLOCK": 1 for p in hints}
        blocks[f"{axis.upper()}BLOCK"] = 2
        baseline = triton.Config(blocks)
        self.assertTrue(tuner.is_valid_config(baseline))
        neighbors = tuner.get_neighbour_configs(baseline, f"{axis.upper()}BLOCK")
        self.assertEqual([c.kwargs[f"{axis.upper()}BLOCK"] for c in neighbors], [4])
        invalid = triton.Config({**blocks, f"{axis.upper()}BLOCK": 1})
        self.assertFalse(tuner.is_valid_config(invalid))
        hints[axis] = 65535 if axis == "y" else 32767
        self.assertTrue(tuner.is_valid_config(invalid))

    @parametrize("axis", ["y", "z0_"])
    def test_3d_rounded_size_hint_keeps_tuning_neighbors(self, axis):
        hints = {"x": 64, "y": 8, "z0_": 8, axis: 1 << 26}
        baseline = triton.Config(
            {"XBLOCK": 16, "YBLOCK": 8, "Z0_BLOCK": 8, f"{axis.upper()}BLOCK": 1024}
        )
        tuner = CoordescTuner(size_hints=hints)
        self.assertTrue(tuner.is_valid_config(baseline))
        neighbors = tuner.get_neighbour_configs(baseline, "XBLOCK")
        self.assertCountEqual([c.kwargs["XBLOCK"] for c in neighbors], [8, 32])

    def test_dynamic_xnumel_config_max(self):
        def config_max(size_hints, **inductor_meta):
            tuner = CoordescTuner(size_hints=size_hints, inductor_meta=inductor_meta)
            return tuner.get_config_max("x")

        # Only a 1D kernel with a dynamic xnumel lets XBLOCK grow past the hint,
        # up to the xnumel's upper bound.
        self.assertEqual(config_max({"x": 64}, dynamic_xnumel=False), 64)
        self.assertEqual(
            config_max({"x": 64}, dynamic_xnumel=True), TRITON_MAX_BLOCK["X"]
        )
        self.assertEqual(
            config_max({"x": 64}, dynamic_xnumel=True, xnumel_upper_bound=200), 256
        )
        self.assertEqual(config_max({"x": 64, "y": 64}, dynamic_xnumel=True), 64)
        # Missing "x" size hint must fall back to max_block rather than crashing.
        self.assertEqual(
            config_max({"r0_": 64}, dynamic_xnumel=True), TRITON_MAX_BLOCK["X"]
        )

    def test_y_grid_overflow_without_z(self):
        tuner = CoordescTuner(size_hints={"x": 16, "y": 65536})
        self.assertTrue(
            tuner.is_valid_config(triton.Config({"XBLOCK": 1, "YBLOCK": 1}))
        )

    def test_abs_function(self):
        """
        The benchmark result is simply abs(XBLOCK - 15)
        """
        tuner = CoordescTuner()
        baseline_config = triton.Config({"XBLOCK": 1}, num_warps=8, num_stages=1)

        def func(config):
            return abs(config.kwargs["XBLOCK"] - 15)

        best_config = tuner.autotune(func, baseline_config)
        self.assertTrue(best_config.kwargs.get("XBLOCK") == 16, str(best_config))

    def test_reduction_blocks(self):
        tuner = CoordescTuner()
        for reduction_dim in range(3):
            block = f"R{reduction_dim}_BLOCK"
            with self.subTest(block=block):
                baseline_config = triton.Config({block: 1}, num_warps=8, num_stages=1)

                def func(config, block=block):
                    return abs(config.kwargs[block] - 15)

                best_config = tuner.autotune(func, baseline_config)
                self.assertEqual(best_config.kwargs[block], 16)

    def test_no_neighbors(self):
        """
        Test the case that there is no available neighbor values for a field.
        """

        # size hint for x being 1 limits the max XBLOCK we try to be 1
        tuner = CoordescTuner(size_hints={"x": 1})
        baseline_config = triton.Config({"XBLOCK": 1}, num_warps=8, num_stages=1)

        def func(config):
            return abs(config.kwargs["XBLOCK"] - 15)

        best_config = tuner.autotune(func, baseline_config)
        self.assertTrue(best_config.kwargs.get("XBLOCK") == 1, str(best_config))

    def test_negative_timings_terminate(self):
        # On Windows ROCm the GPU timer can report a negative time. Every config
        # here "takes" the same -0.01 ms. With a negative baseline, `test < baseline *
        # (1 - threshold)` used to accept an equal timing as an improvement, so the
        # tuner kept moving between neighbour configs and never stopped. The search
        # must terminate and keep the baseline, since no config is actually faster.
        tuner = CoordescTuner(size_hints={"x": 2**20})
        baseline_config = triton.Config({"XBLOCK": 16}, num_warps=4, num_stages=1)
        # Bound the comparisons so that a cycling search fails instead of hanging.
        has_improvement = CoordescTuner.has_improvement
        calls = 0

        def bounded_has_improvement(baseline, test):
            nonlocal calls
            calls += 1
            if calls > 1000:
                raise AssertionError("coordinate descent did not terminate")
            return has_improvement(baseline, test)

        with mock.patch.object(
            CoordescTuner, "has_improvement", staticmethod(bounded_has_improvement)
        ):
            best_config = tuner.autotune(lambda config: -0.01, baseline_config)
        self.assertEqual(best_config.kwargs["XBLOCK"], 16)

    def test_get_neighbour_values(self):
        tuner = CoordescTuner()

        neighbours = tuner.get_neighbour_values("num_stages", 2, radius=2)
        self.assertEqual(set(neighbours), {1, 3, 4})
        neighbours = tuner.get_neighbour_values("num_warps", 2, radius=2)
        self.assertEqual(set(neighbours), {1, 4, 8})

    def test_persistent_reduction(self):
        def f(x):
            return x / x.sum(dim=-1, keepdim=True)

        with mock.patch.object(
            CoordescTuner, "compare_config", mock_compare_config_prefer_larger_XBLOCK
        ):
            x = torch.ones(2, 256).to(GPU_TYPE)
            expected = f(x)
            # the first call get correct result when cache miss. Don't know why yet
            _ = torch.compile(f)(x)
            actual = torch.compile(f)(x)
            self.assertTrue(
                torch.allclose(expected, actual, atol=1e-4, rtol=1e-4),
                lambda msg: f"{msg}\nExpected:\n{expected}\nActual:\n{actual}",
            )

    def test_value_too_large(self):
        # Simulate a reduction
        size_hints = {"x": 2**20, "y": 2**20}

        tuner = CoordescTuner(size_hints=size_hints)

        max_block = TRITON_MAX_BLOCK
        self.assertFalse(tuner.value_too_large("XBLOCK", max_block["X"]))
        self.assertTrue(tuner.value_too_large("XBLOCK", max_block["X"] * 2))
        for prefix in ("R0_", "R1_", "R2_"):
            with self.subTest(prefix=prefix):
                block = f"{prefix}BLOCK"
                self.assertFalse(tuner.value_too_large(block, max_block[prefix]))
                self.assertTrue(tuner.value_too_large(block, max_block[prefix] * 2))

    def test_native_matmul_block_numel_limit(self):
        tuner = CoordescTuner(is_native_matmul=True)

        valid_config = triton.Config(
            {"YBLOCK": 128, "XBLOCK": 128, "R0_BLOCK": 64},
            num_warps=8,
            num_stages=1,
        )
        self.assertTrue(tuner.is_valid_config(valid_config))

        invalid_configs = [
            {"YBLOCK": 128, "XBLOCK": 256, "R0_BLOCK": 64},
            {"YBLOCK": 256, "XBLOCK": 128, "R0_BLOCK": 64},
            {"YBLOCK": 128, "XBLOCK": 128, "R0_BLOCK": 128},
        ]
        for kwargs in invalid_configs:
            self.assertFalse(
                tuner.is_valid_config(triton.Config(kwargs, num_warps=8, num_stages=1))
            )

        regular_tuner = CoordescTuner(is_native_matmul=False)
        self.assertTrue(
            regular_tuner.is_valid_config(
                triton.Config(invalid_configs[0], num_warps=8, num_stages=1)
            )
        )

    def test_native_matmul_rejects_invalid_neighbours(self):
        tuner = CoordescTuner(
            is_native_matmul=True,
            size_hints={"x": 16384, "y": 2048, "r0_": 2048},
        )
        baseline = triton.Config(
            {"YBLOCK": 128, "XBLOCK": 128, "R0_BLOCK": 64},
            num_warps=8,
            num_stages=1,
        )

        for field in ("XBLOCK", "YBLOCK", "R0_BLOCK"):
            for cfg in tuner.get_neighbour_configs(baseline, field):
                self.assertLessEqual(
                    native_matmul_block_numel(cfg.kwargs),
                    TRITON_MAX_TENSOR_NUMEL,
                )

    def test_native_matmul_persistent_uses_rblock_hint_for_limit(self):
        tuner = CoordescTuner(
            is_native_matmul=True,
            size_hints={"x": 16384, "y": 2048, "r0_": 2048},
        )

        valid_config = triton.Config(
            {"YBLOCK": 32, "XBLOCK": 16},
            num_warps=8,
            num_stages=1,
        )
        self.assertTrue(tuner.is_valid_config(valid_config))

        invalid_config = triton.Config(
            {"YBLOCK": 32, "XBLOCK": 32},
            num_warps=8,
            num_stages=1,
        )
        self.assertFalse(tuner.is_valid_config(invalid_config))

        neighbours = tuner.get_neighbour_configs(valid_config, "XBLOCK")
        self.assertNotIn(32, [cfg.kwargs["XBLOCK"] for cfg in neighbours])

    def test_native_matmul_persistent_uses_min_rblock_for_limit(self):
        size_hints = {"x": 4096, "y": 4096, "r0_": 1}
        tuner = CoordescTuner(
            is_native_matmul=True,
            size_hints=size_hints,
        )
        r0_block = native_matmul_persistent_rblock(size_hints["r0_"])

        baseline = triton.Config(
            {"YBLOCK": 256, "XBLOCK": 256},
            num_warps=8,
            num_stages=1,
        )
        self.assertEqual(
            native_matmul_block_numel(baseline.kwargs, r0_block=r0_block),
            TRITON_MAX_TENSOR_NUMEL,
        )
        self.assertTrue(tuner.is_valid_config(baseline))

        invalid_config = triton.Config(
            {"YBLOCK": 256, "XBLOCK": 512},
            num_warps=8,
            num_stages=1,
        )
        self.assertFalse(tuner.is_valid_config(invalid_config))

        neighbours = tuner.get_neighbour_configs(baseline, "XBLOCK")
        self.assertNotIn(512, [cfg.kwargs["XBLOCK"] for cfg in neighbours])

    def test_mix_order_reduction_rejects_incompatible_xblock(self):
        tuner = CoordescTuner(
            is_mix_order_reduction=True,
            size_hints={"x": 40961, "r0_": 129},
        )
        config = triton.Config(
            {"XBLOCK": 1, "RSPLIT_SIZE": 17, "NUM_STAGES": 1},
            num_warps=1,
            num_stages=1,
        )

        neighbours = tuner.get_neighbour_configs(config, "XBLOCK")
        self.assertEqual(neighbours, [])

    @parametrize(
        "rnumel,inductor_meta,xblock,rsplit_size,num_stages,accepted",
        (
            (129, {}, 3, 18, 1, False),
            (129, {}, 32, 64, 1, False),
            (129, {}, 2, 18, 4, False),
            (129, {"mix_order_reduction_allow_multi_stages": False}, 2, 18, 2, False),
            (129, {"uses_device_tma": True}, 2, 18, 2, False),
            (16384, {}, 2, 18, 3, False),
            (129, {}, 2, 18, 3, True),
            (16384, {}, 2, 18, 2, True),
        ),
    )
    def test_mix_order_reduction_validates_config(
        self, rnumel, inductor_meta, xblock, rsplit_size, num_stages, accepted
    ):
        tuner = CoordescTuner(
            is_mix_order_reduction=True,
            size_hints={"x": 40961, "r0_": rnumel},
            inductor_meta=inductor_meta,
        )
        candidate = triton.Config(
            {
                "XBLOCK": xblock,
                "RSPLIT_SIZE": rsplit_size,
                "NUM_STAGES": num_stages,
            },
            num_warps=1,
            num_stages=1,
        )

        self.assertEqual(tuner.is_valid_config(candidate), accepted)

    def test_native_matmul_persistent_uses_meta_rblock_for_limit(self):
        size_hints = {"x": 4096, "y": 4096, "r0_": 64}
        effective_rblock = 1024
        tuner = CoordescTuner(
            is_native_matmul=True,
            size_hints=size_hints,
            inductor_meta={"native_matmul_persistent_rblock": effective_rblock},
        )

        baseline = triton.Config(
            {"YBLOCK": 32, "XBLOCK": 32},
            num_warps=8,
            num_stages=1,
        )
        self.assertEqual(
            native_matmul_block_numel(baseline.kwargs, r0_block=effective_rblock),
            TRITON_MAX_TENSOR_NUMEL,
        )
        self.assertTrue(tuner.is_valid_config(baseline))

        invalid_config = triton.Config(
            {"YBLOCK": 64, "XBLOCK": 32},
            num_warps=8,
            num_stages=1,
        )
        self.assertLessEqual(
            native_matmul_block_numel(
                invalid_config.kwargs,
                r0_block=native_matmul_persistent_rblock(size_hints["r0_"]),
            ),
            TRITON_MAX_TENSOR_NUMEL,
        )
        self.assertGreater(
            native_matmul_block_numel(invalid_config.kwargs, r0_block=effective_rblock),
            TRITON_MAX_TENSOR_NUMEL,
        )
        self.assertFalse(tuner.is_valid_config(invalid_config))

        neighbours = tuner.get_neighbour_configs(baseline, "YBLOCK")
        self.assertNotIn(64, [cfg.kwargs["YBLOCK"] for cfg in neighbours])

    def test_combo_tunable_fields_flow_into_tunable_fields(self):
        """``inductor_meta["combo_coordesc_field_order"]`` must be
        prepended to ``tunable_fields`` so combo-kernel per-subkernel
        block fields are visible from the moment the tuner is
        constructed (not only after ``autotune`` is called)."""
        tuner = CoordescTuner(
            inductor_meta={
                "combo_coordesc_field_order": [
                    "XBLOCK_0",
                    "YBLOCK_0",
                    "XBLOCK_1",
                ],
            }
        )
        fields = tuner.tunable_fields
        # Combo fields appear in order, ahead of the base fields.
        self.assertEqual(fields[:3], ["XBLOCK_0", "YBLOCK_0", "XBLOCK_1"])
        self.assertIn("XBLOCK", fields)

    def test_combo_all_directions_search_is_bounded(self):
        fields = [f"XBLOCK_{i}" for i in range(7)]
        tuner = CoordescTuner(inductor_meta={"combo_coordesc_field_order": fields})
        baseline = triton.Config(
            dict.fromkeys(fields, 2),
            num_warps=4,
            num_stages=1,
        )

        self.assertEqual(tuner.get_all_tuning_directions(baseline), [])

    def test_value_too_large_combo_field_limits(self):
        tuner = CoordescTuner(
            size_hints={"x": 2**20, "r0_": 2**20},
            inductor_meta={
                "combo_coordesc_field_limits": {
                    "XBLOCK_0": 64,
                    "XBLOCK_1": 256,
                    "R0_BLOCK_1": 128,
                },
                "combo_coordesc_field_minimums": {
                    "XBLOCK_0": 4,
                    "XBLOCK_1": 8,
                    "R0_BLOCK_1": 16,
                },
            },
        )

        self.assertTrue(tuner.value_too_small("XBLOCK_0", 2))
        self.assertFalse(tuner.value_too_small("XBLOCK_0", 4))
        self.assertTrue(tuner.value_too_small("XBLOCK_1", 4))
        self.assertFalse(tuner.value_too_small("XBLOCK_1", 8))
        self.assertTrue(tuner.value_too_small("R0_BLOCK_1", 8))
        self.assertFalse(tuner.value_too_small("R0_BLOCK_1", 16))
        self.assertFalse(tuner.value_too_large("XBLOCK_0", 64))
        self.assertTrue(tuner.value_too_large("XBLOCK_0", 128))
        self.assertFalse(tuner.value_too_large("XBLOCK_1", 256))
        self.assertTrue(tuner.value_too_large("XBLOCK_1", 512))
        self.assertFalse(tuner.value_too_large("R0_BLOCK_1", 128))
        self.assertTrue(tuner.value_too_large("R0_BLOCK_1", 256))

    def test_value_limits_from_inductor_meta(self):
        tuner = CoordescTuner(
            size_hints={"x": 1024, "r0_": 1024},
            inductor_meta={
                "min_xblock": 16,
                "min_rblock": 64,
                "tma_min_block_sizes": {"XBLOCK": 4},
            },
        )

        self.assertTrue(tuner.value_too_small("XBLOCK", 8))
        self.assertFalse(tuner.value_too_small("XBLOCK", 16))
        self.assertTrue(tuner.value_too_small("R0_BLOCK", 32))
        self.assertFalse(tuner.value_too_small("R0_BLOCK", 64))
        self.assertEqual(tuner.get_neighbour_values("XBLOCK", 16), [32])
        self.assertEqual(tuner.get_neighbour_values("R0_BLOCK", 64), [128])

    def test_tma_minimum_block_sizes(self):
        tuner = CoordescTuner(
            inductor_meta={
                "uses_tma": True,
                "tma_min_block_sizes": {
                    "XBLOCK": 4,
                    "R0_BLOCK": 16,
                },
            }
        )

        self.assertTrue(tuner.value_too_small("XBLOCK", 2))
        self.assertFalse(tuner.value_too_small("XBLOCK", 4))
        self.assertTrue(tuner.value_too_small("R0_BLOCK", 8))
        self.assertFalse(tuner.value_too_small("R0_BLOCK", 16))

        stale_tma = CoordescTuner(inductor_meta={"tma_min_block_sizes": {"XBLOCK": 4}})
        self.assertFalse(stale_tma.value_too_small("XBLOCK", 2))

    def test_combo_metadata_orders_larger_subkernels_first_for_coordesc(self):
        def make_configs(xblock, yblock):
            return [
                triton.Config(
                    {"XBLOCK": xblock, "YBLOCK": yblock},
                    num_warps=4,
                    num_stages=1,
                )
            ]

        inductor_meta = {
            "combo_grid_meta": {
                "num_kernels": 3,
                "heuristic_0": "pointwise",
                "heuristic_1": "pointwise",
                "heuristic_2": "pointwise",
                "size_hints_0": {"x": 64, "y": 64},
                "size_hints_1": {"x": 256, "y": 256},
                "size_hints_2": {"x": 128, "y": 16},
                "tile_hint_0": "TileHint.SQUARE",
                "tile_hint_1": "TileHint.SQUARE",
                "tile_hint_2": "TileHint.SQUARE",
                "no_x_dim_0": False,
                "no_x_dim_1": False,
                "no_x_dim_2": False,
            }
        }

        configs_by_size = {
            (64, 64): make_configs(64, 32),
            (256, 256): make_configs(256, 64),
            (128, 16): make_configs(128, 16),
        }

        def pointwise_side_effect(size_hints, *args, **kwargs):
            return configs_by_size[(size_hints["x"], size_hints["y"])]

        with mock.patch.object(
            triton_heuristics,
            "pointwise",
            side_effect=pointwise_side_effect,
        ):
            configs = triton_heuristics._handle_combo_kernel_per_subkernel_blocks(
                {"x": 256, "y": 256},
                inductor_meta,
                triton_meta={},
            )

        self.assertIsNotNone(configs)
        self.assertEqual(
            inductor_meta["combo_coordesc_field_order"],
            [
                "XBLOCK_1",
                "YBLOCK_1",
                "XBLOCK_0",
                "YBLOCK_0",
                "XBLOCK_2",
                "YBLOCK_2",
            ],
        )
        self.assertEqual(
            inductor_meta["combo_coordesc_field_limits"],
            {
                "XBLOCK_0": 64,
                "YBLOCK_0": 64,
                "XBLOCK_1": 256,
                "YBLOCK_1": 256,
                "XBLOCK_2": 128,
                "YBLOCK_2": 16,
            },
        )

        # End-to-end: a CoordescTuner constructed with the populated
        # ``inductor_meta`` must surface the combo fields via
        # ``tunable_fields`` in the same order, ahead of the base fields.
        tuner = CoordescTuner(inductor_meta=inductor_meta)
        self.assertEqual(
            tuner.tunable_fields[: len(inductor_meta["combo_coordesc_field_order"])],
            inductor_meta["combo_coordesc_field_order"],
        )

    def test_compile_time_combo_metadata_preserves_block_minimums(self):
        inductor_meta = {
            "combo_grid_meta": {
                "num_kernels": 2,
                "heuristic_0": "pointwise",
                "size_hints_0": {"x": 64},
                "size_hints_1": {"x": 256},
                "inductor_meta_0": {
                    "uses_tma": True,
                    "tma_min_block_sizes": {"XBLOCK": 4},
                },
                "inductor_meta_1": {
                    "uses_tma": True,
                    "tma_min_block_sizes": {"XBLOCK": 4},
                    "min_xblock": 8,
                },
                "block_arg_names": ("XBLOCK_0", "XBLOCK_1"),
                "default_config": {
                    "XBLOCK_0": 4,
                    "R0_BLOCK_0": 16,
                    "XBLOCK_1": 16,
                },
                "stitched_launch_candidates": [({}, 4, 1)],
            }
        }

        configs = triton_heuristics._handle_combo_kernel_per_subkernel_blocks(
            {"x": 256},
            inductor_meta,
            triton_meta={},
        )

        self.assertIsNotNone(configs)
        self.assertEqual(
            inductor_meta["combo_coordesc_field_order"],
            ["XBLOCK_1", "XBLOCK_0"],
        )
        self.assertEqual(
            inductor_meta["combo_coordesc_field_minimums"],
            {"XBLOCK_0": 4, "XBLOCK_1": 8},
        )
        tuner = CoordescTuner(inductor_meta=inductor_meta)
        self.assertEqual(
            [
                cfg.kwargs["XBLOCK_0"]
                for cfg in tuner.get_neighbour_configs(configs[0], "XBLOCK_0")
            ],
            [8],
        )

    @config.patch({"coordinate_descent_tuning": True})
    def test_split_scan_respects_min_split_scan_rblock(self):
        def fn(x):
            return torch.cumsum(x, dim=-1)

        # A single long row is split across blocks on every GPU, whatever its
        # SM/CU count. Small integers keep the float32 cumsum exact.
        x = torch.randint(0, 4, (2**20,), device=GPU_TYPE).to(torch.float32)
        ref = fn(x)
        min_rblock = config.triton.min_split_scan_rblock
        observed_min_rblocks = []
        orig_value_too_small = CoordescTuner.value_too_small

        def spy_value_too_small(tuner_self, name, val):
            if (
                name == "R0_BLOCK"
                and tuner_self.inductor_meta.get("grid_type") == "SplitScanGrid"
            ):
                observed_min_rblocks.append(tuner_self.inductor_meta.get("min_rblock"))
            return orig_value_too_small(tuner_self, name, val)

        with (
            torch._inductor.utils.fresh_cache(),
            mock.patch.object(CoordescTuner, "value_too_small", spy_value_too_small),
        ):
            got = torch.compile(fn, backend="inductor")(x)

        self.assertEqual(got, ref, atol=0, rtol=0)
        self.assertTrue(observed_min_rblocks, "expected a split-scan kernel")
        for meta_min_rblock in observed_min_rblocks:
            self.assertEqual(meta_min_rblock, min_rblock)


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
