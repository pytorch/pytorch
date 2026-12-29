# Owner(s): ["module: inductor"]

import concurrent.futures
import copy
import math
import os
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._dynamo.utils import counters
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.runtime import compile_tasks, triton_heuristics
from torch._inductor.runtime.hints import (
    HeuristicType,
    native_matmul_block_numel,
    native_matmul_persistent_rblock,
    TRITON_MAX_BLOCK,
    TRITON_MAX_TENSOR_NUMEL,
)
from torch._inductor.runtime.runtime_utils import triton_config_to_hashable
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
)
from torch.testing._internal.inductor_utils import HAS_TRITON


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
    hw_classification = HardwareClassification.GENERIC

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

    @parametrize("invalid_timing", (0.0, -1.0))
    @parametrize("invalid_xblock", (4, 2))
    def test_non_positive_timing_does_not_win(self, invalid_timing, invalid_xblock):
        """
        HIP on Windows can report non-positive kernel timings (#193658). Such a
        timing on the baseline (XBLOCK=4) or on a candidate (XBLOCK=2) must
        neither win nor end up as a divisor.
        """
        tuner = CoordescTuner()
        baseline_config = triton.Config({"XBLOCK": 4}, num_warps=8, num_stages=1)

        def func(config):
            if config.kwargs["XBLOCK"] == invalid_xblock and config.num_warps == 8:
                return invalid_timing
            return abs(config.kwargs["XBLOCK"] - 15)

        best_config = tuner.autotune(func, baseline_config)
        self.assertEqual(best_config.kwargs["XBLOCK"], 16)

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

    @parametrize(
        "compile_ahead_batch_size",
        [None, 2],
        name_fn=lambda size: f"compile_ahead_batch_size_{size}",
    )
    @parametrize("check_all_directions", [False, True])
    def test_compile_ahead_keeps_search(
        self, check_all_directions, compile_ahead_batch_size
    ):
        # Fastest at XBLOCK=16, R0_BLOCK=32, num_warps=8: fields keep improving
        # mid-round, so batches are rebuilt around each new best config.
        # compile_ahead_batch_size=2 holds one field's neighbours per batch.
        def timing(config):
            return 1 + sum(
                abs(math.log2(value / target))
                for value, target in (
                    (config.kwargs["XBLOCK"], 16),
                    (config.kwargs["R0_BLOCK"], 32),
                    (config.num_warps, 8),
                )
            )

        def autotune(compile_ahead, events):
            def func(config):
                events.append(("benchmark", triton_config_to_hashable(config)))
                return timing(config)

            tuner = CoordescTuner(
                size_hints={"x": 1024, "r0_": 1024},
                inductor_meta={
                    "coordinate_descent_check_all_directions": check_all_directions,
                    "warp_size": 32,
                    "max_threads_per_block": 1024,
                },
            )
            baseline = triton.Config(
                {"XBLOCK": 1, "R0_BLOCK": 1}, num_warps=1, num_stages=1
            )
            best = tuner.autotune(
                func,
                baseline,
                compile_ahead=compile_ahead,
                compile_ahead_batch_size=compile_ahead_batch_size,
            )
            return triton_config_to_hashable(best)

        serial_events = []
        serial_best = autotune(None, serial_events)

        events = []
        batch_sizes = []

        def compile_ahead(configs):
            batch_sizes.append(len(configs))
            events.extend(
                ("compile_ahead", triton_config_to_hashable(config))
                for config in configs
            )

        best = autotune(compile_ahead, events)

        self.assertEqual(best, serial_best)

        # The all-directions batch holds every candidate: it benchmarks them all.
        if compile_ahead_batch_size is not None and not check_all_directions:
            self.assertLessEqual(max(batch_sizes), compile_ahead_batch_size)

        benchmarks = [key for kind, key in events if kind == "benchmark"]
        self.assertEqual(benchmarks, [key for _, key in serial_events])

        # A batch holds only configs with no timing that no batch sent before, and
        # every benchmark after the baseline's is of a config that an earlier batch
        # compiled.
        seen = {"benchmark": set(), "compile_ahead": set()}
        for index, (kind, key) in enumerate(events):
            if kind == "compile_ahead":
                self.assertNotIn(key, seen["benchmark"] | seen["compile_ahead"])
            elif index > 0:
                self.assertIn(key, seen["compile_ahead"])
            seen[kind].add(key)

    def test_compile_ahead_batch_size_skips_cached_neighbours(self):
        """Cached neighbours must not consume the compile_ahead_batch_size budget."""
        tuner = CoordescTuner(
            size_hints={"x": 1024, "r0_": 1024},
            inductor_meta={"warp_size": 32, "max_threads_per_block": 1024},
        )
        baseline = triton.Config(
            {"XBLOCK": 16, "R0_BLOCK": 16}, num_warps=4, num_stages=1
        )

        # Pre-cache XBLOCK neighbours so field 0 needs 0 worker compiles.
        for cfg in tuner.get_neighbour_configs(baseline, "XBLOCK"):
            tuner.cache_benchmark_result(cfg, 10.0)

        batches = []
        tuner.autotune(
            lambda cfg: 1.0 if cfg == baseline else 10.0,
            baseline,
            baseline_timing=1.0,
            compile_ahead=lambda cfgs: batches.append(cfgs),
            compile_ahead_batch_size=2,
        )

        # Batch 0 must immediately pack R0_BLOCK's 2 uncompiled neighbours instead
        # of letting XBLOCK's 2 cached neighbours fill the budget.
        r0_keys = {
            triton_config_to_hashable(c)
            for c in tuner.get_neighbour_configs(baseline, "R0_BLOCK")
        }
        self.assertGreaterEqual(len(batches), 1)
        self.assertEqual({triton_config_to_hashable(c) for c in batches[0]}, r0_keys)

    def test_compile_worker_job_skips_autotune_cache(self):
        """A coordesc compile-worker job loads the kernel's module without the
        autotune cache read that its decorator does, and compiles the given config."""
        loaded_modules = []
        reload_python_module = compile_tasks._reload_python_module

        def reload_and_record(*args, **kwargs):
            loaded_modules.append(reload_python_module(*args, **kwargs))
            return loaded_modules[-1]

        triton_config = triton.Config({"XBLOCK": 2}, num_warps=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            kernel_path = os.path.join(tmpdir, "kernel_module.py")
            with open(kernel_path, "w") as f:
                f.write(
                    textwrap.dedent(
                        """
                        from unittest import mock

                        import triton
                        from torch._inductor.runtime import triton_heuristics

                        configs = [
                            triton.Config({"XBLOCK": 1}),
                            triton.Config({"XBLOCK": 2}),
                        ]
                        triton_heuristics.check_autotune_cache(
                            configs, __file__, {"autotune_local_cache": True}
                        )
                        kernel = mock.Mock()
                        """
                    )
                )
            with (
                mock.patch.object(
                    compile_tasks, "_reload_python_module", reload_and_record
                ),
                mock.patch.object(triton_heuristics.AutotuneCache, "create") as create,
            ):
                compile_tasks._worker_compile_triton_config(
                    kernel_path, "kernel", triton_config, {}
                )

        create.assert_not_called()
        (module,) = loaded_modules
        module.kernel._precompile_config.assert_called_once_with(triton_config)

    def test_precompile_in_workers_timeout_is_per_job(self):
        """compile_worker_wait_timeout bounds each worker job, not the whole batch:
        5 jobs of 0.3 s on 1 worker pass a 1 s timeout, a 1.5 s job does not."""
        autotuner = object.__new__(CachingAutotuner)
        autotuner.fn = SimpleNamespace(__name__="triton_poi_fake")
        configs = [triton.Config({"XBLOCK": 2**i}, num_warps=1) for i in range(5)]

        def precompile(job_seconds, num_configs):
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            fake_pool = SimpleNamespace(
                submit=lambda *args: pool.submit(time.sleep, job_seconds)
            )
            try:
                with (
                    config.patch(compile_worker_wait_timeout=1),
                    mock.patch.object(
                        AsyncCompile, "process_pool", return_value=fake_pool
                    ),
                ):
                    return autotuner._compile_ahead_in_workers(
                        "/tmp/kernel.py", configs[:num_configs]
                    )
            finally:
                pool.shutdown(wait=False)

        self.assertTrue(precompile(job_seconds=0.3, num_configs=5))
        with self.assertRaisesRegex(RuntimeError, "did not complete within 1s"):
            precompile(job_seconds=1.5, num_configs=1)

    @staticmethod
    def _coordesc_without_gpu(own_module, events):
        """Run CachingAutotuner's coordinate descent with fake compiles and timings
        (fastest at XBLOCK=16), and return the winner's XBLOCK. Each benchmark appends
        ("bench", XBLOCK) to `events`. own_module=False defines the kernel outside its
        module file, like a wrapper run as a script."""

        def kernel():
            pass

        def precompile_config(config):
            launcher = SimpleNamespace(
                config=config, n_regs=0, n_spills=0, shared=0, cache_hash=""
            )
            return SimpleNamespace(make_launcher=lambda: launcher)

        def bench(launcher):
            xblock = launcher.config.kwargs["XBLOCK"]
            events.append(("bench", xblock))
            return 1 + abs(math.log2(xblock / 16))

        autotuner = object.__new__(CachingAutotuner)
        autotuner.fn = SimpleNamespace(fn=kernel, __name__="triton_poi_fake", src="")
        autotuner.filename = (
            kernel.__code__.co_filename if own_module else "/tmp/wrapper.py"
        )
        autotuner.heuristic_type = HeuristicType.POINTWISE
        autotuner.size_hints = {"x": 1024}
        autotuner.inductor_meta = {"coordinate_descent_compile_ahead": True}
        autotuner.coordesc_tuner = CoordescTuner(
            size_hints=autotuner.size_hints,
            inductor_meta={"warp_size": 32, "max_threads_per_block": 1024},
        )
        autotuner.save_cache_hook = None
        autotuner.lock = threading.Lock()
        autotuner._ensure_kernel_loaded = lambda: None
        autotuner._precompile_config = mock.Mock(side_effect=precompile_config)
        autotuner.bench = bench
        baseline = triton.Config({"XBLOCK": 1}, num_warps=1, num_stages=1)
        winner = autotuner._coordinate_descent_tuning(
            precompile_config(baseline).make_launcher()
        )
        return winner.config.kwargs["XBLOCK"]

    @parametrize(
        "case",
        [
            "thread_workers",
            "wrapper_defined_kernel",
            "pool_not_started",
            "compilation_forbidden",
        ],
    )
    def test_coordesc_compiles_here_without_subprocess_workers(self, case):
        """With thread workers, a kernel def outside its module file, an unstarted
        pool, or forbidden compilation, coordesc compiles in this process and never
        starts or touches the process pool."""
        worker_mode = "thread" if case == "thread_workers" else "process"
        own_module = case != "wrapper_defined_kernel"

        ready_patch = (
            mock.patch.object(AsyncCompile, "_ready_future", None)
            if case == "pool_not_started"
            else mock.patch.object(
                AsyncCompile, "is_process_pool_ready", return_value=True
            )
        )
        forbid_patch = mock.patch(
            "torch.compiler._no_compile.is_compilation_forbidden",
            return_value=case == "compilation_forbidden",
        )

        with (
            config.patch(compile_threads=4, compile_worker_mode=worker_mode),
            ready_patch,
            forbid_patch,
            mock.patch.object(
                AsyncCompile, "process_pool", side_effect=AssertionError("pool used")
            ),
        ):
            winner = self._coordesc_without_gpu(own_module=own_module, events=[])

        self.assertEqual(winner, 16)

    @parametrize(
        "error", [RuntimeError, BrokenPipeError], name_fn=lambda error: error.__name__
    )
    def test_coordesc_falls_back_when_pool_breaks(self, error):
        """The pool fails on its second job: coordinate descent waits for the first
        job, sends no more, and benchmarks the same configs as without workers."""
        events = []

        def finish(future):
            events.append(("job done", None))
            future.set_result(None)

        def submit(*args):
            if ("submit", None) in events:
                events.append(("submit failed", None))
                raise error("pool died")
            events.append(("submit", None))
            future = concurrent.futures.Future()
            # Finish the job later, so a benchmark that doesn't wait for it runs first.
            threading.Timer(0.05, finish, (future,)).start()
            return future

        with (
            config.patch(compile_threads=4, compile_worker_mode="process"),
            mock.patch.object(AsyncCompile, "is_process_pool_ready", return_value=True),
            mock.patch.object(
                AsyncCompile,
                "process_pool",
                return_value=SimpleNamespace(submit=submit),
            ),
        ):
            winner = self._coordesc_without_gpu(own_module=True, events=events)

        serial_events = []
        serial_winner = self._coordesc_without_gpu(
            own_module=False, events=serial_events
        )

        self.assertEqual(winner, serial_winner)
        self.assertEqual(
            [event for event in events if event[0] == "bench"], serial_events
        )

        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds.count("submit"), 1)
        self.assertEqual(kinds.count("submit failed"), 1)
        self.assertEqual(kinds[kinds.index("submit failed") + 1], "job done")

    def test_compile_ahead_worker_failure_counts_metric(self):
        """A worker job raising an exception increments coordesc_tuning_precompile_failed."""
        autotuner = object.__new__(CachingAutotuner)
        autotuner.fn = SimpleNamespace(__name__="triton_poi_fake")
        failing_future: concurrent.futures.Future[None] = concurrent.futures.Future()
        failing_future.set_exception(ValueError("boom"))
        fake_pool = SimpleNamespace(submit=lambda *args: failing_future)

        counters.clear()
        with mock.patch.object(AsyncCompile, "process_pool", return_value=fake_pool):
            usable = autotuner._compile_ahead_in_workers(
                "/tmp/kernel.py", [triton.Config({"XBLOCK": 2}, num_warps=1)]
            )

        self.assertTrue(usable)
        self.assertEqual(counters["inductor"]["coordesc_tuning_precompile_failed"], 1)

    def test_get_neighbour_values(self):
        tuner = CoordescTuner()

        neighbours = tuner.get_neighbour_values("num_stages", 2, radius=2)
        self.assertEqual(set(neighbours), {1, 3, 4})
        neighbours = tuner.get_neighbour_values("num_warps", 2, radius=2)
        self.assertEqual(set(neighbours), {1, 4, 8})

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


class TestCoordinateDescentTunerDevice(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_persistent_reduction(self, device):
        def f(x):
            return x / x.sum(dim=-1, keepdim=True)

        with mock.patch.object(
            CoordescTuner, "compare_config", mock_compare_config_prefer_larger_XBLOCK
        ):
            x = torch.ones(2, 256).to(device)
            expected = f(x)
            # the first call get correct result when cache miss. Don't know why yet
            _ = torch.compile(f)(x)
            actual = torch.compile(f)(x)
            self.assertTrue(
                torch.allclose(expected, actual, atol=1e-4, rtol=1e-4),
                lambda msg: f"{msg}\nExpected:\n{expected}\nActual:\n{actual}",
            )

    @unittest.skipIf(getattr(triton, "knobs", None) is None, "needs triton.knobs")
    @parametrize("force_disable_caches", [False, True])
    def test_coordesc_compiles_candidates_in_workers(
        self, device, force_disable_caches
    ):
        """With a ready compile pool, the workers compile the coordesc candidates and
        this process loads each one from Triton's disk cache. The winner is the
        serial one, and a candidate that fails to compile is skipped in both runs.
        force_disable_caches compiles the kernel in a temporary cache dir, which is no
        longer the cache dir when coordesc runs."""

        def f(x):
            return x.sum(dim=-1)

        # As a torch.compile option, which is not set when the kernel first runs.
        options = {"coordinate_descent_compile_ahead": True}

        # Ones: the sum is exact under every config.
        x = torch.ones(64, 4096, device=device)
        benchmarked_xblocks = []
        failing_offers = []

        # The same fake timings in both runs: fastest at XBLOCK=4, num_warps=2.
        def bench(autotuner, launcher, *args, **kwargs):
            config = launcher.config
            benchmarked_xblocks.append(config.kwargs["XBLOCK"])
            return (
                1
                + abs(math.log2(config.kwargs["XBLOCK"] / 4))
                + abs(math.log2(config.num_warps / 2))
            )

        get_neighbour_configs = CoordescTuner.get_neighbour_configs

        def neighbours_and_failing_config(tuner, config, field):
            neighbours = get_neighbour_configs(tuner, config, field)
            if field == "XBLOCK":
                # tl.arange needs a power of 2, so XBLOCK=3 fails to compile.
                failing = copy.deepcopy(config)
                failing.kwargs["XBLOCK"] = 3
                neighbours.append(failing)
                failing_offers.append(failing)
            return neighbours

        coordinate_descent_tuning = CachingAutotuner.coordinate_descent_tuning
        winners = []
        cache_hits = []

        def tune_and_record(autotuner, launcher, *args, **kwargs):
            def listener(*, cache_hit, **compile_info):
                cache_hits.append(cache_hit)

            with triton.knobs.compilation.scope():
                triton.knobs.compilation.listener = listener
                winner = coordinate_descent_tuning(autotuner, launcher, *args, **kwargs)
            winners.append(triton_config_to_hashable(winner.config))
            return winner

        def run(compile_threads):
            winners.clear()
            cache_hits.clear()
            benchmarked_xblocks.clear()
            failing_offers.clear()
            counters.clear()
            torch._dynamo.reset()
            with config.patch(
                compile_threads=compile_threads,
                compile_worker_mode="process",
                force_disable_caches=force_disable_caches,
            ):
                if compile_threads > 1:
                    # Start the workers first: each job must carry fresh_cache's dirs.
                    AsyncCompile.wait_pool_ready()
                with fresh_cache():
                    self.assertEqual(torch.compile(f, options=options)(x), f(x))
            # XBLOCK=3 was tried and never benchmarked: it failed to compile.
            self.assertTrue(failing_offers)
            self.assertNotIn(3, benchmarked_xblocks)
            return list(winners), counters["inductor"]["coordesc_tuning_precompile"]

        with (
            mock.patch.object(CachingAutotuner, "bench", bench),
            mock.patch.object(
                CachingAutotuner, "coordinate_descent_tuning", tune_and_record
            ),
            mock.patch.object(
                CoordescTuner, "get_neighbour_configs", neighbours_and_failing_config
            ),
        ):
            serial_winners, serial_precompiled = run(compile_threads=1)
            worker_winners, worker_precompiled = run(compile_threads=4)

        self.assertEqual(len(serial_winners), 1)
        self.assertEqual(worker_winners, serial_winners)
        self.assertEqual(serial_precompiled, 0)
        self.assertGreater(worker_precompiled, 0)
        # Each candidate's compile here found the binary a worker built. The search may
        # first compile its starting config, if autotuning did not time it yet. That one
        # misses under force_disable_caches: its binary is in the temporary cache dir.
        candidate_hits = cache_hits[1:] if force_disable_caches else cache_hits
        self.assertTrue(candidate_hits)
        self.assertTrue(all(candidate_hits), cache_hits)

    @config.patch({"coordinate_descent_tuning": True})
    def test_split_scan_respects_min_split_scan_rblock(self, device):
        def fn(x):
            return torch.cumsum(x, dim=-1)

        # A single long row is split across blocks on every GPU, whatever its
        # SM/CU count. Small integers keep the float32 cumsum exact.
        x = torch.randint(0, 4, (2**20,), device=device).to(torch.float32)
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

    def test_disable_autotune_dispatch_modes(self, device):
        from torch._ops import _len_torch_dispatch_stack_pre_dispatch
        from torch.utils._python_dispatch import (
            _get_current_dispatch_mode_stack,
            TorchDispatchMode,
        )

        events = []

        class RecordingMode(TorchDispatchMode):
            def __init__(self, name, ignore):
                self.name = name
                self._ignore = ignore

            def ignore_compile_internals(self):
                return self._ignore

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                events.append((self.name, str(func)))
                return func(*args, **(kwargs or {}))

        outer = RecordingMode("outer", ignore=False)
        ignored = RecordingMode("ignored", ignore=True)
        inner = RecordingMode("inner", ignore=False)

        with outer, ignored, inner:
            before_stack = _get_current_dispatch_mode_stack()
            with triton_heuristics._disable_autotune_dispatch_modes():
                self.assertFalse(torch.is_grad_enabled())
                self.assertEqual(_get_current_dispatch_mode_stack(), [outer, inner])
                torch.empty((2,), device=device).zero_()
            self.assertEqual(_get_current_dispatch_mode_stack(), before_stack)
            self.assertTrue(torch.is_grad_enabled())

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with triton_heuristics._disable_autotune_dispatch_modes():
                    raise RuntimeError("boom")
            self.assertEqual(_get_current_dispatch_mode_stack(), before_stack)

        self.assertEqual(
            events,
            [
                ("inner", "aten.empty.memory_format"),
                ("outer", "aten.empty.memory_format"),
                ("inner", "aten.zero_.default"),
                ("outer", "aten.zero_.default"),
            ],
        )

        from torch._subclasses.functional_tensor import FunctionalTensorMode
        from torch._subclasses.schema_check_mode import SchemaCheckMode

        with FunctionalTensorMode(pre_dispatch=True):
            self.assertEqual(_len_torch_dispatch_stack_pre_dispatch(), 1)
            with triton_heuristics._disable_autotune_dispatch_modes():
                self.assertEqual(_len_torch_dispatch_stack_pre_dispatch(), 0)
                torch.empty((2,), device=device)
            self.assertEqual(_len_torch_dispatch_stack_pre_dispatch(), 1)

        schema_mode = SchemaCheckMode()
        schema_mode._dispatch_key = torch._C.DispatchKey.PreDispatch
        with schema_mode:
            self.assertEqual(_len_torch_dispatch_stack_pre_dispatch(), 1)
            with triton_heuristics._disable_autotune_dispatch_modes():
                self.assertEqual(_len_torch_dispatch_stack_pre_dispatch(), 1)
                torch.empty((2,), device=device)
            self.assertEqual(_len_torch_dispatch_stack_pre_dispatch(), 1)

    def test_autotune_entrypoints_disable_ignored_dispatch_modes(self, device):
        from torch.utils._python_dispatch import TorchDispatchMode

        class RecordingMode(TorchDispatchMode):
            def __init__(self, ignore):
                self._ignore = ignore
                self.ops = []

            def ignore_compile_internals(self):
                return self._ignore

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.ops.append(str(func))
                return func(*args, **(kwargs or {}))

        def make_modes_and_input():
            return (
                RecordingMode(True),
                RecordingMode(False),
                torch.zeros((4,), device=device, requires_grad=True),
            )

        def probe_scratch_op():
            if torch.is_grad_enabled():
                raise AssertionError("expected grad disabled during autotuning")
            torch.empty((2,), device=device).zero_()
            return 1.0

        class _DummyLauncher:
            def __init__(self):
                self.config = SimpleNamespace(
                    kwargs={"XBLOCK": 64},
                    num_warps=4,
                    num_stages=2,
                )
                self.n_regs = 0
                self.n_spills = 0
                self.shared = 0
                self.cache_hash = "hash"

        launcher = _DummyLauncher()

        # 1. autotune_to_one_config -> benchmark_all_configs -> bench
        tuner = object.__new__(CachingAutotuner)
        tuner.fn = SimpleNamespace(__name__="dummy")
        tuner.inductor_meta = {}
        tuner.compile_id = None
        tuner.is_backward = False
        tuner.precompile_time_taken_ns = 0
        tuner.benchmark_failure_reasons = {}
        tuner.launchers = [launcher]
        tuner._keep_launcher = lambda _: None
        tuner._close_static_launcher = lambda _: None
        tuner.save_cache_hook = None
        tuner.coordesc_tuner = SimpleNamespace(
            cache_benchmark_result=lambda *a, **kw: None
        )
        tuner.bench = lambda *a, **kw: probe_scratch_op()
        tuner.reset_to_zero_args = lambda *a, **kw: a[0].zero_()
        ignored_mode, kept_mode, x = make_modes_and_input()
        with (
            ignored_mode,
            kept_mode,
            mock.patch.object(triton_heuristics.TritonBundler, "put_winner"),
        ):
            tuner.autotune_to_one_config(x)
        self.assertEqual(ignored_mode.ops, [])
        self.assertIn("aten.empty.memory_format", kept_mode.ops)
        self.assertIn("aten.zero_.default", kept_mode.ops)

        # 2. _combo_sequential_autotune
        combo_tuner = object.__new__(CachingAutotuner)
        combo_tuner.fn = SimpleNamespace(__name__="dummy")
        combo_tuner.inductor_meta = {
            "combo_tuning_groups": [
                {
                    "member_indices": [0],
                    "configs": [launcher.config],
                    "skip_rblock": False,
                }
            ],
            "combo_warp_stage_candidates": [(4, 2)],
        }
        combo_tuner._ensure_kernel_loaded = lambda: None
        combo_tuner.bench = lambda *a, **kw: probe_scratch_op()
        combo_tuner.coordesc_tuner = SimpleNamespace(
            cache_benchmark_result=lambda *a, **kw: None
        )
        combo_tuner.autotune_time_taken_ns = 0
        combo_tuner.save_cache_hook = None
        ignored_mode, kept_mode, x = make_modes_and_input()
        with ignored_mode, kept_mode:
            combo_tuner._combo_sequential_autotune(launcher, x)
        self.assertEqual(ignored_mode.ops, [])
        self.assertIn("aten.empty.memory_format", kept_mode.ops)

        # 3. coordinate_descent_tuning
        coord_tuner = object.__new__(CachingAutotuner)
        coord_tuner._should_coordesc_tune = True
        coord_tuner.inductor_meta = {"kernel_name": "dummy"}
        coord_tuner.compile_id = None
        coord_tuner.is_backward = False
        coord_tuner._coordinate_descent_tuning = lambda l, *a, **kw: (
            probe_scratch_op() and l
        )
        ignored_mode, kept_mode, x = make_modes_and_input()
        with ignored_mode, kept_mode:
            coord_tuner.coordinate_descent_tuning(launcher, x)
        self.assertEqual(ignored_mode.ops, [])
        self.assertIn("aten.empty.memory_format", kept_mode.ops)

        # 4. DebugAutotuner._measure_bandwidth
        dbg_tuner = object.__new__(triton_heuristics.DebugAutotuner)
        dbg_tuner.with_profiler = False
        dbg_tuner.inductor_meta = {"kernel_num_gb": 1.0}
        dbg_tuner.fn = SimpleNamespace(arg_names=[])
        dbg_tuner.bench = lambda *a, **kw: probe_scratch_op()
        dbg_tuner.reset_to_zero_args = lambda *a, **kw: a[0].zero_()
        ignored_mode, kept_mode, x = make_modes_and_input()
        with ignored_mode, kept_mode:
            dbg_tuner._measure_bandwidth(launcher, "dummy", x)
        self.assertEqual(ignored_mode.ops, [])
        self.assertIn("aten.empty.memory_format", kept_mode.ops)
        self.assertIn("aten.zero_.default", kept_mode.ops)

    @config.patch({"coordinate_descent_tuning": True, "force_disable_caches": True})
    def test_autotune_hides_scratch_ops_from_ignored_dispatch_mode(self, device):
        from torch.utils._python_dispatch import TorchDispatchMode

        class OpLog(TorchDispatchMode):
            @classmethod
            def ignore_compile_internals(cls):
                return True

            def __init__(self):
                super().__init__()
                self.ops = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.ops.append(str(func))
                return func(*args, **(kwargs or {}))

        def fn(x):
            return (x.sin() * x).sum(-1)

        x = torch.randn(4096, 4096, device=device)
        ref = fn(x)
        torch._dynamo.reset()
        counters.clear()

        with fresh_cache():
            compiled = torch.compile(fn, backend="inductor")
            log0 = OpLog()
            with log0:
                out0 = compiled(x)
            self.assertGreater(counters["inductor"]["coordesc_tuning_bench"], 0)

            log1 = OpLog()
            with log1:
                out1 = compiled(x)

        self.assertEqual(out0, ref)
        self.assertEqual(out1, ref)
        self.assertEqual(
            [op for op in log0.ops if op.startswith("aten.")],
            [],
            f"unexpected scratch ops seen on tuning call: {log0.ops}",
        )
        self.assertEqual(
            [op for op in log1.ops if op.startswith("aten.")],
            [],
            f"unexpected scratch ops seen on cached call: {log1.ops}",
        )

    @config.patch({"coordinate_descent_tuning": True, "force_disable_caches": True})
    def test_sac_recompute_autotune_does_not_fail(self, device):
        from torch.utils.checkpoint import (
            checkpoint,
            CheckpointPolicy,
            create_selective_checkpoint_contexts,
        )

        def block_fn(x):
            return (x.sin() * x).sum(-1)

        with fresh_cache():
            # Part A: kernel first tuned during SAC recompute.
            torch._dynamo.reset()
            counters.clear()
            compiled = torch.compile(block_fn, backend="inductor")

            def policy_recompute(ctx, func, *args, **kwargs):
                return CheckpointPolicy.PREFER_RECOMPUTE

            def block(x):
                return compiled(x)

            x = torch.randn(4096, 4096, device=device, requires_grad=True)
            compiled(x)
            out = checkpoint(
                block,
                x,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(
                    policy_recompute
                ),
            )
            torch._dynamo.reset()
            counters.clear()
            out.sum().backward()
            self.assertGreater(counters["inductor"]["coordesc_tuning_bench"], 0)
            self.assertIsNotNone(x.grad)

            # Part B: kernel first tuned during SAC forward does not pass scratch ops to policy.
            torch._dynamo.reset()
            counters.clear()
            compiled2 = torch.compile(block_fn, backend="inductor")
            policy_ops = []

            def block2(x):
                return compiled2(x)

            def policy_record(ctx, func, *args, **kwargs):
                policy_ops.append(str(func))
                return CheckpointPolicy.PREFER_RECOMPUTE

            x2 = torch.randn(4096, 4096, device=device, requires_grad=True)
            checkpoint(
                block2,
                x2,
                use_reentrant=False,
                context_fn=lambda: create_selective_checkpoint_contexts(policy_record),
            )
            self.assertGreater(counters["inductor"]["coordesc_tuning_bench"], 0)
            self.assertNotIn("aten.empty.memory_format", policy_ops)
            self.assertNotIn("aten.zero_.default", policy_ops)


instantiate_device_type_tests(
    TestCoordinateDescentTunerDevice, globals(), allow_xpu=True, except_for="cpu"
)

if __name__ == "__main__":
    if HAS_TRITON:
        run_tests()
