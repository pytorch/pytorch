# Owner(s): ["module: dynamo"]

import contextlib
import csv
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
import weakref
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch._inductor.test_case import TestCase as InductorTestCase
from torch.backends import __allow_nonbracketed_mutation as allow_backend_mutation
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    skipCPUIf,
    skipGPUIf,
)
from torch.testing._internal.common_utils import (
    _snapshot_fp32_precision,
    dtype_name,
    HardwareClassification,
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    subtest,
    TestCase,
)
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_GPU
from torch.testing._internal.triton_utils import requires_cuda_and_triton
from torch.utils._import_utils import _check_module_exists


REPO_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO_ROOT)
try:
    from benchmarks.diffusion import compile_benchmark as benchmark
finally:
    sys.path.remove(REPO_ROOT)

skipIfNoDiffusers = unittest.skipUnless(
    _check_module_exists("diffusers"), "requires diffusers"
)
# The runner compiles and counts graphs itself; wrapping tests in Dynamo makes
# its steady-state checks see the test's own compilation.
skipIfWrappedByDynamo = skipIfTorchDynamo("the benchmark runner manages compilation")


def _denoise_scenario(
    mode="eager",
    *,
    device="cpu",
    dtype="float32",
    backend="eager",
    cudagraphs=False,
    **overrides,
):
    recipe = benchmark.RECIPES["denoise_step"]["tiny_sd3"]
    defaults = recipe.workload.parameters
    overrides = {name: v for name, v in overrides.items() if v != defaults.get(name)}
    workload = dataclasses.replace(
        recipe.workload, parameters={**defaults, **overrides}, overrides=overrides
    )
    execution = benchmark.ExecutionConfig(
        backend=backend,
        cudagraphs=cudagraphs,
        warmups=1,
        repetitions=2,
        timeout_s=600,
        device=device,
        dtype=dtype,
        num_threads=None,
    )
    return benchmark.Scenario(recipe.model, workload, execution, mode)


class _SD3TransformerStub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            in_channels=4, patch_size=2, joint_attention_dim=16, pooled_projection_dim=8
        )

    def forward(self, hidden_states, **kwargs):
        return (hidden_states,)


class _SD3SchedulerStub:
    def __init__(self, dynamic=False):
        self.config = {"use_dynamic_shifting": dynamic}
        self.timesteps = None

    def set_timesteps(self, count, device):
        self.timesteps = torch.arange(count, 0, -1, dtype=torch.float32, device=device)


@skipIfWrappedByDynamo
class TestDiffusionCompileBenchmark(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _scenario(self, name, mode="eager"):
        recipe = benchmark.RECIPES["pipeline"][name]
        execution = benchmark.ExecutionConfig(
            backend="eager",
            cudagraphs=False,
            warmups=0,
            repetitions=1,
            timeout_s=600,
            device="cpu",
            dtype="float32",
            num_threads=1,
        )
        return benchmark.Scenario(recipe.model, recipe.workload, execution, mode)

    def _toy_scenarios(self, modes):
        return [self._scenario("toy", mode) for mode in modes]

    def _success_result(self, scenario):
        return {
            "scenario_id": scenario.scenario_id,
            "status": "success",
            "error": None,
            "model": dataclasses.asdict(scenario.model),
            "workload": dataclasses.asdict(scenario.workload),
            "workload_details": {},
            "execution": dataclasses.asdict(scenario.execution),
            "mode": scenario.mode,
            "dtype": scenario.model.default_dtype
            if scenario.execution.dtype == "auto"
            else scenario.execution.dtype,
            "device": scenario.model.default_device
            if scenario.execution.device == "auto"
            else scenario.execution.device,
            "compiled_targets": [] if scenario.mode == "eager" else ["ToyDenoiser"],
            "model_setup_s": 0.1,
            "compile_wrapper_setup_s": 0.0,
            "compile_time_s": 0.0 if scenario.mode == "eager" else 0.5,
            "first_request_s": 0.2,
            "steady_state_samples_s": [0.3] * scenario.execution.repetitions,
            "steady_state_median_s": 0.3,
            "steady_state_mad_s": 0.0,
            "setup_device_peak": {"allocated_bytes": None, "reserved_bytes": None},
            "request_device_peak": {"allocated_bytes": None, "reserved_bytes": None},
            "compiler_diagnostics": {
                "compiler_times_s": {},
                "unique_graphs": int(scenario.mode != "eager"),
            },
            "output_summary": {
                "shape": [1],
                "dtype": "torch.float32",
                "sha256": "0" * 64,
            },
            "output_check": "not requested",
        }

    def _main_error(self, args):
        stderr = io.StringIO()
        with mock.patch("sys.stderr", stderr), self.assertRaises(SystemExit) as error:
            benchmark.main(args)
        self.assertEqual(error.exception.code, 2)
        return stderr.getvalue()

    @parametrize("timeout", ("nan", "inf", "-inf", "0", "-1"))
    def test_timeout_must_be_finite_and_positive(self, timeout):
        args = ["--model", "toy", "--mode", "eager", f"--timeout={timeout}"]
        self.assertIn("--timeout must be finite and positive", self._main_error(args))
        scenario = self._scenario("toy")
        scenario = dataclasses.replace(
            scenario,
            execution=dataclasses.replace(scenario.execution, timeout_s=float(timeout)),
        )
        with self.assertRaisesRegex(ValueError, "timeout must be finite and positive"):
            benchmark._validate_worker_scenario(scenario, "cpu")

    def _mock_toy_loader(self, **kwargs):
        recipe = dataclasses.replace(
            benchmark.RECIPES["pipeline"]["toy"], loader=mock.Mock(**kwargs)
        )
        return mock.patch.dict(benchmark.RECIPES["pipeline"], toy=recipe)

    def test_invalid_mode_and_missing_region(self):
        model = torch.nn.Linear(2, 2)
        with self.assertRaisesRegex(ValueError, "invalid compilation mode"):
            with benchmark.configure_compilation(
                model, "invalid", ("Linear",), "eager", False
            ):
                pass
        with self.assertRaisesRegex(ValueError, "no repeated compilation targets"):
            with benchmark.configure_compilation(
                model, "regional", ("MissingBlock",), "eager", False
            ):
                pass
        with self.assertRaisesRegex(ValueError, "CUDA graphs require the inductor"):
            benchmark._compile_kwargs("eager", True)

        scenario = self._scenario("toy")
        invalid_workload = dataclasses.replace(
            scenario.workload, output_boundary="unspecified"
        )
        with self.assertRaisesRegex(ValueError, "invalid output boundary"):
            benchmark._validate_worker_scenario(
                dataclasses.replace(scenario, workload=invalid_workload), "cpu"
            )

    def test_regional_prefers_model_entry_point(self):
        class Block(torch.nn.Module):
            def forward(self, value):
                return value + 1

        class Model(torch.nn.Module):
            _repeated_blocks = ("Block",)

            def __init__(self):
                super().__init__()
                self.block = Block()
                self.called = False

            def compile_repeated_blocks(self, **kwargs):
                self.called = True

        model = Model()
        with benchmark.configure_compilation(
            model, "regional", ("Block",), "eager", False
        ) as details:
            self.assertTrue(model.called)
            self.assertEqual(
                details["regional_entry_point"], "model.compile_repeated_blocks"
            )

    def test_regional_falls_back_to_explicit_classes(self):
        class Block(torch.nn.Module):
            def forward(self, value):
                return value + 1

        class Mismatched(torch.nn.Sequential):
            _repeated_blocks = ("Other",)

            def compile_repeated_blocks(self, **kwargs):
                raise AssertionError("mismatched entry point must not be used")

        model = torch.nn.Sequential(Block(), Block())
        with mock.patch.object(torch.nn.Module, "compile") as compile_module:
            with benchmark.configure_compilation(
                model, "regional", ("Block",), "eager", False
            ) as details:
                pass
        self.assertEqual(details["regional_entry_point"], "explicit class selection")
        self.assertEqual(compile_module.call_count, 2)
        with self.assertRaisesRegex(ValueError, "do not match recipe"):
            with benchmark.configure_compilation(
                Mismatched(Block()), "regional", ("Block",), "eager", False
            ):
                pass

    def test_hierarchical_marking_is_idempotent_and_restored(self):
        class Block(torch.nn.Module):
            def forward(self, value):
                return value + 1

        model = torch.nn.Sequential(Block(), Block())
        original = Block.forward
        with benchmark.configure_compilation(
            model, "hierarchical", ("Block",), "eager", False
        ):
            marked = Block.forward
            self.assertTrue(hasattr(marked, "__marked_compile_region_fn__"))
            with benchmark.configure_compilation(
                model, "hierarchical", ("Block",), "eager", False
            ):
                self.assertIs(Block.forward, marked)
            self.assertIs(Block.forward, marked)
        self.assertIs(Block.forward, original)

    def test_request_state_is_reconstructed(self):
        class Scheduler:
            config = {"value": 1}

            def __init__(self, value):
                self.value = value

            @classmethod
            def from_config(cls, config):
                return cls(**config)

        class Pipeline:
            scheduler = Scheduler(1)

        pipeline = Pipeline()
        make_request = benchmark._fresh_request(
            pipeline, {}, 7, "cpu", mutable_parameters={"input": lambda: [1]}
        )
        _, first = make_request()
        first["input"].append(2)
        first_value = torch.rand(2, generator=first["generator"])
        first_scheduler = pipeline.scheduler
        pipeline.scheduler.value = 9
        _, second = make_request()
        second_value = torch.rand(2, generator=second["generator"])
        self.assertIsNot(pipeline.scheduler, first_scheduler)
        self.assertEqual(pipeline.scheduler.value, 1)
        self.assertEqual(second["input"], [1])
        self.assertEqual(first_value, second_value)

    def test_device_initializes_before_setup_timing(self):
        scenario = self._scenario("toy")
        scenario = dataclasses.replace(
            scenario,
            execution=dataclasses.replace(
                scenario.execution, device="cuda:0", num_threads=None
            ),
        )
        calls = []
        resolved = ("cuda:0", "float32", torch.float32)

        def record(name):
            return lambda device: calls.append((name, device))

        with (
            mock.patch.object(
                benchmark, "_resolve_device_and_dtype", return_value=resolved
            ),
            mock.patch.object(
                torch, "empty", side_effect=lambda size, device: record("init")(device)
            ),
            mock.patch.object(benchmark, "_synchronize", side_effect=record("sync")),
            mock.patch.object(
                benchmark, "_reset_device_memory", side_effect=record("reset")
            ),
            mock.patch.object(benchmark, "time") as timer,
            self._mock_toy_loader(side_effect=RuntimeError("reached model setup")),
            self.assertRaisesRegex(RuntimeError, "reached model setup"),
        ):
            timer.perf_counter.side_effect = lambda: calls.append(("timer", None))
            benchmark.execute_scenario(scenario)
        # Synchronizing and resetting peaks do not start the runtime of an indexed
        # device, so without the explicit initialization setup would include it.
        expected = [
            ("init", "cuda:0"),
            ("sync", "cuda:0"),
            ("reset", "cuda:0"),
            ("timer", None),
        ]
        self.assertEqual(calls, expected)

    @parametrize("modes", (("all",), ("full", "eager")))
    def test_cudagraphs_with_eager_reference(self, modes):
        def run_worker(scenario, command, result_path, log_path, timeout_s, env):
            config = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
            scenario = benchmark._scenario_from_dict(config["scenario"])
            benchmark._validate_worker_scenario(scenario, "cuda:0")
            torch.save(torch.ones(1), config["sample_path"])
            return self._success_result(scenario)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(benchmark, "run_worker_process", side_effect=run_worker),
            mock.patch.object(benchmark, "_validate_device"),
        ):
            output = Path(directory) / "result.csv"
            args = ["--model", "toy", "--device", "cuda:0", "--cudagraphs"]
            args.extend(("--check-outputs", "--output", str(output)))
            for mode in modes:
                args.extend(("--mode", mode))
            self.assertEqual(benchmark.main(args), 0)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))

        expected_modes = benchmark.MODES if modes == ("all",) else modes
        self.assertEqual([row["mode"] for row in rows], list(expected_modes))
        for row in rows:
            info = json.loads(row["provenance"])
            eager = row["mode"] == "eager"
            self.assertEqual(info["execution"]["cudagraphs"], not eager)
            check = "unbounded: relative RMS difference vs eager 0"
            self.assertEqual(info["output_check"], "reference" if eager else check)

    @parametrize(
        "flags,message",
        (
            subtest((("--mode", "eager"), "at least one compiled mode"), name="eager"),
            subtest(
                (("--mode", "full", "--backend", "eager"), "--backend inductor"),
                name="backend",
            ),
            subtest(
                (("--mode", "full", "--device", "cpu"), "requires a CUDA device"),
                name="device",
            ),
            subtest(
                (("--mode", "full", "--warmups", "0"), "at least one warmup"),
                name="warmups",
            ),
        ),
    )
    def test_cudagraphs_rejected_before_workers(self, flags, message):
        args = ["--model", "toy", "--device", "cuda:0", "--cudagraphs", *flags]
        with mock.patch.object(benchmark, "_run_scenarios") as run_scenarios:
            self.assertIn(message, self._main_error(args))
        run_scenarios.assert_not_called()

    @parametrize(
        "flags,message",
        (
            subtest((("--warmups", "-1"), "--warmups must"), name="warmups"),
            subtest((("--repetitions", "0"), "--repetitions must"), name="repetitions"),
            subtest((("--num-threads", "0"), "--num-threads must"), name="num_threads"),
            subtest((("--mode", "all"), "cannot be combined"), name="all"),
            subtest((("--mode", "full"), "only once"), name="duplicate"),
            subtest((("--backend", "inducter"), "Invalid backend"), name="backend"),
            subtest((("--device", "not_a_device"), "not_a_device"), name="device"),
            subtest((("--check-outputs",), "--check-outputs requires"), name="check"),
        ),
    )
    def test_invalid_arguments_rejected_before_workers(self, flags, message):
        args = ["--model", "toy", "--mode", "full", *flags]
        with mock.patch.object(benchmark, "_run_scenarios") as run_scenarios:
            self.assertIn(message, self._main_error(args))
        run_scenarios.assert_not_called()

    @parametrize(
        "requested,available,message",
        (
            ("cuda", None, "unavailable"),
            ("xpu", "cuda", "unavailable"),
            ("mps", None, "unavailable"),
            ("cuda:7", "cuda", "index out of range"),
            ("cuda:256", "cuda", "invalid device index"),
        ),
    )
    def test_unavailable_device_rejected_before_workers(
        self, requested, available, message
    ):
        args = ["--model", "toy", "--mode", "eager", "--device", requested]
        accelerator = torch.device(available) if available else None
        with (
            mock.patch(
                "torch.accelerator.current_accelerator", return_value=accelerator
            ),
            mock.patch("torch.accelerator.device_count", return_value=1),
            mock.patch.object(benchmark, "_run_scenarios") as run,
        ):
            self.assertIn(message, self._main_error(args))
        run.assert_not_called()

    def test_backend_preflight_does_not_load_plugins(self):
        from torch._dynamo.backends import registry

        plugin = mock.Mock()
        torch._dynamo.list_backends(exclude_tags=None)
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.dict(registry._BACKENDS, {"plugin": plugin}),
            mock.patch.object(
                benchmark, "_run_scenarios", return_value=([], [])
            ) as run,
        ):
            args = [
                "--model",
                "toy",
                "--mode",
                "full",
                "--backend",
                "plugin",
                "--output",
                str(Path(directory) / "result.csv"),
            ]
            self.assertEqual(benchmark.main(args), 0)
        plugin.load.assert_not_called()
        run.assert_called_once()

    @parametrize("failure", ("log_file", "log_subdirectory", "first_worker"))
    def test_no_results_preserves_previous_run(self, failure):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                benchmark, "run_worker_process", side_effect=KeyboardInterrupt
            ) as worker,
        ):
            output = Path(directory) / "results.csv"
            dashboard = output.with_suffix(".json")
            output.write_text("previous CSV")
            dashboard.write_text("previous JSON")
            log_dir = Path(directory) / "results_logs"
            args = ["--model", "toy", "--mode", "eager", "--output", str(output)]
            if failure == "first_worker":
                log_dir.mkdir()
                previous = log_dir / "0-eager.log"
                previous.write_text("previous log")
                with self.assertRaises(KeyboardInterrupt):
                    benchmark.main(args)
                worker.assert_called_once()
                self.assertEqual(previous.read_text(), "previous log")
            else:
                if failure == "log_file":
                    log_dir.touch()
                else:
                    (log_dir / "0-eager.log").mkdir(parents=True)
                self.assertIn("cannot write worker log", self._main_error(args))
                worker.assert_not_called()
            self.assertEqual(output.read_text(), "previous CSV")
            self.assertEqual(dashboard.read_text(), "previous JSON")

    def test_unwritable_output_rejected_before_workers(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(benchmark, "_run_scenarios") as run_scenarios,
        ):
            args = ["--model", "toy", "--mode", "eager", "--output", directory]
            self.assertIn("cannot write", self._main_error(args))
        run_scenarios.assert_not_called()

    @parametrize("cudagraphs", (True, False))
    def test_timed_request_cudagraph_boundary(self, cudagraphs):
        output = object()

        def make_request():
            mark.assert_not_called()
            return (), {}

        def pipeline():
            self.assertEqual(mark.call_count, int(cudagraphs))
            return output

        loaded = benchmark.LoadedPipeline(pipeline, None, make_request, ())
        with mock.patch.object(torch.compiler, "cudagraph_mark_step_begin") as mark:
            for _ in range(3):
                mark.reset_mock()
                _, result = benchmark._timed_request(
                    loaded, "cpu", cudagraphs=cudagraphs
                )
                self.assertIs(result, output)
                self.assertEqual(mark.call_count, int(cudagraphs))

    @parametrize("cli", (True, False))
    @parametrize("filename", ("results.json", "results.JSON", "results.JsOn"))
    def test_json_output_rejected(self, cli, filename):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                benchmark, "_run_scenarios", return_value=([], [])
            ) as run_scenarios,
        ):
            output = Path(directory) / filename
            output.write_text("existing results", encoding="utf-8")
            if cli:
                args = ["--model", "toy", "--mode", "eager", "--output", str(output)]
                self.assertIn("must not end in .json", self._main_error(args))
            else:
                with self.assertRaisesRegex(ValueError, "must not end in .json"):
                    benchmark.write_outputs(output, [])
            run_scenarios.assert_not_called()
            self.assertEqual(output.read_text(encoding="utf-8"), "existing results")

    def test_fresh_worker_timing_and_output_boundary(self):
        scenarios = self._toy_scenarios(benchmark.MODES)
        run_worker = benchmark.run_worker_process
        cache_dirs = []
        probe = """
import runpy
import sys
from pathlib import Path
from torch._dynamo import config as dynamo_config
from torch._functorch import config as aot_config
from torch._inductor import config
from torch._inductor.runtime.cache_dir_utils import cache_dir, triton_cache_dir

if any(value is not False for value in (
    config.force_disable_caches,
    config.fx_graph_cache,
    config.fx_graph_remote_cache,
    config.autotune_remote_cache,
    config.bundled_autotune_remote_cache,
    config.remote_gemm_autotune_cache,
    aot_config.enable_autograd_cache,
    aot_config.enable_remote_autograd_cache,
    dynamo_config.automatic_dynamic_remote_pgo,
)):
    raise RuntimeError("worker inherited compiler cache settings")
if not Path(triton_cache_dir(0)).is_relative_to(Path(cache_dir())):
    raise RuntimeError("worker inherited a shared Triton cache")
# Override a default to check the report reads the effective settings.
config.remote_gemm_autotune_cache = True
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""

        def run_isolated(scenario, command, result_path, log_path, timeout_s, env):
            cache_dirs.append(env["TORCHINDUCTOR_CACHE_DIR"])
            return run_worker(
                scenario,
                [sys.executable, "-c", probe, *command[1:]],
                result_path,
                log_path,
                timeout_s,
                env,
            )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.csv"
            stale_log = Path(directory) / "result_logs" / "9-hierarchical.log"
            stale_log.parent.mkdir()
            stale_log.touch()
            unrelated = stale_log.with_name("notes.log")
            unrelated.write_text("keep")
            inherited = {
                "TRITON_CACHE_DIR": str(Path(directory) / "shared"),
                "TORCHINDUCTOR_FORCE_DISABLE_CACHES": "1",
                "TORCH_COMPILE_FORCE_DISABLE_CACHES": "1",
                "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
                "TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE": "1",
                "TORCHINDUCTOR_AUTOGRAD_REMOTE_CACHE": "1",
                "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE": "1",
                "TORCHINDUCTOR_BUNDLED_AUTOTUNE_REMOTE_CACHE": "1",
                "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_REMOTE_PGO": "1",
                "TORCH_DYNAMO_AUTOMATIC_DYNAMIC_LOCAL_PGO": "1",
            }
            with (
                mock.patch.dict(os.environ, inherited),
                mock.patch.object(
                    benchmark, "run_worker_process", side_effect=run_isolated
                ),
            ):
                results, errors = benchmark._run_scenarios(scenarios, output, True)
            self.assertFalse(stale_log.exists())
            self.assertEqual(unrelated.read_text(), "keep")
        self.assertEqual(errors, [])
        self.assertNotIn(os.getpid(), {result["pid"] for result in results})
        self.assertEqual(len(set(cache_dirs)), len(scenarios))
        for result in results:
            self.assertEqual(result["output_summary"], results[0]["output_summary"])
            graphs = result["compiler_diagnostics"]["unique_graphs"]
            self.assertEqual(graphs > 0, result["mode"] != "eager")
            self.assertEqual(result["compile_time_s"] > 0, result["mode"] != "eager")
            caches = dict(result["compiler_caches"])
            self.assertTrue(caches.pop("autotune_local"))
            self.assertTrue(caches.pop("dynamo_pgo_local"))
            self.assertIs(caches.pop("gemm_autotune_remote"), True)
            self.assertEqual(set(caches.values()), {False})
            environment = result["environment"]
            self.assertEqual(environment["TORCHINDUCTOR_FX_GRAPH_CACHE"], "0")
            self.assertEqual(result["workload"]["output_boundary"], "latent")
            self.assertEqual(len(result["steady_state_samples_s"]), 1)
            self.assertGreaterEqual(result["model_setup_s"], 0)
            self.assertGreaterEqual(result["first_request_s"], 0)

    @parametrize("backend", ("eager", "inductor"))
    def test_dashboard_distinguishes_compilation_modes(self, backend):
        scenarios = self._toy_scenarios(benchmark.MODES)
        scenarios += [
            dataclasses.replace(
                scenario,
                execution=dataclasses.replace(scenario.execution, cudagraphs=True),
            )
            for scenario in scenarios
            if scenario.mode != "eager"
        ]
        backends = []
        for scenario in scenarios:
            scenario = dataclasses.replace(
                scenario,
                execution=dataclasses.replace(scenario.execution, backend=backend),
            )
            records = benchmark.dashboard_records(self._success_result(scenario))
            backends.append(records[0]["model"]["backend"])
        self.assertEqual(len(set(backends)), len(scenarios))

    @parametrize("filename", ("results", "results.csv", "results.txt"))
    def test_result_schema_and_scenario_accounting(self, filename):
        scenarios = self._toy_scenarios(("eager",))
        scenario_id = scenarios[0].scenario_id
        result = self._success_result(scenarios[0])
        self.assertEqual(
            benchmark.validate_scenario_results([scenario_id], [result]), []
        )
        accounting_errors = benchmark.validate_scenario_results(
            [scenario_id, "missing"], [result, result, {"status": "success"}]
        )
        self.assertTrue(any("duplicate" in error for error in accounting_errors))
        self.assertTrue(any("missing result" in error for error in accounting_errors))
        self.assertTrue(
            any("without a string scenario_id" in error for error in accounting_errors)
        )
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / filename
            json_path = benchmark.write_outputs(csv_path, [result])
            self.assertNotEqual(csv_path, json_path)
            with csv_path.open(newline="") as file:
                rows = list(csv.DictReader(file))
            records = [
                json.loads(line)
                for line in json_path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(rows[0]["scenario_id"], scenario_id)
        self.assertEqual(rows[0]["backend"], records[0]["model"]["backend"])
        self.assertEqual(records[0]["benchmark"]["name"], benchmark.BENCHMARK_NAME)
        self.assertIn("benchmark_values", records[0]["metric"])
        metrics = {record["metric"]["name"] for record in records}
        self.assertIn("compile_time_s", metrics)
        self.assertFalse(any(name.startswith("compiler_") for name in metrics))
        extra_info = records[0]["benchmark"]["extra_info"]
        self.assertEqual(extra_info["device"], "cpu")
        self.assertTrue(all(not isinstance(v, dict) for v in extra_info.values()))
        failure_record = benchmark.dashboard_records(
            {"scenario_id": "failed", "status": "failed", "error": "boom /home/user"}
        )[0]
        self.assertNotIn("/home/user", json.dumps(failure_record))
        self.assertNotIn("benchmark_values", failure_record["metric"])
        self.assertEqual(
            failure_record["metric"]["extra_info"], {"benchmark_values": ["failed"]}
        )

    def test_worker_exception_is_reported(self):
        scenario = self._scenario("toy", "full")
        execution = dataclasses.replace(scenario.execution, backend="no_such_backend")
        scenario = dataclasses.replace(scenario, execution=execution)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.csv"
            (result,), errors = benchmark._run_scenarios([scenario], output, False)
        self.assertEqual(result["status"], "failed")
        self.assertIn("no_such_backend", result["error"])
        self.assertEqual(len(errors), 1)

    @parametrize(
        "failure",
        ("failed", "timed_out", "killed", "crashed", "reported_then_killed", "missing"),
    )
    def test_worker_failure_stays_visible_alongside_success(self, failure):
        signals = ("killed", "crashed", "reported_then_killed")
        if failure in signals and IS_WINDOWS:
            self.skipTest("POSIX signals are unavailable on Windows")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            success_path = root / "success.json"
            eager, compiled = self._toy_scenarios(("eager", "full"))
            success_value = self._success_result(eager)
            success_code = (
                "from pathlib import Path; "
                f"Path({str(success_path)!r}).write_text({json.dumps(success_value)!r})"
            )
            success = benchmark.run_worker_process(
                eager,
                [sys.executable, "-c", success_code],
                success_path,
                root / "success.log",
                10,
            )

            failure_path = root / "failure.json"
            failure_value = {
                "scenario_id": compiled.scenario_id,
                "status": "failed",
                "error": "intentional failure",
            }
            report = (
                "from pathlib import Path; "
                f"Path({str(failure_path)!r}).write_text({json.dumps(failure_value)!r}); "
            )
            kill = "import os, signal; os.kill(os.getpid(), signal.{})"
            code = {
                "failed": report + "raise SystemExit(1)",
                "timed_out": "import time; time.sleep(10)",
                "killed": kill.format("SIGKILL"),
                # A fatal signal without a core dump avoids host crash collectors.
                "crashed": kill.format("SIGUSR1"),
                "reported_then_killed": report + kill.format("SIGKILL"),
                "missing": "pass",
            }[failure]
            timeout = 0.05 if failure == "timed_out" else 60
            # A reused path must not hide a crash or supply stale timings.
            failure_path.write_text(json.dumps(self._success_result(compiled)))
            failed = benchmark.run_worker_process(
                compiled,
                [sys.executable, "-c", code],
                failure_path,
                root / f"{failure}.log",
                timeout,
            )
        self.assertEqual(success["status"], "success")
        # Only an external kill is "killed"; a crash or a worker's own report is not.
        crashed = failure in ("crashed", "reported_then_killed")
        self.assertEqual(failed["status"], "failed" if crashed else failure)
        if failure == "reported_then_killed":
            self.assertEqual(failed["error"], "intentional failure")
        errors = benchmark.validate_scenario_results(
            [eager.scenario_id, compiled.scenario_id], [success, failed]
        )
        self.assertIn(compiled.scenario_id, errors[0])
        record = benchmark.dashboard_records(failed)[0]
        expected = benchmark.dashboard_records(self._success_result(compiled))[0]
        self.assertEqual(record["model"], expected["model"])
        self.assertEqual(record["benchmark"]["dtype"], "float32")
        self.assertEqual(record["benchmark"]["extra_info"]["device"], "cpu")
        self.assertEqual(len(errors), 1)

    @parametrize(
        "field",
        (
            "status",
            "compile_wrapper_setup_s",
            "compile_time_s",
            "execution",
            "setup_device_peak",
            "compiler_diagnostics",
            "steady_state_samples_s",
            "compiler_times_s",
            "allocated_bytes",
            "nonfinite_timing",
            "failed_metadata",
            "torch",
            "torch_version",
            "failed_torch",
            "device",
            "dtype",
            "output_summary",
            "workload_details",
            "workload_name",
            "unique_graphs",
            "requested_mode",
            "requested_model",
            "requested_workload",
            "requested_repetitions",
            "resolved_device",
            "resolved_dtype",
        ),
    )
    def test_malformed_child_preserves_other_results(self, field):
        args = ["--model", "toy", "--backend", "eager", "--timeout", "60"]
        args += ["--mode", "eager", "--mode", "full", "--mode", "regional"]
        execution = benchmark._execution_from_args(benchmark._parser().parse_args(args))
        scenarios = [
            dataclasses.replace(scenario, execution=execution)
            for scenario in self._toy_scenarios(("eager", "full", "regional"))
        ]
        payloads = {
            scenario.scenario_id: self._success_result(scenario)
            for scenario in scenarios
        }
        malformed = payloads[scenarios[1].scenario_id]
        if field in ("status", "compile_wrapper_setup_s", "compile_time_s"):
            del malformed[field]
        elif field == "compiler_times_s":
            malformed["compiler_diagnostics"]["compiler_times_s"] = []
        elif field == "allocated_bytes":
            del malformed["request_device_peak"]["allocated_bytes"]
        elif field == "nonfinite_timing":
            malformed["first_request_s"] = float("nan")
        elif field == "failed_metadata":
            malformed.update(status="failed", model=None, error="worker failed")
        elif field == "torch_version":
            malformed["torch"] = {"version": {}}
        elif field == "failed_torch":
            malformed.update(status="failed", torch=None, error="worker failed")
        elif field == "unique_graphs":
            del malformed["compiler_diagnostics"]["unique_graphs"]
        elif field == "requested_mode":
            malformed.update(mode="eager", compiled_targets=[])
            malformed["compiler_diagnostics"]["unique_graphs"] = 0
        elif field == "requested_model":
            malformed["model"]["revision"] = "wrong-revision"
        elif field == "requested_workload":
            malformed["workload"]["parameters"]["num_inference_steps"] = 1
        elif field == "workload_name":
            malformed["workload"]["name"] = "invalid"
        elif field == "requested_repetitions":
            malformed["execution"]["repetitions"] = 1
            malformed["steady_state_samples_s"] = [0.3]
        elif field == "resolved_device":
            malformed["device"] = "cuda:0"
        elif field == "resolved_dtype":
            malformed["dtype"] = "float16"
        else:
            malformed[field] = None
        run_worker = benchmark.run_worker_process

        def run_child(scenario, command, result_path, log_path, timeout_s, env):
            code = (
                "import sys; from pathlib import Path; "
                "Path(sys.argv[1]).write_text(sys.argv[2])"
            )
            command = [
                sys.executable,
                "-c",
                code,
                str(result_path),
                json.dumps(payloads[scenario.scenario_id]),
            ]
            return run_worker(scenario, command, result_path, log_path, timeout_s, env)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(benchmark, "run_worker_process", side_effect=run_child),
        ):
            output = Path(directory) / "results.csv"
            exit_code = benchmark.main([*args, "--output", str(output)])
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
            records = [
                json.loads(line)
                for line in output.with_suffix(".json").read_text().splitlines()
            ]
        self.assertEqual(exit_code, 1)
        self.assertEqual(
            [row["status"] for row in rows], ["success", "malformed", "success"]
        )
        self.assertIn("; log: ", rows[1]["error"])
        # Failures resolve "auto" so they share a dashboard series with successes.
        self.assertEqual([row["dtype"] for row in rows], ["float32"] * 3)
        self.assertEqual([row["device"] for row in rows], ["cpu"] * 3)
        self.assertEqual(
            [
                record["benchmark"]["extra_info"]["mode"]
                for record in records
                if record["metric"]["name"] == "steady_state_latency_s"
            ],
            ["eager", "regional"],
        )
        failures = [
            record
            for record in records
            if record["metric"]["name"] == "scenario_status"
        ]
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["benchmark"]["dtype"], "float32")
        version = failures[0]["benchmark"]["extra_info"]["torch_version"]
        self.assertEqual(version, torch.__version__)
        self.assertEqual(
            failures[0]["metric"]["extra_info"]["benchmark_values"], ["malformed"]
        )

    def test_output_comparison_requires_matching_scenarios(self):
        eager, compiled = self._toy_scenarios(("eager", "full"))
        other = dataclasses.replace(
            compiled, execution=dataclasses.replace(compiled.execution, dtype="float16")
        )
        with self.assertRaisesRegex(ValueError, "matching"):
            benchmark._compare_outputs([eager, other], [], {})
        with self.assertRaisesRegex(ValueError, "only one reference"):
            benchmark._compare_outputs([eager, eager], [], {})

    def test_missing_output_does_not_abort_comparisons(self):
        scenarios = self._toy_scenarios(("eager", "full", "regional", "hierarchical"))
        results = [self._success_result(scenario) for scenario in scenarios[:-1]]
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory) / "sample.pt"
            torch.save(torch.ones(2), sample)
            paths = {scenarios[i].scenario_id: sample for i in (0, 2)}
            benchmark._compare_outputs(scenarios, results, paths)
        self.assertEqual(
            [r["status"] for r in results], ["success", "failed", "success"]
        )
        self.assertIn("relative RMS", results[2]["output_check"])

    def test_interruption_reaps_worker(self):
        wait = benchmark.subprocess.Popen.wait
        processes = []

        def interrupt_wait(process, timeout=None):
            if not processes:
                processes.append(process)
                raise KeyboardInterrupt("cancelled worker")
            return wait(process, timeout)

        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                mock.patch.object(benchmark.subprocess.Popen, "wait", interrupt_wait),
            ):
                root = Path(directory)
                with self.assertRaisesRegex(KeyboardInterrupt, "cancelled worker"):
                    benchmark.run_worker_process(
                        self._scenario("toy"),
                        [sys.executable, "-c", "import time; time.sleep(60)"],
                        root / "result.json",
                        root / "worker.log",
                        30,
                    )
                self.assertEqual(len(processes), 1)
                # The worker sleeps for 60s, so only a kill ends it this early.
                if IS_WINDOWS:
                    self.assertNotEqual(processes[0].returncode, 0)
                else:
                    self.assertEqual(processes[0].returncode, -benchmark.signal.SIGKILL)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    wait(process)

    @parametrize("check_outputs", (False, True))
    @parametrize("interrupt", (KeyboardInterrupt, SystemExit, RuntimeError))
    def test_interruption_preserves_finished_results(self, check_outputs, interrupt):
        scenarios = self._toy_scenarios(("eager", "full", "hierarchical"))
        completed = [self._success_result(scenario) for scenario in scenarios[:2]]
        del completed[0]["output_check"]
        completed[1]["output_check"] = "reference"
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                benchmark,
                "run_worker_process",
                side_effect=[*completed, interrupt("stopped")],
            ),
        ):
            output = Path(directory) / "results.csv"
            with self.assertRaisesRegex(interrupt, "stopped"):
                benchmark._run_scenarios(scenarios, output, check_outputs)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
            records = [
                json.loads(line)
                for line in output.with_suffix(".json").read_text().splitlines()
            ]
        self.assertEqual([row["mode"] for row in rows], ["eager", "full"])
        expected = "failed" if check_outputs else "success"
        self.assertEqual([row["status"] for row in rows], [expected, expected])
        samples = [json.loads(row["steady_state_samples_s"]) for row in rows]
        self.assertEqual(samples, [[0.3], [0.3]])
        if check_outputs:
            self.assertEqual(
                [record["metric"]["name"] for record in records],
                ["scenario_status"] * 2,
            )
            reason = (
                "RuntimeError: stopped"
                if interrupt is RuntimeError
                else "run interrupted"
            )
            for row in rows:
                self.assertIn("output comparison not completed", row["error"])
                self.assertIn(reason, row["error"])

    def test_failed_worker_cleanup_preserves_interrupt(self):
        process = mock.Mock(pid=123)
        process.wait.side_effect = KeyboardInterrupt("stopped")
        process.kill.side_effect = PermissionError("cannot kill")
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(benchmark.subprocess, "Popen", return_value=process),
            mock.patch.object(
                benchmark.os,
                "killpg",
                side_effect=PermissionError("cannot kill"),
                create=True,
            ) as killpg,
            self.assertRaisesRegex(KeyboardInterrupt, "stopped") as caught,
        ):
            root = Path(directory)
            benchmark.run_worker_process(
                self._scenario("toy"), [], root / "result.json", root / "worker.log", 30
            )
        self.assertIsInstance(caught.exception.__cause__, PermissionError)
        process.wait.assert_called_once_with(timeout=30)
        if IS_WINDOWS:
            process.kill.assert_called_once_with()
        else:
            killpg.assert_called_once_with(123, benchmark.signal.SIGKILL)

    def test_provenance_excludes_credentials_and_paths(self):
        environment = {
            "OMP_NUM_THREADS": "2",
            "TORCHINDUCTOR_MAX_AUTOTUNE": "1",
            "TORCHINDUCTOR_REDIS_URL": "redis://user:secret@cache.invalid/0",
            "TRITON_API_KEY": "secret",
            "TORCH_UNKNOWN_TOKEN": "secret",
            "CXX": "/private/compiler",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            recorded = benchmark._relevant_environment()
        expected = {"OMP_NUM_THREADS": "2", "TORCHINDUCTOR_MAX_AUTOTUNE": "1"}
        self.assertEqual(recorded, expected)
        result = self._success_result(self._toy_scenarios(("eager",))[0])
        result["environment"] = recorded
        result["traceback"] = "private traceback"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.csv"
            benchmark.write_outputs(output, [result])
            with output.open(newline="") as file:
                provenance = json.loads(next(csv.DictReader(file))["provenance"])
            self.assertEqual(provenance["environment"], expected)
            self.assertNotIn("traceback", provenance)

    def test_measured_outputs_are_released_between_requests(self):
        scenario = self._scenario("toy")
        scenario = dataclasses.replace(
            scenario,
            execution=dataclasses.replace(
                scenario.execution, warmups=1, repetitions=3, num_threads=None
            ),
        )
        outputs = []

        def pipeline():
            if outputs:
                self.assertIsNone(outputs[-1]())
            value = torch.ones(1)
            outputs.append(weakref.ref(value))
            return {"images": value}

        loaded = benchmark.LoadedPipeline(
            pipeline, torch.nn.Identity(), lambda: ((), {}), ("images",)
        )
        with (
            self._mock_toy_loader(return_value=loaded),
            torch.random.fork_rng(devices=[]),
        ):
            benchmark.execute_scenario(scenario)
        self.assertEqual(len(outputs), 5)

    @parametrize("mode", ("full", "regional", "hierarchical"))
    def test_compiled_toy_matches_eager(self, mode):
        scenario = self._scenario("toy")
        execution = dataclasses.replace(
            scenario.execution, num_threads=None, repetitions=2
        )
        eager = dataclasses.replace(scenario, execution=execution)
        with torch.random.fork_rng(devices=[]):
            expected = benchmark.execute_scenario(eager)
            actual = benchmark.execute_scenario(dataclasses.replace(eager, mode=mode))
        self.assertEqual(actual["output_summary"], expected["output_summary"])
        self.assertEqual(len(actual["steady_state_samples_s"]), 2)
        self.assertTrue(actual["compiled_targets"])
        self.assertIn("Dynamo", actual["compile_time_definition"])

    def test_steady_state_recompilation_is_rejected(self):
        scenario = self._scenario("toy", "full")
        scenario = dataclasses.replace(
            scenario,
            execution=dataclasses.replace(
                scenario.execution, repetitions=2, num_threads=None
            ),
        )
        model = torch.nn.Linear(4, 4)
        rows = iter((1, 2, 3))

        def make_request():
            return (torch.randn(next(rows), 4),), {}

        loaded = benchmark.LoadedPipeline(model, model, make_request, ())
        with (
            self._mock_toy_loader(return_value=loaded),
            self.assertRaisesRegex(RuntimeError, "during steady-state measurement"),
        ):
            benchmark.execute_scenario(scenario)

    def test_reference_failure_keeps_eager_timings(self):
        scenarios = [_denoise_scenario(mode) for mode in ("eager", "full")]

        def high_precision_reference():
            raise torch.OutOfMemoryError("out of memory")

        loaded = benchmark.LoadedPipeline(
            lambda: torch.ones(2),
            torch.nn.Identity(),
            lambda: ((), {}),
            (),
            high_precision_reference=high_precision_reference,
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = {
                scenario.scenario_id: Path(directory) / f"{scenario.mode}.pt"
                for scenario in scenarios
            }
            with (
                mock.patch.dict(
                    benchmark.RECIPES["denoise_step"],
                    tiny_sd3=dataclasses.replace(
                        benchmark.RECIPES["denoise_step"]["tiny_sd3"],
                        loader=mock.Mock(return_value=loaded),
                    ),
                ),
                mock.patch("traceback.print_exc"),
                torch.random.fork_rng(devices=[]),
            ):
                eager = benchmark.execute_scenario(
                    scenarios[0], str(paths[scenarios[0].scenario_id])
                )
            self.assertFalse(
                benchmark._reference_path(paths[scenarios[0].scenario_id]).exists()
            )
            torch.save(torch.ones(2), paths[scenarios[1].scenario_id])
            results = [eager, self._success_result(scenarios[1])]
            benchmark._compare_outputs(scenarios, results, paths)
        self.assertEqual(eager["status"], "success")
        self.assertEqual(eager["output_check"], "reference failed")
        self.assertIn("OutOfMemoryError", eager["reference_error"])
        records = benchmark.dashboard_records(eager)
        metrics = [record["metric"]["name"] for record in records]
        self.assertIn("steady_state_median_s", metrics)
        compiled = results[1]
        self.assertEqual(compiled["status"], "failed")
        self.assertEqual(compiled["output_check"], "reference unavailable")
        self.assertIn("high-precision reference failed", compiled["error"])

    def test_high_precision_reference_bounds_compiled_error(self):
        scenarios = [_denoise_scenario(mode) for mode in ("eager", "full", "regional")]
        generator = torch.Generator().manual_seed(0)
        high = torch.randn(4096, generator=generator, dtype=torch.float64)

        def perturbed(scale):
            noise = torch.randn(4096, generator=generator, dtype=torch.float64)
            return (high + scale * noise).float()

        eager = perturbed(1e-2)
        loaded = benchmark.LoadedPipeline(
            lambda: eager,
            torch.nn.Identity(),
            lambda: ((), {}),
            (),
            high_precision_reference=lambda: high,
        )
        with tempfile.TemporaryDirectory() as directory:
            paths = {
                scenario.scenario_id: Path(directory) / f"{scenario.mode}.pt"
                for scenario in scenarios
            }
            eager_path = str(paths[scenarios[0].scenario_id])
            with mock.patch.dict(
                benchmark.RECIPES["denoise_step"],
                tiny_sd3=dataclasses.replace(
                    benchmark.RECIPES["denoise_step"]["tiny_sd3"],
                    loader=mock.Mock(return_value=loaded),
                ),
            ):
                results = [benchmark.execute_scenario(scenarios[0], eager_path)]
            torch.save(perturbed(1e-2), paths[scenarios[1].scenario_id])
            torch.save(perturbed(1e-1), paths[scenarios[2].scenario_id])
            results += [self._success_result(scenario) for scenario in scenarios[1:]]
            benchmark._compare_outputs(scenarios, results, paths)
        eager_result, close, far = results
        self.assertEqual(eager_result["output_check"], "reference")
        self.assertIsNone(eager_result["reference_error"])
        self.assertEqual(close["status"], "success", close.get("error"))
        self.assertIn("relative RMS error vs torch.float64", close["output_check"])
        self.assertEqual(far["status"], "failed")
        self.assertIn("bound 2 x eager", far["error"])

    @parametrize("case", ("captured", "empty", "skipped"))
    def test_cudagraph_diagnostics(self, case):
        from torch._dynamo.utils import counters

        captured = case != "empty"
        leaf = SimpleNamespace(graph=object() if captured else None, children={})
        child = SimpleNamespace(
            graph=object() if captured else None, children={1: [leaf]}
        )
        root = SimpleNamespace(graph=None, children={0: [child]})
        manager = SimpleNamespace(get_roots=lambda: iter([root]))
        module = SimpleNamespace(get_manager=lambda *args, **kwargs: manager)
        values = {
            "stats": {"unique_graphs": 1},
            "inductor": {"cudagraph_skips": int(case == "skipped")},
        }
        with (
            mock.patch.dict(counters, values, clear=True),
            mock.patch.dict(sys.modules, {"torch._inductor.cudagraph_trees": module}),
        ):
            if case == "captured":
                diagnostics = benchmark._compiler_diagnostics("full", "cuda:0", True)
                self.assertEqual(diagnostics["cudagraph_capture_count"], 2)
            else:
                message = "skipped them 1 time" if captured else "no graph capture"
                with self.assertRaisesRegex(RuntimeError, message):
                    benchmark._compiler_diagnostics("full", "cuda:0", True)

    def test_hierarchical_requires_nested_region(self):
        from torch._dynamo.utils import compilation_time_metrics, counters

        with (
            mock.patch.dict(counters, {"stats": {"unique_graphs": 1}}, clear=True),
            mock.patch.dict(compilation_time_metrics, {}, clear=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "no nested region"):
                benchmark._compiler_diagnostics("hierarchical", "cpu", False)
            compilation_time_metrics["invoke_subgraph_trace"] = [0.1]
            benchmark._compiler_diagnostics("hierarchical", "cpu", False)

    def test_extract_tensor_handles_pipeline_outputs(self):
        import numpy as np
        from PIL import Image

        pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        expected = torch.from_numpy(pixels).expand(2, 2, 2, 3)
        fields = ("images", "frames")
        for output in (
            {"images": [Image.fromarray(pixels)] * 2},
            SimpleNamespace(frames=np.stack([pixels, pixels])),
        ):
            self.assertEqual(benchmark._extract_tensor(output, fields), expected)
        stacked = benchmark._extract_tensor((torch.ones(3), torch.ones(3)), fields)
        self.assertEqual(stacked, torch.ones(2, 3))
        with self.assertRaisesRegex(TypeError, "cannot extract a tensor"):
            benchmark._extract_tensor(object(), fields)

    def test_pipeline_output_check(self):
        eager = torch.tensor([3.0, 4.0])
        check = benchmark._check_pipeline_output(torch.tensor([3.0, 4.5]), eager)
        self.assertEqual(check, "unbounded: relative RMS difference vs eager 0.1")
        for actual, message in (
            (eager.reshape(2, 1), "does not match eager"),
            (eager.double(), "does not match eager"),
            (torch.tensor([3.0, float("inf")]), "non-finite"),
        ):
            with self.assertRaisesRegex(AssertionError, message):
                benchmark._check_pipeline_output(actual, eager)

    @parametrize("case", ("eager_nan", "eager_zeros", "compiled_nan", "compiled_zeros"))
    def test_output_check_rejects_unusable_outputs(self, case):
        scenarios = self._toy_scenarios(("eager", "full"))
        results = [self._success_result(scenario) for scenario in scenarios]
        values = {
            "eager_nan": (float("nan"), 1.0),
            "eager_zeros": (0.0, 1.0),
            "compiled_nan": (1.0, float("nan")),
            "compiled_zeros": (1, 0),
        }[case]
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for scenario, value in zip(scenarios, values):
                path = Path(directory) / f"{scenario.mode}.pt"
                dtype = torch.uint8 if case == "compiled_zeros" else torch.float32
                torch.save(torch.tensor([value], dtype=dtype), path)
                paths[scenario.scenario_id] = path
            benchmark._compare_outputs(scenarios, results, paths)
        eager, compiled = results
        self.assertEqual(compiled["status"], "failed")
        if case.startswith("compiled"):
            self.assertEqual(eager["output_check"], "reference")
            self.assertEqual(compiled["output_check"], "failed")
            problem = "non-finite" if case == "compiled_nan" else "all zeros"
            self.assertIn(problem, compiled["error"])
        else:
            self.assertEqual(eager["status"], "failed")
            problem = "non-finite" if case == "eager_nan" else "all zeros"
            self.assertIn(problem, eager["error"])
            self.assertEqual(compiled["output_check"], "reference unavailable")

    @parametrize("failure", ("worker_failed", "missing_sample"))
    def test_output_check_requires_eager_reference(self, failure):
        scenarios = self._toy_scenarios(("eager", "full"))
        results = [self._success_result(scenario) for scenario in scenarios]
        if failure == "worker_failed":
            results[0].update(status="failed", error="eager worker failed")
        with tempfile.TemporaryDirectory() as directory:
            paths = {
                scenario.scenario_id: Path(directory) / f"{scenario.mode}.pt"
                for scenario in scenarios
            }
            benchmark._compare_outputs(scenarios, results, paths)
            output = Path(directory) / "results.csv"
            benchmark.write_outputs(output, results)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
        compiled = results[1]
        self.assertEqual(compiled["status"], "failed")
        self.assertEqual(compiled["output_check"], "reference unavailable")
        self.assertEqual(json.loads(rows[1]["steady_state_samples_s"]), [0.3])
        records = benchmark.dashboard_records(compiled)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["metric"]["name"], "scenario_status")
        self.assertNotIn("benchmark_values", records[0]["metric"])

    @parametrize("corrupt_mode", ("eager", "full"))
    @parametrize(
        "payload", ("empty", "invalid_pickle", "truncated", "non_tensor", "meta")
    )
    def test_corrupt_output_preserves_other_results(self, corrupt_mode, payload):
        scenarios = self._toy_scenarios(("eager", "full", "regional"))

        def run_worker(scenario, command, result_path, log_path, timeout_s, env):
            config = json.loads(Path(command[-1]).read_text())
            scenario = benchmark._scenario_from_dict(config["scenario"])
            sample = Path(config["sample_path"])
            if scenario.mode == corrupt_mode:
                if payload == "meta":
                    torch.save(torch.ones(1, device="meta"), sample)
                elif payload == "non_tensor":
                    torch.save({}, sample)
                else:
                    data = {
                        "empty": b"",
                        "invalid_pickle": b"not a checkpoint",
                        "truncated": b"\x80",
                    }
                    sample.write_bytes(data[payload])
            else:
                torch.save(torch.ones(2), sample)
            return self._success_result(scenario)

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(benchmark, "run_worker_process", side_effect=run_worker),
        ):
            output = Path(directory) / "results.csv"
            results, errors = benchmark._run_scenarios(scenarios, output, True)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertTrue(errors)
        expected = ["success", "failed", "success"]
        if corrupt_mode == "eager":
            expected = ["failed"] * 3
        self.assertEqual([result["status"] for result in results], expected)
        self.assertEqual([row["status"] for row in rows], expected)
        self.assertEqual(len(rows), 3)

    # File names from the pinned revisions; "unused" files must not be downloaded.
    @parametrize(
        "name,needed,unused",
        (
            subtest(
                (
                    "auraflow",
                    ("model_index.json", "text_encoder/model.safetensors"),
                    (
                        "aura_flow_0.3.safetensors",
                        "text_encoder/model.fp16.safetensors",
                        "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
                        "vae/diffusion_pytorch_model.fp16.safetensors",
                    ),
                ),
                name="auraflow",
            ),
            subtest(
                (
                    "flux",
                    ("model_index.json", "transformer/config.json"),
                    ("flux1-dev.safetensors", "ae.safetensors"),
                ),
                name="flux",
            ),
            subtest(
                (
                    "wan",
                    ("image_encoder/model.safetensors", "vae/config.json"),
                    ("assets/logo.png", "examples/i2v_input.JPG"),
                ),
                name="wan",
            ),
            subtest(
                (
                    "ltx",
                    ("model_index.json", "vae/diffusion_pytorch_model.safetensors"),
                    ("media/trailer.gif",),
                ),
                name="ltx",
            ),
        ),
    )
    def test_prefetch_excludes_unused_weights(self, name, needed, unused):
        model = benchmark.RECIPES["pipeline"][name].model
        artifacts = model.artifacts
        self.assertEqual(artifacts[0].repo_id, model.checkpoint)
        self.assertEqual(artifacts[0].revision, model.revision)
        snapshot = mock.Mock(return_value="snapshot")
        download = mock.Mock(return_value="file")
        hub = SimpleNamespace(snapshot_download=snapshot, hf_hub_download=download)
        errors = SimpleNamespace(
            GatedRepoError=type("GatedRepoError", (Exception,), {})
        )
        with mock.patch.dict(
            sys.modules, {"huggingface_hub": hub, "huggingface_hub.utils": errors}
        ):
            benchmark._prefetch(artifacts)
        self.assertEqual(snapshot.call_args.kwargs["repo_id"], artifacts[0].repo_id)
        self.assertEqual(snapshot.call_args.kwargs["revision"], artifacts[0].revision)
        patterns = snapshot.call_args.kwargs["ignore_patterns"]
        for filename in needed:
            self.assertFalse(
                any(fnmatchcase(filename, pattern) for pattern in patterns)
            )
        for filename in unused:
            self.assertTrue(any(fnmatchcase(filename, pattern) for pattern in patterns))
        self.assertIsNone(snapshot.call_args.kwargs["allow_patterns"])
        files = [
            {
                "repo_id": artifact.repo_id,
                "revision": artifact.revision,
                "filename": artifact.filename,
                "repo_type": artifact.repo_type,
            }
            for artifact in artifacts
            if artifact.filename is not None
        ]
        self.assertEqual([call.kwargs for call in download.call_args_list], files)

    def test_distinct_artifact_revisions(self):
        base = benchmark.RECIPES["pipeline"]["wan"].model.artifacts[0]
        other = dataclasses.replace(base, revision="another-revision")
        self.assertNotEqual(base.key, other.key)

    def test_pipeline_scenario_round_trip(self):
        scenario = self._scenario("auraflow")
        serialized = json.loads(json.dumps(benchmark._scenario_to_dict(scenario)))
        self.assertEqual(benchmark._scenario_from_dict(serialized), scenario)
        other = dataclasses.replace(scenario.execution, dtype="float16")
        self.assertNotEqual(
            scenario.scenario_id,
            dataclasses.replace(scenario, execution=other).scenario_id,
        )

    def test_toy_request_is_repeatable_without_gradients(self):
        recipe = benchmark.RECIPES["pipeline"]["toy"]
        with torch.random.fork_rng(devices=[]), torch.enable_grad():
            loaded = recipe.loader(self._scenario("toy"), {}, "cpu", torch.float32)
            args, kwargs = loaded.make_request()
            first = loaded.pipeline(*args, **kwargs)["images"]
            args, kwargs = loaded.make_request()
            second = loaded.pipeline(*args, **kwargs)["images"]
        self.assertFalse(first.requires_grad)
        self.assertEqual(first, second)

    @parametrize(
        "name,pipeline_name,fields",
        (
            ("tiny_stable_diffusion", "StableDiffusionPipeline", ("images", "frames")),
            ("ltx", "LTXConditionPipeline", ("frames",)),
            ("flux", "FluxPipeline", ("images", "frames")),
        ),
    )
    def test_pipeline_uses_pinned_snapshot(self, name, pipeline_name, fields):
        recipe = benchmark.RECIPES["pipeline"][name]
        scenario = self._scenario(name)
        pipeline_cls = mock.Mock()
        diffusers = SimpleNamespace(**{pipeline_name: pipeline_cls})
        paths = {recipe.model.artifacts[0].key: "snapshot"}
        with mock.patch.dict(sys.modules, {"diffusers": diffusers}):
            pipeline = pipeline_cls.from_pretrained.return_value
            pipeline.to.return_value = pipeline
            pipeline.components = {}
            pipeline.scheduler.config = {}
            loaded = recipe.loader(scenario, paths, "cpu", torch.float32)
        options = {"safety_checker": None} if name == "tiny_stable_diffusion" else {}
        pipeline_cls.from_pretrained.assert_called_once_with(
            "snapshot", torch_dtype=torch.float32, **options
        )
        expected = (
            pipeline.unet if name == "tiny_stable_diffusion" else pipeline.transformer
        )
        self.assertIs(loaded.component, expected)
        self.assertEqual(loaded.output_fields, fields)

    def test_video_dependencies(self):
        self.assertIn("ftfy", benchmark.RECIPES["pipeline"]["wan"].model.dependencies)
        self.assertIn(
            "sentencepiece", benchmark.RECIPES["pipeline"]["ltx"].model.dependencies
        )
        self.assertIn(
            "protobuf", benchmark.RECIPES["pipeline"]["ltx"].model.dependencies
        )

    def test_auraflow_uses_prefetched_config(self):
        recipe = benchmark.RECIPES["pipeline"]["auraflow"]
        scenario = self._scenario("auraflow")
        base, gguf = recipe.model.artifacts
        paths = {base.key: "pinned-base", gguf.key: "pinned.gguf"}
        diffusers = SimpleNamespace(
            AuraFlowPipeline=mock.Mock(),
            AuraFlowTransformer2DModel=mock.Mock(),
            GGUFQuantizationConfig=mock.Mock(),
        )
        with (
            mock.patch.dict(sys.modules, {"diffusers": diffusers}),
            mock.patch.object(benchmark, "_finish_loading"),
        ):
            recipe.loader(scenario, paths, "cpu", torch.float32)
        diffusers.AuraFlowTransformer2DModel.from_single_file.assert_called_once_with(
            paths[gguf.key],
            config=paths[base.key],
            subfolder="transformer",
            local_files_only=True,
            quantization_config=diffusers.GGUFQuantizationConfig.return_value,
            torch_dtype=torch.float32,
        )
        diffusers.GGUFQuantizationConfig.assert_called_once_with(
            compute_dtype=torch.float32
        )
        diffusers.AuraFlowPipeline.from_pretrained.assert_called_once_with(
            paths[base.key],
            torch_dtype=torch.float32,
            transformer=diffusers.AuraFlowTransformer2DModel.from_single_file.return_value,
        )

    def test_wan_request_contract(self):
        from PIL import Image

        recipe = benchmark.RECIPES["pipeline"]["wan"]
        scenario = self._scenario("wan")
        model, image = recipe.model.artifacts
        paths = {model.key: "pinned-model", image.key: "pinned-image.png"}
        diffusers = SimpleNamespace(
            AutoencoderKLWan=mock.Mock(), WanImageToVideoPipeline=mock.Mock()
        )
        encoder = mock.Mock()
        transformers = SimpleNamespace(CLIPVisionModel=encoder)
        pipeline = diffusers.WanImageToVideoPipeline.from_pretrained.return_value
        source = Image.new("RGB", (640, 480), "red")
        with (
            mock.patch.dict(
                sys.modules, {"diffusers": diffusers, "transformers": transformers}
            ),
            mock.patch.object(Image, "open", return_value=source) as open_image,
            mock.patch.object(benchmark, "_finish_loading") as finish,
        ):
            recipe.loader(scenario, paths, "cpu", torch.bfloat16)
        open_image.assert_called_once_with(paths[image.key])
        encoder.from_pretrained.assert_called_once_with(
            paths[model.key], subfolder="image_encoder", torch_dtype=torch.float32
        )
        diffusers.AutoencoderKLWan.from_pretrained.assert_called_once_with(
            paths[model.key], subfolder="vae", torch_dtype=torch.float32
        )
        diffusers.WanImageToVideoPipeline.from_pretrained.assert_called_once_with(
            paths[model.key],
            vae=diffusers.AutoencoderKLWan.from_pretrained.return_value,
            image_encoder=encoder.from_pretrained.return_value,
            torch_dtype=torch.bfloat16,
        )
        self.assertEqual(finish.call_args.args, (pipeline, scenario, "cpu"))
        self.assertEqual(finish.call_args.kwargs["output_fields"], ("frames",))
        image_factory = finish.call_args.kwargs["mutable_parameters"]["image"]
        first = image_factory()
        first.putpixel((0, 0), (0, 0, 0))
        second = image_factory()
        self.assertEqual(second.size, (720, 544))
        self.assertEqual(second.getpixel((0, 0)), (255, 0, 0))

    @parametrize(
        "model,workload,loader",
        (
            ("toy", None, "_load_toy"),
            ("sd35_medium", None, "_load_sd35_medium"),
            ("sd35_medium", "denoise_step", "_load_sd35_medium_denoise_step"),
            ("tiny_sd3", "denoise_step", "_load_tiny_sd3_denoise_step"),
        ),
    )
    def test_workload_dispatch(self, model, workload, loader):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                benchmark, "_run_scenarios", return_value=([], [])
            ) as run_scenarios,
            mock.patch("sys.stderr"),
        ):
            args = [
                "--model",
                model,
                "--mode",
                "eager",
                "--mode",
                "regional",
                "--device",
                "cpu",
            ]
            args += ["--output", str(Path(directory) / "results.csv")]
            if workload is not None:
                args += ["--workload", workload]
            self.assertEqual(benchmark.main(args), 0)
        scenarios = run_scenarios.call_args.args[0]
        self.assertEqual(
            [scenario.mode for scenario in scenarios], ["eager", "regional"]
        )
        for scenario in scenarios:
            self.assertEqual(scenario.workload.name, workload or "pipeline")
            recipe = benchmark.RECIPES[scenario.workload.name][scenario.model.name]
            self.assertEqual(recipe.loader.__name__, loader)
            self.assertIn(f":{scenario.workload.name}:", scenario.scenario_id)

    @parametrize(
        "flags,expected,label",
        (
            subtest(
                (
                    ("--workload", "denoise_step", "--batch-size", "3"),
                    {"num_images_per_prompt": 3},
                    "denoise_step[num_images_per_prompt=3]",
                ),
                name="denoise_batch",
            ),
            subtest(
                (
                    ("--guidance-scale", "1", "--height", "512", "--width", "768"),
                    {"guidance_scale": 1.0, "height": 512, "width": 768},
                    "pipeline[guidance_scale=1.0,height=512,width=768]",
                ),
                name="pipeline_shape_and_cfg",
            ),
            subtest(
                (("--height", "1024", "--guidance-scale", "4.5"), {}, "pipeline"),
                name="recipe_defaults",
            ),
            # A denoiser forward only depends on whether CFG is enabled.
            subtest(
                (("--workload", "denoise_step", "--guidance-scale", "7"), {}, None),
                name="denoise_cfg",
            ),
            subtest(
                (
                    ("--workload", "denoise_step", "--guidance-scale", "0.5"),
                    {"guidance_scale": 1.0},
                    "denoise_step[guidance_scale=1.0]",
                ),
                name="denoise_no_cfg",
            ),
        ),
    )
    def test_workload_overrides(self, flags, expected, label):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(
                benchmark, "_run_scenarios", return_value=([], [])
            ) as run_scenarios,
        ):
            args = [
                "--model",
                "sd35_medium",
                "--mode",
                "eager",
                "--device",
                "cpu",
                *flags,
            ]
            args += ["--output", str(Path(directory) / "results.csv")]
            self.assertEqual(benchmark.main(args), 0)
        scenario = run_scenarios.call_args.args[0][0]
        workload = scenario.workload
        recipe = benchmark.RECIPES[workload.name]["sd35_medium"]
        self.assertEqual(
            workload.parameters, {**recipe.workload.parameters, **expected}
        )
        self.assertEqual(workload.overrides, expected)
        label = label or workload.name
        self.assertTrue(scenario.scenario_id.startswith(f"sd35_medium:{label}:"))
        record = benchmark.dashboard_records(self._success_result(scenario))[0]
        self.assertEqual(record["model"]["name"], f"sd35_medium:{label}")

    @parametrize(
        "flags,message",
        (
            subtest((("--batch-size", "0"), "--batch-size must be"), name="zero_batch"),
            subtest((("--guidance-scale", "nan"), "must be finite"), name="nan_cfg"),
            subtest((("--guidance-scale", "-1"), "must be finite"), name="negative"),
            subtest((("--height", "1000"), "multiples of 16"), name="height"),
            subtest(
                (("--model", "toy", "--batch-size", "2"), "not supported for toy"),
                name="fixed_recipe",
            ),
            subtest(
                (("--model", "tiny_sd3"), "--model tiny_sd3 requires --workload"),
                name="missing_workload",
            ),
            subtest(
                (("--model", "toy", "--workload", "denoise_step"), "workload pipeline"),
                name="wrong_workload",
            ),
        ),
    )
    def test_workload_arguments_rejected_before_workers(self, flags, message):
        args = ["--model", "sd35_medium", "--mode", "eager", "--device", "cpu", *flags]
        with mock.patch.object(benchmark, "_run_scenarios") as run_scenarios:
            self.assertIn(message, self._main_error(args))
        run_scenarios.assert_not_called()

    def test_scenario_round_trip(self):
        recipe = benchmark.RECIPES["denoise_step"]["sd35_medium"]
        scenario = dataclasses.replace(
            _denoise_scenario(num_images_per_prompt=2),
            model=recipe.model,
        )
        self.assertTrue(recipe.model.artifacts[0].allow_patterns)
        value = json.loads(json.dumps(benchmark._scenario_to_dict(scenario)))
        self.assertEqual(benchmark._scenario_from_dict(value), scenario)
        unknown = dataclasses.replace(scenario.workload, name="unknown")
        with self.assertRaisesRegex(ValueError, "invalid workload"):
            benchmark._validate_worker_scenario(
                dataclasses.replace(scenario, workload=unknown), "cpu"
            )

    def test_workload_is_part_of_result_identity(self):
        results = []
        for workload in benchmark.WORKLOADS:
            recipe = benchmark.RECIPES[workload]["sd35_medium"]
            scenario = dataclasses.replace(
                self._toy_scenarios(("full",))[0],
                model=recipe.model,
                workload=recipe.workload,
            )
            result = self._success_result(scenario)
            result["workload_details"] = {
                "height": 1024,
                "width": 1024,
                "requested_batch_size": 1,
                "effective_batch_size": 2,
                "conditioning_length": 333,
                "guidance_scale": 4.5,
            }
            results.append(result)
        pipeline, denoise_step = results
        self.assertNotEqual(pipeline["scenario_id"], denoise_step["scenario_id"])
        records = [benchmark.dashboard_records(result)[0] for result in results]
        self.assertEqual(records[0]["model"]["backend"], records[1]["model"]["backend"])
        self.assertEqual(
            [record["model"]["name"] for record in records],
            ["sd35_medium:pipeline", "sd35_medium:denoise_step"],
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.csv"
            benchmark.write_outputs(output, results)
            with output.open(newline="") as file:
                rows = list(csv.DictReader(file))
        self.assertEqual([row["workload"] for row in rows], list(benchmark.WORKLOADS))
        self.assertEqual(
            [row["output_boundary"] for row in rows], ["latent", "denoiser_prediction"]
        )
        for row in rows:
            self.assertEqual(row["checkpoint_revision"], pipeline["model"]["revision"])
            self.assertEqual(row["cudagraphs"], "False")
            self.assertEqual(
                (row["requested_batch_size"], row["effective_batch_size"]), ("1", "2")
            )
            self.assertEqual(row["conditioning_length"], "333")

    def test_csv_falls_back_to_workload_parameters(self):
        recipe = benchmark.RECIPES["pipeline"]["flux"]
        scenario = dataclasses.replace(
            self._toy_scenarios(("full",))[0],
            model=recipe.model,
            workload=recipe.workload,
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.csv"
            benchmark.write_outputs(output, [self._success_result(scenario)])
            with output.open(newline="") as file:
                (row,) = csv.DictReader(file)
        dimensions = (row["height"], row["width"], row["guidance_scale"])
        self.assertEqual(dimensions, ("1024", "1024", "3.5"))
        self.assertEqual(row["effective_batch_size"], "")

    def test_sd35_artifacts_and_gated_access(self):
        def selected(artifact, filename):
            ignored = any(fnmatchcase(filename, p) for p in artifact.ignore_patterns)
            allowed = not artifact.allow_patterns or any(
                fnmatchcase(filename, p) for p in artifact.allow_patterns
            )
            return allowed and not ignored

        (pipeline,) = benchmark.RECIPES["pipeline"]["sd35_medium"].model.artifacts
        (denoise,) = benchmark.RECIPES["denoise_step"]["sd35_medium"].model.artifacts
        self.assertEqual(
            (pipeline.repo_id, pipeline.revision), (denoise.repo_id, denoise.revision)
        )
        files = {
            "transformer/diffusion_pytorch_model.safetensors": (True, True),
            "transformer/config.json": (True, True),
            "scheduler/scheduler_config.json": (True, True),
            "tokenizer/vocab.json": (True, False),
            "tokenizer/tokenizer_config.json": (True, True),
            "vae/config.json": (True, True),
            "vae/diffusion_pytorch_model.safetensors": (True, False),
            "text_encoder_3/model-00001-of-00002.safetensors": (True, False),
            "text_encoder_3/model.fp16-00001-of-00002.safetensors": (False, False),
            "text_encoder/model.fp16.safetensors": (False, False),
            "text_encoders/t5xxl_fp16.safetensors": (False, False),
            "sd3.5_medium.safetensors": (False, False),
        }
        for filename, expected in files.items():
            actual = (selected(pipeline, filename), selected(denoise, filename))
            self.assertEqual(actual, expected, filename)

        gated = type("GatedRepoError", (Exception,), {})
        snapshot = mock.Mock(side_effect=gated("401"))
        hub = SimpleNamespace(snapshot_download=snapshot, hf_hub_download=mock.Mock())
        errors = SimpleNamespace(GatedRepoError=gated)
        with (
            mock.patch.dict(
                sys.modules, {"huggingface_hub": hub, "huggingface_hub.utils": errors}
            ),
            self.assertRaisesRegex(RuntimeError, "is gated: accept its license"),
        ):
            benchmark._prefetch((denoise,))
        self.assertEqual(
            snapshot.call_args.kwargs["allow_patterns"], list(denoise.allow_patterns)
        )

    def test_sd35_pipeline_contract(self):
        recipe = benchmark.RECIPES["pipeline"]["sd35_medium"]
        scenario = dataclasses.replace(
            self._toy_scenarios(("eager",))[0],
            model=recipe.model,
            workload=recipe.workload,
        )
        self.assertEqual(
            recipe.model.repeated_block_classes, ("JointTransformerBlock",)
        )
        self.assertEqual(recipe.workload.output_boundary, "latent")
        self.assertEqual(recipe.workload.parameters["output_type"], "latent")
        diffusers = SimpleNamespace(StableDiffusion3Pipeline=mock.Mock())
        pipeline = diffusers.StableDiffusion3Pipeline.from_pretrained.return_value
        pipeline.tokenizer_max_length = 77
        (artifact,) = recipe.model.artifacts
        with (
            mock.patch.dict(sys.modules, {"diffusers": diffusers}),
            mock.patch.object(benchmark, "_finish_loading") as finish,
        ):
            benchmark._load_sd35_medium(
                scenario, {artifact.key: "snapshot"}, "cpu", torch.bfloat16
            )
        diffusers.StableDiffusion3Pipeline.from_pretrained.assert_called_once_with(
            "snapshot", torch_dtype=torch.bfloat16
        )
        kwargs = finish.call_args.kwargs
        self.assertEqual(kwargs["output_fields"], ("images",))
        details = kwargs["workload_details"]
        self.assertEqual(details["requested_batch_size"], 1)
        self.assertEqual(details["effective_batch_size"], 2)
        self.assertEqual(details["conditioning_length"], 77 + 256)

    @parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32))
    @parametrize("numel", (512, 4096))
    def test_prediction_check_is_anchored_to_high_precision(self, dtype, numel):
        generator = torch.Generator().manual_seed(0)
        high = torch.randn(numel, generator=generator, dtype=torch.float64)

        def perturbed(scale):
            noise = torch.randn(numel, generator=generator, dtype=torch.float64)
            return (high + scale * noise).to(dtype)

        eager = perturbed(1e-2)
        self.assertIn(
            "passed", benchmark._check_prediction(perturbed(1e-2), eager, high)
        )
        # As in torch._dynamo.utils.same, 2.5x eager's error passes only with the
        # 3x multiplier for half precision or small tensors.
        loose = perturbed(2.5e-2)
        if dtype == torch.float32 and numel >= 1000:
            with self.assertRaisesRegex(AssertionError, "bound 2 x eager"):
                benchmark._check_prediction(loose, eager, high)
        else:
            check = benchmark._check_prediction(loose, eager, high)
            self.assertIn("bound 3 x eager", check)
        for actual, reference, message in (
            (perturbed(5e-2), high, "bound"),
            (perturbed(1e-2).reshape(2, -1), high, "does not match eager"),
            (perturbed(1e-2).to(torch.float64), high, "does not match eager"),
            (perturbed(1e-2), high[1:], "reference .* does not match"),
            (torch.full_like(eager, float("nan")), high, "non-finite"),
            (eager * 10, torch.zeros_like(high), "bound"),
        ):
            with self.assertRaisesRegex(AssertionError, message):
                benchmark._check_prediction(actual, eager, reference)

    def test_prediction_check_rejects_invalid_precision_and_overflow(self):
        eager = torch.ones(2)
        with self.assertRaisesRegex(AssertionError, "float64 reference"):
            benchmark._check_prediction(eager, eager, eager)
        with self.assertRaisesRegex(AssertionError, "unsupported prediction dtype"):
            benchmark._check_prediction(eager.int(), eager.int(), eager.double())
        with self.assertRaisesRegex(AssertionError, "non-finite"):
            benchmark._check_prediction(eager, eager, eager.double() * 1e307)

    @parametrize("reference", ("missing", "non_tensor"))
    def test_prediction_check_requires_high_precision_reference(self, reference):
        scenarios = [_denoise_scenario(mode) for mode in ("eager", "full")]
        results = [self._success_result(scenario) for scenario in scenarios]
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for scenario in scenarios:
                paths[scenario.scenario_id] = Path(directory) / f"{scenario.mode}.pt"
                torch.save(torch.ones(2), paths[scenario.scenario_id])
            if reference == "non_tensor":
                path = benchmark._reference_path(paths[scenarios[0].scenario_id])
                torch.save({}, path)
            benchmark._compare_outputs(scenarios, results, paths)
        self.assertEqual(results[0]["status"], "failed")
        message = "eager.reference.pt" if reference == "missing" else "not a tensor"
        self.assertIn(message, results[0]["error"])
        self.assertEqual(results[1]["output_check"], "reference unavailable")
        self.assertIn("successful eager reference", results[1]["error"])

    @parametrize("phase", ("warmups", "repetitions"))
    def test_prediction_check_requires_matching_requests(self, phase):
        scenarios = [_denoise_scenario(mode) for mode in ("eager", "full")]
        compiled = scenarios[1]
        execution = dataclasses.replace(
            compiled.execution, **{phase: getattr(compiled.execution, phase) + 1}
        )
        scenarios[1] = dataclasses.replace(compiled, execution=execution)
        results = [self._success_result(scenario) for scenario in scenarios]
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for scenario in scenarios:
                path = Path(directory) / f"{scenario.mode}.pt"
                torch.save(torch.ones(2), path)
                paths[scenario.scenario_id] = path
            reference = benchmark._reference_path(paths[scenarios[0].scenario_id])
            torch.save(torch.ones(2, dtype=torch.float64), reference)
            benchmark._compare_outputs(scenarios, results, paths)
        self.assertEqual(results[0]["output_check"], "reference")
        self.assertEqual(results[1]["status"], "failed")
        self.assertEqual(
            results[1]["error"], "eager and compiled ran different numbers of requests"
        )

    def test_prediction_check_rejects_non_finite_reference(self):
        scenarios = [_denoise_scenario(mode) for mode in ("eager", "full")]
        results = [self._success_result(scenario) for scenario in scenarios]
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            for scenario in scenarios:
                paths[scenario.scenario_id] = Path(directory) / f"{scenario.mode}.pt"
                torch.save(torch.ones(2), paths[scenario.scenario_id])
            reference = benchmark._reference_path(paths[scenarios[0].scenario_id])
            torch.save(torch.full((2,), float("nan")), reference)
            benchmark._compare_outputs(scenarios, results, paths)
        eager, compiled = results
        self.assertEqual(eager["status"], "success")
        self.assertEqual(eager["output_check"], "reference failed")
        self.assertEqual(eager["reference_error"], "it contains non-finite values")
        self.assertEqual(compiled["output_check"], "reference unavailable")
        self.assertIn("high-precision reference", compiled["error"])

    @parametrize("guidance_scale", (1.0, 4.5))
    @parametrize("batch_size", (1, 2))
    def test_denoise_inputs_match_pipeline_contract(self, guidance_scale, batch_size):
        scenario = _denoise_scenario(
            guidance_scale=guidance_scale, num_images_per_prompt=batch_size
        )
        loads = [
            benchmark._sd3_denoise_step(
                _SD3TransformerStub(),
                _SD3SchedulerStub(),
                scenario,
                "cpu",
                torch.float32,
                vae_scale_factor=8,
                tokenizer_max_length=4,
            )
            for _ in range(2)
        ]
        requests = [loaded.make_request()[1] for loaded in loads]
        self.assertEqual(requests[0], requests[1])
        inputs = requests[0]
        effective = batch_size * (2 if guidance_scale > 1 else 1)
        details = loads[0].workload_details
        self.assertEqual(details["requested_batch_size"], batch_size)
        self.assertEqual(details["effective_batch_size"], effective)
        self.assertEqual(details["classifier_free_guidance"], guidance_scale > 1)
        self.assertEqual(details["conditioning_length"], 8)
        self.assertEqual(inputs["hidden_states"].shape, (effective, 4, 8, 8))
        self.assertEqual(inputs["encoder_hidden_states"].shape, (effective, 8, 16))
        self.assertEqual(inputs["pooled_projections"].shape, (effective, 8))
        self.assertEqual(inputs["timestep"].shape, (effective,))
        self.assertEqual(inputs["timestep"].stride(), (0,))
        self.assertEqual(inputs["timestep"].dtype, torch.float32)
        if guidance_scale > 1:
            latents = inputs["hidden_states"].chunk(2)
            self.assertEqual(latents[0], latents[1])
        with torch.inference_mode():
            prediction = loads[0].pipeline(**inputs)
        self.assertEqual(prediction.shape, inputs["hidden_states"].shape)
        schedule = loads[0].workload_details["timesteps"]
        following = [loads[0].make_request()[1] for _ in schedule]
        timesteps = [request["timestep"][0].item() for request in following]
        self.assertEqual(timesteps, schedule[1:] + schedule[:1])

    def test_dynamic_shifting_rejected(self):
        scenario = _denoise_scenario()
        with self.assertRaisesRegex(ValueError, "dynamic shifting"):
            benchmark._sd3_denoise_step(
                _SD3TransformerStub(),
                _SD3SchedulerStub(dynamic=True),
                scenario,
                "cpu",
                torch.float32,
                vae_scale_factor=8,
                tokenizer_max_length=4,
            )

    @parametrize(
        "device_name,has_fp64,expected",
        (
            ("cpu", True, "cpu"),
            ("cuda:1", True, "cuda:1"),
            ("mps", False, "cpu"),
            ("xpu:1", True, "xpu:1"),
            ("xpu:1", False, "cpu"),
        ),
    )
    def test_reference_device(self, device_name, has_fp64, expected):
        with mock.patch(
            "torch._inductor.utils.device_supports_fp64", return_value=has_fp64
        ) as supports:
            self.assertEqual(benchmark._reference_device(device_name), expected)
        if device_name == "mps":
            supports.assert_not_called()
        else:
            supports.assert_called_once_with(torch.device(device_name))

    @parametrize("customized", (False, True))
    @parametrize("fails", (False, True))
    @parametrize("dtype", (torch.float32, torch.bfloat16))
    def test_reference_precision_is_restored(self, customized, fails, dtype):
        transformer = _SD3TransformerStub()
        transformer.weight = torch.nn.Parameter(torch.ones(1, dtype=dtype))
        loaded = benchmark._sd3_denoise_step(
            transformer,
            _SD3SchedulerStub(),
            _denoise_scenario(),
            "cpu",
            dtype,
            vae_scale_factor=8,
            tokenizer_max_length=4,
        )
        loaded.make_request()
        original = _snapshot_fp32_precision()

        def forward(**kwargs):
            self.assertEqual(_snapshot_fp32_precision(), before)
            self.assertTrue(torch.backends.cudnn.benchmark)
            self.assertTrue(torch.backends.cudnn.deterministic)
            self.assertEqual(transformer.weight.dtype, torch.float64)
            self.assertEqual(transformer.weight.device, torch.device("cpu"))
            for name, value in kwargs.items():
                if name != "return_dict":
                    self.assertEqual(value.dtype, torch.float64)
                    self.assertEqual(value.device, transformer.weight.device)
            if fails:
                raise RuntimeError("reference failed")
            return (kwargs["hidden_states"],)

        with allow_backend_mutation():
            benchmark_flag = torch.backends.cudnn.benchmark
            deterministic = torch.backends.cudnn.deterministic
            try:
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = True
                with (
                    torch.backends.flags(fp32_precision="tf32" if customized else None),
                    mock.patch.object(
                        transformer, "forward", side_effect=forward
                    ) as call,
                ):
                    before = _snapshot_fp32_precision()
                    expectation = (
                        self.assertRaisesRegex(RuntimeError, "reference failed")
                        if fails
                        else contextlib.nullcontext()
                    )
                    with expectation:
                        reference = loaded.high_precision_reference()
                        self.assertEqual(reference.dtype, torch.float64)
                        self.assertEqual(reference.device, torch.device("cpu"))
                    call.assert_called_once()
                    self.assertEqual(_snapshot_fp32_precision(), before)
            finally:
                torch.backends.cudnn.benchmark = benchmark_flag
                torch.backends.cudnn.deterministic = deterministic
        self.assertEqual(_snapshot_fp32_precision(), original)

    @skipIfNoDiffusers
    def test_denoise_step_times_one_forward_per_changing_timestep(self):
        from diffusers import FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel

        scenario = _denoise_scenario("full")
        loaded = benchmark._load_tiny_sd3_denoise_step(
            scenario, {}, "cpu", torch.float32
        )
        schedule = loaded.workload_details["timesteps"]
        forward = SD3Transformer2DModel.forward
        with (
            mock.patch.object(
                SD3Transformer2DModel, "forward", autospec=True, side_effect=forward
            ) as transformer_forward,
            mock.patch.object(
                FlowMatchEulerDiscreteScheduler,
                "step",
                side_effect=AssertionError("scheduler step inside the forward"),
            ),
            torch.inference_mode(),
        ):
            for count in range(len(schedule) + 1):
                _, prediction = benchmark._timed_request(
                    loaded, "cpu", cudagraphs=False
                )
                self.assertEqual(transformer_forward.call_count, count + 1)
                self.assertEqual(prediction.shape, (2, 4, 8, 8))
        requests = [call.kwargs for call in transformer_forward.call_args_list]
        timesteps = [request["timestep"][0].item() for request in requests]
        self.assertEqual(timesteps, schedule + schedule[:1])
        for request in requests:
            self.assertIs(request["hidden_states"], requests[0]["hidden_states"])
            self.assertEqual(request["timestep"].stride(), (0,))

        result = benchmark.execute_scenario(scenario)
        self.assertEqual(result["compiler_diagnostics"]["unique_graphs"], 1)
        self.assertEqual(result["compiled_component"], "transformer")
        self.assertEqual(result["output_summary"]["shape"], [2, 4, 8, 8])

    @skipIfNoDiffusers
    def test_sd35_denoise_step_derives_inputs_from_checkpoint(self):
        from diffusers import FlowMatchEulerDiscreteScheduler, SD3Transformer2DModel

        recipe = benchmark.RECIPES["denoise_step"]["sd35_medium"]
        parameters = {"height": 64, "width": 96, "max_sequence_length": 4}
        parameters["num_inference_steps"] = 3
        workload = dataclasses.replace(
            recipe.workload, parameters={**recipe.workload.parameters, **parameters}
        )
        scenario = dataclasses.replace(
            _denoise_scenario(),
            model=recipe.model,
            workload=workload,
        )
        tiny = benchmark._load_tiny_sd3_denoise_step(
            _denoise_scenario(), {}, "cpu", torch.float32
        ).component
        # SD3.5's dual-attention, plain, and final context_pre_only variants.
        dual = [block.attn2 is not None for block in tiny.transformer_blocks]
        pre_only = [block.context_pre_only for block in tiny.transformer_blocks]
        self.assertEqual(dual, [True, False, False])
        self.assertEqual(pre_only, [False, False, True])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tiny.save_pretrained(root / "transformer")
            # The shift and VAE scale factor (4) differ from tiny_sd3's, so they
            # must come from the checkpoint.
            FlowMatchEulerDiscreteScheduler(shift=2.0).save_pretrained(
                root / "scheduler"
            )
            (root / "vae").mkdir()
            vae_config = {"block_out_channels": [8, 16, 32]}
            (root / "vae" / "config.json").write_text(json.dumps(vae_config))
            (root / "tokenizer").mkdir()
            (root / "tokenizer" / "tokenizer_config.json").write_text(
                json.dumps({"model_max_length": 65})
            )
            (artifact,) = recipe.model.artifacts
            loaded = benchmark._load_sd35_medium_denoise_step(
                scenario, {artifact.key: str(root)}, "cpu", torch.float32
            )
            with self.assertRaisesRegex(ValueError, "divisible by 8"):
                benchmark._load_sd35_medium_denoise_step(
                    dataclasses.replace(
                        scenario,
                        workload=dataclasses.replace(
                            workload,
                            parameters={**workload.parameters, "width": 68},
                        ),
                    ),
                    {artifact.key: str(root)},
                    "cpu",
                    torch.float32,
                )
        self.assertIsInstance(loaded.component, SD3Transformer2DModel)
        config = loaded.component.config
        inputs = loaded.make_request()[1]
        conditioning_length = 65 + 4
        self.assertEqual(
            loaded.workload_details["conditioning_length"], conditioning_length
        )
        self.assertEqual(
            inputs["hidden_states"].shape, (2, config.in_channels, 64 // 4, 96 // 4)
        )
        self.assertEqual(
            inputs["encoder_hidden_states"].shape,
            (2, conditioning_length, config.joint_attention_dim),
        )
        self.assertEqual(
            inputs["pooled_projections"].shape, (2, config.pooled_projection_dim)
        )
        scheduler = FlowMatchEulerDiscreteScheduler(shift=2.0)
        scheduler.set_timesteps(3)
        self.assertEqual(
            loaded.workload_details["timesteps"], scheduler.timesteps.tolist()
        )
        classes, count = benchmark._matched_region_classes(
            loaded.component, recipe.model.repeated_block_classes
        )
        self.assertEqual([cls.__name__ for cls in classes], ["JointTransformerBlock"])
        self.assertEqual(count, config.num_layers)

    @skipIfNoDiffusers
    def test_denoise_step_fresh_workers_check_outputs(self):
        scenarios = [_denoise_scenario(mode) for mode in benchmark.MODES]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.csv"
            results, errors = benchmark._run_scenarios(scenarios, output, True)
        self.assertEqual(errors, [])
        for result in results:
            graphs = result["compiler_diagnostics"]["unique_graphs"]
            self.assertEqual(graphs == 0, result["mode"] == "eager")
            self.assertEqual(result["workload"]["name"], "denoise_step")
            self.assertEqual(result["workload_details"]["effective_batch_size"], 2)
            check = result["output_check"]
            self.assertTrue(
                check == "reference"
                if result["mode"] == "eager"
                else check.startswith("passed"),
                check,
            )


def _compiled_denoise_result(device, mode, dtype, cudagraphs):
    # 128x128 gives 2048 output elements, so float32 gets the strict 2x bound.
    scenarios = [
        _denoise_scenario(
            scenario_mode,
            device=device,
            dtype=dtype,
            backend="inductor",
            cudagraphs=cudagraphs and scenario_mode != "eager",
            height=128,
            width=128,
        )
        for scenario_mode in ("eager", mode)
    ]
    with tempfile.TemporaryDirectory() as directory:
        paths = {
            scenario.scenario_id: Path(directory) / f"{scenario.mode}.pt"
            for scenario in scenarios
        }
        results = [
            benchmark.execute_scenario(scenario, str(paths[scenario.scenario_id]))
            for scenario in scenarios
        ]
        benchmark._compare_outputs(scenarios, results, paths)
    return results[1]


def _toy_inductor_scenario(mode, device, cudagraphs):
    recipe = benchmark.RECIPES["pipeline"]["toy"]
    execution = benchmark.ExecutionConfig(
        backend="inductor",
        cudagraphs=cudagraphs,
        warmups=1,
        repetitions=2,
        timeout_s=600,
        device=device,
        dtype="float32",
        num_threads=None,
    )
    return benchmark.Scenario(recipe.model, recipe.workload, execution, mode)


@requires_cuda_and_triton
@skipIfWrappedByDynamo
class TestDiffusionCompileBenchmarkDeviceType(InductorTestCase):
    hw_classification = HardwareClassification.CUDA

    def test_cudagraph_request_retains_predictions(self, device):
        def denoise(value):
            return value + 1

        compiled = torch.compile(
            denoise,
            backend="inductor",
            fullgraph=True,
            options=benchmark._compile_kwargs("inductor", True)["options"],
        )
        value = torch.ones(8, device=device)
        other = torch.full_like(value, 2)

        def pipeline():
            first = compiled(value)
            second = compiled(other)
            return first, second

        loaded = benchmark.LoadedPipeline(pipeline, compiled, lambda: ((), {}), ())
        with torch.inference_mode():
            for _ in range(3):
                _, output = benchmark._timed_request(loaded, device, cudagraphs=True)
                self.assertEqual(output[0], torch.full_like(value, 2))
                self.assertEqual(output[1], torch.full_like(value, 3))
                del output
        benchmark._compiler_diagnostics("full", device, True)

    @parametrize("mode", ("full", "regional", "hierarchical"))
    def test_cudagraph_scenario(self, device, mode):
        scenario = _toy_inductor_scenario(mode, device, cudagraphs=True)
        result = benchmark.execute_scenario(scenario)
        options = result["effective_compile_options"]["options"]
        self.assertFalse(options["graph_partition"])
        self.assertTrue(options["triton.cudagraph_or_error"])

    @skipIfNoDiffusers
    @parametrize("mode", ("full", "regional", "hierarchical"))
    def test_cudagraph_prediction_matches_eager(self, device, mode):
        compiled = _compiled_denoise_result(device, mode, "float32", cudagraphs=True)
        self.assertEqual(compiled["status"], "success", compiled.get("error"))
        check = compiled["output_check"]
        self.assertTrue(check.startswith("passed"), check)


@skipIfWrappedByDynamo
class TestInductorScenarioDeviceType(InductorTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @skipCPUIf(not HAS_CPU, "requires a C++ compiler")
    @skipGPUIf(not HAS_GPU, "requires a GPU with Triton")
    @parametrize("mode", ("full", "regional", "hierarchical"))
    def test_compiled_scenario(self, device, mode):
        scenario = _toy_inductor_scenario(mode, device, cudagraphs=False)
        run_worker = benchmark.run_worker_process
        cache_entries = []

        def run_tracked(scenario, command, result_path, log_path, timeout_s, env):
            result = run_worker(
                scenario, command, result_path, log_path, timeout_s, env
            )
            cache_entries.extend(Path(env["TORCHINDUCTOR_CACHE_DIR"]).glob("*"))
            return result

        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(benchmark, "run_worker_process", side_effect=run_tracked),
        ):
            output = Path(directory) / "result.csv"
            (result,), errors = benchmark._run_scenarios([scenario], output, False)
        self.assertEqual(errors, [], result.get("error"))
        self.assertGreater(result["compile_time_s"], 0)
        self.assertTrue(cache_entries, "the worker did not use its private cache")


@skipIfNoDiffusers
@skipIfWrappedByDynamo
class TestDenoiseStepNumericsDeviceType(InductorTestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    @skipCPUIf(not HAS_CPU, "requires a C++ compiler")
    @skipGPUIf(not HAS_GPU, "requires a GPU with Triton")
    @dtypes(torch.float32, torch.bfloat16)
    @parametrize("mode", ("full", "regional", "hierarchical"))
    def test_compiled_prediction_matches_eager(self, device, mode, dtype):
        compiled = _compiled_denoise_result(
            device, mode, dtype_name(dtype), cudagraphs=False
        )
        self.assertEqual(compiled["status"], "success", compiled.get("error"))
        check = compiled["output_check"]
        self.assertTrue(check.startswith("passed"), check)


instantiate_parametrized_tests(TestDiffusionCompileBenchmark)
instantiate_device_type_tests(
    TestDiffusionCompileBenchmarkDeviceType, globals(), only_for="cuda"
)
instantiate_device_type_tests(TestInductorScenarioDeviceType, globals(), allow_xpu=True)
instantiate_device_type_tests(
    TestDenoiseStepNumericsDeviceType, globals(), allow_xpu=True
)


if __name__ == "__main__":
    run_tests()
