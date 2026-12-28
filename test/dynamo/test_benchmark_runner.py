# Owner(s): ["module: dynamo"]

import collections
import contextlib
import csv
import dataclasses
import functools
import importlib.metadata
import io
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch._dynamo.testing import CompileCounter, CompileCounterWithBackend
from torch._vendor.packaging.version import Version
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    IS_WINDOWS,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TEST_CONFIG,
    TEST_WITH_SLOW,
    TestCase,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton


REPO_ROOT = Path(__file__).resolve().parents[2]
if torch.distributed.is_available():
    from torch.testing._internal.common_distributed import MultiProcessTestCase
else:
    # The distributed classes are skipped, but their bases must still resolve.
    MultiProcessTestCase = TestCase

BENCHMARK_CI = TEST_CONFIG in ("inductor_benchmark_runner", "inductor_distributed")
launches_processes = unittest.skipUnless(
    BENCHMARK_CI or TEST_WITH_SLOW, "launches processes; set PYTORCH_TEST_WITH_SLOW=1"
)
# Bind the namespace package explicitly: some CI images install pysbd, whose wheel
# ships a regular top-level `benchmarks` package that would shadow the repo's.
sys.modules["benchmarks"] = types.ModuleType("benchmarks")
sys.modules["benchmarks"].__path__ = [str(REPO_ROOT / "benchmarks")]
from benchmarks.dynamo import common


requires_distributed = unittest.skipIf(
    not torch.distributed.is_available(), "requires distributed"
)


requires_gloo = unittest.skipUnless(
    torch.distributed.is_available() and torch.distributed.is_gloo_available(),
    "requires Gloo",
)


def _require_transformers():
    # Dedicated jobs must fail on a missing or mismatched dependency.
    unavailable = AssertionError if BENCHMARK_CI else unittest.SkipTest
    try:
        version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        raise unavailable("requires transformers") from None
    try:
        with mock.patch(
            "subprocess.check_call",
            side_effect=unavailable("requires compatible transformers"),
        ):
            from benchmarks.dynamo.huggingface_llm_models import (
                CACHE_TRANSFORMERS_VERSION,
            )
    except ImportError as e:
        raise unavailable("requires compatible transformers") from e
    if Version(version) != Version(CACHE_TRANSFORMERS_VERSION):
        raise unavailable(
            f"requires transformers == {CACHE_TRANSFORMERS_VERSION}, found {version}"
        )


def _run_phase(mode, model, example_inputs):
    from benchmarks.dynamo.huggingface_llm_models import INFERENCE_PHASES

    phase = INFERENCE_PHASES[mode]
    phase.setup_fn(model, example_inputs)
    return phase.iter_fn(model, example_inputs)


def _import_huggingface():
    from transformers import AutoConfig

    with (
        mock.patch.object(AutoConfig, "from_pretrained", return_value=None),
        mock.patch(
            "subprocess.check_call",
            side_effect=AssertionError("unexpected install"),
        ),
    ):
        from benchmarks.dynamo import huggingface

    return huggingface


def _tiny_causal_lm(model_type, **config_overrides):
    import transformers

    model_cls = getattr(transformers, model_type + "ForCausalLM")
    config_name = "Qwen3_5Text" if model_type == "Qwen3_5" else model_type
    config_cls = getattr(transformers, config_name + "Config")
    config_kwargs = {
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 3 if model_type == "Qwen3_5" else 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "max_position_embeddings": 4096,
    }
    if model_type != "Llama":
        config_kwargs["head_dim"] = 8
    if model_type == "Gemma2":
        config_kwargs["sliding_window"] = 8
    if model_type == "Qwen3_5":
        config_kwargs.update(
            layer_types=["linear_attention", "linear_attention", "full_attention"],
            linear_num_key_heads=1,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
        )
    config_kwargs.update(config_overrides)
    return model_cls(config_cls(**config_kwargs))


class BenchmarkRunnerTests(TestCase):
    def test_non_tp_json_preserves_metadata(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(common, "current_name", "model"),
            mock.patch.object(common, "current_device", "cuda"),
            mock.patch.object(common, "current_batch_size", 32),
            mock.patch.object(common, "current_dtype", "float32"),
            mock.patch.object(common, "current_quantization", ""),
            mock.patch.object(
                common, "current_settings", {"batch_size": None, "tp_size": 1}
            ),
        ):
            filename = os.path.join(tmp, "torchbench.csv")
            common.output_json(
                filename,
                ["dev", "name", "batch_size", "speedup"],
                ["cuda", "model", 32, 1.5],
            )
            with open(os.path.join(tmp, "torchbench.json")) as f:
                (record,) = [json.loads(line) for line in f]
        self.assertEqual(
            record["benchmark"]["extra_info"],
            {"device": "cuda", "quantization": "", "batch_size": None},
        )
        self.assertEqual(record["benchmark"]["dtype"], "float32")
        self.assertEqual(record["model"]["name"], "model")
        self.assertEqual(
            record["metric"], {"name": "speedup", "benchmark_values": [1.5]}
        )

    def test_timed_excludes_external_setup(self):
        clock = [0.0]
        queued = [0.0]
        calls = collections.Counter()

        def setup(model, inputs):
            calls["setup"] += 1
            clock[0] += 100.0
            queued[0] += 50.0

        def forward(model, inputs, collect_outputs=False):
            calls["forward"] += 1
            queued[0] += 10.0

        def synchronize():
            clock[0] += queued[0]
            queued[0] = 0.0

        with (
            mock.patch.object(common, "synchronize", side_effect=synchronize),
            mock.patch.object(common, "reset_rng_state"),
            mock.patch.object(common.time, "perf_counter", new=lambda: clock[0]),
        ):
            elapsed = common.timed(None, forward, (), times=2, setup_fn=setup)
        self.assertEqual(elapsed, 20.0)
        self.assertEqual(calls, {"setup": 2, "forward": 2})

    @requires_distributed
    def test_default_fsdp_policy_does_not_import_model_dependencies(self):
        from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

        model_deps = frozenset({"diffusers", "torchbenchmark", "transformers"})
        with mock.patch.dict(sys.modules):
            for name in list(sys.modules):
                if name.partition(".")[0] in model_deps:
                    del sys.modules[name]
            policy = common.BenchmarkRunner().get_fsdp_auto_wrap_policy("resnet50")
            loaded = {name.partition(".")[0] for name in sys.modules} & model_deps

        self.assertEqual(loaded, set())
        self.assertIs(policy.func, size_based_auto_wrap_policy)
        self.assertEqual(policy.keywords["min_num_params"], int(1e5))

    @skipIfTorchDynamo("parse_args is slow to trace")
    @parametrize(
        "flag",
        (
            "--hf-inference-mode=prefill",
            "--hf-inference-mode=decode",
            "--prompt-length=8",
            "--decode-length=8",
            "--tp-size=2",
        ),
    )
    def test_hf_inference_options_require_huggingface(self, flag):
        args = common.parse_args(["--performance", "--inference", flag])
        with self.assertRaisesRegex(ValueError, "requires the huggingface suite"):
            common.BenchmarkRunner().validate_args(args)

    @parametrize("stream", ("stdout", "stderr"))
    def test_fatal_worker_exit_survives_flush_failure(self, stream):
        args = types.SimpleNamespace(tp_size=1)
        with (
            mock.patch.object(common, "sys") as streams,
            mock.patch.object(common, "log"),
            mock.patch.object(os, "_exit", side_effect=SystemExit(1)) as exit_worker,
        ):
            output = getattr(streams, stream)
            output.flush.side_effect = BrokenPipeError
            common.exit_on_tensor_parallel_error(args)
            exit_worker.assert_not_called()
            args.tp_size = 2
            with self.assertRaisesRegex(SystemExit, "1"):
                common.exit_on_tensor_parallel_error(args)
            output.flush.assert_called_once()
            exit_worker.assert_called_once_with(1)

    @skipIfTorchDynamo("parse_args is slow to trace")
    @parametrize("rank, signposts", ((0, 1), (1, 0)))
    def test_tp_signposts_come_from_rank_zero(self, rank, signposts):
        args = common.parse_args(["--performance", "--inference", "--tp-size=2"])
        args.rank = rank
        with mock.patch.object(common, "open_source_signpost") as signpost:
            common.output_signpost({"name": "model"}, args, "huggingface")
        self.assertEqual(signpost.call_count, signposts)

    @skipIfTorchDynamo("speedup_experiment calls set_stance")
    @torch._dynamo.config.patch(repro_tolerance=1e-4)
    def test_tp_speedup_row_accounting(self):
        args = common.parse_args(
            [
                "--performance",
                "--inference",
                "--backend=eager",
                "--hf-inference-mode=prefill",
                "--tp-size=2",
                "--prompt-length=3",
                "--iterations-per-run=4",
                "--repeat=1",
            ]
        )
        args.rank = 0
        group = object()
        setup = mock.Mock()
        model = torch.nn.Identity()
        inputs = {"input_ids": torch.zeros(2, 3, dtype=torch.long)}
        with (
            mock.patch.object(common, "current_batch_size", 2),
            mock.patch.object(
                common, "current_settings", {"prompt_length": 3, "decode_length": 0}
            ),
            mock.patch.object(common, "output_filename", "results.csv"),
            mock.patch.object(
                common, "timed", side_effect=[(4.0, None), (2.0, None)]
            ) as timed,
            mock.patch.object(torch._dynamo, "run", side_effect=lambda fn: fn),
            mock.patch.object(common, "write_outputs") as write,
            mock.patch("torch._dynamo.utils.compile_times", return_value=([], [])),
            mock.patch.object(common, "output_signpost"),
        ):
            common.speedup_experiment(
                args,
                mock.Mock(),
                model,
                inputs,
                compile_forward=True,
                setup_fn=setup,
                request_tokens={"input_tokens_per_second": 6},
                report_eager_latency=True,
                tp_group=group,
                compilation_latency=1.0,
                compression_ratio=1.0,
                eager_peak_mem=2.0,
                dynamo_peak_mem=1.5,
                eager_peak_mem_per_rank=[1.0, 2.0],
                dynamo_peak_mem_per_rank=[1.5, 1.25],
            )
        _, headers, values = write.call_args_list[0].args
        row = dict(zip(headers, values))
        identity = headers[3:7]
        self.assertEqual(identity, list(common.TP_IDENTITY_HEADERS))
        self.assertEqual([row[header] for header in identity], ["prefill", 2, 3, 0])
        self.assertEqual(row["abs_latency"], 2000.0)
        self.assertEqual(row["eager_latency"], 4000.0)
        # Logical tokens only: 4 requests of 2 x 3 tokens, not multiplied by TP size.
        self.assertEqual(row["input_tokens_per_second"], 12.0)
        self.assertEqual(row["eager_peak_mem"], 2.0)
        self.assertEqual(row["eager_peak_mem_per_rank"], "1.000;2.000")
        self.assertEqual(row["dynamo_peak_mem_per_rank"], "1.500;1.250")
        for call in timed.call_args_list:
            self.assertIs(call.kwargs["group"], group)
            self.assertIs(call.kwargs["setup_fn"], setup)

    @requires_distributed
    def test_tp_worker_requires_torchrun(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(common.is_torchrun_worker())
            os.environ.update(RANK="0", LOCAL_RANK="0", WORLD_SIZE="2")
            with self.assertRaisesRegex(ValueError, "requires torchrun"):
                common.is_torchrun_worker()
            os.environ["TORCHELASTIC_RUN_ID"] = "test"
            self.assertTrue(common.is_torchrun_worker())
            del os.environ["LOCAL_RANK"]
            with self.assertRaisesRegex(ValueError, "incomplete torchrun"):
                common.is_torchrun_worker()

    @requires_distributed
    @skipIfTorchDynamo("parse_args is slow to trace")
    @parametrize(
        "env, extra, message",
        [
            ({"WORLD_SIZE": "4"}, (), "must equal WORLD_SIZE=4"),
            ({"LOCAL_WORLD_SIZE": "1"}, (), "single node"),
            ({}, ("--only=",), "require --only"),
        ],
    )
    def test_tensor_parallel_entry_validation(self, env, extra, message):
        args = common.parse_args(
            ["--performance", "--inference", "--tp-size=2", "--only=model", *extra]
        )
        env = {
            "RANK": "0",
            "LOCAL_RANK": "0",
            "WORLD_SIZE": "2",
            "LOCAL_WORLD_SIZE": "2",
            **env,
        }
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(torch.distributed, "init_process_group") as init,
            self.assertRaisesRegex(ValueError, message),
        ):
            common.tensor_parallel_entry(None, None, args)
        init.assert_not_called()

    @requires_distributed
    def test_diffusion_fsdp_policy_imports_current_model_class(self):
        from torch.distributed.fsdp.wrap import ModuleWrapPolicy

        class Transformer2DModel(torch.nn.Module):
            pass

        module = types.SimpleNamespace(Transformer2DModel=Transformer2DModel)
        with mock.patch("importlib.import_module", return_value=module) as imported:
            policy = common.BenchmarkRunner().get_fsdp_auto_wrap_policy(
                "stable_diffusion_unet"
            )

        imported.assert_called_once_with("diffusers.models.transformers.transformer_2d")
        self.assertIsInstance(policy, ModuleWrapPolicy)
        self.assertTrue(policy(Transformer2DModel(), recurse=False))


class TestHuggingFaceLLMPerformance(TestCase):
    @skipIfTorchDynamo("run_performance_test calls set_stance")
    @parametrize("prefill, device", [(False, "cuda"), (True, "cuda"), (True, "cpu")])
    def test_compilation_latency_uses_matched_work(self, prefill, device):
        test_case = self
        calls = collections.Counter()
        clock = [0.0]
        result = {}
        warmup_times = []
        collect_outputs_calls = []
        timed = common.timed

        def measure_warmup(*args, **kwargs):
            elapsed = timed(*args, **kwargs)
            warmup_times.append(elapsed)
            return elapsed

        class Model(torch.nn.Module):
            def forward(self, inputs):
                calls["eager"] += 1
                clock[0] += 10.0

        class Runner(common.BenchmarkRunner):
            suite_name = "test"

            def pick_grad(self, name, is_training):
                return contextlib.nullcontext()

            def generate(self, model, inputs, collect_outputs=True):
                collect_outputs_calls.append(collect_outputs)
                return model(inputs)

            def get_workload(self, example_inputs, *, is_performance=False):
                test_case.assertTrue(is_performance)
                return common.BenchmarkWorkload(
                    self.generate,
                    setup_fn=self.setup if prefill else None,
                    compile_forward=True,
                    measure_iters=1,
                    stabilization_iters=4,
                )

            def setup(self, model, inputs):
                calls["setup"] += 1
                clock[0] += 100.0

        def optimize_ctx(fn):
            def compiled(*args, **kwargs):
                calls["compiled"] += 1
                clock[0] += 30.0 if calls["compiled"] == 1 else 10.0

            return compiled

        def experiment(args, model_iter_fn, model, example_inputs, **kwargs):
            result.update(kwargs)
            return "done"

        runner = Runner()
        runner.args = common.parse_args(
            ["-dcpu", "--backend=eager", "--performance", "--inference", "--only=model"]
        )
        with (
            mock.patch.object(common, "current_device", device),
            mock.patch.object(common.psutil, "Process") as process,
            mock.patch.object(common, "synchronize"),
            mock.patch.object(common, "reset_rng_state"),
            mock.patch.object(common, "timed", side_effect=measure_warmup),
            mock.patch.object(common, "empty_gpu_cache"),
            mock.patch.object(
                common,
                "get_dynamo_stats",
                side_effect=lambda: collections.Counter(
                    calls_captured=calls["compiled"]
                ),
            ),
            mock.patch.object(
                common,
                "get_peak_memory",
                side_effect=lambda: calls["compiled"] or calls["eager"],
            ),
            mock.patch.object(common.time, "perf_counter", new=lambda: clock[0]),
            mock.patch.object(torch.cuda, "reset_peak_memory_stats"),
            mock.patch.object(common, "speedup_experiment", experiment),
        ):
            process.return_value.memory_info.side_effect = [
                types.SimpleNamespace(rss=10**9),
                types.SimpleNamespace(rss=5 * 10**9),
            ]
            runner.run_performance_test(
                "model", Model(), (), optimize_ctx, functools.partial(experiment, None)
            )
        self.assertEqual(collect_outputs_calls, [False] * 6)
        self.assertEqual(calls["setup"], 6 if prefill else 0)
        self.assertEqual(calls["eager"], 1)
        self.assertEqual(calls["compiled"], 5)
        self.assertEqual(warmup_times, [10.0, 30.0] if prefill else [])
        self.assertEqual(result["compilation_latency"], 20.0)
        self.assertEqual(result["eager_peak_mem"], 1)
        self.assertEqual(result["dynamo_peak_mem"], 5)
        self.assertEqual(result["dynamo_stats"], {"calls_captured": 5})


@skipIfTorchDynamo("drives the benchmark harness, which calls set_stance")
class HuggingFaceLLMPhaseTestCase(TestCase):
    def setUp(self):
        super().setUp()
        _require_transformers()
        self.huggingface = _import_huggingface()
        # common.run() adds the CPU skips to the cached skip list.
        common.load_yaml_file.cache_clear()
        self.addCleanup(common.load_yaml_file.cache_clear)

    def _runner_args(self, *extra, mode="prefill"):
        return common.parse_args(
            [
                "-dcpu",
                "--backend=eager",
                "--performance",
                "--inference",
                f"--hf-inference-mode={mode}",
                *extra,
            ]
        )

    def _make_model(self, model_type, device, dtype=torch.float32):
        from benchmarks.dynamo.huggingface_llm_models import TextGenerationCacheModel

        model = _tiny_causal_lm(model_type).eval().to(device=device, dtype=dtype)
        return TextGenerationCacheModel(model, 2, 4, 11).eval()

    def _decode_inputs(self, device):
        from benchmarks.dynamo.huggingface_llm_models import _decode_ids

        return {
            "input_ids": torch.randint(0, 32, (2, 4), device=device),
            "decode_ids": _decode_ids(32, 2, 5, device),
        }

    @contextlib.contextmanager
    def _patch_phase(self, mode, **changes):
        phases = self.huggingface.INFERENCE_PHASES
        phase = dataclasses.replace(phases[mode], **changes)
        with mock.patch.dict(phases, {mode: phase}):
            yield

    @contextlib.contextmanager
    def _record_cache_lengths(self, mode):
        iter_fn = self.huggingface.INFERENCE_PHASES[mode].iter_fn
        cache_lengths = []

        def record(model, example_inputs, collect_outputs=True):
            before = int(model.cache.get_seq_length())
            result = iter_fn(model, example_inputs, collect_outputs)
            cache_lengths.append((before, int(model.cache.get_seq_length())))
            return result

        with self._patch_phase(mode, iter_fn=record):
            yield cache_lengths

    @contextlib.contextmanager
    def _mock_pretrained(self):
        from benchmarks.dynamo import huggingface_llm_models as llm
        from transformers import AutoConfig

        model = self._make_model("Llama", "cpu").model
        tokenizer = types.SimpleNamespace(vocab_size=32, eos_token_id=2)
        with (
            mock.patch.object(
                llm.AutoTokenizer, "from_pretrained", return_value=tokenizer
            ),
            mock.patch.object(
                llm.AutoModelForCausalLM, "from_pretrained", return_value=model
            ),
            mock.patch.object(AutoConfig, "from_pretrained", return_value=model.config),
        ):
            yield


class TestHuggingFaceLLMPhases(HuggingFaceLLMPhaseTestCase):
    def test_copy_preserves_shared_module_modes(self):
        model = self._make_model("Llama", "cpu")
        model.model.lm_head.train()
        copied = model.copy_sharing_weights()
        self.assertIs(copied.model, model.model)
        self.assertFalse(copied.training)
        self.assertFalse(model.model.training)
        self.assertTrue(model.model.lm_head.training)

    def test_cli_modes_match_phases(self):
        self.assertEqual(
            set(common.HF_INFERENCE_MODES),
            {"generate", *self.huggingface.INFERENCE_PHASES},
        )

    @parametrize(
        "length, extra_requests", [(1, 4), (2, 2), (3, 1), (4, 1), (5, 0), (128, 0)]
    )
    def test_decode_warmup(self, length, extra_requests):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args(mode="decode")
        inputs = {"decode_ids": torch.zeros(2, length, dtype=torch.long)}
        workload = runner.get_workload(inputs, is_performance=True)
        self.assertEqual(workload.measure_iters, 1)
        self.assertEqual(workload.stabilization_iters, extra_requests)

    @torch._dynamo.config.patch(repro_tolerance=1e-4)
    @parametrize("mode", ("generate", "prefill", "decode"))
    def test_timing_units_setup_and_csv_columns(self, mode):
        clock = [0.0]
        calls = collections.Counter()

        class Model(torch.nn.Module):
            name = "Qwen/Qwen3-0.6B"

            def forward(self, input_ids):
                clock[0] += 1.0 if calls["forward"] % 8 < 4 else 0.5
                calls["forward"] += 1

            def generate(self, input_ids):
                calls["generate"] += 1
                return self(input_ids)

            def prepare_for_prefill(self, input_ids):
                calls["setup"] += 1
                clock[0] += 100.0

            prepare_for_decode = prepare_for_prefill

        inputs = {"input_ids": torch.zeros(2, 3, dtype=torch.long)}
        if mode == "decode":
            # One step per request, so every mode times the same 16 forwards.
            inputs["decode_ids"] = torch.zeros(2, 1, dtype=torch.long)
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args(
            "--iterations-per-run=4", "--repeat=1", "--export-profiler-trace", mode=mode
        )
        runner.args.profile_details = {}
        runner.args.profiler_trace_name = "profile"
        runner.hf_llm = True
        runner.model_iter_fn = runner.forward_pass
        workload = runner.get_workload(inputs, is_performance=True)
        self.assertTrue(workload.compile_forward)
        self.assertEqual((workload.measure_iters, workload.stabilization_iters), (1, 4))
        if mode == "generate":
            self.assertEqual(workload.iter_fn, runner.generate)
            self.assertIsNone(workload.setup_fn)
            self.assertFalse(workload.report_eager_latency)
            self.assertIsNone(workload.request_tokens)
            accuracy = runner.get_workload(inputs)
            self.assertEqual(accuracy.iter_fn, runner.forward_pass)
            self.assertFalse(accuracy.compile_forward)
        profile = mock.Mock()
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "results.csv")
            with (
                mock.patch.object(common, "current_name", Model.name),
                mock.patch.object(common, "current_batch_size", 2),
                mock.patch.object(common, "output_filename", output),
                mock.patch.object(common, "synchronize"),
                mock.patch.object(common, "reset_rng_state"),
                mock.patch("time.perf_counter", new=lambda: clock[0]),
                mock.patch.object(torch._dynamo, "run", side_effect=lambda fn: fn),
                mock.patch.object(common, "write_outputs", common.output_csv),
                mock.patch("torch._dynamo.utils.compile_times", return_value=([], [])),
                mock.patch.object(common, "output_signpost"),
                mock.patch(
                    "torch._inductor.utils.maybe_profile",
                    return_value=contextlib.nullcontext(profile),
                ),
            ):
                common.speedup_experiment(
                    runner.args,
                    workload.iter_fn,
                    Model(),
                    inputs,
                    compile_forward=workload.compile_forward,
                    setup_fn=workload.setup_fn,
                    request_tokens=workload.request_tokens,
                    report_eager_latency=workload.report_eager_latency,
                    compilation_latency=3.0,
                    compression_ratio=4.0,
                    eager_peak_mem=5.0,
                    dynamo_peak_mem=6.0,
                    dynamo_stats={"calls_captured": 7},
                )
            with open(output) as f:
                (row,) = csv.DictReader(f)
        self.assertEqual(calls["forward"], 16)
        self.assertEqual(calls["generate"], 16 if mode == "generate" else 0)
        self.assertEqual(calls["setup"], 0 if mode == "generate" else 16)
        trace = Path(profile.export_chrome_trace.call_args.args[0])
        self.assertEqual(trace.name, "profile_Qwen_Qwen3-0.6B.json")
        self.assertEqual(row["name"], Model.name)
        self.assertEqual(float(row["speedup"]), 2.0)
        self.assertEqual(float(row["abs_latency"]), 2000.0)
        self.assertEqual(float(row["compilation_latency"]), 3.0)
        self.assertEqual(float(row["compression_ratio"]), 4.0)
        self.assertEqual(float(row["eager_peak_mem"]), 5.0)
        self.assertEqual(float(row["dynamo_peak_mem"]), 6.0)
        self.assertEqual(int(row["calls_captured"]), 7)
        # Four requests per 2 s, each with 6 prompt tokens or 2 decode tokens.
        expected = {
            "generate": {},
            "prefill": {"eager_latency": 4000.0, "input_tokens_per_second": 12.0},
            "decode": {"eager_latency": 4000.0, "output_tokens_per_second": 4.0},
        }
        columns = set().union(*expected.values())
        actual = {column: float(row[column]) for column in columns & row.keys()}
        self.assertEqual(actual, expected[mode])

    @parametrize(
        "extra, message",
        [
            ("--amp", "does not support --amp"),
            ("--dynamic-shapes", "does not support --dynamic-shapes"),
            ("--randomize-input", "does not support --randomize-input"),
            ("-dcuda", "does not support multiple --devices"),
            ("--trace-on-xla", "does not support --trace-on-xla"),
            ("--multiprocess", "does not support --multiprocess"),
            ("--batch-size=0", "--batch-size must be positive"),
            ("--prompt-length=0", "--prompt-length must be positive"),
            ("--repeat=0", "--repeat must be positive"),
            ("--iterations-per-run=0", "--iterations-per-run must be positive"),
        ],
    )
    @parametrize("mode", ("prefill", "decode"))
    def test_invalid_phase_options(self, extra, message, mode):
        runner = self.huggingface.HuggingfaceRunner()
        with self.assertRaisesRegex(ValueError, message):
            runner.validate_args(self._runner_args(extra, mode=mode))

    def test_reject_indexed_device_for_timing(self):
        args = self._runner_args()
        args.devices = ["cuda:1"]
        with self.assertRaisesRegex(ValueError, "does not support --device=cuda:1"):
            self.huggingface.HuggingfaceRunner().validate_args(args)

    @parametrize("version", ("5.0.0", "5.14.2"))
    def test_prefill_requires_transformers_version(self, version):
        runner = self.huggingface.HuggingfaceRunner()
        with (
            mock.patch("importlib.metadata.version", return_value=version),
            self.assertRaisesRegex(ValueError, f"transformers==.*, found {version}"),
        ):
            runner.validate_args(self._runner_args())

    def test_generate_import_does_not_require_cache_classes(self):
        from benchmarks.dynamo import huggingface_llm_models as llm

        transformers = types.ModuleType("transformers")
        for name in (
            "AutoConfig",
            "AutoModelForCausalLM",
            "AutoTokenizer",
            "WhisperForConditionalGeneration",
            "WhisperProcessor",
        ):
            setattr(transformers, name, getattr(llm, name))
        spec = importlib.util.spec_from_file_location("llm_without_cache", llm.__file__)
        module = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"transformers": transformers}):
            spec.loader.exec_module(module)
        self.assertIn("Qwen/Qwen3-0.6B", module.HF_LLM_MODELS)

    @parametrize("dtype", (None, torch.float32))
    def test_generate_forwards_only_explicit_dtype(self, dtype):
        from benchmarks.dynamo import huggingface_llm_models as llm

        tokenizer = types.SimpleNamespace(vocab_size=32, eos_token_id=2)
        with (
            mock.patch.object(
                llm.AutoTokenizer, "from_pretrained", return_value=tokenizer
            ),
            mock.patch.object(llm.AutoModelForCausalLM, "from_pretrained") as load,
        ):
            llm.TextGenerationBenchmark.get_model_and_inputs("tiny", "cpu", dtype=dtype)
        if dtype is None:
            load.assert_called_once_with("tiny", device_map="cpu")
        else:
            load.assert_called_once_with("tiny", device_map="cpu", dtype=dtype)

    def test_invalid_inference_mode_does_not_download(self):
        from benchmarks.dynamo import huggingface_llm_models as llm

        with (
            mock.patch.object(llm.AutoTokenizer, "from_pretrained") as tokenizer,
            mock.patch.object(llm.AutoModelForCausalLM, "from_pretrained") as model,
            self.assertRaisesRegex(ValueError, "unsupported inference mode: prefil"),
        ):
            llm.TextGenerationBenchmark.get_model_and_inputs(
                "Qwen/Qwen3-0.6B", "cpu", inference_mode="prefil"
            )
        tokenizer.assert_not_called()
        model.assert_not_called()

    @parametrize(
        "extra, message",
        [
            (
                ["--hf-inference-mode=prefill", "--multiprocess", "--backend=eager"],
                "does not support --multiprocess",
            ),
            (
                ["--prompt-length=7", "--multiprocess"],
                "--prompt-length requires --hf-inference-mode=prefill or decode",
            ),
            (
                ["--decode-length=7", "--multiprocess"],
                "--decode-length requires --hf-inference-mode=decode",
            ),
            (
                ["--hf-inference-mode=prefill", "--quantization=int8dynamic"],
                "does not support --quantization",
            ),
            (
                ["--hf-inference-mode=prefill", "--optimus=all"],
                "does not support --optimus",
            ),
        ],
    )
    def test_invalid_options_rejected_before_launch(self, extra, message):
        runner = self.huggingface.HuggingfaceRunner()
        launched = AssertionError("launched before validation")
        with (
            mock.patch.object(common.mp, "spawn", side_effect=launched),
            mock.patch.object(common, "process_entry", side_effect=launched),
            self.assertRaisesRegex(ValueError, message),
        ):
            common.main(
                runner,
                args=[
                    "--performance",
                    "--inference",
                    "--only=Qwen/Qwen3-0.6B",
                    *extra,
                ],
            )

    @parametrize("mode", ("prefill", "decode"))
    def test_phase_requires_inference_backend(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._runner_args(mode=mode)
        args.inference = False
        with self.assertRaisesRegex(ValueError, "requires --inference"):
            runner.validate_args(args)
        args.inference = True
        args.backend = None
        with self.assertRaisesRegex(ValueError, "requires --backend or --inductor"):
            runner.validate_args(args)
        flags = ["--inference", "--inductor", f"--hf-inference-mode={mode}"]
        args = common.parse_args(["--performance", *flags])
        self.assertEqual(args.backend, "inductor")
        runner.validate_args(args)

    @parametrize("mode", ("prefill", "decode"))
    @parametrize("name", ("Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"))
    def test_phase_honors_model_filter(self, mode, name):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._runner_args(mode=mode)
        args.filter, args.exclude, args.exclude_exact = ["."], ["^$"], []
        runner.args = args
        with mock.patch.dict(
            self.huggingface.BATCH_SIZE_KNOWN_MODELS,
            {name: 8, "openai/whisper-tiny": 8},
            clear=True,
        ):
            self.assertEqual(list(runner.iter_model_names(args)), [name])
        args.only = name
        runner.validate_args(args)
        args.only = "openai/whisper-tiny"
        with self.assertRaisesRegex(ValueError, "does not support openai/whisper-tiny"):
            runner.validate_args(args)

    def test_decode_excludes_gemma2(self):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._runner_args(mode="decode")
        args.filter, args.exclude, args.exclude_exact = ["."], ["^$"], []
        runner.args = args
        names = {"google/gemma-2-2b": 8, "Qwen/Qwen3-0.6B": 8}
        with mock.patch.dict(
            self.huggingface.BATCH_SIZE_KNOWN_MODELS, names, clear=True
        ):
            self.assertEqual(list(runner.iter_model_names(args)), ["Qwen/Qwen3-0.6B"])
        args.only = "google/gemma-2-2b"
        with self.assertRaisesRegex(ValueError, "does not support google/gemma-2-2b"):
            runner.validate_args(args)

    def test_prompt_length_requires_prefill_or_decode(self):
        runner = self.huggingface.HuggingfaceRunner()
        args = common.parse_args(["--performance", "--inference", "--prompt-length=8"])
        message = "requires --hf-inference-mode=prefill or decode"
        with self.assertRaisesRegex(ValueError, message):
            runner.validate_args(args)

    @parametrize("mode", ("generate", "prefill"))
    def test_decode_length_requires_decode(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._runner_args("--decode-length=8", mode=mode)
        with self.assertRaisesRegex(ValueError, "requires --hf-inference-mode=decode"):
            runner.validate_args(args)

    @parametrize("decode_length", (0, 2000))
    def test_decode_length_range(self, decode_length):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._runner_args(f"--decode-length={decode_length}", mode="decode")
        with self.assertRaisesRegex(ValueError, "must be between 1 and 1999"):
            runner.validate_args(args)
        for valid in (1, 1999):
            args.decode_length = valid
            runner.validate_args(args)

    @parametrize("mode", ("prefill", "decode"))
    @parametrize("prompt_length", (None, 7))
    def test_requested_input_dimensions(self, mode, prompt_length):
        runner = self.huggingface.HuggingfaceRunner()
        extra = () if prompt_length is None else (f"--prompt-length={prompt_length}",)
        runner.args = self._runner_args(*extra, mode=mode)
        with self._mock_pretrained(), mock.patch.object(runner, "validate_model"):
            _, _, _, inputs, _ = runner.load_model(
                "cpu", "Qwen/Qwen3-0.6B", batch_size=3
            )
        expected_length = prompt_length or 1000
        self.assertEqual(inputs["input_ids"].shape, (3, expected_length))
        self.assertEqual(
            runner.get_model_metadata(inputs),
            {
                "batch_size": 3,
                "phase": mode,
                "prompt_length": expected_length,
                "decode_length": 128 if mode == "decode" else 0,
            },
        )
        if mode == "decode":
            self.assertEqual(inputs["decode_ids"].shape, (3, 128))
            for step in range(3):
                tokens = inputs["decode_ids"][:, step : step + 1]
                self.assertTrue(tokens.is_contiguous())
                self.assertEqual(tokens.data_ptr() % 16, 0)
        else:
            self.assertNotIn("decode_ids", inputs)

    def test_requested_decode_length(self):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args("--decode-length=5", mode="decode")
        name = "Qwen/Qwen3-0.6B"
        with self._mock_pretrained(), mock.patch.object(runner, "validate_model"):
            _, _, _, inputs, _ = runner.load_model("cpu", name, batch_size=2)
        self.assertEqual(inputs["decode_ids"].shape, (2, 5))

    @parametrize(
        "failing_run, mismatch, status",
        [
            (2, None, "eager_1st_run_fail"),
            (3, None, "eager_2nd_run_fail"),
            (None, 0, "eager_two_runs_differ"),
            (4, None, "fail_to_run"),
            (None, 1, "fail_accuracy"),
        ],
    )
    def test_non_tp_accuracy_failure_status(self, failing_run, mismatch, status):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args()
        runner.args.performance, runner.args.accuracy = False, True
        runner.hf_llm = True
        runner.model_iter_fn = runner.forward_pass
        model = self._make_model("Llama", "cpu")
        inputs = {"input_ids": torch.randint(0, 32, (2, 4))}
        # Runs: fp64 reference, two eager runs, compiled run. Comparisons: the two
        # eager runs, then compiled against eager.
        run_n_iterations, same = runner.run_n_iterations, common.same
        runs, comparisons = itertools.count(1), itertools.count()

        def run(*args, **kwargs):
            if next(runs) == failing_run:
                raise RuntimeError("injected failure")
            return run_n_iterations(*args, **kwargs)

        def compare(*args, **kwargs):
            return next(comparisons) != mismatch and same(*args, **kwargs)

        with (
            mock.patch.object(runner, "run_n_iterations", run),
            mock.patch.object(common, "same", compare),
            mock.patch.object(common, "current_name", "tiny"),
            mock.patch.object(common, "current_device", "cpu"),
            mock.patch.object(common, "write_outputs"),
            mock.patch.object(common, "output_signpost", return_value=0),
        ):
            optimize = functools.partial(torch.compile, backend="eager", fullgraph=True)
            result = runner.check_accuracy("tiny", model, inputs, optimize, None, None)
        self.assertEqual(result, status)

    def test_generate_workload_after_load(self):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = common.parse_args(["-dcpu", "--performance", "--inference"])
        runner.model_iter_fn = runner.forward_pass
        with self._mock_pretrained(), mock.patch.object(runner, "validate_model"):
            _, _, model, inputs, _ = runner.load_model("cpu", "Qwen/Qwen3-0.6B")
        workload = runner.get_workload(inputs, is_performance=True)
        self.assertTrue(workload.compile_forward)
        with mock.patch.object(model, "generate") as generate:
            workload.iter_fn(model, inputs)
        generate.assert_called_once_with(**inputs)
        self.assertEqual(runner.get_workload(inputs).iter_fn, runner.forward_pass)

    def test_prompt_must_fit_generation_context(self):
        runner = self.huggingface.HuggingfaceRunner()
        name = "Qwen/Qwen3-0.6B"
        runner.args = self._runner_args(f"--only={name}", "--prompt-length=2096")
        benchmark = self.huggingface.HF_LLM_MODELS["Qwen/Qwen3-0.6B"]
        with (
            self._mock_pretrained(),
            mock.patch.object(runner, "validate_model"),
            mock.patch.object(
                benchmark, "get_model_and_inputs", wraps=benchmark.get_model_and_inputs
            ) as load,
        ):
            runner.load_model("cpu", name, batch_size=1)
            runner.args.prompt_length = 2097
            with self.assertRaisesRegex(ValueError, "exceeds .* context length 4096"):
                runner.load_model("cpu", name, batch_size=1)
            load.assert_called_once()

    def test_prompt_config_download_retries(self):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args("--only=Qwen/Qwen3-0.6B", "--prompt-length=7")
        config = mock.Mock()
        config.get_text_config.return_value.max_position_embeddings = 4096
        with (
            self._mock_pretrained(),
            mock.patch.object(runner, "validate_model"),
            mock.patch.object(
                self.huggingface.AutoConfig,
                "from_pretrained",
                side_effect=[OSError("temporary download failure"), config],
            ) as download,
            mock.patch.object(common.time, "sleep") as sleep,
        ):
            runner.load_model("cpu", runner.args.only, batch_size=1)
        download.assert_has_calls([mock.call(runner.args.only)] * 2)
        self.assertEqual(download.call_count, 2)
        sleep.assert_called_once_with(30)

    @parametrize("mode", ("prefill", "decode"))
    @parametrize("sweep", (False, True))
    def test_config_download_failure_records_result(self, mode, sweep):
        name = "Qwen/Qwen3-0.6B"

        def child(cmd, **kwargs):
            with mock.patch.dict(vars(common)):
                try:
                    common.run(
                        self.huggingface.HuggingfaceRunner(), common.parse_args(cmd[2:])
                    )
                except OSError as error:
                    raise subprocess.CalledProcessError(1, cmd) from error

        with (
            tempfile.TemporaryDirectory() as tmp,
            torch._dynamo.config.patch(base_dir=tmp, repro_tolerance=1e-4),
            torch._inductor.config.patch(fallback_random=True),
            mock.patch.dict(os.environ),
            mock.patch.dict(vars(common)),
            mock.patch.object(common, "setup_determinism"),
            mock.patch.object(
                self.huggingface.HuggingfaceRunner,
                "_download_config",
                side_effect=OSError("config unavailable"),
            ),
            mock.patch.object(
                self.huggingface.HF_LLM_MODELS["Qwen/Qwen3-0.6B"],
                "get_model_and_inputs",
            ) as text_load,
            mock.patch.object(subprocess, "check_call", side_effect=child),
        ):
            output = os.path.join(tmp, "results.csv")
            argv = [
                "benchmarks/dynamo/huggingface.py",
                "--accuracy",
                "--inference",
                "--backend=eager",
                "-dcpu",
                "--no-skip",
                f"--hf-inference-mode={mode}",
                "--prompt-length=7",
                f"--output={output}",
                f"--filter=^{name}$" if sweep else f"--only={name}",
            ]
            with mock.patch.object(sys, "argv", argv):
                args = common.parse_args(argv[1:])
                common.run(self.huggingface.HuggingfaceRunner(), args)
            with open(output) as f:
                (row,) = csv.DictReader(f)
            text_load.assert_not_called()
        self.assertEqual(row["name"], name)
        self.assertEqual(row["accuracy"], "eager_fail_to_run")

    @torch._dynamo.config.patch(repro_tolerance=1e-4)
    @parametrize("mode", ("prefill", "decode"))
    def test_phase_performance_run(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        with (
            tempfile.TemporaryDirectory() as tmp,
            torch._dynamo.config.patch(base_dir=tmp),
            # run() rebinds module globals such as output_filename and current_name.
            mock.patch.dict(vars(common)),
            mock.patch.object(common, "output_signpost") as signpost,
            self._record_cache_lengths(mode) as cache_lengths,
            self._mock_pretrained(),
        ):
            extra = ("--decode-length=3",) if mode == "decode" else ()
            args = self._runner_args(
                "--only=Qwen/Qwen3-0.6B",
                "--batch-size=2",
                "--prompt-length=7",
                "--repeat=1",
                "--iterations-per-run=2",
                "--export-profiler-trace",
                *extra,
                mode=mode,
            )
            common.run(runner, args)
            signpost.assert_called_once_with(mock.ANY, args, "huggingface")
            trace = os.path.join(tmp, f"eager_{mode}_Qwen_Qwen3-0.6B.json")
            self.assertTrue(os.path.exists(trace))
            with open(os.path.join(tmp, f"speedup_eager_{mode}.csv")) as f:
                (row,) = csv.DictReader(f)
            with open(os.path.join(tmp, f"speedup_eager_{mode}.json")) as f:
                records = [json.loads(line) for line in f]
        # validate_model, eager and compiled warmup, timed runs, and profiled runs.
        # Three decode steps per request need only one extra warmup request.
        expected = [(0, 7)] * 15 if mode == "prefill" else [(7, 10)] * 12
        self.assertEqual(cache_lengths, expected)
        self.assertEqual(row["name"], "Qwen/Qwen3-0.6B")
        self.assertEqual(int(row["batch_size"]), 2)
        self.assertTrue(records)
        for record in records:
            info = record["benchmark"]["extra_info"]
            self.assertEqual(info["batch_size"], 2)
            self.assertEqual(info["phase"], mode)
            self.assertEqual(info["prompt_length"], 7)
            self.assertEqual(info["decode_length"], 3 if mode == "decode" else 0)
        self.assertGreater(float(row["eager_latency"]), 0)
        column, tokens = {
            "prefill": ("input_tokens_per_second", 7),
            "decode": ("output_tokens_per_second", 3),
        }[mode]
        tokens_per_second = 2 * 2 * tokens / (float(row["abs_latency"]) / 1000)
        self.assertEqual(float(row[column]), tokens_per_second, rtol=1e-3, atol=0)

    @parametrize("mode", ("prefill", "decode"))
    def test_operator_logging_prepares_cache(self, mode):
        from benchmarks.dynamo.microbenchmarks.operator_inp_utils import (
            OperatorInputsMode,
        )

        runner = self.huggingface.HuggingfaceRunner()
        phase = self.huggingface.INFERENCE_PHASES[mode]

        def setup_fn(model, example_inputs):
            modes = torch.utils._python_dispatch._get_current_dispatch_mode_stack()
            self.assertFalse(any(isinstance(m, OperatorInputsMode) for m in modes))
            phase.setup_fn(model, example_inputs)

        def forward(model, example_inputs, collect_outputs=True):
            self.assertIsNotNone(model.cache)
            return phase.iter_fn(model, example_inputs, collect_outputs)

        setup = mock.Mock(side_effect=setup_fn)
        run_forward = mock.Mock(side_effect=forward)
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(vars(common)),
            mock.patch.dict(os.environ),
            self._patch_phase(mode, setup_fn=setup, iter_fn=run_forward),
            self._mock_pretrained(),
        ):
            extra = ("--decode-length=3",) if mode == "decode" else ()
            args = self._runner_args(
                "--only=Qwen/Qwen3-0.6B",
                "--batch-size=2",
                "--prompt-length=7",
                "--log-operator-inputs",
                f"--output-directory={tmp}",
                *extra,
                mode=mode,
            )
            common.run(runner, args)
            self.assertEqual(run_forward.call_count, 2)
            self.assertEqual(setup.call_count, run_forward.call_count)
            log = Path(tmp) / "Qwen_Qwen3-0.6B_eval.txt"
            self.assertIn("aten.", log.read_text())


class TestHuggingFaceTensorParallelOptions(HuggingFaceLLMPhaseTestCase):
    def setUp(self):
        super().setUp()
        # Validate as with a CPU-only PyTorch build, where -dcpu TP is allowed.
        patcher = mock.patch.object(
            torch.accelerator, "current_accelerator", return_value=None
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _tp_args(self, *extra, mode="decode"):
        return self._runner_args(
            "--tp-size=2", "--float32", "--disable-cudagraphs", *extra, mode=mode
        )

    @parametrize(
        "extra, message",
        [
            ("--tp-size=0", "--tp-size must be positive"),
            ("--output=results.json", "expected a .csv output file"),
            ("--device-index=0", "does not support --device-index"),
            ("--warm-start-latency", "does not support --warm-start-latency"),
            ("--caching-precompile", "does not support --caching-precompile"),
            ("--save-model-outputs-to=x", "does not support --save-model-outputs-to"),
            ("--compare-model-outputs-with=x", "support --compare-model-outputs-with"),
            ("--diff-branch=x", "does not support --diff-branch"),
            ("--log-operator-inputs", "does not support --log-operator-inputs"),
            ("--minify", "does not support --minify"),
        ],
    )
    def test_invalid_tp_options(self, extra, message):
        runner = self.huggingface.HuggingfaceRunner()
        with self.assertRaisesRegex(ValueError, message):
            runner.validate_args(self._tp_args(extra))

    @parametrize(
        "flag", ("multiprocess", "warm-start-latency", "compare-backed-unbacked")
    )
    def test_main_rejects_other_launch_modes(self, flag):
        runner = self.huggingface.HuggingfaceRunner()
        args = [
            "--performance",
            "--inference",
            "--backend=eager",
            "-dcpu",
            "--tp-size=2",
            "--float32",
            "--disable-cudagraphs",
            "--hf-inference-mode=decode",
            "--only=Qwen/Qwen3-0.6B",
            f"--{flag}",
        ]
        launched = AssertionError("launched before validation")
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(common, "is_torchrun_worker", return_value=False)
            )
            for target, name in (
                (common, "process_entry"),
                (common, "run_tp_worker_group"),
                (common, "_run_compare_backed_unbacked"),
                (common.mp, "spawn"),
                (subprocess, "check_call"),
            ):
                stack.enter_context(
                    mock.patch.object(target, name, side_effect=launched)
                )
            with self.assertRaisesRegex(ValueError, f"does not support --{flag}"):
                common.main(runner, args=args)

    def test_tp_requires_prefill_or_decode(self):
        runner = self.huggingface.HuggingfaceRunner()
        with self.assertRaisesRegex(ValueError, "requires --hf-inference-mode"):
            runner.validate_args(self._tp_args(mode="generate"))

    def test_tp_requires_dtype_and_disabled_cudagraphs(self):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._runner_args("--tp-size=2", "--float32")
        with self.assertRaisesRegex(ValueError, "requires --disable-cudagraphs"):
            runner.validate_args(args)
        args = self._runner_args("--tp-size=2", "--disable-cudagraphs")
        with self.assertRaisesRegex(ValueError, "--bfloat16, --float16, or --float32"):
            runner.validate_args(args)
        args = self._tp_args("--backend=cudagraphs")
        with self.assertRaisesRegex(ValueError, "a backend other than cudagraphs"):
            runner.validate_args(args)

    @parametrize("mode", ("reduce-overhead", "max-autotune"))
    def test_tp_rejects_cudagraph_compile_modes(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._tp_args()
        # As parse_args resolves --inductor.
        args.backend, args.inductor = "inductor", True
        args.devices = ["cuda"]
        args.inductor_compile_mode = mode
        args.inductor_config = ["triton.cudagraphs=False"]
        with self.assertRaisesRegex(ValueError, "re-enable CUDA graphs"):
            runner.validate_args(args)
        args.inductor_compile_mode = "max-autotune-no-cudagraphs"
        with mock.patch.object(torch.cuda, "device_count", return_value=2):
            runner.validate_args(args)

    @parametrize("use_inductor_flag", (False, True))
    @parametrize("enabled", ("True", "1"))
    def test_tp_rejects_cudagraph_config(self, use_inductor_flag, enabled):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._tp_args()
        args.devices = ["cuda"]
        args.backend, args.inductor = "inductor", use_inductor_flag
        override = f"triton.cudagraphs={enabled}"
        args.inductor_config = ["triton.cudagraphs=False", override]
        with self.assertRaisesRegex(ValueError, "re-enable CUDA graphs"):
            runner.validate_args(args)
        args.inductor_config.append("triton.cudagraphs=False")
        with mock.patch.object(torch.cuda, "device_count", return_value=2):
            runner.validate_args(args)

    def test_cpu_tp_requires_no_accelerator(self):
        runner = self.huggingface.HuggingfaceRunner()
        cuda = torch.device("cuda")
        with (
            mock.patch.object(
                torch.accelerator, "current_accelerator", return_value=cuda
            ),
            self.assertRaisesRegex(ValueError, "build without accelerator"),
        ):
            runner.validate_args(self._tp_args())

    @parametrize("use_inductor_flag", (False, True))
    def test_inductor_tp_requires_cuda(self, use_inductor_flag):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._tp_args()
        args.backend, args.inductor = "inductor", use_inductor_flag
        with self.assertRaisesRegex(ValueError, "Inductor TP requires CUDA/NCCL"):
            runner.validate_args(args)
        args.devices = []
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            self.assertRaisesRegex(ValueError, "Inductor TP requires CUDA/NCCL"),
        ):
            runner.validate_args(args)
        args.devices = ["cuda"]
        with mock.patch.object(torch.cuda, "device_count", return_value=2):
            runner.validate_args(args)

    def test_tp_rejects_unusable_devices(self):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._tp_args()
        args.devices = ["cuda"]
        with (
            mock.patch.object(torch.cuda, "device_count", return_value=1),
            self.assertRaisesRegex(ValueError, "needs 2 CUDA devices, found 1"),
        ):
            runner.validate_args(args)
        args.devices = ["xpu"]
        with self.assertRaisesRegex(ValueError, "supports only -dcuda or -dcpu"):
            runner.validate_args(args)

    @parametrize("mode", ("prefill", "decode"))
    def test_tp_result_identity(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._tp_args(mode=mode)
        runner.validate_args(runner.args)
        inputs = {"input_ids": torch.zeros(1, 7, dtype=torch.long)}
        if mode == "decode":
            inputs["decode_ids"] = torch.zeros(1, 3, dtype=torch.long)
        with mock.patch.dict(vars(common)):
            common.current_settings = None
            # Rows written without a loaded model record the requested dimensions.
            identity = common.tensor_parallel_identity(runner.args)[1]
            self.assertEqual(identity, [mode, 2, None, None])
            metadata = runner.get_model_metadata(inputs)
            common.set_current_metadata(runner.args, model_metadata=metadata)
            identity = common.tensor_parallel_identity(runner.args)[1]
        self.assertEqual(identity, [mode, 2, 7, 3 if mode == "decode" else 0])

    @parametrize("mode", ("prefill", "decode"))
    def test_tp_selection_matches_ci_expected_models(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        args = self._tp_args(mode=mode)
        args.filter, args.exclude, args.exclude_exact = ["."], ["^$"], []
        runner.args = args
        selected = set(runner.iter_model_names(args))
        expected_file = (
            REPO_ROOT
            / "benchmarks/dynamo/ci_expected_accuracy"
            / f"inductor_huggingface_tp_{mode}.csv"
        )
        with expected_file.open() as f:
            expected = {row["name"] for row in csv.DictReader(f)}
        self.assertEqual(selected, expected)
        self.assertEqual(selected, self.huggingface.TP_MODELS)
        # Narrow the TP set independently of each phase's supported models.
        args.only = min(selected)
        with mock.patch.object(self.huggingface, "TP_MODELS", selected - {args.only}):
            with self.assertRaisesRegex(ValueError, f"does not support {args.only}"):
                runner.validate_args(args)

    def test_tp_requires_divisible_heads(self):
        from benchmarks.dynamo import huggingface_llm_models as llm

        config = types.SimpleNamespace(num_attention_heads=8, num_key_value_heads=2)
        config.get_text_config = lambda decoder: config
        with (
            mock.patch.object(llm.AutoConfig, "from_pretrained", return_value=config),
            mock.patch.object(llm.AutoModelForCausalLM, "from_pretrained") as load,
            self.assertRaisesRegex(
                ValueError, "must divide .* 8 attention heads and 2 KV"
            ),
        ):
            llm.load_tensor_parallel_model("Qwen/Qwen3.5-0.8B", torch.bfloat16, 4)
        load.assert_not_called()

    @parametrize("mode", ("prefill", "decode"))
    def test_driver_uses_per_model_defaults(self, mode):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._tp_args(mode=mode)
        benchmark = types.SimpleNamespace(INPUT_LENGTH=5, DECODE_LENGTH=7)
        with mock.patch.dict(self.huggingface.HF_LLM_MODELS, {"tiny": benchmark}):
            metadata = runner.get_requested_metadata("tiny")
        self.assertEqual(metadata["prompt_length"], 5)
        self.assertEqual(metadata["decode_length"], 7 if mode == "decode" else 0)

    @parametrize(
        "tp_size, accuracy, filename",
        [
            (1, True, "accuracy_inductor_prefill.csv"),
            (1, False, "inductor_prefill.csv"),
            (2, True, "accuracy_inductor_prefill_tp2.csv"),
            (2, False, "inductor_prefill_tp2.csv"),
        ],
    )
    def test_inductor_phase_report_names(self, tp_size, accuracy, filename):
        runner = self.huggingface.HuggingfaceRunner()
        args = common.parse_args(
            [
                "--accuracy" if accuracy else "--performance",
                "--inductor",
                "--inference",
                "--float32",
                "--disable-cudagraphs",
                "--hf-inference-mode=prefill",
                f"--tp-size={tp_size}",
                "-dcuda",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            torch._dynamo.config.patch(base_dir=tmp),
            torch._inductor.config.patch(fallback_random=True),
            mock.patch.dict(vars(common)),
            mock.patch.dict(os.environ),
            mock.patch.object(torch.cuda, "device_count", return_value=2),
            mock.patch.object(common, "setup_determinism"),
            mock.patch.object(runner, "iter_model_names", return_value=[]),
            mock.patch.object(common, "print_summary"),
        ):
            runner.validate_args(args)
            common.run(runner, args)
            self.assertEqual(Path(common.output_filename), Path(tmp) / filename)

    @parametrize("accuracy", (False, True))
    @parametrize("disable_output", (False, True))
    def test_driver_launches_one_worker_group_per_model(self, accuracy, disable_output):
        runner = self.huggingface.HuggingfaceRunner()
        names = {"Qwen/Qwen3-0.6B": 8, "Qwen/Qwen3.5-0.8B": 8}
        args = self._tp_args("--prompt-length=7", "--no-skip")
        args.disable_output = disable_output
        if accuracy:
            args.performance, args.accuracy = False, True
        runner.validate_args(args)
        torchrun_env = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TORCHELASTIC_RUN_ID")
        env = {
            key: value for key, value in os.environ.items() if key not in torchrun_env
        }
        calls = 0

        def launch_worker(cmd, *unused):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise subprocess.TimeoutExpired("torchrun", 1)
            name = cmd[-1].removeprefix("--only=")
            headers, fields = common.tensor_parallel_identity(args)
            if accuracy:
                headers += ["accuracy"]
                fields += ["pass"]
            else:
                headers += ["speedup", "abs_latency"]
                fields += [1.0, 1.0]
            common.write_outputs(
                common.output_filename,
                ["dev", "name", "batch_size", *headers],
                ["cpu", name, 1, *fields],
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            torch._dynamo.config.patch(base_dir=tmp),
            # Accuracy runs set fallback_random globally.
            torch._inductor.config.patch(fallback_random=True),
            mock.patch.dict(vars(common)),
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.dict(
                self.huggingface.BATCH_SIZE_KNOWN_MODELS, names, clear=True
            ),
            mock.patch.object(
                common, "run_tp_worker_group", side_effect=launch_worker
            ) as launch,
            mock.patch.object(
                self.huggingface.AutoConfig,
                "from_pretrained",
                return_value=_tiny_causal_lm("Qwen3").config,
            ),
            mock.patch.object(subprocess, "check_call") as check_call,
            mock.patch.object(common, "setup_determinism"),
        ):
            args.output = os.path.join(tmp, "results.csv")
            reports = common.tensor_parallel_output_files(args.output, args.performance)
            for path in reports:
                path.write_text("stale results\n")
            with (
                mock.patch.object(common, "print_summary") as summary,
                self.assertRaises(SystemExit) as raised,
            ):
                common.run(runner, args)
            self.assertEqual(raised.exception.code, 1)
            if disable_output:
                self.assertEqual(launch.call_count, 2)
                summary.assert_not_called()
                for path in reports:
                    self.assertEqual(path.read_text(), "stale results\n")
                return
            with open(args.output) as f:
                rows = list(csv.DictReader(f))
            with open(os.path.join(tmp, "results.json")) as f:
                records = [json.loads(line) for line in f]
            self.assertEqual(
                {record["model"]["name"] for record in records}, set(names)
            )
        check_call.assert_not_called()
        launched = [call.args[0][-1] for call in launch.call_args_list]
        self.assertEqual(launched, [f"--only={name}" for name in sorted(names)])
        for call in launch.call_args_list:
            self.assertEqual(call.args[1], 2)
        row, success = rows
        self.assertEqual(row["name"], "Qwen/Qwen3-0.6B")
        self.assertEqual(success["name"], "Qwen/Qwen3.5-0.8B")
        self.assertEqual([row["phase"], row["tp_size"]], ["decode", "2"])
        self.assertEqual([row["prompt_length"], row["decode_length"]], ["7", "128"])
        self.assertEqual(row["batch_size"], "0")
        if accuracy:
            self.assertEqual(row["accuracy"], "timeout")
            self.assertEqual(success["accuracy"], "pass")
        else:
            self.assertEqual(float(row["speedup"]), 0)
            self.assertEqual(float(success["speedup"]), 1)


def _cache_tensors(model):
    return [
        (layer.conv_states[0], layer.recurrent_states[0])
        if is_linear
        else (layer.keys, layer.values)
        for layer, is_linear in zip(model.cache.layers, model.cache.is_linear)
    ]


class TestHuggingFaceLLMPhasesDevice(HuggingFaceLLMPhaseTestCase):
    def test_prefill_retries_failed_cache_setup(self, device):
        from transformers import StaticCache

        model = self._make_model("Qwen3_5", device)
        inputs = torch.zeros((2, 4), dtype=torch.long, device=device)
        with (
            mock.patch.object(
                StaticCache,
                "early_initialization",
                side_effect=RuntimeError("setup failed"),
            ),
            self.assertRaisesRegex(RuntimeError, "setup failed"),
        ):
            model.prepare_for_prefill(inputs)
        self.assertIsNone(model.cache)
        model.prepare_for_prefill(inputs)
        self.assertEqual(model(inputs).shape, (2, 32))

    @parametrize("model_type", ("Llama", "Gemma2", "Qwen3", "Qwen3_5"))
    @parametrize("length", (4, 7))
    def test_prefill_cache_capacity_matches_generate(self, device, model_type, length):
        from benchmarks.dynamo import huggingface_llm_models as llm
        from transformers import StaticCache, StoppingCriteriaList

        native = self._make_model(model_type, device).model
        tokenizer = types.SimpleNamespace(vocab_size=32, eos_token_id=2)
        benchmark = llm.TextGenerationBenchmark
        with (
            mock.patch.object(
                llm.AutoTokenizer, "from_pretrained", return_value=tokenizer
            ),
            mock.patch.object(
                llm.AutoModelForCausalLM, "from_pretrained", return_value=native
            ),
        ):
            model, inputs = benchmark.get_model_and_inputs(
                "tiny",
                device,
                batch_size=2,
                prompt_length=length,
                inference_mode="prefill",
            )
        native.generation_config.disable_compile = True
        with torch.no_grad():
            # Stop after prefill while retaining generate's full cache capacity.
            generated = native.generate(
                **inputs,
                return_dict_in_generate=True,
                stopping_criteria=StoppingCriteriaList([lambda *args, **kwargs: True]),
            )
            model.prepare_for_prefill(inputs["input_ids"])
        self.assertEqual(generated.sequences.shape, (2, length + 1))
        native_cache = generated.past_key_values
        self.assertIsInstance(native_cache, StaticCache)
        self.assertEqual(model.cache.max_cache_len, native_cache.max_cache_len)

    @dtypes(torch.float16, torch.bfloat16, torch.float32, torch.float64)
    def test_qwen_recurrent_state_matches_native_cache(self, device, dtype):
        from transformers import StaticCache

        model = self._make_model("Qwen3_5", device, dtype)
        prompt = torch.randint(0, 32, (2, 4), device=device)
        tokens = torch.randint(0, 32, (2, 6), device=device)
        with torch.no_grad():
            for _ in range(2):
                model.prepare_for_prefill(prompt)
                native = StaticCache(
                    config=model.model.config, max_cache_len=model.cache_capacity
                )
                for layer, linear in zip(model.cache.layers, model.cache.is_linear):
                    if linear:
                        self.assertEqual(layer.conv_states[0].dtype, dtype)
                        self.assertEqual(layer.recurrent_states[0].dtype, torch.float32)
                        self.assertEqual(
                            layer.recurrent_states[0],
                            torch.zeros_like(layer.recurrent_states[0]),
                        )
                for ids in (prompt, *tokens.split(1, dim=1)):
                    expected = model.model(
                        ids, past_key_values=native, use_cache=True, logits_to_keep=1
                    ).logits[:, -1, :]
                    self.assertEqual(model(ids), expected, atol=0, rtol=0)
                    for actual, reference, linear in zip(
                        model.cache.layers, native.layers, model.cache.is_linear
                    ):
                        if linear:
                            self.assertEqual(
                                actual.recurrent_states[0],
                                reference.recurrent_states[0],
                                atol=0,
                                rtol=0,
                            )

    @parametrize("model_type", ("Llama", "Gemma2", "Qwen3", "Qwen3_5"))
    def test_prefill_resets_cache(self, device, model_type):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args("--iterations=2")
        model = self._make_model(model_type, device)
        inputs = {"input_ids": torch.randint(0, 32, (2, 4), device=device)}
        original_forward = model.model.forward
        starting_lengths = []

        def forward(*args, **kwargs):
            cache = kwargs["past_key_values"]
            starting_lengths.append(int(cache.get_seq_length()))
            if model_type == "Qwen3_5":
                linear_layers = [
                    layer
                    for layer, linear in zip(cache.layers, cache.is_linear)
                    if linear
                ]
                self.assertTrue(linear_layers)
                for layer in linear_layers:
                    self.assertFalse(layer.has_previous_state[0])
                    for states in (layer.conv_states[0], layer.recurrent_states[0]):
                        self.assertEqual(states, torch.zeros_like(states))
            return original_forward(*args, **kwargs)

        with (
            torch.no_grad(),
            mock.patch.object(model.model, "forward", side_effect=forward),
        ):
            workload = runner.get_workload(inputs)
            output = runner.run_n_iterations(
                model, inputs, workload.iter_fn, setup_fn=workload.setup_fn
            )
        self.assertEqual(starting_lengths, [0, 0])
        if model_type == "Qwen3_5":
            linear_states = [
                states.data_ptr()
                for layer, is_linear in zip(model.cache.layers, model.cache.is_linear)
                if is_linear
                for states in (layer.conv_states[0], layer.recurrent_states[0])
            ]
            self.assertTrue(linear_states)
            self.assertEqual(len(set(linear_states)), len(linear_states))
        self.assertEqual(output.shape, (2, 32))
        with torch.no_grad():
            expected = model.model(**inputs, use_cache=False, logits_to_keep=1)
        self.assertEqual(output, expected.logits[:, -1, :])

    @parametrize("model_type", ("Llama", "Qwen3", "Qwen3_5"))
    def test_decode_matches_full_forward(self, device, model_type):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args("--iterations=2", mode="decode")
        model = self._make_model(model_type, device)
        inputs = self._decode_inputs(device)
        with self._record_cache_lengths("decode") as cache_lengths:
            workload = runner.get_workload(inputs)
            output = runner.run_n_iterations(
                model, inputs, workload.iter_fn, setup_fn=workload.setup_fn
            )
        self.assertEqual(cache_lengths, [(4, 9)] * 2)
        full_ids = torch.cat([inputs["input_ids"], inputs["decode_ids"]], dim=1)
        with torch.no_grad():
            expected = model.model(full_ids, use_cache=False, logits_to_keep=1)
        self.assertEqual(output, expected.logits[:, -1, :])

    @parametrize("model_type", ("Llama", "Qwen3", "Qwen3_5"))
    def test_decode_compiles_once(self, device, model_type):
        model = self._make_model(model_type, device)
        inputs = self._decode_inputs(device)
        torch._dynamo.reset()
        counter = CompileCounter()
        model.forward = torch.compile(model.forward, backend=counter, fullgraph=True)
        first_step = {**inputs, "decode_ids": inputs["decode_ids"][:, :1]}
        _run_phase("decode", model, first_step)
        with torch._dynamo.config.patch(error_on_recompile=True):
            for _ in range(2):
                _run_phase("decode", model, inputs)
        self.assertEqual(counter.frame_count, 1)

    @parametrize("mode", ("prefill", "decode"))
    def test_accuracy_compilation_boundary(self, device, mode):
        runner = self.huggingface.HuggingfaceRunner()
        runner.args = self._runner_args(mode=mode)
        runner.args.performance, runner.args.accuracy = False, True
        runner.hf_llm = True
        runner.model_iter_fn = runner.forward_pass
        model = self._make_model("Llama", device)
        inputs = self._decode_inputs(device)
        if mode == "prefill":
            del inputs["decode_ids"]
        compiled_functions = []

        def optimize(fn):
            compiled_functions.append(fn.__name__)
            return torch.compile(fn, backend="eager", fullgraph=True)

        with (
            mock.patch.object(common, "current_name", "tiny"),
            mock.patch.object(common, "current_device", device),
            mock.patch.object(common, "write_outputs"),
            mock.patch.object(common, "output_signpost", return_value=0),
        ):
            status = runner.check_accuracy("tiny", model, inputs, optimize, None, None)
        self.assertEqual(status, "pass")
        # The fp64 reference ran, rather than falling back to cosine similarity.
        self.assertFalse(runner.args.cosine)
        self.assertEqual(compiled_functions, ["forward"])

    @onlyCUDA
    @requires_cuda_and_triton
    @parametrize(
        "model_type, cudagraphs",
        [
            ("Llama", False),
            ("Llama", True),
            ("Gemma2", True),
            ("Qwen3", True),
            ("Qwen3_5", False),
            ("Qwen3_5", True),
        ],
    )
    def test_inductor_prefill_cache(self, device, model_type, cudagraphs):
        from torch._dynamo.utils import counters
        from torch._inductor.cudagraph_trees import ExecutionState, get_manager

        torch._dynamo.reset()
        model = self._make_model(model_type, device)
        inputs = torch.randint(0, 32, (2, 4), device=device)
        skips_before = counters["inductor"]["cudagraph_skips"]
        with (
            torch.no_grad(),
            torch._inductor.config.patch(
                {"triton.cudagraphs": cudagraphs, "triton.cudagraph_trees": True}
            ),
        ):
            model.prepare_for_prefill(inputs)
            cache = _cache_tensors(model)
            pointers = [
                (first.data_ptr(), second.data_ptr()) for first, second in cache
            ]
            expected = model(inputs)
            expected_cache = [
                (first.clone(), second.clone()) for first, second in cache
            ]
            compiled = torch.compile(model.forward, backend="inductor", fullgraph=True)
            for _ in range(3):
                torch.compiler.cudagraph_mark_step_begin()
                model.prepare_for_prefill(inputs)
                self.assertEqual(int(model.cache.get_seq_length()), 0)
                self.assertEqual(compiled(inputs), expected)
                self.assertEqual(int(model.cache.get_seq_length()), 4)
                cache = _cache_tensors(model)
                self.assertEqual(cache, expected_cache)
                actual_pointers = [(k.data_ptr(), v.data_ptr()) for k, v in cache]
                self.assertEqual(actual_pointers, pointers)
            if cudagraphs:
                manager = get_manager(inputs.device.index, create_if_none_exists=False)
                self.assertIsNotNone(manager)
                self.assertEqual(manager.path_state, ExecutionState.EXECUTION)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], skips_before)

    @onlyCUDA
    @requires_cuda_and_triton
    @parametrize(
        "model_type, cudagraphs",
        [
            ("Llama", False),
            ("Llama", True),
            ("Qwen3", True),
            ("Qwen3_5", False),
            ("Qwen3_5", True),
        ],
    )
    def test_inductor_decode(self, device, model_type, cudagraphs):
        from torch._dynamo.utils import counters
        from torch._inductor.cudagraph_trees import get_manager

        model = self._make_model(model_type, device)
        inputs = self._decode_inputs(device)
        expected = _run_phase("decode", model, inputs)
        pointers = [(k.data_ptr(), v.data_ptr()) for k, v in _cache_tensors(model)]
        # Also resets the cudagraph trees, so the manager only holds this test's graphs.
        torch._dynamo.reset()
        skips_before = counters["inductor"]["cudagraph_skips"]
        model.forward = torch.compile(model.forward, backend="inductor", fullgraph=True)
        with torch._inductor.config.patch(
            {"triton.cudagraphs": cudagraphs, "triton.cudagraph_trees": True}
        ):
            for _ in range(3):
                self.assertEqual(_run_phase("decode", model, inputs), expected)
                cache = _cache_tensors(model)
                actual_pointers = [(k.data_ptr(), v.data_ptr()) for k, v in cache]
                self.assertEqual(actual_pointers, pointers)
        if cudagraphs:
            index = inputs["input_ids"].device.index
            manager = get_manager(index, create_if_none_exists=False)
            roots = [node for nodes in manager.roots.values() for node in nodes]
            self.assertEqual(len(roots), 1)
            self.assertEqual(roots[0].num_descendants(), 0)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], skips_before)


def _tp_device():
    """Device for two-rank TP tests: Hugging Face shards onto the accelerator, if any."""
    accelerator = torch.accelerator.current_accelerator()
    if accelerator is None and torch.distributed.is_gloo_available():
        return "cpu"
    if (
        accelerator is not None
        and accelerator.type == "cuda"
        and torch.cuda.device_count() >= 2
        and torch.distributed.is_nccl_available()
    ):
        return "cuda"
    if TEST_CONFIG == "inductor_distributed":
        raise AssertionError("tensor parallel tests require two GPUs with NCCL")
    return None


class TensorParallelTestCase(MultiProcessTestCase):
    @property
    def world_size(self):
        return 2

    def _init_process_group(self, device):
        device = torch.device(device).type
        # Hugging Face picks each rank's shard device from LOCAL_RANK.
        os.environ["LOCAL_RANK"] = str(self.rank)
        if device == "cuda":
            torch.cuda.set_device(self.rank)
        store = torch.distributed.FileStore(self.file_name, self.world_size)
        torch.distributed.init_process_group(
            "nccl" if device == "cuda" else "gloo",
            rank=self.rank,
            world_size=self.world_size,
            store=store,
        )
        return device


@skipIfTorchDynamo("drives the benchmark harness, which calls set_stance")
@requires_gloo
@launches_processes
class TestTensorParallelHarness(TensorParallelTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(Path(self.file_name).unlink, missing_ok=True)
        self._spawn_processes()

    def test_timed_takes_slowest_rank_per_request(self):
        self._init_process_group("cpu")
        durations = iter([[1.0, 5.0], [4.0, 2.0]][self.rank])
        clock = [0.0]

        def forward(model, inputs, collect_outputs=False):
            clock[0] += next(durations)

        barrier = torch.distributed.barrier
        with (
            mock.patch.object(common, "synchronize"),
            mock.patch.object(common, "reset_rng_state"),
            mock.patch.object(common.time, "perf_counter", new=lambda: clock[0]),
            mock.patch.object(
                torch.distributed, "barrier", side_effect=barrier
            ) as barriers,
        ):
            elapsed = common.timed(
                None,
                forward,
                (),
                times=2,
                setup_fn=lambda model, inputs: None,
                group=torch.distributed.group.WORLD,
            )
        # max(1, 4) + max(5, 2), rather than either rank's own total.
        self.assertEqual(elapsed, 9.0)
        self.assertEqual(barriers.call_count, 2)

    @parametrize(
        "statuses",
        (("pass", "fail_accuracy"), ("fail_accuracy", "eager_two_runs_differ")),
    )
    def test_agree_on_status_takes_first_failure_in_rank_order(self, statuses):
        self._init_process_group("cpu")
        runner = common.BenchmarkRunner()
        runner.args = common.parse_args(["--performance", "--inference", "--tp-size=2"])
        self.assertEqual(runner.agree_on_status(statuses[self.rank]), "fail_accuracy")
        self.assertEqual(runner.agree_on_status("pass"), "pass")


# Divisible by a TP size of 2, with tied embeddings like the benchmarked checkpoints.
TP_CONFIG = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "tie_word_embeddings": True,
}
TP_QWEN3_5_CONFIG = {"linear_num_key_heads": 2, "linear_num_value_heads": 4}


@skipIfTorchDynamo("drives the benchmark harness, which calls set_stance")
@requires_distributed
@launches_processes
class TestHuggingFaceTensorParallel(TensorParallelTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(Path(self.file_name).unlink, missing_ok=True)
        _require_transformers()
        if _tp_device() != self.device_type:
            raise unittest.SkipTest(
                "requires Gloo without an accelerator or two CUDA devices with NCCL"
            )
        if "backend_inductor" in self._testMethodName and self.device_type != "cuda":
            raise unittest.SkipTest("Inductor TP requires CUDA/NCCL")
        # The parent removes the checkpoint after both workers exit, even if
        # one fails partway through loading and cannot join another collective.
        self.addCleanup(
            shutil.rmtree, f"{self.file_name}_checkpoint", ignore_errors=True
        )
        self._spawn_processes()

    def _checkpoint(self, model_type):
        path = f"{self.file_name}_checkpoint"
        if self.rank == 0:
            torch.manual_seed(0)
            overrides = dict(TP_CONFIG)
            if model_type == "Qwen3_5":
                overrides.update(TP_QWEN3_5_CONFIG)
            _tiny_causal_lm(model_type, **overrides).save_pretrained(path)
        torch.distributed.barrier()
        return path

    def _load(self, path, device, mode, *, batch_size=2):
        from benchmarks.dynamo import huggingface_llm_models as llm

        tokenizer = types.SimpleNamespace(vocab_size=32, eos_token_id=2)
        with mock.patch.object(
            llm.AutoTokenizer, "from_pretrained", return_value=tokenizer
        ):
            return llm.TextGenerationBenchmark.get_model_and_inputs(
                path,
                device,
                batch_size=batch_size,
                prompt_length=4,
                inference_mode=mode,
                decode_length=3,
                dtype=torch.float32,
                tp_size=2,
            )

    @contextlib.contextmanager
    def _count_eager_all_reduces(self):
        counts = collections.Counter()
        all_reduce = torch.distributed.all_reduce

        def counted(*args, **kwargs):
            counts["all_reduce"] += 1
            return all_reduce(*args, **kwargs)

        with mock.patch.object(torch.distributed, "all_reduce", counted):
            yield counts

    def _gather(self, tensor):
        # NCCL requires contiguous buffers on both sides of the collective.
        buffer = tensor.contiguous()
        gathered = [torch.empty_like(buffer) for _ in range(self.world_size)]
        torch.distributed.all_gather(gathered, buffer)
        return gathered

    def _check_sharding(self, model, reference):
        layer_types = getattr(model.model.config, "layer_types", None) or [
            "full_attention"
        ]
        full_attention = layer_types.index("full_attention")
        sharded = [
            (f"layers.{full_attention}.self_attn.q_proj.weight", 0),
            (f"layers.{full_attention}.self_attn.k_proj.weight", 0),
            (f"layers.{full_attention}.self_attn.o_proj.weight", 1),
            ("layers.0.mlp.down_proj.weight", 1),
        ]
        if "linear_attention" in layer_types:
            linear = layer_types.index("linear_attention")
            sharded.append((f"layers.{linear}.linear_attn.in_proj_qkv.weight", 0))
        local = model.model.model.get_parameter
        full = reference.model.model.get_parameter
        for name, dim in sharded:
            expected = list(full(name).shape)
            expected[dim] //= 2
            self.assertEqual(list(local(name).shape), expected, msg=name)
        # Each rank holds a different shard, so this is not replicated execution.
        weight = local(sharded[0][0])
        self.assertNotEqual(*self._gather(weight))

    def _check_cache_shapes(self, model):
        config = model.model.config
        for layer, is_linear in zip(model.cache.layers, model.cache.is_linear):
            if is_linear:
                # The linear-attention projections gather their outputs, so the
                # recurrent state keeps every head.
                key_dim = config.linear_num_key_heads * config.linear_key_head_dim
                value_dim = config.linear_num_value_heads * config.linear_value_head_dim
                conv_shape = (2, 2 * key_dim + value_dim, config.linear_conv_kernel_dim)
                self.assertEqual(layer.conv_states[0].shape, conv_shape)
                self.assertEqual(layer.recurrent_states[0].shape, (2, 4, 8, 8))
            else:
                # One of two KV heads per rank, not divided by the TP size twice.
                self.assertEqual(layer.keys.shape, (2, 1, model.cache_capacity, 8))

    @parametrize("backend", ("aot_eager", "inductor"))
    @parametrize("model_type", ("Llama", "Qwen3", "Qwen3_5"))
    def test_tp_matches_unsharded_reference(self, device, model_type, backend):
        from benchmarks.dynamo.huggingface_llm_models import TextGenerationCacheModel
        from transformers import AutoModelForCausalLM

        device = self._init_process_group(device)
        tolerance = {"atol": 1e-5, "rtol": 1e-4}
        path = self._checkpoint(model_type)
        # Rank-dependent seeds: the loader must broadcast rank 0's request.
        torch.manual_seed(self.rank)
        model, inputs = self._load(path, device, "decode")
        for tensor in inputs.values():
            self.assertEqual(*self._gather(tensor))
        reference_model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float32
        )
        reference = TextGenerationCacheModel(
            reference_model.to(device).eval(), 2, 4, model.cache_capacity
        )
        self._check_sharding(model, reference)

        prompt = {"input_ids": inputs["input_ids"]}
        with self._count_eager_all_reduces() as counts:
            prefill = _run_phase("prefill", model, prompt)
        self.assertGreater(counts["all_reduce"], 0)
        self.assertEqual(prefill, _run_phase("prefill", reference, prompt), **tolerance)
        self.assertEqual(int(model.cache.get_seq_length()), 4)
        self._check_cache_shapes(model)
        self.assertEqual(_run_phase("prefill", model, prompt), prefill)
        changed = {"input_ids": (prompt["input_ids"] + 1) % 32}
        changed_prefill = _run_phase("prefill", model, changed)
        self.assertNotEqual(changed_prefill, prefill)
        self.assertEqual(
            changed_prefill, _run_phase("prefill", reference, changed), **tolerance
        )

        decode = _run_phase("decode", model, inputs)
        self.assertEqual(int(model.cache.get_seq_length()), 4 + 3)
        full_ids = torch.cat([inputs["input_ids"], inputs["decode_ids"]], dim=1)
        with torch.no_grad():
            expected = reference.model(full_ids, use_cache=False, logits_to_keep=1)
        self.assertEqual(decode, expected.logits[:, -1, :], **tolerance)
        self.assertEqual(_run_phase("decode", model, inputs), decode)

        for mode, mode_inputs, eager_result in (
            ("prefill", prompt, prefill),
            ("decode", inputs, decode),
        ):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend(backend)
            eager_length = int(model.cache.get_seq_length())
            eager_cache = [(k.clone(), v.clone()) for k, v in _cache_tensors(model)]
            self.assertFalse(model.training)
            compiled = model.copy_sharing_weights()
            self.assertFalse(compiled.training)
            self.assertFalse(model.model.training)
            compiled.forward = torch.compile(
                compiled.forward, backend=counter, fullgraph=True
            )
            request = functools.partial(_run_phase, mode)
            self.assertEqual(request(compiled, mode_inputs), eager_result, **tolerance)
            with torch._dynamo.config.patch(error_on_recompile=True):
                self.assertEqual(
                    request(compiled, mode_inputs), eager_result, **tolerance
                )
                changed_inputs = {
                    key: (value + 1) % 32 for key, value in mode_inputs.items()
                }
                actual = request(compiled, changed_inputs)
                # Check isolation before the next eager request resets the cache.
                self.assertEqual(int(model.cache.get_seq_length()), eager_length)
                self.assertEqual(_cache_tensors(model), eager_cache)
                self.assertEqual(actual, request(model, changed_inputs), **tolerance)
            self.assertEqual(counter.frame_count, 1)
            (graph,) = counter.graphs
            self.assertIn("_c10d_functional.all_reduce", graph.code)

    def test_tp_broadcast_padded_decode_ids(self, device):
        device = self._init_process_group(device)
        path = self._checkpoint("Llama")
        torch.manual_seed(self.rank)
        _, inputs = self._load(path, device, "decode", batch_size=3)
        tokens = inputs["decode_ids"]
        self.assertEqual(tokens.shape, (3, 3))
        self.assertEqual(tokens.stride(), (1, 4))
        self.assertEqual(*self._gather(tokens))

    def test_tp_accuracy_outcomes_agree(self, device):
        device = self._init_process_group(device)
        runner = _import_huggingface().HuggingfaceRunner()
        runner.args = common.parse_args(
            [
                f"-d{device}",
                "--accuracy",
                "--inference",
                "--float32",
                "--backend=eager",
                "--hf-inference-mode=prefill",
                "--tp-size=2",
                "--disable-cudagraphs",
            ]
        )
        runner.hf_llm = True
        runner.model_iter_fn = runner.forward_pass
        path = self._checkpoint("Llama")
        model, inputs = self._load(path, device, "prefill")
        weight = model.model.model.layers[0].self_attn.q_proj.weight
        original_weight = weight.detach().clone()

        def check_accuracy():
            with (
                mock.patch.object(common, "current_name", "tiny"),
                mock.patch.object(common, "current_device", device),
                mock.patch.object(common, "write_outputs"),
                mock.patch.object(common, "output_signpost", return_value=0),
            ):
                return runner.check_accuracy(
                    "tiny",
                    model,
                    inputs,
                    functools.partial(torch.compile, backend="eager", fullgraph=True),
                    None,
                    None,
                )

        self.assertEqual(check_accuracy(), "pass")
        # The fp64 reference cast the shared shards; check_accuracy casts them back.
        self.assertEqual(weight.dtype, torch.float32)
        self.assertEqual(weight, original_weight, atol=0, rtol=0)

        # Only rank 1 sees an accuracy mismatch, yet both ranks report it.
        same = common.same
        comparisons = iter(range(100))

        def mismatch_on_rank_1(*args, **kwargs):
            is_compiled_comparison = next(comparisons) == 1
            if self.rank == 1 and is_compiled_comparison:
                return False
            return same(*args, **kwargs)

        with mock.patch.object(common, "same", mismatch_on_rank_1):
            self.assertEqual(check_accuracy(), "fail_accuracy")


@skipIfTorchDynamo("checks benchmark result files")
class TestTensorParallelResults(TestCase):
    @parametrize("performance", (True, False))
    def test_reject_non_csv_tp_output(self, performance):
        with self.assertRaisesRegex(ValueError, "expected a .csv"):
            common.tensor_parallel_output_files("results.json", performance)

    def test_interrupt_during_worker_startup(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.addCleanup(signal.signal, sig, signal.signal(sig, signal.SIG_DFL))
        previous = {
            sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)
        }
        proc = mock.Mock()

        def start(*args, **kwargs):
            self.assertTrue(kwargs["start_new_session"])
            self.assertEqual(kwargs["env"], {"RANK": "1"})
            handler = signal.getsignal(signal.SIGTERM)
            self.assertTrue(callable(handler))
            self.assertIsNot(handler, previous[signal.SIGTERM])
            handler(signal.SIGTERM, None)
            return proc

        def wait(timeout=None):
            if timeout is not None:
                # A second interrupt must not prevent escalation or reaping.
                handler = signal.getsignal(signal.SIGINT)
                self.assertTrue(callable(handler))
                self.assertIsNot(handler, previous[signal.SIGINT])
                handler(signal.SIGINT, None)
                raise subprocess.TimeoutExpired("torchrun", timeout)

        proc.wait.side_effect = wait
        with (
            mock.patch.object(subprocess, "Popen", side_effect=start),
            self.assertRaises(SystemExit) as caught,
        ):
            common.run_tp_worker_group(
                ["test.py"], 2, 5, {"PET_REDIRECTS": "3", "RANK": "1"}
            )
        self.assertEqual(caught.exception.code, 128 + signal.SIGTERM)
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        proc.wait.assert_has_calls([mock.call(timeout=95), mock.call()])
        for sig, handler in previous.items():
            self.assertIs(signal.getsignal(sig), handler)

    def test_interrupt_during_timeout_cleanup(self):
        previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
        self.addCleanup(signal.signal, signal.SIGTERM, previous)
        proc = mock.Mock()

        def wait(timeout):
            if timeout == 5:
                raise subprocess.TimeoutExpired("torchrun", timeout)
            handler = signal.getsignal(signal.SIGTERM)
            self.assertTrue(callable(handler))
            handler(signal.SIGTERM, None)
            return -signal.SIGTERM

        proc.wait.side_effect = wait
        with (
            mock.patch.object(subprocess, "Popen", return_value=proc),
            self.assertRaises(SystemExit) as caught,
        ):
            common.run_tp_worker_group(["test.py"], 4, 5, {})
        self.assertEqual(caught.exception.code, 128 + signal.SIGTERM)
        proc.terminate.assert_called_once_with()
        proc.wait.assert_has_calls([mock.call(timeout=5), mock.call(timeout=155)])

    @parametrize("error", (KeyboardInterrupt, SystemExit))
    def test_interrupted_worker_restores_reports(self, error):
        args = common.parse_args(["--performance", "--inference", "--tp-size=2"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(common, "output_filename", os.path.join(tmp, "run.csv")),
            mock.patch.object(common, "disable_output", False),
        ):
            reports = common.tensor_parallel_output_files(common.output_filename, True)
            for path in reports:
                path.write_text(f"earlier {path.name}\n")

            def interrupt(*unused):
                for path in reports:
                    path.write_text("partial result")
                raise error

            with (
                mock.patch.object(common, "run_tp_worker_group", side_effect=interrupt),
                self.assertRaises(error),
            ):
                common.run_model_subprocess("model", [], args, {}, "huggingface")
            for path in reports:
                self.assertEqual(path.read_text(), f"earlier {path.name}\n")

    def test_single_worker_timeout(self):
        args = common.parse_args(
            ["--performance", "--inference", "--timeout=10", "--diff-branch=other"]
        )
        with (
            mock.patch.object(
                subprocess,
                "check_call",
                side_effect=subprocess.TimeoutExpired("run", 20),
            ) as launch,
            mock.patch.object(common, "write_csv_when_exception") as failure,
            mock.patch.object(common, "output_signpost") as signpost,
        ):
            script_args = ["benchmark.py", "--only=model"]
            self.assertFalse(
                common.run_model_subprocess("model", script_args, args, {}, "test")
            )
        launch.assert_called_once_with(
            [sys.executable, *script_args], timeout=20, env={}
        )
        failure.assert_called_once_with(args, "model", "timeout")
        signpost.assert_called_once_with(
            {"name": "model"}, args, "test", error="timeout"
        )

    @parametrize("metric", ("speedup", "abs_latency"))
    @parametrize("value", (0, -1, "invalid", "", float("nan"), float("inf")))
    def test_successful_worker_with_invalid_performance(self, metric, value):
        args = common.parse_args(
            ["--performance", "--inference", "--tp-size=2", "-dcpu"]
        )

        def worker(*unused):
            values = {"speedup": 1, "abs_latency": 2, metric: value}
            common.output_csv(
                common.output_filename,
                ["name", "speedup", "abs_latency"],
                ["model", values["speedup"], values["abs_latency"]],
            )

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                common, "output_filename", os.path.join(tmp, "results.csv")
            ),
            mock.patch.object(common, "disable_output", False),
            mock.patch.object(common, "run_tp_worker_group", side_effect=worker),
            mock.patch.object(common, "output_signpost") as signpost,
        ):
            succeeded = common.run_model_subprocess(
                "model", [], args, {}, "huggingface"
            )
            self.assertFalse(succeeded)
            with open(common.output_filename) as f:
                (row,) = csv.DictReader(f)
        self.assertEqual(row["name"], "model")
        self.assertEqual(float(row["speedup"]), 0.0)
        self.assertEqual(float(row["abs_latency"]), 0.0)
        self.assertEqual(signpost.call_args.kwargs["error"], "performance_failed")

    @parametrize("report_dir", ("test/test-reports", "test-reports"))
    def test_update_expected_reads_tp_artifacts(self, report_dir):
        import runpy
        from zipfile import ZipFile

        import pandas as pd

        archive = io.BytesIO()
        with ZipFile(archive, "w") as zipped:
            for phase, status in (("prefill", "pass"), ("decode", "fail_accuracy")):
                zipped.writestr(
                    f"{report_dir}/{phase}_huggingface.csv",
                    "name,accuracy,graph_breaks,batch_size,phase,tp_size\n"
                    f"model,{status},0,1,{phase},2\n"
                    f"old,worker_failed,0,1,{phase},2\n"
                    f"other_size,pass,0,1,{phase},4\n"
                    "other_phase,pass,0,1,generate,2\n"
                    f"unreported,missing_result,0,1,{phase},2\n"
                    f"stalled,timeout,0,1,{phase},2\n"
                    f"duplicate,pass,0,1,{phase},2\n"
                    f"duplicate,fail_accuracy,1,1,{phase},2\n"
                    f"eager,eager_two_runs_differ,0,1,{phase},2\n"
                    f"incomplete,pass,,1,{phase},2\n",
                )
        job = {
            "workflowName": "inductor-periodic",
            "jobName": "periodic-dynamo-benchmarks-test / test (inductor_huggingface_tp, 1, 1, a10g-4)",
            "workflowId": "1",
            "id": "2",
            "runAttempt": 1,
        }
        script = REPO_ROOT / "benchmarks/dynamo/ci_expected_accuracy/update_expected.py"
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(os.environ, {"CH_KEY_ID": "test", "CH_KEY_SECRET": "test"}),
            mock.patch("requests.post") as query,
            mock.patch(
                "urllib.request.urlopen", return_value=io.BytesIO(archive.getvalue())
            ),
            mock.patch("subprocess.check_output", return_value=b"{}"),
            mock.patch.object(sys, "argv", [str(script), "test-sha"]),
        ):
            query.return_value.json.return_value = {"data": [job]}
            root = Path(tmp) / "benchmarks/dynamo/ci_expected_accuracy"
            (root / "rocm").mkdir(parents=True)
            for phase in ("prefill", "decode"):
                (root / f"inductor_huggingface_tp_{phase}.csv").write_text(
                    "name,accuracy,graph_breaks\nold,pass,2\n"
                    "eager,pass,3\nincomplete,pass,4\n"
                )
            original_dir = os.getcwd()
            try:
                os.chdir(tmp)
                runpy.run_path(str(script), run_name="__main__")
            finally:
                os.chdir(original_dir)
            for phase, status in (("prefill", "pass"), ("decode", "fail_accuracy")):
                result = pd.read_csv(root / f"inductor_huggingface_tp_{phase}.csv")
                self.assertEqual(
                    list(result.columns), ["name", "accuracy", "graph_breaks"]
                )
                self.assertEqual(
                    result.to_dict("records"),
                    [
                        {"name": "eager", "accuracy": "pass", "graph_breaks": 3},
                        {"name": "incomplete", "accuracy": "pass", "graph_breaks": 4},
                        {"name": "model", "accuracy": status, "graph_breaks": 0},
                        {"name": "old", "accuracy": "pass", "graph_breaks": 2},
                    ],
                )

    @parametrize("tp", (False, True))
    @parametrize("accuracy", (False, True))
    @parametrize("failure_first", (False, True))
    def test_tagged_failure_preserves_columns(self, tp, accuracy, failure_first):
        tp_flags = ["--tp-size=2", "--hf-inference-mode=prefill", "--prompt-length=7"]
        args = common.parse_args(
            [
                "--accuracy" if accuracy else "--performance",
                "--tag=experiment",
                "--inference",
                *(tp_flags if tp else []),
                "-dcpu",
            ]
        )
        metrics = ["accuracy"] if accuracy else ["speedup", "abs_latency"]
        values = ["pass"] if accuracy else [1.0, 2.0]
        requested = {"phase": "prefill", "prompt_length": 7, "decode_length": 0}
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                common, "output_filename", os.path.join(tmp, "results.csv")
            ),
            mock.patch.object(common, "disable_output", False),
            mock.patch.object(
                common, "current_settings", collections.ChainMap(requested, vars(args))
            ),
        ):
            headers, fields = common.tensor_parallel_identity(args)

            def failure():
                common.write_csv_when_exception(args, "failed", "timeout")

            if failure_first:
                failure()
            common.write_outputs(
                common.output_filename,
                ["dev", "name", "batch_size", "tag", *headers, *metrics],
                ["cpu", "passed", 1, "experiment", *fields, *values],
            )
            if not failure_first:
                failure()
            with open(common.output_filename) as f:
                rows = {row["name"]: row for row in csv.DictReader(f)}
        for row in rows.values():
            self.assertEqual(row["tag"], "experiment")
            if tp:
                self.assertEqual(row["phase"], "prefill")
                self.assertEqual(row["tp_size"], "2")
                self.assertEqual(row["prompt_length"], "7")
                self.assertEqual(row["decode_length"], "0")
            else:
                self.assertNotIn("phase", row)
        if accuracy:
            self.assertEqual(rows["failed"]["accuracy"], "timeout")
            self.assertEqual(rows["passed"]["accuracy"], "pass")
        else:
            self.assertEqual(float(rows["failed"]["speedup"]), 0.0)
            self.assertEqual(float(rows["passed"]["speedup"]), 1.0)

    @parametrize("mode", ("prefill", "decode"))
    @parametrize("tp_size", (1, 2))
    def test_json_result_identity_and_metrics(self, mode, tp_size):
        args = common.parse_args(
            [
                "--performance",
                "--inference",
                "--float32",
                f"--tp-size={tp_size}",
                f"--hf-inference-mode={mode}",
            ]
        )
        metrics = {
            "speedup": 1.5,
            "abs_latency": 2.0,
            "eager_peak_mem_per_rank": "1.000;2.000",
            "dynamo_peak_mem_per_rank": "0.500;1.500",
        }
        decode_length = 128 if mode == "decode" else 0
        metadata = {
            "batch_size": 4,
            "phase": mode,
            "prompt_length": 1000,
            "decode_length": decode_length,
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(vars(common)),
        ):
            common.set_current_metadata(args, model_metadata=metadata)
            # Accuracy fallback can enable cosine comparison after model loading.
            args.cosine = True
            common.current_name = "Qwen/Qwen3-0.6B"
            common.current_device = "cuda"
            common.current_batch_size = 4
            filename = os.path.join(tmp, "results.csv")
            headers = ["dev", "name", "batch_size"]
            identity = ["cuda", common.current_name, 4]
            if tp_size > 1:
                headers += common.TP_IDENTITY_HEADERS
                identity += [mode, tp_size, 1000, decode_length]
            common.output_json(
                filename,
                [*headers, *metrics],
                [*identity, *metrics.values()],
            )
            with open(os.path.join(tmp, "results.json")) as f:
                records = [json.loads(line) for line in f]
        names = [record["metric"]["name"] for record in records]
        self.assertEqual(names, list(metrics))
        for record in records:
            self.assertEqual(record["model"]["name"], "Qwen/Qwen3-0.6B")
            self.assertEqual(record["benchmark"]["dtype"], "float32")
            info = record["benchmark"]["extra_info"]
            self.assertEqual(info["device"], "cuda")
            self.assertTrue(info["cosine"])
            self.assertEqual(info["batch_size"], 4)
            self.assertEqual(info["phase"], mode)
            if tp_size > 1:
                self.assertEqual(info["tp_size"], tp_size)
            else:
                self.assertNotIn("tp_size", info)
            self.assertEqual(info["prompt_length"], 1000)
            self.assertEqual(info["decode_length"], decode_length)
            metric = record["metric"]
            value = metrics[metric["name"]]
            expected = {"benchmark_values": [value]}
            if isinstance(value, str):
                expected = {"extra_info": expected}
            self.assertEqual(metric, {"name": metric["name"], **expected})

    @parametrize(
        "case",
        (
            "pass",
            "crash",
            "timeout",
            "missing",
            "reported_failure",
            "late_crash",
            "duplicate",
            "wrong_model",
            "malformed",
        ),
    )
    @parametrize("accuracy", (False, True))
    def test_worker_result_accounting(self, case, accuracy):
        args = common.parse_args(
            [
                "--accuracy" if accuracy else "--performance",
                "--inference",
                "--float32",
                "--hf-inference-mode=prefill",
                "--tp-size=2",
                "--backend=eager",
                "-dcpu",
            ]
        )

        # As the driver records from HuggingfaceRunner.get_requested_metadata().
        requested = {"phase": "prefill", "prompt_length": 1000, "decode_length": 0}

        def worker(*unused):
            headers, fields = common.tensor_parallel_identity(args)
            if accuracy:
                headers += ["accuracy"]
                fields += ["fail_accuracy" if case == "reported_failure" else "pass"]
                if case == "malformed":
                    fields[-1] = ""
            else:
                headers += ["speedup", "abs_latency"]
                fields += [0.0, 0.0] if case == "reported_failure" else [1.0, 2.0]
                if case == "malformed":
                    fields[-1] = "invalid"
            if case not in ("crash", "timeout", "missing"):
                name = "other" if case == "wrong_model" else "model"
                for _ in range(2 if case == "duplicate" else 1):
                    common.write_outputs(
                        common.output_filename,
                        ["dev", "name", "batch_size", *headers],
                        ["cpu", name, 1, *fields],
                    )
            if case == "late_crash" and not accuracy:
                common.write_outputs(
                    common.output_filename[:-4] + "_compilation_metrics.csv",
                    ["name", "compile_time"],
                    ["model", 3.0],
                )
            if case in ("crash", "late_crash"):
                raise subprocess.CalledProcessError(3, "torchrun")
            if case == "timeout":
                raise subprocess.TimeoutExpired("torchrun", 1)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                common, "output_filename", os.path.join(tmp, "results.csv")
            ),
            mock.patch.object(common, "disable_output", False),
            mock.patch.object(common, "current_name", ""),
            mock.patch.object(
                common, "current_settings", collections.ChainMap(requested, vars(args))
            ),
            mock.patch.object(common, "output_signpost") as signpost,
            mock.patch.object(common, "run_tp_worker_group", side_effect=worker),
        ):
            common.write_csv_when_exception(args, "earlier", "timeout")
            expected = case == "pass" or (accuracy and case == "reported_failure")
            succeeded = common.run_model_subprocess(
                "model", [], args, {}, "huggingface"
            )
            self.assertEqual(succeeded, expected)
            if expected:
                signpost.assert_not_called()
            else:
                status = {
                    "crash": "worker_failed",
                    "late_crash": "worker_failed",
                    "timeout": "timeout",
                    "missing": "missing_result",
                    "duplicate": "invalid_results",
                    "wrong_model": "invalid_results",
                    "malformed": "invalid_results"
                    if accuracy
                    else "performance_failed",
                    "reported_failure": "performance_failed",
                }[case]
                self.assertEqual(signpost.call_args.kwargs["error"], status)
            with open(common.output_filename) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([row["name"] for row in rows], ["earlier", "model"])
            self.assertEqual(list(Path(tmp).glob("*_compilation_metrics.*")), [])
            if not expected:
                self.assertEqual(rows[-1]["batch_size"], "0")
                if accuracy:
                    self.assertEqual(rows[-1]["accuracy"], status)
                else:
                    self.assertEqual(float(rows[-1]["speedup"]), 0.0)
                    self.assertEqual(float(rows[-1]["abs_latency"]), 0.0)
            with open(os.path.join(tmp, "results.json")) as f:
                records = [json.loads(line) for line in f]
            self.assertEqual(len(records), 2 if accuracy else 4)
            rows_by_name = {row["name"]: row for row in rows}
            self.assertEqual(
                {record["model"]["name"] for record in records}, set(rows_by_name)
            )
            for record in records:
                row = rows_by_name[record["model"]["name"]]
                info = record["benchmark"]["extra_info"]
                self.assertEqual(info["device"], "cpu")
                self.assertEqual(info["phase"], "prefill")
                self.assertEqual(info["tp_size"], 2)
                self.assertEqual(info["world_size"], 2)
                self.assertEqual(info["only"], row["name"])
                self.assertEqual(info["batch_size"], int(row["batch_size"]))

    @parametrize("source", ("actual", "expected"))
    @parametrize("name", ("", float("nan")))
    def test_accuracy_rejects_missing_names(self, source, name):
        import pandas as pd

        from benchmarks.dynamo.check_accuracy import check_accuracy

        actual = pd.DataFrame({"name": ["model"], "accuracy": ["pass"]})
        expected = actual.copy()
        data = actual if source == "actual" else expected
        data.loc[0, "name"] = name
        with self.assertRaisesRegex(ValueError, f"Every {source} result"):
            check_accuracy(actual, expected, "expected.csv", require_complete=True)

    def test_performance_requires_complete_model_set(self):
        import pandas as pd

        from benchmarks.dynamo.check_perf_csv import check_complete_results

        expected = pd.DataFrame({"name": ["first", "second"]})
        actual = pd.DataFrame(
            {
                "name": ["second", "first"],
                "speedup": [0.0, 1.2],
                "abs_latency": [0.0, 3.0],
            }
        )
        check_complete_results(actual, expected)
        for names in ([], ["first"], ["first", "first"], ["first", "extra"]):
            with (
                self.subTest(names=names),
                self.assertRaisesRegex(ValueError, "Incomplete"),
            ):
                check_complete_results(pd.DataFrame({"name": names}), expected)
        with self.assertRaisesRegex(ValueError, "No successful"):
            check_complete_results(actual.assign(speedup=0, abs_latency=0), expected)
        for column in ("speedup", "abs_latency"):
            for value in (0, -1, float("nan"), float("inf")):
                with (
                    self.subTest(column=column, value=value),
                    self.assertRaisesRegex(ValueError, "Invalid speedup or latency"),
                ):
                    # One success must not hide a malformed or truncated row.
                    partial = actual.copy()
                    partial.loc[0, ["speedup", "abs_latency"]] = [1.2, 3.0]
                    partial.loc[0, column] = value
                    check_complete_results(partial, expected)
        for names in ([], ["first", "first"], ["first", ""], ["first", None]):
            with (
                self.subTest(names=names),
                self.assertRaisesRegex(ValueError, "unique"),
            ):
                check_complete_results(actual, pd.DataFrame({"name": names}))

    @parametrize("case", ("complete", "missing", "duplicate", "unexpected", "empty"))
    def test_accuracy_requires_complete_model_set(self, case):
        import pandas as pd

        from benchmarks.dynamo.check_accuracy import check_accuracy

        expected = pd.DataFrame(
            {"name": ["first", "second"], "accuracy": ["pass", "pass"]}
        )
        names = {
            "complete": ["first", "second"],
            "missing": ["first"],
            "duplicate": ["first", "first", "second"],
            "unexpected": ["first", "second", "extra"],
            "empty": [],
        }[case]
        actual = pd.DataFrame({"name": names, "accuracy": ["pass"] * len(names)})
        if case == "duplicate":
            for source, left, right in (
                ("actual", actual, expected),
                ("expected", expected, actual),
            ):
                with self.assertRaisesRegex(
                    ValueError, f"Duplicate {source} results for first"
                ):
                    check_accuracy(left, right, "expected.csv", require_complete=True)
            return
        failed, _ = check_accuracy(
            actual, expected, "expected.csv", require_complete=True
        )
        self.assertEqual(
            failed,
            {
                "complete": [],
                "missing": ["second"],
                "unexpected": ["extra"],
                "empty": ["first", "second"],
            }[case],
        )
        if case in ("missing", "empty"):
            failed, _ = check_accuracy(actual, expected, "expected.csv")
            self.assertFalse(failed)
        with self.assertRaisesRegex(ValueError, "at least one model"):
            check_accuracy(
                actual, expected.iloc[:0], "expected.csv", require_complete=True
            )


# Bind the same repository namespace as the parent in generated scripts.
BENCHMARK_IMPORTS = f"""
import sys
import types

benchmarks = types.ModuleType("benchmarks")
benchmarks.__path__ = [{str(REPO_ROOT / "benchmarks")!r}]
sys.modules["benchmarks"] = benchmarks
"""


@contextlib.contextmanager
def _worker_directory():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            yield tmp
        finally:
            for path in Path(tmp).glob("pid[0-9]*"):
                pid = path.read_text().strip()
                if pid:
                    try:
                        os.killpg(int(pid), signal.SIGKILL)
                    except ProcessLookupError:
                        pass


@skipIfTorchDynamo("launches benchmark processes")
@requires_distributed
@unittest.skipIf(IS_WINDOWS, "relies on POSIX signals and sessions")
@launches_processes
class TestTensorParallelLaunch(TestCase):
    def _write_script(self, tmp, source):
        path = os.path.join(tmp, "worker.py")
        with open(path, "w") as f:
            f.write(BENCHMARK_IMPORTS + textwrap.dedent(source))
        return path

    def _wait_for_workers(self, tmp, driver):
        paths = [Path(tmp) / f"pid{rank}" for rank in range(2)]
        deadline = time.monotonic() + 60
        while not all(path.exists() and path.read_text().strip() for path in paths):
            self.assertIsNone(driver.poll(), "driver exited before workers started")
            self.assertLess(time.monotonic(), deadline, "workers did not start")
            time.sleep(0.1)
        return [int(path.read_text()) for path in paths]

    def _wait_until_dead(self, pid):
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.1)
        self.fail(f"worker {pid} outlived its torchrun group")

    def test_timeout_stops_workers_that_ignore_sigterm(self):
        with _worker_directory() as tmp:
            script = self._write_script(
                tmp,
                f"""
                import os, signal, time
                rank = os.environ["LOCAL_RANK"]
                if rank == "1":
                    signal.signal(signal.SIGTERM, signal.SIG_IGN)
                with open(os.path.join({tmp!r}, "pid" + rank), "w") as f:
                    f.write(str(os.getpid()))
                time.sleep(600)
                """,
            )
            # Start the timeout once both workers are ready, even on a busy runner.
            wait = subprocess.Popen.wait
            pids = []

            def wait_after_start(proc, timeout=None):
                if timeout == 1:
                    pids.extend(self._wait_for_workers(tmp, proc))
                return wait(proc, timeout=timeout)

            # Inherited defaults must not disable SIGTERM forwarding or extend
            # torchrun's grace period beyond the driver's cleanup timeout.
            env = dict(
                os.environ,
                TORCH_ELASTIC_SHUTDOWN_TIMEOUT="120",
                PET_SIGNALS_TO_HANDLE="SIGINT",
                PET_VIRTUAL_LOCAL_RANK="1",
                PET_MODULE="1",
                PET_RUN_PATH="1",
                PET_NO_PYTHON="1",
            )
            with (
                mock.patch.object(subprocess.Popen, "wait", wait_after_start),
                self.assertRaisesRegex(subprocess.TimeoutExpired, "timed out"),
            ):
                common.run_tp_worker_group([script], 2, 1, env, shutdown_timeout=5)
            self.assertEqual(len(pids), 2)
            for pid in pids:
                self._wait_until_dead(pid)

    @parametrize("name", ("SIGINT", "SIGTERM", "SIGHUP", "SIGQUIT"))
    def test_driver_interrupt_stops_workers(self, name):
        signum = signal.Signals[name]
        with _worker_directory() as tmp, tempfile.TemporaryFile() as log:
            script = self._write_script(
                tmp,
                f"""
                import os, time

                if len(sys.argv) > 1:
                    rank = os.environ["LOCAL_RANK"]
                    with open(os.path.join({tmp!r}, "pid" + rank), "w") as f:
                        f.write(str(os.getpid()))
                    time.sleep(600)
                else:
                    from benchmarks.dynamo import common

                    import signal
                    signum = signal.{name}
                    signal.signal(signum, signal.SIG_DFL)
                    previous = signal.getsignal(signum)
                    try:
                        common.run_tp_worker_group(
                            [__file__, "worker"], 2, 300, os.environ.copy()
                        )
                    except (KeyboardInterrupt, SystemExit):
                        if signal.getsignal(signum) != previous:
                            raise RuntimeError("signal handler was not restored")
                        print("DRIVER_INTERRUPTED", flush=True)
                """,
            )
            driver = subprocess.Popen(
                [sys.executable, script],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                pids = self._wait_for_workers(tmp, driver)
                if signum == signal.SIGINT:
                    # Model Ctrl+C sent to the entire foreground process group.
                    os.killpg(driver.pid, signal.SIGINT)
                else:
                    driver.send_signal(signum)
                driver.wait(timeout=105)
                log.seek(0)
                output = log.read()
                self.assertEqual(driver.returncode, 0, output.decode())
                self.assertIn(b"DRIVER_INTERRUPTED", output)
                for pid in pids:
                    self._wait_until_dead(pid)
            finally:
                if driver.poll() is None:
                    driver.kill()
                    driver.wait(timeout=10)

    @requires_gloo
    def test_worker_failure_stops_live_peer(self):
        with _worker_directory() as tmp:
            script = self._write_script(
                tmp,
                f"""
                import os, sys, time
                import torch
                torch.distributed.init_process_group("gloo")
                rank = torch.distributed.get_rank()
                with open(os.path.join({tmp!r}, f"pid{{rank}}"), "w") as f:
                    f.write(str(os.getpid()))
                torch.distributed.barrier()
                if rank == 1:
                    sys.exit(3)
                time.sleep(600)
                """,
            )
            # Rank 0 cannot exit on a closed Gloo connection; unless torchrun stops
            # it, the group times out instead of failing.
            with self.assertRaisesRegex(subprocess.CalledProcessError, "exit status"):
                common.run_tp_worker_group([script], 2, 120, os.environ.copy())
            with open(os.path.join(tmp, "pid0")) as f:
                self._wait_until_dead(int(f.read()))

    @requires_gloo
    @parametrize(
        "stage",
        (
            "load",
            "fp64",
            "cast",
            "eager_first",
            "eager_second",
            "compare_eager",
            "compiled",
            "compare_compiled",
            "warmup",
        ),
    )
    def test_rank_local_exception_stops_benchmark(self, stage):
        with _worker_directory() as tmp:
            script = self._write_script(
                tmp,
                f"""
                import os, time
                from unittest import mock
                import torch

                from benchmarks.dynamo import common

                stage = {stage!r}
                rank = int(os.environ["RANK"])
                with open(os.path.join({tmp!r}, f"pid{{rank}}"), "w") as f:
                    f.write(str(os.getpid()))

                def fail_here(current_stage):
                    if current_stage != stage:
                        return
                    torch.distributed.barrier()
                    if rank == 1:
                        with open(os.path.join({tmp!r}, "failure_stage"), "w") as f:
                            f.write(stage)
                        raise torch.cuda.OutOfMemoryError("injected " + stage)
                    torch.distributed.broadcast(torch.ones(1), src=1)

                comparisons = iter(("compare_eager", "compare_compiled"))

                def compare(*args, **kwargs):
                    fail_here(next(comparisons))
                    return True

                class Runner(common.BenchmarkRunner):
                    suite_name = "huggingface"

                    def __init__(self):
                        super().__init__()
                        self.calls = 0

                    def validate_args(self, args):
                        pass

                    def pick_grad(self, name, training):
                        return torch.no_grad()

                    def get_tolerance_and_cosine_flag(self, training, device, name):
                        return 1e-4, False

                    def maybe_cast(self, model, inputs):
                        fail_here("cast")
                        return super().maybe_cast(model, inputs)

                    def load_model(self, device, name, **kwargs):
                        fail_here("load")
                        return device, name, torch.nn.Linear(1, 1), (torch.ones(1, 1),), 1

                    def get_workload(self, example_inputs, *, is_performance=False):
                        return common.BenchmarkWorkload(
                            self.forward_pass, compile_forward=True
                        )

                    def forward_pass(self, model, inputs, collect_outputs=False):
                        phases = ("fp64", "eager_first", "eager_second", "compiled")
                        phase = "warmup" if self.args.performance else phases[self.calls]
                        self.calls += 1
                        fail_here(phase)
                        return model(*inputs)

                args = common.parse_args([
                    "--performance" if stage == "warmup" else "--accuracy",
                    "--inference", "--float32", "--backend=eager", "-dcpu",
                    "--tp-size=2", "--only=model", "--iterations=1", "--disable-output",
                ])
                with (
                    mock.patch.object(
                        torch.accelerator, "current_accelerator", return_value=None
                    ),
                    mock.patch.object(common, "same", side_effect=compare),
                    # Model NCCL cleanup waiting on outstanding collectives.
                    mock.patch.object(
                        torch.distributed, "destroy_process_group",
                        side_effect=lambda: time.sleep(600),
                    ),
                ):
                    try:
                        common.tensor_parallel_entry(Runner(), None, args)
                    except BaseException:
                        # A plain uncaught exception would also fail torchrun.
                        if rank == 1:
                            with open(os.path.join({tmp!r}, "escaped"), "w") as f:
                                f.write(stage)
                        raise
                """,
            )
            with self.assertRaisesRegex(subprocess.CalledProcessError, "exit status"):
                common.run_tp_worker_group([script], 2, 300, os.environ.copy())
            with open(os.path.join(tmp, "failure_stage")) as f:
                self.assertEqual(f.read(), stage)
            self.assertFalse((Path(tmp) / "escaped").exists())
            for rank in range(2):
                with open(os.path.join(tmp, f"pid{rank}")) as f:
                    self._wait_until_dead(int(f.read()))


# Exercise driver accounting with one tiny Qwen3 checkpoint for both names.
# test_tp_matches_unsharded_reference covers the distinct architectures.
TP_BENCHMARK_SCRIPT = (
    BENCHMARK_IMPORTS
    + """
import os
from pathlib import Path
from unittest import mock

if "LOCAL_RANK" in os.environ:
    pid = str(os.getpid())
    Path(__file__).with_name("pid" + pid).write_text(pid)

import transformers

with (
    mock.patch.object(transformers.AutoConfig, "from_pretrained", return_value=None),
    mock.patch("subprocess.check_call", side_effect=AssertionError("unexpected install")),
):
    from benchmarks.dynamo import huggingface
    from benchmarks.dynamo import huggingface_llm_models as llm

checkpoint = os.environ["TP_TEST_CHECKPOINT"]
load_model = llm.AutoModelForCausalLM.from_pretrained
load_config = llm.AutoConfig.from_pretrained
tokenizer = types.SimpleNamespace(vocab_size=32, eos_token_id=2)
with (
    mock.patch.object(llm.AutoTokenizer, "from_pretrained", return_value=tokenizer),
    mock.patch.object(
        llm.AutoModelForCausalLM,
        "from_pretrained",
        side_effect=lambda name, **kwargs: load_model(checkpoint, **kwargs),
    ),
    mock.patch.object(
        llm.AutoConfig,
        "from_pretrained",
        side_effect=lambda name, **kwargs: load_config(checkpoint, **kwargs),
    ),
):
    huggingface.huggingface_main()
"""
)


@skipIfTorchDynamo("launches benchmark processes")
@requires_distributed
@unittest.skipIf(IS_WINDOWS, "relies on POSIX signals and sessions")
@launches_processes
class TestHuggingFaceTensorParallelLaunch(TestCase):
    def setUp(self):
        super().setUp()
        _require_transformers()
        self.device = _tp_device()
        if self.device is None:
            raise unittest.SkipTest(
                "requires Gloo without an accelerator or two CUDA devices with NCCL"
            )

    def _run_benchmark(self, tmp, *args):
        checkpoint = os.path.join(tmp, "checkpoint")
        torch.manual_seed(0)
        _tiny_causal_lm("Qwen3", **TP_CONFIG).save_pretrained(checkpoint)
        script = os.path.join(tmp, "benchmark.py")
        with open(script, "w") as f:
            f.write(TP_BENCHMARK_SCRIPT)
        env = {
            key: value
            for key, value in os.environ.items()
            if key not in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "TORCHELASTIC_RUN_ID")
        }
        env["TP_TEST_CHECKPOINT"] = checkpoint
        output = os.path.join(tmp, "results.csv")
        with subprocess.Popen(
            [
                sys.executable,
                script,
                f"-d{self.device}",
                "--inference",
                "--float32",
                "--backend=aot_eager",
                "--tp-size=2",
                "--disable-cudagraphs",
                "--no-skip",
                "--batch-size=2",
                "--prompt-length=5",
                f"--output={output}",
                # Two sequential groups can each take 300s plus 95s to stop.
                "--timeout=300",
                *args,
            ],
            env=env,
            # Exercise the wheel-install launch path from the source checkout.
            cwd=REPO_ROOT,
            start_new_session=True,
        ) as driver:
            try:
                self.assertEqual(driver.wait(timeout=900), 0)
            finally:
                if driver.poll() is None:
                    # The driver forwards termination to its separate torchrun session.
                    driver.terminate()
                    try:
                        driver.wait(timeout=105)
                    except subprocess.TimeoutExpired:
                        driver.kill()
                        driver.wait()
        with open(output) as f:
            return list(csv.DictReader(f))

    def test_decode_performance_writes_one_row_per_model(self):
        with _worker_directory() as tmp:
            rows = self._run_benchmark(
                tmp,
                "--performance",
                "--hf-inference-mode=decode",
                "--decode-length=3",
                "--repeat=2",
                "--iterations-per-run=2",
                "--filter=Qwen3",
            )
        self.assertEqual(
            [row["name"] for row in rows], ["Qwen/Qwen3-0.6B", "Qwen/Qwen3.5-0.8B"]
        )
        for row in rows:
            identity = [row[header] for header in common.TP_IDENTITY_HEADERS]
            self.assertEqual(identity, ["decode", "2", "5", "3"])
            self.assertEqual(int(row["unique_graphs"]), 1)
            self.assertEqual(int(row["graph_breaks"]), 0)
            # Two requests of 2 x 3 decode steps, not multiplied by the TP size.
            tokens_per_second = 2 * 2 * 3 / (float(row["abs_latency"]) / 1000)
            self.assertEqual(
                float(row["output_tokens_per_second"]),
                tokens_per_second,
                rtol=1e-3,
                atol=0,
            )
            for metric in ("eager_peak_mem", "dynamo_peak_mem"):
                per_rank = [float(mem) for mem in row[f"{metric}_per_rank"].split(";")]
                self.assertEqual(len(per_rank), 2)
                self.assertEqual(float(row[metric]), max(per_rank), atol=1e-3, rtol=0)

    def test_prefill_accuracy_writes_one_agreed_status(self):
        with _worker_directory() as tmp:
            rows = self._run_benchmark(
                tmp,
                "--accuracy",
                "--hf-inference-mode=prefill",
                "--no-translation-validation",
                "--only=Qwen/Qwen3-0.6B",
            )
        (row,) = rows
        self.assertEqual(row["accuracy"], "pass")
        self.assertEqual([row["phase"], row["tp_size"]], ["prefill", "2"])


instantiate_parametrized_tests(BenchmarkRunnerTests)
instantiate_parametrized_tests(TestHuggingFaceLLMPerformance)
instantiate_parametrized_tests(TestHuggingFaceLLMPhases)
instantiate_parametrized_tests(TestHuggingFaceTensorParallelOptions)
instantiate_parametrized_tests(TestTensorParallelHarness)
instantiate_device_type_tests(
    TestHuggingFaceTensorParallel, globals(), only_for=("cpu", "cuda")
)
instantiate_parametrized_tests(TestTensorParallelResults)
instantiate_parametrized_tests(TestTensorParallelLaunch)
instantiate_device_type_tests(
    TestHuggingFaceLLMPhasesDevice, globals(), only_for=("cpu", "cuda")
)


if __name__ == "__main__":
    run_tests()
