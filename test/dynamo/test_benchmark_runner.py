# Owner(s): ["module: dynamo"]

import collections
import contextlib
import functools
import importlib.metadata
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch._vendor.packaging.version import Version
from torch.testing._internal.common_device_type import (
    dtypes,
    instantiate_device_type_tests,
    onlyCUDA,
)
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    skipIfTorchDynamo,
    TEST_CONFIG,
    TestCase,
)
from torch.testing._internal.triton_utils import requires_cuda_and_triton


REPO_ROOT = Path(__file__).resolve().parents[2]
# Bind the namespace package explicitly: some CI images install pysbd, whose wheel
# ships a regular top-level `benchmarks` package that would shadow the repo's.
sys.modules["benchmarks"] = types.ModuleType("benchmarks")
sys.modules["benchmarks"].__path__ = [str(REPO_ROOT / "benchmarks")]
from benchmarks.dynamo import common


requires_distributed = unittest.skipIf(
    not torch.distributed.is_available(), "requires distributed"
)


class BenchmarkRunnerTests(TestCase):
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
    @parametrize("prefill", (False, True))
    def test_compilation_latency_uses_matched_work(self, prefill):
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
            mock.patch.object(common, "current_device", "cuda"),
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


@skipIfTorchDynamo("exercises compiled prefill and native generation")
class HuggingFacePrefillTestCase(TestCase):
    def setUp(self):
        super().setUp()
        # The inductor_benchmark_runner CI jobs supply the pinned transformers for these
        # tests, so a skip there would hide a pin bump.
        unavailable = (
            AssertionError
            if TEST_CONFIG == "inductor_benchmark_runner"
            else unittest.SkipTest
        )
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
                    PREFILL_TRANSFORMERS_VERSION,
                )
        except ImportError as e:
            raise unavailable("requires compatible transformers") from e
        if Version(version) != Version(PREFILL_TRANSFORMERS_VERSION):
            raise unavailable(
                f"requires transformers == {PREFILL_TRANSFORMERS_VERSION}, "
                f"found {version}"
            )

    def _make_model(self, model_type, device, dtype=torch.float32):
        import transformers

        from benchmarks.dynamo.huggingface_llm_models import TextGenerationPrefillModel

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
        config = config_cls(**config_kwargs)
        model = model_cls(config).eval().to(device=device, dtype=dtype)
        return TextGenerationPrefillModel(model, 2, 4, 11).eval()


class TestHuggingFacePrefillDevice(HuggingFacePrefillTestCase):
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

    def _cache_tensors(self, model):
        return [
            (layer.conv_states[0], layer.recurrent_states[0])
            if is_linear
            else (layer.keys, layer.values)
            for layer, is_linear in zip(model.cache.layers, model.cache.is_linear)
        ]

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
            cache = self._cache_tensors(model)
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
                cache = self._cache_tensors(model)
                self.assertEqual(cache, expected_cache)
                actual_pointers = [(k.data_ptr(), v.data_ptr()) for k, v in cache]
                self.assertEqual(actual_pointers, pointers)
            if cudagraphs:
                manager = get_manager(inputs.device.index, create_if_none_exists=False)
                self.assertIsNotNone(manager)
                self.assertEqual(manager.path_state, ExecutionState.EXECUTION)
        self.assertEqual(counters["inductor"]["cudagraph_skips"], skips_before)


instantiate_parametrized_tests(BenchmarkRunnerTests)
instantiate_parametrized_tests(TestHuggingFaceLLMPerformance)
instantiate_device_type_tests(
    TestHuggingFacePrefillDevice, globals(), only_for=("cpu", "cuda")
)


if __name__ == "__main__":
    run_tests()
