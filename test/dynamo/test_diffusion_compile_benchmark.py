# Owner(s): ["module: dynamo"]

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


REPO_ROOT = str(Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO_ROOT)
try:
    from benchmarks.diffusion import compile_benchmark as benchmark
finally:
    sys.path.remove(REPO_ROOT)


class TestDiffusionCompileBenchmark(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def _scenario(self, name, mode="eager"):
        recipe = benchmark.RECIPES[name]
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
            pipeline, {}, 7, mutable_parameters={"input": lambda: [1]}
        )
        _, first = make_request()
        self.assertEqual(first["generator"].device.type, "cpu")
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

    # File names from the pinned revisions; "unused" files must not be downloaded.
    def test_distinct_artifact_revisions(self):
        base = benchmark.RECIPES["tiny_stable_diffusion"].model.artifacts[0]
        other = dataclasses.replace(base, revision="another-revision")
        self.assertNotEqual(base.key, other.key)

    def test_scenario_round_trip(self):
        scenario = self._scenario("tiny_stable_diffusion")
        serialized = json.loads(json.dumps(benchmark._scenario_to_dict(scenario)))
        restored = benchmark._scenario_from_dict(serialized)
        self.assertEqual(restored, scenario)
        self.assertEqual(hash(restored), hash(scenario))
        with self.assertRaisesRegex(TypeError, "does not support mutation"):
            scenario.workload.parameters["width"] = 1
        other = dataclasses.replace(scenario.execution, dtype="float16")
        self.assertNotEqual(
            scenario.scenario_id,
            dataclasses.replace(scenario, execution=other).scenario_id,
        )

    def test_toy_request_is_repeatable_without_gradients(self):
        recipe = benchmark.RECIPES["toy"]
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
        (("tiny_stable_diffusion", "StableDiffusionPipeline", ("images", "frames")),),
    )
    def test_pipeline_uses_pinned_snapshot(self, name, pipeline_name, fields):
        recipe = benchmark.RECIPES[name]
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


instantiate_parametrized_tests(TestDiffusionCompileBenchmark)


if __name__ == "__main__":
    run_tests()
