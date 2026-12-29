# Owner(s): ["module: dynamo"]

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from benchmarks.dynamo import common, perf_cli


sys.path.remove(str(REPO_ROOT))


requires_distributed = unittest.skipIf(
    not torch.distributed.is_available(), "requires distributed"
)


class BenchmarkRunnerTests(TestCase):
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


@instantiate_parametrized_tests
class PerfCliTests(TestCase):
    @parametrize(
        "config,warm",
        [
            ("inductor_no_cudagraphs_torchbench_bfloat16_inference_cuda_b200", True),
            ("inductor_cpp_wrapper_torchbench_bfloat16_inference_cuda_b200", True),
            ("inductor_deterministic_perf_torchbench_amp_training_cuda_h100", True),
            ("inductor_no_cudagraphs_torchbench_amp_training_rocm", True),
            # A cudagraph replay does not allocate, so its warm peak is too low.
            ("inductor_with_cudagraphs_torchbench_bfloat16_inference_cuda_b200", False),
            ("inductor_dynamic_torchbench_bfloat16_inference_cuda_b200", False),
            ("inductor_max_autotune_torchbench_bfloat16_inference_cuda_b200", False),
            # The aot_inductor warmup loads the model without calling it.
            ("inductor_aot_inductor_torchbench_bfloat16_inference_cuda_b200", False),
            # CPU memory is the process RSS, which a warm call does not reset.
            ("inductor_no_cudagraphs_torchbench_amp_inference_cpu_x86", False),
            # The harness does not measure memory on XPU.
            ("inductor_no_cudagraphs_torchbench_bfloat16_inference_xpu", False),
        ],
    )
    def test_repro_command_warm_peak_memory(self, config, warm):
        command = perf_cli.config_to_command(config, "torchbench").split()
        self.assertEqual("--use-warm-peak-memory" in command, warm)
        if warm:
            self.assertIn("--disable-cudagraphs", command)
            self.assertEqual(command[command.index("--device") + 1], "cuda")


if __name__ == "__main__":
    run_tests()
