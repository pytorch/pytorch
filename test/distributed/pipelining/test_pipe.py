# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]
import sys

import torch.distributed as dist


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

from model_registry import MLPModule, ModelWithParamAlias

import torch
from torch.distributed.pipelining import pipe_split, pipeline
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    serialTestFile,
    TestCase,
)


d_hid = 512
microbatch_size = 16

torch.manual_seed(0)


# No other test runs beside those of this file: test/run_test.py runs every file with
# "distributed" in its name so.
pytestmark = serialTestFile()


# Basic example
class ExampleCode(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mm_param1 = torch.nn.Parameter(torch.randn(d_hid, d_hid))
        self.mm_param2 = torch.nn.Parameter(torch.randn(d_hid, d_hid))
        self.lin1 = torch.nn.Linear(d_hid, d_hid)
        self.lin2 = torch.nn.Linear(d_hid, d_hid)

    def forward(self, x, y):
        x = torch.mm(x, self.mm_param1)  # mutli-use param
        skip_connection = x
        x = x + y
        x = torch.relu(x)
        pipe_split()
        x = torch.mm(x, self.mm_param1)  # mutli-use param
        x = self.lin1(x)
        pipe_split()
        x = torch.relu(x)
        x = x + skip_connection
        x = torch.mm(x, self.mm_param2)
        pipe_split()
        x = self.lin2(x)
        x = torch.relu(x)
        return x


class MultiMLP(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp0 = MLPModule(d_hid)
        self.mlp1 = MLPModule(d_hid)
        self.mlp2 = MLPModule(d_hid)
        self.mlp3 = MLPModule(d_hid)

    def forward(self, x, y):
        x = self.mlp0(x)
        pipe_split()
        x = self.mlp1(x)
        pipe_split()
        x = self.mlp2(x)
        pipe_split()
        x = self.mlp3(x)
        return x - y


EXPECTED_N_STAGES = {
    ExampleCode: 4,
    MultiMLP: 4,
    ModelWithParamAlias: 2,
}

# Currently, we don't enforce full set equality on the FQNs between the original
# and pipelined models, because in the multi-use param case, PP will deduplicate
# the FQNs from the state_dict.
# TODO
CHECK_FQN_SET_EQUALITY = False


class PipeTests(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @parametrize("ModelClass", [ExampleCode, MultiMLP, ModelWithParamAlias])
    def test_model_split(self, ModelClass):
        mod = ModelClass()
        x = torch.randn(microbatch_size, d_hid)
        y = torch.randn(microbatch_size, d_hid)

        pipe = pipeline(
            mod,
            mb_args=(x, y),
        )

        if pipe.num_stages != EXPECTED_N_STAGES[ModelClass]:
            raise AssertionError(
                f"nstages = {pipe.num_stages}, expect {EXPECTED_N_STAGES[ModelClass]}"
            )

        ref_out = mod(x, y)
        out = pipe(x, y)[0]
        torch.testing.assert_close(out, ref_out)
        print(f"equivalence test passed {torch.sum(out)} ref {torch.sum(ref_out)}")

        # Check qualname
        # state_dict.keys include both parameters and persistent buffers
        old_names = set(mod.state_dict().keys())
        new_names = set()
        for idx in range(pipe.num_stages):
            stage_mod = pipe.get_stage_module(idx)
            stage_fqns = set(stage_mod.state_dict().keys())
            if not stage_fqns.issubset(old_names):
                raise AssertionError(
                    f"stage_fqns {stage_fqns} is not a subset of old_names {old_names}"
                )
            new_names.update(stage_fqns)

        if CHECK_FQN_SET_EQUALITY:
            if old_names != new_names:
                raise AssertionError(f"""
            old names {old_names}
            new names {new_names}
            """)
        print("Qualname check passed")

    def test_pipeline_with_non_float_inputs(self):
        """Test that pipeline() handles non-float tensors crossing stage boundaries."""

        class EmbeddingModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(100, 64)
                self.linear = torch.nn.Linear(64, 64)

            def forward(self, input_ids, mask):
                x = self.embed(input_ids)
                pipe_split()
                x = self.linear(x)
                x = x * mask.unsqueeze(-1).float()
                return x

        model = EmbeddingModel()
        input_ids = torch.randint(0, 100, (2, 16))
        mask = torch.ones(2, 16, dtype=torch.bool)

        # This should not raise "only Tensors of floating point dtype can require gradients"
        pipe = pipeline(model, mb_args=(input_ids, mask))
        self.assertEqual(pipe.num_stages, 2)

        # Verify non-float tensors don't have requires_grad in metadata
        ref_out = model(input_ids, mask)
        out = pipe(input_ids, mask)[0]
        torch.testing.assert_close(out, ref_out)


instantiate_parametrized_tests(PipeTests)

if __name__ == "__main__":
    run_tests()
