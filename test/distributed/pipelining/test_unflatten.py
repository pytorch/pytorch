# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]
import sys

import torch.distributed as dist


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

import torch
from torch.distributed.pipelining import pipe_split, pipeline
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    serialTestFile,
    TestCase,
)


# No other test runs beside those of this file: test/run_test.py runs every file with
# "distributed" in its name so.
pytestmark = serialTestFile()


# Building block for model
class Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(
            in_channels=16, out_channels=16, kernel_size=3, padding=1
        )
        self.lin0 = torch.nn.Linear(256, 256)
        self.relu = torch.nn.ReLU()
        self.lin1 = torch.nn.Linear(256, 256)

    def forward(self, x: torch.Tensor, constant=None) -> torch.Tensor:
        x = self.conv(x)
        x = self.lin0(x)
        pipe_split()
        x.add(constant)
        x = self.lin1(x)
        return self.relu(x)


# Full model
class M(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.block0 = Block()
        self.block1 = Block()

    def forward(self, x: torch.Tensor, constant=None) -> torch.Tensor:
        x = self.block0(x, constant=constant)
        pipe_split()
        x = self.block1(x, constant=constant)
        return x


class UnflattenTests(TestCase):
    hw_classification = HardwareClassification.ACCELERATOR

    def test_unflatten(self, device):
        x = torch.randn(1, 16, 256, 256, device=device)
        constant = torch.ones(1, 16, 256, 256, device=device)

        mod = M().to(device)

        pipe = pipeline(
            mod,
            (x,),
            {"constant": constant},
        )

        if pipe.num_stages != 4:
            raise AssertionError(
                f"Expected pipe.num_stages == 4, got {pipe.num_stages}"
            )
        orig_state_dict = mod.state_dict()

        # Check qualnames
        for stage_idx in range(pipe.num_stages):
            stage_mod = pipe.get_stage_module(stage_idx)
            for param_name, _ in stage_mod.named_parameters():
                if param_name not in orig_state_dict:
                    raise AssertionError(f"{param_name} not in original state dict")
        print("Param qualname test passed")

        # Check equivalence
        ref = mod(x, constant)
        out = pipe(x, constant)[0]
        torch.testing.assert_close(out, ref)
        print(f"Equivalence test passed {torch.sum(out)} ref {torch.sum(ref)}")


class UnflattenPlaceholderOrderingTests(TestCase):
    """regression tests for https://github.com/pytorch/pytorch/issues/162898"""

    hw_classification = HardwareClassification.GENERIC

    def _check(self, node_ops, expected_ops):
        from torch.distributed.pipelining._IR import _move_placeholders_to_front

        g = torch.fx.Graph()
        for i, op in enumerate(node_ops):
            if op == "placeholder":
                g.placeholder(f"n{i}")
            elif op == "get_attr":
                g.create_node("get_attr", f"submod_{i}")
        g.output(None)

        _move_placeholders_to_front(g)
        g.lint()

        result = [n.op for n in g.nodes if n.op != "output"]
        self.assertEqual(result, expected_ops)

    def test_get_attr_between_placeholders(self):
        self._check(
            ["placeholder", "placeholder", "get_attr", "placeholder", "placeholder"],
            ["placeholder", "placeholder", "placeholder", "placeholder", "get_attr"],
        )

    def test_get_attr_before_all_placeholders(self):
        self._check(
            ["get_attr", "placeholder", "placeholder", "placeholder"],
            ["placeholder", "placeholder", "placeholder", "get_attr"],
        )

    def test_multiple_get_attrs(self):
        self._check(
            ["placeholder", "get_attr", "placeholder", "get_attr", "placeholder"],
            ["placeholder", "placeholder", "placeholder", "get_attr", "get_attr"],
        )

    def test_no_interleaving(self):
        self._check(
            ["placeholder", "placeholder", "placeholder", "get_attr"],
            ["placeholder", "placeholder", "placeholder", "get_attr"],
        )

    def test_only_placeholders(self):
        self._check(
            ["placeholder", "placeholder", "placeholder"],
            ["placeholder", "placeholder", "placeholder"],
        )


instantiate_device_type_tests(UnflattenTests, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
