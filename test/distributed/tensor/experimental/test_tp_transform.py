# Owner(s): ["oncall: distributed"]
import unittest
from collections import defaultdict

import torch
from torch.distributed.tensor.experimental._tp_transform import (
    tensor_parallel_transformation,
)
from torch.distributed.tensor.parallel.style import (
    ColwiseParallel,
    ParallelStyle,
    RowwiseParallel,
)
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification, run_tests
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorContinuousTestBase,
    NUM_DEVICES,
    with_comms,
)


class MLPListModule(torch.nn.Module):
    """
    A dummy model with list of MLPs.
    """

    def __init__(self, num_mlps=3, bias=True):
        super().__init__()
        self.mlps = torch.nn.ModuleList()
        for _ in range(num_mlps):
            self.mlps.append(
                torch.nn.Sequential(
                    torch.nn.Linear(6, 18),
                    torch.nn.ReLU(),
                    torch.nn.Linear(18, 6, bias=bias),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.chunk(x, 2, dim=1)[0]
        for mlp in self.mlps:
            x = mlp(x)
        return x + torch.ones_like(x)


class DummyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, 5)
        self.register_buffer("boundaries", torch.tensor([-1.0, 0.0, 1.0]))

    def forward(self, x):
        return torch.searchsorted(self.boundaries, self.fc(x))


class TensorParallelTest(DTensorContinuousTestBase):
    hw_classification = HardwareClassification.ACCELERATOR
    world_size = NUM_DEVICES

    @classmethod
    def _get_world_size(cls, device_type):
        if device_type != "cpu" and torch.accelerator.device_count() < cls.world_size:
            raise unittest.SkipTest(f"Requires {cls.world_size} accelerators")
        return cls.world_size

    def assert_has_c10d_ops(
        self, gm: torch.fx.GraphModule, expected_ops_count: dict[str, int]
    ) -> None:
        actual_ops_count: dict[str, int] = defaultdict(int)
        for node in gm.graph.nodes:
            if node.op == "call_function":
                if "c10d_functional" in str(node.target):
                    actual_ops_count[str(node.target)] += 1
        self.assertDictEqual(expected_ops_count, actual_ops_count)

    @with_comms
    def test_tp_transform_with_uncovered_op(self, device):
        device_type = torch.device(device).type
        model = DummyModel().to(device=device_type)
        inputs = (torch.randn(7, 3, requires_grad=False).to(device=device_type),)
        with torch.no_grad():
            res = model(*inputs)
            exported_program = torch.export.export(
                model, inputs, strict=True
            ).run_decompositions()
        tp_exported_program = tensor_parallel_transformation(
            exported_program,
            self.rank,
            self.world_size,
            device_type,
            {"fc": ColwiseParallel},
        )
        tp_model = tp_exported_program.module()
        with torch.no_grad():
            tp_res = tp_model(*inputs)
        self.assertEqual(res, tp_res)
        # Expect all_gather to be inserted to distributed sharded fc results
        self.assert_has_c10d_ops(
            tp_exported_program.graph_module,
            {
                "_c10d_functional.all_gather_into_tensor.default": 1,
                "_c10d_functional.wait_tensor.default": 1,
            },
        )

    @with_comms
    def test_tp_transform_e2e(self, device):
        device_type = torch.device(device).type
        torch.manual_seed(0)
        model = MLPListModule(2).to(device=device_type)
        inputs = (torch.randn((10, 12)).to(device=device_type),)
        parallel_strategies: dict[str, ParallelStyle] = {
            "mlps.0.0": ColwiseParallel,
            "mlps.0.2": RowwiseParallel,
            "mlps.1.0": ColwiseParallel,
            "mlps.1.2": RowwiseParallel,
        }

        with torch.inference_mode():
            res = model(*inputs)
            exported_program = torch.export.export(
                model, inputs, strict=True
            ).run_decompositions()
        tp_exported_program = tensor_parallel_transformation(
            exported_program,
            self.rank,
            self.world_size,
            device_type,
            parallel_strategies,
        )
        tp_model = tp_exported_program.module()
        with torch.inference_mode():
            tp_res = tp_model(*inputs)
        self.assertEqual(res, tp_res)
        # Expect all_reduce to be inserted at the end of each MLP
        self.assert_has_c10d_ops(
            tp_exported_program.graph_module,
            {
                "_c10d_functional.all_reduce.default": 2,
                "_c10d_functional.wait_tensor.default": 2,
            },
        )

    @with_comms
    def test_tp_transform_no_bias(self, device):
        device_type = torch.device(device).type
        torch.manual_seed(0)
        model = MLPListModule(1, bias=False).to(device=device_type)
        inputs = (torch.randn((10, 12)).to(device=device_type),)
        parallel_strategies: dict[str, ParallelStyle] = {
            "mlps.0.0": ColwiseParallel,
            "mlps.0.2": RowwiseParallel,
        }

        with torch.inference_mode():
            res = model(*inputs)
            exported_program = torch.export.export(
                model, inputs, strict=True
            ).run_decompositions()
        tp_exported_program = tensor_parallel_transformation(
            exported_program,
            self.rank,
            self.world_size,
            device_type,
            parallel_strategies,
        )
        tp_model = tp_exported_program.module()
        with torch.inference_mode():
            tp_res = tp_model(*inputs)
        self.assertEqual(res, tp_res)
        self.assert_has_c10d_ops(
            tp_exported_program.graph_module,
            {
                "_c10d_functional.all_reduce.default": 1,
                "_c10d_functional.wait_tensor.default": 1,
            },
        )

    @with_comms
    def test_tp_transform_list_and_static_args(self, device):
        device_type = torch.device(device).type
        # The pass must build OpSchemas with the op's RuntimeSchemaInfo: list
        # args (cat, index.Tensor) need needs_pytree, and ops differing only in
        # non-tensor args (two permutes) must not share a cached sharding. A
        # node repeated in a list arg (cat([w, w]), index_put with [i, i]) must
        # be matched with the spec of each occurrence.
        aten = torch.ops.aten

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = torch.nn.Linear(3, 8, bias=False)

            def forward(self, x):
                w = self.fc.weight  # (8, 3), Shard(0) under ColwiseParallel
                idx = torch.tensor([0, 5], device=w.device)
                w3 = w.t().unsqueeze(1)  # (3, 1, 8), Shard(2)
                vals = torch.ones(2, 8, device=w.device) * x
                rows = torch.tensor([0, 0], device=w.device)
                return (
                    aten.cat.default([w, w], 1) + x,
                    aten.index.Tensor(w, [idx]) + x,
                    aten.permute.default(w, [1, 0]) + x,
                    aten.permute.default(w, [0, 1]) + x,
                    # A node passed twice in a list arg: the input specs have
                    # one entry per occurrence.
                    aten.index_put.default(w3, [rows, rows], vals) + x,
                )

        torch.manual_seed(0)
        model = Model().to(device=device_type)
        inputs = (torch.tensor(1.0, device=device_type),)
        with torch.no_grad():
            res = model(*inputs)
            exported_program = torch.export.export(model, inputs, strict=True)
        tp_exported_program = tensor_parallel_transformation(
            exported_program,
            self.rank,
            self.world_size,
            device_type,
            {"fc": ColwiseParallel},
        )
        with torch.no_grad():
            tp_res = tp_exported_program.module()(*inputs)
        self.assertEqual(res, tp_res)


instantiate_device_type_tests(TensorParallelTest, globals(), allow_xpu=True)

if __name__ == "__main__":
    run_tests()
