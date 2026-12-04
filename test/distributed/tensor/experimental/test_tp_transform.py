# Owner(s): ["oncall: distributed"]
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
from torch.testing._internal.common_utils import run_tests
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


class SqueezeCopyOfShardedWeightModel(torch.nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, out_features, bias=False)
        self.fc_empty = torch.nn.Linear(4, 0, bias=False)

    def forward(self, x):
        aten = torch.ops.aten
        w = self.fc.weight
        return (
            aten.squeeze_copy.dim(w + x, 0).view(-1),
            aten.squeeze_copy.dim(w, 0) + x,
            aten.squeeze_copy.default(self.fc_empty.weight) + x,
        )


class DynamicSqueezeCopyModel(torch.nn.Module):
    def forward(self, x):
        aten = torch.ops.aten
        return aten.squeeze_copy.dim(x, 1), aten.squeeze_copy.default(x)


class DynamicHighRankSqueezeModel(torch.nn.Module):
    def forward(self, x):
        aten = torch.ops.aten
        return aten.squeeze_copy.default(x), aten.squeeze_copy.dim(x, 0).flatten()


class HighRankSqueezeModel(torch.nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, out_features, bias=False)

    def forward(self, x):
        aten = torch.ops.aten
        y = self.fc.weight + x
        for _ in range(63):
            y = aten.unsqueeze.default(y, -1)
        return (
            aten.squeeze_copy.default(y),
            aten.squeeze_copy.dim(y, 0).flatten(),
            aten.squeeze_copy.dim(y, -1).flatten(),
        )


class TensorParallelTest(DTensorContinuousTestBase):
    world_size = NUM_DEVICES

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
    def test_tp_transform_with_uncovered_op(self):
        model = DummyModel().to(device=self.device_type)
        inputs = (torch.randn(7, 3, requires_grad=False).to(device=self.device_type),)
        with torch.no_grad():
            res = model(*inputs)
            exported_program = torch.export.export(
                model, inputs, strict=True
            ).run_decompositions()
        tp_exported_program = tensor_parallel_transformation(
            exported_program,
            self.rank,
            self.world_size,
            self.device_type,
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
    def test_tp_transform_e2e(self):
        torch.manual_seed(0)
        model = MLPListModule(2).to(device=self.device_type)
        inputs = (torch.randn((10, 12)).to(device=self.device_type),)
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
            self.device_type,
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
    def test_tp_transform_no_bias(self):
        torch.manual_seed(0)
        model = MLPListModule(1, bias=False).to(device=self.device_type)
        inputs = (torch.randn((10, 12)).to(device=self.device_type),)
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
            self.device_type,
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
    def test_tp_transform_squeeze_copy_of_sharded_weight(self):
        # squeeze_copy keeps the replicated fallback of ops without a sharding
        # strategy: this pass does not apply the local args DTensor dispatch
        # rewrites, which a shard with local size 1 (or none) would need.
        for out_features in (3, 2):
            model = SqueezeCopyOfShardedWeightModel(out_features).to(self.device_type)
            inputs = (torch.tensor(1.0, device=self.device_type),)
            with torch.no_grad():
                res = model(*inputs)
                exported_program = torch.export.export(model, inputs, strict=True)
            tp_exported_program = tensor_parallel_transformation(
                exported_program,
                self.rank,
                self.world_size,
                self.device_type,
                {"fc": ColwiseParallel, "fc_empty": RowwiseParallel},
            )
            with torch.no_grad():
                tp_res = tp_exported_program.module()(*inputs)
            self.assertEqual(res, tp_res)

        model = DynamicSqueezeCopyModel()
        inputs = (torch.ones(4, 1, 3, device=self.device_type),)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=2, max=8)},)
        with torch.no_grad():
            res = model(*inputs)
            exported_program = torch.export.export(
                model, inputs, strict=True, dynamic_shapes=dynamic_shapes
            )
        tp_exported_program = tensor_parallel_transformation(
            exported_program, self.rank, self.world_size, self.device_type, {}
        )
        with torch.no_grad():
            tp_res = tp_exported_program.module()(*inputs)
        self.assertEqual(res, tp_res)

    @with_comms
    def test_tp_transform_high_rank_squeeze(self):
        # 65-dim squeeze_copy inputs, replicated (also dynamic) or colwise
        # sharded with or without a size-1 local dim (out_features equal to
        # world_size), exceed what squeeze_copy's .dims overload supports.
        for out_features in (2 * self.world_size, self.world_size):
            model = HighRankSqueezeModel(out_features).to(self.device_type)
            inputs = (torch.tensor(1.0, device=self.device_type),)
            with torch.no_grad():
                res = model(*inputs)
                exported_program = torch.export.export(model, inputs, strict=True)
            for plan in ({}, {"fc": ColwiseParallel}):
                tp_exported_program = tensor_parallel_transformation(
                    exported_program, self.rank, self.world_size, self.device_type, plan
                )
                with torch.no_grad():
                    tp_res = tp_exported_program.module()(*inputs)
                self.assertEqual(res, tp_res)

        model = DynamicHighRankSqueezeModel()
        inputs = (torch.ones(4, *(1,) * 64, device=self.device_type),)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=2, max=8)},)
        with torch.no_grad():
            exported_program = torch.export.export(
                model, inputs, strict=True, dynamic_shapes=dynamic_shapes
            )
        tp_exported_program = tensor_parallel_transformation(
            exported_program, self.rank, self.world_size, self.device_type, {}
        )
        for batch in (4, 3):
            x = torch.randn(batch, *(1,) * 64, device=self.device_type)
            with torch.no_grad():
                self.assertEqual(model(x), tp_exported_program.module()(x))


if __name__ == "__main__":
    run_tests()
