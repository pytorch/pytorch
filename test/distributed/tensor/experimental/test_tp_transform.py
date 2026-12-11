# Owner(s): ["oncall: distributed"]
from collections import defaultdict

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.debug import _clear_sharding_prop_cache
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


class SqueezeOfShardedWeightModel(torch.nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.out_features = out_features
        self.fc = torch.nn.Linear(3, out_features, bias=False)
        self.fc_empty = torch.nn.Linear(4, 0, bias=False)

    def forward(self, x):
        aten = torch.ops.aten
        w = self.fc.weight
        return (
            aten.squeeze_copy.dim(w + x, 0),
            aten.squeeze_copy.dim(w, 0) + x,
            aten.squeeze_copy.default(self.fc_empty.weight) + x,
            aten.squeeze.default(w + x),
            aten.squeeze.dim(w + x, 0),
            aten.view.default(w + x, [self.out_features, 3]),
        )


class DynamicSqueezeCopyModel(torch.nn.Module):
    def forward(self, x):
        aten = torch.ops.aten
        return (
            aten.squeeze_copy.dim(x, 1),
            aten.squeeze_copy.dim(x, 0),
            aten.squeeze_copy.default(x),
            aten.squeeze.default(x),
        )


class DynamicShardedViewModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, 12, bias=False)

    def forward(self, x):
        return torch.mm(x, self.fc.weight.t()).view(-1, 4, 3)


class DynamicShardedSqueezeModel(torch.nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, out_features, bias=False)

    def forward(self, x):
        y = torch.mm(x, self.fc.weight.t()).unsqueeze(1)
        return torch.ops.aten.squeeze_copy.default(y)


class DynamicSqueezeBeforeShardedDimModel(torch.nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, out_features, bias=False)

    def forward(self, x):
        y = torch.mm(x, self.fc.weight.t()).unsqueeze(-1).repeat(1, 1, 4)
        return torch.ops.aten.squeeze_copy.dim(y, 0)


class DynamicShardedSqueezeDim0Model(torch.nn.Module):
    def __init__(self, out_features: int) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(3, out_features, bias=False)

    def forward(self, x):
        y = torch.mm(self.fc.weight, x)
        return torch.ops.aten.squeeze_copy.dim(y, 0)


class StaticMultiOutputModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(4, 8, bias=False)

    def forward(self, x):
        y = torch.mm(x, self.fc.weight.t())
        return y.max(dim=-1).values + y.max(dim=-1).values


class DynamicHighRankSqueezeModel(torch.nn.Module):
    def forward(self, x):
        aten = torch.ops.aten
        return aten.squeeze_copy.default(x), aten.squeeze_copy.dim(x, 0)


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
            aten.squeeze_copy.dim(y, 0),
            aten.squeeze_copy.dim(y, -1),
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
    def test_tp_transform_list_and_static_args(self):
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
        model = Model().to(device=self.device_type)
        inputs = (torch.tensor(1.0, device=self.device_type),)
        with torch.no_grad():
            res = model(*inputs)
            exported_program = torch.export.export(model, inputs, strict=True)
        tp_exported_program = tensor_parallel_transformation(
            exported_program,
            self.rank,
            self.world_size,
            self.device_type,
            {"fc": ColwiseParallel},
        )
        with torch.no_grad():
            tp_res = tp_exported_program.module()(*inputs)
        self.assertEqual(res, tp_res)

    @with_comms
    def test_tp_transform_squeeze_of_sharded_weight(self):
        from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
        from torch.distributed.tensor._op_schema import OpSchema
        from torch.distributed.tensor.experimental._tp_transform import (
            _op_schema_has_symint,
        )
        from torch.distributed.tensor.placement_types import _MaskPartial

        for out_features in (3, 2):
            model = SqueezeOfShardedWeightModel(out_features).to(self.device_type)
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
        inputs = (torch.ones(4, 1, 8, device=self.device_type),)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=1, max=8)},)
        with torch.no_grad():
            exported_program = torch.export.export(
                model, inputs, strict=True, dynamic_shapes=dynamic_shapes
            )
        tp_exported_program = tensor_parallel_transformation(
            exported_program, self.rank, self.world_size, self.device_type, {}
        )
        for batch in (4, 1):
            x = torch.randn(batch, 1, 8, device=self.device_type)
            with torch.no_grad():
                self.assertEqual(tp_exported_program.module()(x), model(x))

        # Rewriting local view shape args to symbolic values cannot be emitted
        # into an FX graph, so the pass must raise NotImplementedError rather
        # than silently leaving global shape args on the local shard.
        view_model = DynamicShardedViewModel().to(self.device_type)
        view_in = (torch.randn(4, 3, device=self.device_type),)
        with torch.no_grad():
            view_ep = torch.export.export(
                view_model,
                view_in,
                strict=True,
                dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=8)},),
            )
        with self.assertRaisesRegex(
            NotImplementedError, "rewriting local args to symbolic values"
        ):
            tensor_parallel_transformation(
                view_ep,
                self.rank,
                self.world_size,
                self.device_type,
                {"fc": ColwiseParallel},
            )

        # Sharded squeeze_copy.default with a symbolic dim whose range includes
        # 1 raises instead of freezing .dims; squeezing a symbolic dim before a
        # higher sharded dim also raises rather than shifting the shard index.
        sq_model = DynamicShardedSqueezeModel(self.world_size).to(self.device_type)
        sq_in = (torch.randn(4, 3, device=self.device_type),)
        with torch.no_grad():
            sq_ep_min1 = torch.export.export(
                sq_model,
                sq_in,
                strict=True,
                dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=8)},),
            )
            sq_ep_min2 = torch.export.export(
                sq_model,
                sq_in,
                strict=True,
                dynamic_shapes=({0: torch.export.Dim("batch", min=2, max=8)},),
            )
        with self.assertRaisesRegex(NotImplementedError, "symbolic candidate dim"):
            tensor_parallel_transformation(
                sq_ep_min1,
                self.rank,
                self.world_size,
                self.device_type,
                {"fc": ColwiseParallel},
            )
        before_sharded = DynamicSqueezeBeforeShardedDimModel(2 * self.world_size).to(
            self.device_type
        )
        with torch.no_grad():
            before_ep = torch.export.export(
                before_sharded,
                (torch.randn(2, 3, device=self.device_type),),
                strict=True,
                dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=8)},),
            )
        with self.assertRaisesRegex(NotImplementedError, "symbolic candidate dim"):
            tensor_parallel_transformation(
                before_ep,
                self.rank,
                self.world_size,
                self.device_type,
                {"fc": ColwiseParallel},
            )

        tp_sq_min2 = tensor_parallel_transformation(
            sq_ep_min2,
            self.rank,
            self.world_size,
            self.device_type,
            {"fc": ColwiseParallel},
        )
        for batch in (4, 6):
            x = torch.randn(batch, 3, device=self.device_type)
            with torch.no_grad():
                self.assertEqual(tp_sq_min2.module()(x), sq_model(x))

        sq_dim0 = DynamicShardedSqueezeDim0Model(self.world_size).to(self.device_type)
        sq_dim0_in = (torch.randn(3, 2, device=self.device_type),)
        with torch.no_grad():
            sq_dim0_ep = torch.export.export(
                sq_dim0,
                sq_dim0_in,
                strict=True,
                dynamic_shapes=({1: torch.export.Dim("batch", min=1, max=8)},),
            )
        tp_sq_dim0 = tensor_parallel_transformation(
            sq_dim0_ep,
            self.rank,
            self.world_size,
            self.device_type,
            {"fc": ColwiseParallel},
        )
        for batch in (2, 1):
            x = torch.randn(3, batch, device=self.device_type)
            with torch.no_grad():
                self.assertEqual(tp_sq_dim0.module()(x), sq_dim0(x))

        # Static-shape TP passes reuse propagate_op_sharding's Python LRU cache
        # without mutating cached specs' tensor_meta in _get_output_spec_from_output_sharding
        # or _insert_reshard_gm.
        propagator = DTensor._op_dispatcher.sharding_propagator
        _clear_sharding_prop_cache()
        multi_model = StaticMultiOutputModel().to(self.device_type)
        multi_in = (torch.randn(2, 4, device=self.device_type),)
        with torch.no_grad():
            multi_ep = torch.export.export(multi_model, multi_in, strict=True)
            multi_res = multi_model(*multi_in)
        tp_multi = tensor_parallel_transformation(
            multi_ep,
            self.rank,
            self.world_size,
            self.device_type,
            {"fc": ColwiseParallel},
        )
        with torch.no_grad():
            self.assertEqual(tp_multi.module()(*multi_in), multi_res)
        hits_before = propagator.propagate_op_sharding.cache_info().hits
        self.assertGreater(hits_before, 0)
        mesh = torch.distributed.device_mesh.init_device_mesh(
            self.device_type, (self.world_size,)
        )
        max_op = torch.ops.aten.max.dim
        max_info = propagator.op_to_schema_info.get(
            max_op
        ) or propagator.op_to_schema_info_for_single_dim_strategy.get(max_op)
        max_spec = DTensorSpec(
            mesh,
            (torch.distributed.tensor.Shard(1),),
            TensorMeta(torch.Size((2, 8)), (8, 1), torch.float32),
        )
        max_schema = OpSchema(max_op, (max_spec, -1), {}, max_info)
        cached_max = propagator.propagate_op_sharding(max_schema)
        self.assertEqual(
            propagator.propagate_op_sharding.cache_info().hits, hits_before + 1
        )
        self.assertIsNotNone(cached_max.output_spec[0].tensor_meta)
        self.assertIsInstance(cached_max.output_spec[0].tensor_meta, TensorMeta)
        if cached_max.redistribute_schema is not None:
            self.assertIsInstance(
                cached_max.redistribute_schema.args_spec[0].tensor_meta, TensorMeta
            )

        sym_s0 = (
            next(n for n in sq_ep_min1.graph.nodes if n.name == "x")
            .meta["val"]
            .shape[0]
        )
        sym_mask_spec = DTensorSpec(
            mesh,
            (_MaskPartial(offset_shape=torch.Size((sym_s0, 4)), offset_dim=0),),
            TensorMeta(torch.Size((1, 4)), (4, 1), torch.float32),
        )
        self.assertTrue(
            _op_schema_has_symint(
                OpSchema(torch.ops.aten.relu.default, (sym_mask_spec,), {})
            )
        )

    @with_comms
    def test_tp_transform_high_rank_squeeze(self):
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
                self.assertEqual([t.shape for t in tp_res], [t.shape for t in res])
                self.assertEqual(
                    [t.flatten() for t in tp_res], [t.flatten() for t in res]
                )

        model = DynamicHighRankSqueezeModel()
        inputs = (torch.ones(4, *(1,) * 64, device=self.device_type),)
        dynamic_shapes = ({0: torch.export.Dim("batch", min=1, max=8)},)
        with torch.no_grad():
            exported_program = torch.export.export(
                model, inputs, strict=True, dynamic_shapes=dynamic_shapes
            )
        tp_exported_program = tensor_parallel_transformation(
            exported_program, self.rank, self.world_size, self.device_type, {}
        )
        for batch in (4, 1):
            x = torch.randn(batch, *(1,) * 64, device=self.device_type)
            with torch.no_grad():
                expected = model(x)
                actual = tp_exported_program.module()(x)
            self.assertEqual([t.shape for t in actual], [t.shape for t in expected])
            self.assertEqual(
                [t.flatten() for t in actual], [t.flatten() for t in expected]
            )


if __name__ == "__main__":
    run_tests()
