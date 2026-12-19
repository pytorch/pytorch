# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import copy
import functools
import itertools
from pprint import pformat
from typing import NamedTuple

import torch
import torch.distributed as dist
from torch._decomp import decomposition_table, register_decomposition
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_module,
    distribute_tensor,
    DTensor,
    Partial,
    Replicate,
    Shard,
)
from torch.distributed.tensor._ops.utils import is_tensor_partial, normalize_dim
from torch.distributed.tensor._utils import ExplicitRedistributionContext
from torch.distributed.tensor.debug import CommDebugMode
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    parallelize_module,
    RowwiseParallel,
    SequenceParallel,
)
from torch.distributed.tensor.placement_types import _StridedShard
from torch.overrides import TorchFunctionMode
from torch.testing._internal.common_device_type import (
    instantiate_device_type_tests,
    ops,
    skipGPUIf,
)
from torch.testing._internal.common_distributed import skip_if_lt_x_gpu
from torch.testing._internal.common_methods_invocations import op_db
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import (
    create_local_tensor_test_class,
    DTensorContinuousTestBase,
    LocalDTensorContinuousTestBase,
    map_local_for_rank,
    NUM_DEVICES,
    skip_unless_torch_gpu,
    with_comms,
)
from torch.utils._debug_mode import DebugMode
from torch.utils._python_dispatch import TorchDispatchMode


funcol = torch.ops.c10d_functional


F = torch.nn.functional

# name -> (spatial_rank, fn); fn returns a tuple whose first element is pooled values.
POOL_BACKWARD_FNS = {
    "avg_pool2d": (2, lambda t: (F.avg_pool2d(t, 2),)),
    "max_pool2d": (2, lambda t: F.max_pool2d(t, 2, return_indices=True)),
    "adaptive_avg_pool2d": (2, lambda t: (F.adaptive_avg_pool2d(t, (4, 4)),)),
    "adaptive_max_pool2d": (
        2,
        lambda t: F.adaptive_max_pool2d(t, (4, 4), return_indices=True),
    ),
    "avg_pool3d": (3, lambda t: (F.avg_pool3d(t, 2),)),
    "max_pool3d": (3, lambda t: F.max_pool3d(t, 2, return_indices=True)),
    "adaptive_avg_pool3d": (3, lambda t: (F.adaptive_avg_pool3d(t, (4, 4, 4)),)),
    "adaptive_max_pool3d": (
        3,
        lambda t: F.adaptive_max_pool3d(t, (4, 4, 4), return_indices=True),
    ),
}


aten = torch.ops.aten


def _max_pool_idx(t):
    pool = F.max_pool2d if t.ndim == 4 else F.max_pool3d
    return pool(t, 3, 2, return_indices=True)[1]


def _adaptive_max_pool_idx(t):
    if t.ndim == 4:
        return F.adaptive_max_pool2d(t, (5, 5), return_indices=True)[1]
    return F.adaptive_max_pool3d(t, (3, 3, 3), return_indices=True)[1]


def _fractional_max_pool_idx(t):
    n = t.ndim - 2
    samples = torch.rand(*t.shape[:2], n, device=t.device)
    pool = getattr(F, f"fractional_max_pool{n}d")
    out_size = t.shape[-1] // 2
    return pool(t, 3, out_size, _random_samples=samples, return_indices=True)[1]


# name -> (spatial_rank, indices fn, backward fn, linear in grad_output).
# Kernel 3 / stride 2 and the adaptive output sizes make the windows overlap,
# so the indices contain duplicates.
POOL_BACKWARD_PARTIAL_FNS = {
    "avg_pool2d_backward": (
        2,
        _max_pool_idx,
        lambda g, x, i: aten.avg_pool2d_backward(
            g, x, [3, 3], [2, 2], [0, 0], False, True, None
        ),
        True,
    ),
    "avg_pool3d_backward": (
        3,
        _max_pool_idx,
        lambda g, x, i: aten.avg_pool3d_backward(
            g, x, [3, 3, 3], [2, 2, 2], [0, 0, 0], False, True, None
        ),
        True,
    ),
    "_adaptive_avg_pool2d_backward": (
        2,
        _adaptive_max_pool_idx,
        lambda g, x, i: aten._adaptive_avg_pool2d_backward(g, x),
        True,
    ),
    "_adaptive_avg_pool3d_backward": (
        3,
        _adaptive_max_pool_idx,
        lambda g, x, i: aten._adaptive_avg_pool3d_backward(g, x),
        True,
    ),
    "max_pool2d_with_indices_backward": (
        2,
        _max_pool_idx,
        lambda g, x, i: aten.max_pool2d_with_indices_backward(
            g, x, [3, 3], [2, 2], [0, 0], [1, 1], False, i
        ),
        True,
    ),
    "max_pool3d_with_indices_backward": (
        3,
        _max_pool_idx,
        lambda g, x, i: aten.max_pool3d_with_indices_backward(
            g, x, [3, 3, 3], [2, 2, 2], [0, 0, 0], [1, 1, 1], False, i
        ),
        True,
    ),
    "adaptive_max_pool2d_backward": (
        2,
        _adaptive_max_pool_idx,
        lambda g, x, i: aten.adaptive_max_pool2d_backward(g, x, i),
        True,
    ),
    "adaptive_max_pool3d_backward": (
        3,
        _adaptive_max_pool_idx,
        lambda g, x, i: aten.adaptive_max_pool3d_backward(g, x, i),
        True,
    ),
    "fractional_max_pool2d_backward": (
        2,
        _fractional_max_pool_idx,
        lambda g, x, i: aten.fractional_max_pool2d_backward(g, x, [3, 3], [8, 8], i),
        True,
    ),
    "fractional_max_pool3d_backward": (
        3,
        _fractional_max_pool_idx,
        lambda g, x, i: aten.fractional_max_pool3d_backward(
            g, x, [3, 3, 3], [4, 4, 4], i
        ),
        True,
    ),
    # max_unpool keeps one of the duplicates instead of adding them, so it is
    # not linear and a Partial input must be reduced first.
    "max_unpool2d": (
        2,
        _max_pool_idx,
        lambda g, x, i: aten.max_unpool2d(g, i, x.shape[2:]),
        False,
    ),
    "max_unpool3d": (
        3,
        _max_pool_idx,
        lambda g, x, i: aten.max_unpool3d(g, i, x.shape[2:], [2, 2, 2], [0, 0, 0]),
        False,
    ),
}


# name -> (input shape with the channel dim set by the test, fn of the input).
CHANNEL_SHARDED_FNS = {
    "avg_pool1d": ((2, 0, 8), lambda t: F.avg_pool1d(t, 2)),
    "max_pool1d": ((2, 0, 8), lambda t: F.max_pool1d(t, 2, return_indices=True)),
    "adaptive_max_pool1d": ((2, 0, 8), lambda t: F.adaptive_max_pool1d(t, 3)),
    "fractional_max_pool2d": (
        (2, 0, 8, 8),
        lambda t: F.fractional_max_pool2d(
            t, 2, output_size=4, _random_samples=torch.full_like(t[:, :, 0, :2], 0.5)
        ),
    ),
    "interpolate_nearest": ((2, 0, 4, 4), lambda t: F.interpolate(t, scale_factor=2)),
    "interpolate_linear": (
        (2, 0, 4),
        lambda t: F.interpolate(t, scale_factor=2, mode="linear"),
    ),
    "interpolate_bilinear": (
        (2, 0, 4, 4),
        lambda t: F.interpolate(t, scale_factor=2, mode="bilinear"),
    ),
    "interpolate_trilinear": (
        (2, 0, 3, 3, 3),
        lambda t: F.interpolate(t, scale_factor=2, mode="trilinear"),
    ),
    "upsample_nearest2d_backward": (
        (2, 0, 8, 8),
        lambda g: aten.upsample_nearest2d_backward(g, [8, 8], [2, g.shape[1], 4, 4]),
    ),
    "upsample_linear1d_backward": (
        (2, 0, 8),
        lambda g: aten.upsample_linear1d_backward(g, [8], [2, g.shape[1], 4], False),
    ),
}


def _channels_for(layout: str, world_size: int) -> int:
    """A channel count that torch.chunk splits with an empty or an uneven last shard.

    "empty" leaves the last rank no channels (6 on 4 ranks are split 2, 2, 2,
    0; on 2 ranks only a single channel does), "uneven" gives it one channel.
    """
    if layout == "empty":
        return 2 * world_size - 2 if world_size > 2 else 1
    return 2 * world_size - 1


BOOL_REDUCTION_OPINFOS = [op for op in op_db if op.name in ("any", "all")]


class _AllReduceInputShapeMode(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.shapes: list[torch.Size] = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if any(t is DTensor for t in types):
            return NotImplemented
        if func == torch.ops._c10d_functional.all_reduce.default:
            self.shapes.append(args[0].shape)
        return func(*args, **(kwargs or {}))


class _CountTensorAnyMode(TorchFunctionMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in (torch.Tensor.any, torch.any):
            self.count += 1
        return func(*args, **(kwargs or {}))


class _DTensorBoolReductionTestBase(DTensorContinuousTestBase):
    mesh_shape: tuple[int, ...] | None = None
    _mesh: DeviceMesh | None = None

    def _get_mesh(self, device):
        cls = type(self)
        if cls._mesh is None:
            shape = self.mesh_shape or (self.world_size,)
            cls._mesh = init_device_mesh(torch.device(device).type, shape)
        return cls._mesh

    @classmethod
    def _cleanup_worker(cls):
        cls._mesh = None

    def _assert_full_tensor(self, result, expected, expected_comms):
        self.assertEqual(result.shape, expected.shape)
        self.assertEqual(result.dtype, expected.dtype)
        self.assertEqual(result.to_local().dtype, expected.dtype)
        with CommDebugMode() as comm:
            actual = result.full_tensor()
        self.assertEqual(comm.get_comm_counts(), expected_comms)
        self.assertEqual(actual, expected)


class DTensorBoolReductionTest(_DTensorBoolReductionTestBase):
    hw_classification = HardwareClassification.ACCELERATOR
    world_size = 2

    @ops(
        BOOL_REDUCTION_OPINFOS,
        allowed_dtypes=(torch.bool, torch.uint8, torch.float32),
    )
    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    @parametrize(
        "shape,dim,keepdim,shard_dim,out_dim",
        [
            subtest(((4, 3, 2), None, False, 0, None), name="full"),
            subtest(((4, 3, 2), None, True, 0, None), name="full_keepdim"),
            subtest(((4, 3, 2), 0, False, 0, None), name="dim"),
            subtest(((4, 3, 2), 0, True, 0, None), name="keepdim"),
            subtest(((4, 3, 2), -3, False, 0, None), name="negative_dim"),
            subtest(((4, 3, 2), (0, 2), True, 0, None), name="dims_keepdim"),
            subtest(((4, 3, 2), (2, 0), False, 0, None), name="dims"),
            subtest(((4, 3, 2), 1, False, 2, 1), name="nonreduced_remap"),
            subtest(((4, 3, 2), 1, True, 2, 2), name="nonreduced_keepdim"),
            subtest(((1, 3, 2), (1,), False, 0, 0), name="empty_shard_nonreduced_dims"),
            subtest(((4, 3, 2), (), False, 0, 0), name="empty_dims"),
            subtest(((5, 3, 2), 0, False, 0, None), name="uneven"),
            subtest(((1, 3, 2), 0, False, 0, None), name="empty_shard"),
            subtest(((0, 3, 2), 0, False, 0, None), name="empty"),
        ],
    )
    def test_sharded_bool_reduction(
        self, device, dtype, op, shape, dim, keepdim, shard_dim, out_dim
    ):
        mesh = self._get_mesh(device)
        tensor = torch.full(shape, op.identity, dtype=dtype, device=mesh.device_type)
        if tensor.numel():
            tensor.reshape(-1)[-1] = (
                0 if op.identity else (255 if dtype == torch.uint8 else -1)
            )
        kwargs = {} if dim is None and not keepdim else {"dim": dim, "keepdim": keepdim}
        expected = op(tensor, **kwargs)
        dtensor = distribute_tensor(tensor, mesh, [Shard(shard_dim)])

        with CommDebugMode() as compute:
            result = op(dtensor, **kwargs)

        if out_dim is None:
            # The shard is reduced locally; only the reduced output is all-reduced.
            self.assertEqual(compute.get_comm_counts(), {funcol.all_reduce: 1})
            self.assertEqual(result.placements, (Replicate(),))
            self._assert_full_tensor(result, expected, {})
        else:
            self.assertEqual(compute.get_comm_counts(), {})
            self.assertEqual(result.placements, (Shard(out_dim),))
            self._assert_full_tensor(
                result, expected, {funcol.all_gather_into_tensor: 1}
            )

    @ops(BOOL_REDUCTION_OPINFOS, allowed_dtypes=(torch.bool,))
    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    def test_bool_reduction_result_is_global(self, device, dtype, op):
        mesh = self._get_mesh(device)
        tensor = torch.full((4, 3), op.identity, dtype=dtype, device=mesh.device_type)
        tensor[-1, -1] = not op.identity
        expected = bool(op(tensor))
        result = op(distribute_tensor(tensor, mesh, [Shard(0)]))
        self.assertEqual(result.placements, (Replicate(),))
        self.assertEqual(result.item(), expected)
        self.assertEqual(bool(result), expected)

    @ops(
        BOOL_REDUCTION_OPINFOS,
        allowed_dtypes=(torch.bool, torch.int64, torch.float32),
    )
    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    def test_bool_reduction_partial_input(self, device, dtype, op):
        mesh = self._get_mesh(device)
        if dtype == torch.bool:
            local = torch.tensor([self.rank == 0, self.rank == 1])
            cases = [("min", local), ("max", local)]
        else:
            # Every local value is nonzero but the global value is [0, 0], so
            # reducing each rank's values to bool before combining them gives
            # the wrong answer; numeric partials must be resolved first.
            cases = [("sum", torch.full((2,), 1 - 2 * self.rank, dtype=dtype))]
        matching_op = "min" if op.name == "all" else "max"
        for reduce_op, local in cases:
            dtensor = DTensor.from_local(
                local.to(mesh.device_type), mesh, [Partial(reduce_op)]
            )
            expected = op(dtensor.full_tensor())
            with CommDebugMode() as compute, _AllReduceInputShapeMode() as shapes:
                result = op(dtensor)
            self.assertEqual(compute.get_comm_counts(), {funcol.all_reduce: 1})
            # A matching bool partial is reduced locally first, so only the
            # reduced output is all-reduced; other partials are resolved on the
            # input, before the reduction.
            reduced_first = dtype == torch.bool and reduce_op == matching_op
            self.assertEqual(
                shapes.shapes, [expected.shape if reduced_first else local.shape]
            )
            self.assertEqual(result.placements, (Replicate(),))
            self._assert_full_tensor(result, expected, {})

    @ops(BOOL_REDUCTION_OPINFOS, allowed_dtypes=(torch.bool,))
    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    def test_bool_reduction_explicit_redistribution_context(self, device, dtype, op):
        mesh = self._get_mesh(device)
        dtensor = distribute_tensor(
            torch.ones(4, 3, dtype=dtype, device=mesh.device_type), mesh, [Shard(0)]
        )
        with ExplicitRedistributionContext():
            self.assertEqual(op(dtensor, dim=1).placements, (Shard(0),))
            with self.assertRaisesRegex(RuntimeError, "Implicit redistribution"):
                op(dtensor)

    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    def test_bool_reduction_in_decompositions(self, device):
        # isin, and the custom op below, get their strategies by tracing their
        # decompositions, which call any/all. Those strategies must not see a
        # Partial from any/all: isin would return a rank-local bool tensor and the
        # custom op would average uneven shards.
        mesh = self._get_mesh(device)
        elements = torch.arange(6, device=mesh.device_type)
        test_elements = torch.tensor([5, 7, 9, 11], device=mesh.device_type)
        result = torch.isin(
            distribute_tensor(elements, mesh, [Replicate()]),
            distribute_tensor(test_elements, mesh, [Shard(0)]),
        )
        self.assertFalse(any(p.is_partial() for p in result.placements))
        self.assertEqual(result.full_tensor(), torch.isin(elements, test_elements))

        # Checks its input with all() before averaging, as the decomposition of
        # binary_cross_entropy does. That op has its own sharding strategy, so this
        # custom op stands in for it.
        with torch.library._scoped_library("dtensor_bool_decomp", "FRAGMENT") as lib:
            lib.define("checked_mean(Tensor x) -> Tensor")

            def checked_mean(x):
                aten._assert_async.msg(torch.all(x >= 0), "x must be non-negative")
                return x.mean()

            lib.impl("checked_mean", checked_mean, "CompositeExplicitAutograd")
            op = torch.ops.dtensor_bool_decomp.checked_mean.default
            register_decomposition(op)(checked_mean)
            try:
                torch.manual_seed(0)
                x = torch.rand(5, 2, device=mesh.device_type)
                result = op(distribute_tensor(x, mesh, [Shard(0)]))
                self.assertEqual(result.full_tensor(), x.mean())
            finally:
                decomposition_table.pop(op, None)

    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    def test_trunc_normal_rejection_loop_stays_in_sync(self, device):
        mesh = self._get_mesh(device)
        std = 0.02
        for seed in range(16):
            # DTensor's RNG tracker needs the same seed on every rank; without it
            # (CPU meshes) per-rank seeds make the shards differ.
            torch.manual_seed(seed if mesh.device_type != "cpu" else seed + self.rank)
            weight = DTensor.from_local(
                torch.empty(16, 8, device=mesh.device_type), mesh, [Shard(0)]
            )
            with CommDebugMode() as comm, _CountTensorAnyMode() as any_calls:
                torch.nn.init.trunc_normal_(weight, std=std, a=-2 * std, b=2 * std)
            self.assertNotIn(funcol.all_gather_into_tensor, comm.get_comm_counts())
            self.assertTrue(bool(weight.to_local().abs().le(2 * std).all()))
            self.assertGreater(any_calls.count, 0)
            # Every rank must leave the rejection loop at the same iteration;
            # otherwise ranks run different numbers of random ops and DTensor's
            # RNG offsets diverge.
            counts = [None] * self.world_size
            dist.all_gather_object(counts, any_calls.count)
            self.assertEqual(counts, [any_calls.count] * self.world_size)


class DTensorBoolReduction2DMeshTest(_DTensorBoolReductionTestBase):
    hw_classification = HardwareClassification.ACCELERATOR
    world_size = 4
    mesh_shape = (2, 2)

    @ops(BOOL_REDUCTION_OPINFOS, allowed_dtypes=(torch.bool, torch.float32))
    @skip_if_lt_x_gpu(4, allow_cpu=True)
    @parametrize(
        "placements,kwargs,out_placements,all_reduces",
        [
            subtest(
                ((Shard(0), Replicate()), {"dim": 0}, (Replicate(), Shard(0)), 1),
                name="move_shard",
            ),
            subtest(
                ((Shard(1), Replicate()), {"dim": 1}, (Replicate(), Shard(0)), 1),
                name="move_shard_dim1",
            ),
            subtest(
                ((Replicate(), Shard(0)), {"dim": 0}, (Replicate(), Replicate()), 1),
                name="replicate",
            ),
            subtest(
                ((Shard(1), Shard(0)), {"dim": 0}, (Shard(0), Replicate()), 1),
                name="keep_shard",
            ),
            subtest(
                ((Shard(0), Shard(1)), {}, (Replicate(), Replicate()), 2), name="full"
            ),
            subtest(
                ((Shard(0), Shard(0)), {}, (Replicate(), Replicate()), 2),
                name="full_same_dim",
            ),
            subtest(
                (
                    (Shard(0), Replicate()),
                    {"dim": 1, "keepdim": True},
                    (Shard(0), Replicate()),
                    0,
                ),
                name="nonreduced",
            ),
        ],
    )
    def test_mixed_placements_reduce_locally(
        self, device, dtype, op, placements, kwargs, out_placements, all_reduces
    ):
        # The output placements are what the any/all strategy chooses when it
        # redistributes the input; only the collective changes, from gathering
        # the input to reducing the reduced output.
        mesh = self._get_mesh(device)
        tensor = torch.full((8, 4), op.identity, dtype=dtype, device=mesh.device_type)
        tensor[-1, -1] = not op.identity
        dtensor = distribute_tensor(tensor, mesh, placements)
        with CommDebugMode() as compute:
            result = op(dtensor, **kwargs)
        self.assertEqual(
            compute.get_comm_counts(),
            {funcol.all_reduce: all_reduces} if all_reduces else {},
        )
        self.assertEqual(result.placements, out_placements)
        self.assertEqual(result.full_tensor(), op(tensor, **kwargs))

    @ops(BOOL_REDUCTION_OPINFOS, allowed_dtypes=(torch.bool, torch.float32))
    @skip_if_lt_x_gpu(4, allow_cpu=True)
    def test_partial_and_shard_input(self, device, dtype, op):
        # A matching bool partial is reduced locally like a shard of a reduced
        # dim; a numeric partial is resolved on the input first.
        mesh = self._get_mesh(device)
        reduce_op = "min" if op.name == "all" else "max"
        tensor = torch.full((8, 4), op.identity, dtype=dtype, device=mesh.device_type)
        local = distribute_tensor(tensor, mesh, (Replicate(), Shard(0))).to_local()
        if dtype == torch.bool:
            if self.rank == 3:
                local[-1, -1] = not op.identity
        elif self.rank in (1, 3):
            # Ranks 1 and 3 hold partial values of the same element. Combined,
            # it is zero for any (max(-1, 0)) and nonzero for all (min(0, -1)),
            # so reducing each rank's values before combining would be wrong.
            local[-1, -1] = -1.0 if (self.rank == 3) == (op.name == "any") else 0.0
        dtensor = DTensor.from_local(
            local,
            mesh,
            (Partial(reduce_op), Shard(0)),
            shape=tensor.shape,
            stride=tensor.stride(),
        )
        expected = op(dtensor.full_tensor())
        with CommDebugMode() as compute, _AllReduceInputShapeMode() as shapes:
            result = op(dtensor)
        self.assertEqual(compute.get_comm_counts(), {funcol.all_reduce: 2})
        reduced_first = dtype == torch.bool
        self.assertEqual(
            shapes.shapes[0], expected.shape if reduced_first else local.shape
        )
        self.assertEqual(result.placements, (Replicate(), Replicate()))
        self.assertEqual(result.full_tensor(), expected)


class DTensorLogsumexpTest(DTensorContinuousTestBase):
    world_size = 2

    @with_comms
    @skipGPUIf(torch.accelerator.device_count() < 2, "requires two accelerator devices")
    @parametrize(
        "shape,dim,shard_dim,out_dim",
        [
            subtest(((3, 4), 0, 1, 0), name="even"),
            subtest(((3, 5), 0, 1, 0), name="uneven"),
            subtest(((3, 1), 0, 1, 0), name="empty_shard"),
            subtest(((3, 5), -2, 1, 0), name="negative_dim"),
            subtest(((2, 3, 5), (0, 1), 2, 0), name="multiple_dims"),
            subtest(((2, 3, 5), 1, 2, 1), name="middle_dim"),
        ],
    )
    @parametrize("keepdim", [False, True])
    @parametrize("positional", [False, True])
    def test_keepdim(self, device, shape, dim, shard_dim, out_dim, keepdim, positional):
        mesh = init_device_mesh(torch.device(device).type, (self.world_size,))
        inp = torch.randn(shape, device=mesh.device_type, requires_grad=True)
        dt = distribute_tensor(inp, mesh, [Shard(shard_dim)])
        expected = torch.logsumexp(inp, dim, keepdim)
        if positional:
            result = torch.logsumexp(dt, dim, keepdim)
        else:
            result = torch.logsumexp(dt, dim=dim, keepdim=keepdim)
        self.assertEqual(result.placements, (Shard(shard_dim if keepdim else out_dim),))
        self.assertEqual(result.full_tensor(), expected)
        expected.sum().backward()
        result.sum().backward()
        self.assertEqual(dt.grad.full_tensor(), inp.grad)


class DistMathOpsTest(DTensorContinuousTestBase):
    world_size = NUM_DEVICES

    def _check_module(self, m1, m2, check_grad=False):
        named_parameters = dict(m1.named_parameters())
        for name, param_m2 in m2.named_parameters():
            self.assertTrue(name in named_parameters)
            param_m1 = named_parameters[name]
            if check_grad:
                param_m2 = param_m2.grad
                param_m1 = param_m1.grad
            if isinstance(param_m2, DTensor):
                replicate = [Replicate()]
                param_m2 = param_m2.redistribute(
                    device_mesh=param_m2.device_mesh, placements=replicate
                ).to_local()
            self.assertEqual(param_m2, param_m1)

    def linear_op_reductions(self, op_str):
        device_mesh = self.build_device_mesh()
        shard_spec = [Shard(0)]

        tensor = torch.randn(12, 8, 8)
        if op_str in ("any", "all"):
            # Test bool tensor for any() and all() reduction ops
            # Previously all() had a bug using sum reduction instead of product
            tensor = tensor < 0
        dtensor = distribute_tensor(tensor, device_mesh, shard_spec)

        op = getattr(tensor, op_str)
        op_dt = getattr(dtensor, op_str)

        keep_dim_or_not = [True, False, None]
        for dim in range(tensor.ndim):
            for keep_dim in keep_dim_or_not:
                args = (dim, keep_dim) if keep_dim is not None else (dim,)
                if op_str in ("max", "min"):
                    # min and max return a tuple when dim specified
                    dim_reduced_tensor, _ = op(*args)
                    dt_reduced, _ = op_dt(*args)
                else:
                    dim_reduced_tensor = op(*args)
                    dt_reduced = op_dt(*args)
                dt_dim_reduced_tensor = dt_reduced.full_tensor()
                self.assertEqual(dt_dim_reduced_tensor, dim_reduced_tensor)

        full_reduced_tensor = op()
        dt_full_reduced = op_dt().full_tensor()
        self.assertEqual(dt_full_reduced, full_reduced_tensor)

    @with_comms
    def test_linear_op_reductions(self):
        for op_str in (
            "all",
            "sum",
            "prod",
            "max",
            "min",
            "any",
            "amax",
            "amin",
            "var",
            "std",
            "nansum",
        ):
            self.linear_op_reductions(op_str)

    @with_comms
    def test_nansum_with_nan(self):
        device_mesh = self.build_device_mesh()
        # Tensor with NaN values sharded across the reduction dim
        tensor = torch.tensor(
            [[1.0, float("nan"), 3.0], [float("nan"), 5.0, 6.0]],
            device=self.device_type,
        )
        dtensor = distribute_tensor(tensor, device_mesh, [Shard(0)])

        # Full reduction: Shard(0) reduces to Partial(sum), then to Replicate
        dt_full = dtensor.nansum()
        self.assertEqual(dt_full.full_tensor(), tensor.nansum())
        self.assertEqual(dt_full.placements, (Partial("sum"),))

        # Reduction along sharded dim 0: produces Partial(sum)
        dt_dim0 = dtensor.nansum(dim=0)
        self.assertEqual(dt_dim0.full_tensor(), tensor.nansum(dim=0))
        self.assertEqual(dt_dim0.placements, (Partial("sum"),))

        # Reduction along non-sharded dim 1: preserves Shard(0)
        dt_dim1 = dtensor.nansum(dim=1)
        self.assertEqual(dt_dim1.full_tensor(), tensor.nansum(dim=1))
        self.assertEqual(dt_dim1.placements, (Shard(0),))

        # Pending Partial(sum) input is reduced first: nansum would drop a NaN
        # held by one rank, but the reduced input is NaN there.
        rows = torch.zeros(self.world_size, 2, device=self.device_type)
        rows[0] = torch.tensor([float("nan"), 1.0])
        rows[1] = torch.tensor([2.0, 3.0])
        # Local value on rank r is rows[r]
        partial = distribute_tensor(rows, device_mesh, [Shard(0)]).sum(0)
        self.assertEqual(partial.placements, (Partial("sum"),))
        self.assertEqual(partial.nansum().full_tensor(), partial.full_tensor().nansum())

    @with_comms
    def test_integer_partial_sum_promotion(self):
        # Integer pieces wrap in their dtype, so promoting ops must reduce first.
        device_mesh = self.build_device_mesh()
        ws = self.world_size
        rows = torch.zeros(ws, 2, dtype=torch.int8, device=self.device_type)
        rows[0] = torch.tensor([100, 1])
        rows[1] = torch.tensor([100, 2])
        sharded = distribute_tensor(rows, device_mesh, [Shard(0)])
        partial = torch.sum(sharded, 0, dtype=torch.int8)
        self.assertEqual(partial.placements, (Partial("sum"),))
        full = partial.full_tensor()

        # Same dtype wraps alike, so these keep the Partial.
        out = torch.sum(partial, dtype=torch.int8)
        self.assertEqual(out.placements, (Partial("sum"),))
        self.assertEqual(out.full_tensor(), torch.sum(full, dtype=torch.int8))
        out = partial.to(torch.uint8)
        self.assertEqual(out.placements, (Partial("sum"),))
        self.assertEqual(out.full_tensor(), full.to(torch.uint8))

        for fn in (
            torch.sum,
            lambda t: t.cumsum(0),
            lambda t: t.to(torch.int32),
            lambda t: t.to(torch.float32),
        ):
            self.assertEqual(fn(partial).full_tensor(), fn(full))

        # Narrowing wraps alike too.
        rows32 = torch.full((ws, 2), 300, dtype=torch.int32, device=self.device_type)
        sharded32 = distribute_tensor(rows32, device_mesh, [Shard(0)])
        partial32 = torch.sum(sharded32, 0, dtype=torch.int32)
        out = partial32.to(torch.int8)
        self.assertEqual(out.placements, (Partial("sum"),))
        self.assertEqual(out.full_tensor(), partial32.full_tensor().to(torch.int8))

    @with_comms
    @parametrize(
        "op_str",
        [
            "sum",
            "mean",
            "amax",
            "amin",
            "nansum",
            "std",
            "var",
            "logsumexp",
            "norm",
            "norm_inf",
        ],
    )
    @parametrize("shard_dim", [0, 1])
    def test_reduction_empty_dim(self, op_str, shard_dim):
        device_mesh = self.build_device_mesh()
        # 3 * world_size - 1 columns: uneven shards, none of them empty.
        tensor = torch.randn(
            2 * self.world_size, 3 * self.world_size - 1, device=self.device_type
        )
        dtensor = distribute_tensor(tensor, device_mesh, [Shard(shard_dim)])
        if op_str.startswith("norm"):
            norm_ord = float("inf") if op_str == "norm_inf" else 2
            fn = functools.partial(torch.linalg.vector_norm, ord=norm_ord)
        else:
            fn = getattr(torch, op_str)

        for keepdim in (True, False):
            # Eager logsumexp(dim=[], keepdim=False) raises: amax reads the empty
            # list as all dims but squeeze reads it as none, so the shapes mismatch.
            # https://github.com/pytorch/pytorch/issues/206379
            if op_str == "logsumexp" and not keepdim:
                continue
            out = fn(dtensor, dim=[], keepdim=keepdim)
            self.assertFalse(any(p.is_shard() for p in out.placements))
            self.assertEqual(out.full_tensor(), fn(tensor, dim=[], keepdim=keepdim))

            # Eager var/std(dim=[]) backward is itself wrong (var_backward counts an
            # empty dim list as one element), so there is no reference gradient:
            # https://github.com/pytorch/pytorch/issues/206384
            if op_str in ("std", "var"):
                continue
            ref = tensor.clone().requires_grad_()
            fn(ref, dim=[], keepdim=keepdim).sum().backward()
            grad_dt = dtensor.detach().requires_grad_()
            fn(grad_dt, dim=[], keepdim=keepdim).sum().backward()
            self.assertEqual(grad_dt.grad.full_tensor(), ref.grad)

    @with_comms
    def test_bool_reduction_empty_dim(self):
        device_mesh = self.build_device_mesh()
        tensor = torch.randn(2 * self.world_size, 3, device=self.device_type) > 0
        dtensor = distribute_tensor(tensor, device_mesh, [Shard(0)])
        # any/all read dim=[] as no reduction.
        for op_str in ("any", "all"):
            out = getattr(dtensor, op_str)(dim=[])
            self.assertEqual(out.placements, (Shard(0),))
            self.assertEqual(out.full_tensor(), getattr(tensor, op_str)(dim=[]))

    @with_comms
    @parametrize(
        "op,dtype",
        [(op, torch.float32) for op in ("amax", "amin", "sum", "prod", "var")]
        + [
            (op, dtype)
            for op in ("amax", "amin", "prod")
            for dtype in (torch.int32, torch.bool)
        ]
        + [("var", torch.complex64)],
    )
    def test_prims_empty_dims_matches_eager(self, op, dtype):
        mesh = self.build_device_mesh()
        tensor = torch.arange(40, device=self.device_type).reshape(8, 5).to(dtype)
        dtensor = distribute_tensor(tensor, mesh, [Shard(0)])
        prim = getattr(torch.ops.prims, op).default
        expected = prim(tensor, [])
        with CommDebugMode() as comm:
            result = prim(dtensor, [])
        self.assertEqual(comm.get_total_counts(), 1 if op == "var" else 0)
        self.assertEqual(result.full_tensor(), expected)
        self.assertEqual(result.shape, expected.shape)
        self.assertEqual(result.dtype, expected.dtype)
        if op == "prod":
            self.assertEqual(result.placements, (Shard(0),))
            self.assertEqual(result.to_local().shape, dtensor.to_local().shape)
        elif op == "var":
            self.assertEqual(result.placements, (Replicate(),))
            self.assertEqual(result.to_local().shape, ())
        else:
            reduce_op = {"amax": "max", "amin": "min", "sum": "sum"}[op]
            self.assertEqual(result.placements, (Partial(reduce_op),))
            self.assertEqual(result.to_local().shape, ())

    @with_comms
    def test_prims_amax_amin(self):
        device_mesh = self.build_device_mesh()
        tensor = torch.randn(12, 8, 8, device=self.device_type)
        dtensor = distribute_tensor(tensor, device_mesh, [Shard(0)])

        for op in (torch.ops.prims.amax.default, torch.ops.prims.amin.default):
            # Reducing a sharded dim produces a partial max/min that is resolved
            # when materializing the full tensor.
            dt_dim0 = op(dtensor, [0])
            self.assertEqual(dt_dim0.full_tensor(), op(tensor, [0]))
            self.assertTrue(dt_dim0.placements[0].is_partial())

            # Reducing a non-sharded dim preserves the input sharding.
            dt_dim1 = op(dtensor, [1])
            self.assertEqual(dt_dim1.full_tensor(), op(tensor, [1]))
            self.assertEqual(dt_dim1.placements, (Shard(0),))

            full_dims = list(range(tensor.ndim))
            dt_full = op(dtensor, full_dims)
            self.assertEqual(dt_full.full_tensor(), op(tensor, full_dims))
            self.assertTrue(dt_full.placements[0].is_partial())

    @with_comms
    @skip_unless_torch_gpu
    def test_mean(self):
        self.linear_op_reductions("mean")

    @with_comms
    def test_mean_dtype_out_uneven_shards(self):
        if self.world_size < 2:
            self.skipTest("Uneven sharding requires at least two ranks")
        device_mesh = self.build_device_mesh()
        size = 2 * self.world_size - 1
        x = torch.randn(size, size, device=self.device_type)
        dx = distribute_tensor(x, device_mesh, [Shard(0)])
        zeros = torch.zeros((), device=self.device_type)

        # Partial("avg") of the uneven shards would weight every rank's mean equally.
        out = DTensor.from_local(zeros, device_mesh, [Partial("avg")])
        with self.assertRaisesRegex(
            RuntimeError, r"redistribute from S\(0\) to P\(avg\) not supported yet"
        ):
            torch.mean(dx, dtype=torch.float32, out=out)

    # TODO: forward test can be removed once test_softmax_with_bwd passes on CPU
    @with_comms
    def test_softmax_fwd(self):
        device_mesh = self.build_device_mesh()

        x = torch.rand(8, 12, 16, device=self.device_type)
        dims = range(3)  # used to convert -1 to the actual dim
        softmax_dims = [-1, 0, 1, 2]
        shard_dims = [-1, 0, 1, 2]
        test_list = list(itertools.product(softmax_dims, shard_dims))

        for softmax_dim, shard_dim in test_list:
            local_y = torch.nn.functional.softmax(
                x, dim=softmax_dim, dtype=torch.float32
            )
            dist_x = distribute_tensor(x, device_mesh, [Shard(shard_dim)])
            dist_y = torch.nn.functional.softmax(
                dist_x, dim=softmax_dim, dtype=torch.float32
            )
            shard_dim = normalize_dim(shard_dim, dist_x.ndim)
            if dims[shard_dim] == dims[softmax_dim]:
                self.assertTrue(dist_y.placements[0].is_replicate())
                self.assertEqual(dist_y.to_local(), local_y)
            else:
                self.assertTrue(dist_y.placements[0].is_shard(dim=shard_dim))
                self.assertEqual(dist_y.full_tensor(), local_y)

    # TODO: get test_softmax_with_bwd pass on CPU
    # DTensor's _softmax_backward_data produces wrong result on CPU on certain dimension.
    # fail_on_cpu_list = [(0, -1), (1, -1)]
    @with_comms
    @skip_unless_torch_gpu
    def test_softmax_with_bwd(self):
        device_mesh = self.build_device_mesh()

        dims = range(3)  # used to convert -1 to the actual dim
        softmax_dims = [-1, 0, 1, 2]
        shard_dims = [-1, 0, 1, 2]
        test_list = list(itertools.product(softmax_dims, shard_dims))

        for params in test_list:
            softmax_dim, shard_dim = params
            x = torch.rand(8, 12, 16, device=self.device_type, requires_grad=True)
            self.assertTrue(x.requires_grad)
            local_y = torch.nn.functional.softmax(
                x, dim=softmax_dim, dtype=torch.float32
            ).sum()
            local_y.backward()

            dist_x = distribute_tensor(x, device_mesh, [Shard(shard_dim)])
            self.assertTrue(dist_x.requires_grad)
            dist_softmax = dist_x.softmax(dim=softmax_dim)
            shard_dim = normalize_dim(shard_dim, dist_x.ndim)
            if dims[softmax_dim] == dims[shard_dim]:
                self.assertTrue(dist_softmax.placements[0].is_replicate())
            else:
                self.assertTrue(dist_softmax.placements[0].is_shard(dim=shard_dim))
            dist_y = dist_softmax.sum()
            if dims[softmax_dim] == dims[shard_dim]:
                self.assertTrue(dist_y.placements[0].is_replicate())
            else:
                self.assertTrue(dist_y.placements[0].is_partial())
                dist_y = dist_y.redistribute(device_mesh, [Replicate()])
            self.assertEqual(dist_y.to_local(), local_y)
            self.assertIsNone(dist_x.grad)
            dist_y.backward()
            self.assertIsNotNone(dist_x.grad)
            if dims[softmax_dim] == dims[shard_dim]:
                self.assertTrue(dist_x.grad.placements[0].is_replicate())
            else:
                self.assertTrue(dist_x.grad.placements[0].is_shard(dim=shard_dim))
            self.assertEqual(dist_x.grad.full_tensor(), x.grad)

    @with_comms
    @parametrize(
        "loss_name",
        [
            "binary_cross_entropy",
            "binary_cross_entropy_with_logits",
            "huber_loss",
            "mse_loss",
            "smooth_l1_loss",
            "soft_margin_loss",
        ],
    )
    def test_pointwise_loss_on_sharded_input(self, loss_name):
        device_mesh = self.build_device_mesh()
        loss_fn = getattr(torch.nn.functional, loss_name)
        for rows in (2 * self.world_size, 3 * self.world_size - 1):
            x = torch.randn(rows, 3, device=self.device_type, dtype=torch.float64)
            target = torch.rand(rows, 3, device=self.device_type, dtype=torch.float64)
            if loss_name == "binary_cross_entropy":
                x = x.sigmoid()
            elif loss_name == "soft_margin_loss":
                target = target.round() * 2 - 1
            weight_cases = [({}, {})]
            if loss_name.startswith("binary_cross_entropy"):
                # A weight that broadcasts against the input stays replicated; one
                # shaped like the input is sharded with it, and its "mean" backward
                # was wrong when these losses went through their decompositions.
                weight_cases = []
                for shape, placement in (((3,), Replicate()), ((rows, 3), Shard(0))):
                    w = torch.rand(shape, device=self.device_type, dtype=torch.float64)
                    dist_w = distribute_tensor(w, device_mesh, [placement])
                    weight_cases.append(({"weight": w}, {"weight": dist_w}))
            reductions = ("mean", "sum", "none")
            for (kwargs, dist_kwargs), reduction in itertools.product(
                weight_cases, reductions
            ):
                ref_x = x.clone().requires_grad_()
                ref = loss_fn(ref_x, target, reduction=reduction, **kwargs)
                ref.sum().backward()

                dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
                dist_x.requires_grad_()
                dist_target = distribute_tensor(target, device_mesh, [Shard(0)])
                out = loss_fn(dist_x, dist_target, reduction=reduction, **dist_kwargs)
                loss = out.sum()
                comm_mode = CommDebugMode()
                with comm_mode:
                    loss.backward()
                weight = [w.placements for w in dist_kwargs.values()]
                msg = f"rows={rows} reduction={reduction} weight={weight}"
                self.assertEqual(out.full_tensor(), ref, msg=msg)
                self.assertEqual(dist_x.grad.full_tensor(), ref_x.grad, msg=msg)

                even = rows % self.world_size == 0
                expected_out = {
                    "none": Shard(0),
                    "sum": Partial("sum"),
                    "mean": Partial("avg") if even else Replicate(),
                }[reduction]
                self.assertEqual(out.placements, (expected_out,), msg=msg)
                # The backward stays sharded, also for "mean": the *_backward kernels
                # run as "sum" with a scaled grad_output, and autograd's formula for
                # binary_cross_entropy_with_logits divides by the global numel.
                self.assertEqual(dist_x.grad.placements, (Shard(0),), msg=msg)
                self.assertEqual(comm_mode.get_total_counts(), 0, msg=msg)

    @with_comms
    def test_pointwise_loss_uneven_2d_mesh(self):
        # The Partial("avg") filter must count the shards of all mesh dims.
        if self.world_size != 4:
            self.skipTest("needs a 2x2 mesh")
        device_mesh = init_device_mesh(self.device_type, (2, 2))
        cases = [
            ((6, 3), [Shard(0), Shard(0)]),
            ((4, 7), [Shard(0), Shard(1)]),
        ]
        for shape, placements in cases:
            x = torch.randn(shape, device=self.device_type, dtype=torch.float64)
            target = torch.randn(shape, device=self.device_type, dtype=torch.float64)
            ref_x = x.clone().requires_grad_()
            ref = torch.nn.functional.mse_loss(ref_x, target)
            ref.backward()

            dist_x = distribute_tensor(x, device_mesh, placements).requires_grad_()
            dist_target = distribute_tensor(target, device_mesh, placements)
            out = torch.nn.functional.mse_loss(dist_x, dist_target)
            out.backward()
            self.assertEqual(out.full_tensor(), ref, msg=str(placements))
            self.assertEqual(dist_x.grad.full_tensor(), ref_x.grad, msg=str(placements))

        # This 16-row _StridedShard layout keeps Partial("avg") on both mesh dims; 12
        # rows, though even, still all-gather (_is_spec_evenly_sharded_on_dim
        # over-counts split_factor).
        x = torch.randn(16, 3, device=self.device_type, dtype=torch.float64)
        target = torch.randn(16, 3, device=self.device_type, dtype=torch.float64)
        placements = [_StridedShard(0, split_factor=2), Shard(0)]
        dist_x = distribute_tensor(x, device_mesh, placements)
        dist_target = distribute_tensor(target, device_mesh, placements)
        out = torch.nn.functional.mse_loss(dist_x, dist_target)
        self.assertEqual(out.placements, (Partial("avg"), Partial("avg")))
        self.assertEqual(out.full_tensor(), torch.nn.functional.mse_loss(x, target))

    @with_comms
    def test_pointwise_loss_out_variants(self):
        device_mesh = self.build_device_mesh()
        x = torch.randn(2 * self.world_size, 3, device=self.device_type)
        target = torch.randn(2 * self.world_size, 3, device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dist_target = distribute_tensor(target, device_mesh, [Shard(0)])

        def dtensor_like(t, placement):
            if placement.is_partial():
                return DTensor.from_local(torch.empty_like(t), device_mesh, [placement])
            return distribute_tensor(torch.empty_like(t), device_mesh, [placement])

        # reduction -> sharded placements of the loss out buffer and of grad_input
        cases = {
            0: (Shard(0), Shard(0)),
            1: (Partial("avg"), Shard(0)),
            2: (Partial("sum"), Shard(0)),
        }
        for reduction, sharded in cases.items():
            ref = aten.mse_loss(x, target, reduction)
            grad = torch.ones_like(ref)
            ref_grad = aten.mse_loss_backward(grad, x, target, reduction)
            grad_placement = Shard(0) if reduction == 0 else Replicate()
            dist_grad = distribute_tensor(grad, device_mesh, [grad_placement])
            # A Replicate out after a sharded one: the out placement is part of
            # the sharding cache key, so the second call must not reuse the first.
            for out_placement, grad_input_placement in (sharded, [Replicate()] * 2):
                msg = f"reduction={reduction} out={out_placement}"
                out = dtensor_like(ref, out_placement)
                grad_input = dtensor_like(ref_grad, grad_input_placement)
                comm_mode = CommDebugMode()
                with comm_mode:
                    aten.mse_loss.out(dist_x, dist_target, reduction, out=out)
                if out_placement != Replicate():
                    self.assertEqual(comm_mode.get_total_counts(), 0, msg=msg)
                with comm_mode:
                    result = aten.mse_loss_backward.grad_input(
                        dist_grad, dist_x, dist_target, reduction, grad_input=grad_input
                    )
                self.assertIs(result, grad_input, msg=msg)
                if grad_input_placement != Replicate():
                    self.assertEqual(comm_mode.get_total_counts(), 0, msg=msg)
                self.assertEqual(out.placements, (out_placement,), msg=msg)
                self.assertEqual(
                    grad_input.placements, (grad_input_placement,), msg=msg
                )
                self.assertEqual(out.full_tensor(), ref, msg=msg)
                self.assertEqual(grad_input.full_tensor(), ref_grad, msg=msg)

        # Uneven rows: Partial("avg") is not a valid output placement, so a
        # Replicate out buffer is honored and a Partial("avg") one is rejected
        # instead of being filled with a biased value.
        rows = 2 * self.world_size + 1
        x = torch.randn(rows, 3, device=self.device_type)
        target = torch.randn(rows, 3, device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dist_target = distribute_tensor(target, device_mesh, [Shard(0)])
        ref = aten.mse_loss(x, target, 1)
        out = dtensor_like(ref, Replicate())
        aten.mse_loss.out(dist_x, dist_target, 1, out=out)
        self.assertEqual(out.full_tensor(), ref)
        with self.assertRaisesRegex(RuntimeError, "no valid sharding strategy"):
            aten.mse_loss.out(
                dist_x, dist_target, 1, out=dtensor_like(ref, Partial("avg"))
            )

    @with_comms
    def test_binary_cross_entropy_squeezed_shapes(self):
        # The BCE kernels squeeze their inputs instead of broadcasting them, so an
        # input and target that differ only in size-1 dims are valid and have to
        # run replicated rather than through the elementwise rule.
        device_mesh = self.build_device_mesh()
        x = torch.rand(2 * self.world_size, 1, device=self.device_type)
        target = torch.rand(2 * self.world_size, device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dist_target = distribute_tensor(target, device_mesh, [Shard(0)])
        for reduction in range(3):
            ref = aten.binary_cross_entropy(x, target, None, reduction)
            out = aten.binary_cross_entropy(dist_x, dist_target, None, reduction)
            self.assertEqual(out.full_tensor(), ref, msg=f"reduction={reduction}")
            grad = torch.ones_like(ref)
            ref_grad = aten.binary_cross_entropy_backward(
                grad, x, target, None, reduction
            )
            dist_grad = distribute_tensor(grad, device_mesh, [Replicate()])
            grad_input = aten.binary_cross_entropy_backward(
                dist_grad, dist_x, dist_target, None, reduction
            )
            self.assertEqual(grad_input.full_tensor(), ref_grad)

    @with_comms
    def test_binary_cross_entropy_domain_check(self):
        if self.device_type != "cpu":
            self.skipTest("only the CPU kernel raises a catchable range error")
        device_mesh = self.build_device_mesh()
        x = torch.rand(2 * self.world_size, 3, device=self.device_type)
        target = torch.rand(2 * self.world_size, 3, device=self.device_type)
        # The kernel checks the range on each rank's own shard, so put an
        # out-of-range value in every shard: a rank that did not raise would
        # otherwise block in the next collective.
        x[:, 0] = 1.5
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dist_target = distribute_tensor(target, device_mesh, [Shard(0)])
        with self.assertRaisesRegex(RuntimeError, "between 0 and 1"):
            torch.nn.functional.binary_cross_entropy(dist_x, dist_target)

    @with_comms
    @skip_unless_torch_gpu
    def test_nll_loss_and_cross_entropy(self):
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        channel_size, channel_dim = 16, 1
        test_setup = [
            (2, (8, channel_size), (8,)),  # calling aten.nll_loss_forward
            (3, (8, channel_size, 12), (8, 12)),  # calling aten.nll_loss2d_forward
        ]
        for input_ndim, input_size, target_size in test_setup:
            x = torch.rand(*input_size, device=self.device_type, requires_grad=True)
            target = torch.randint(channel_size, target_size, device=self.device_type)
            dist_target = distribute_tensor(target, device_mesh, [Replicate()])

            shard_dims = list(range(input_ndim))
            reductions = ["none", "mean", "sum"]
            # Compared with nll_loss, cross_entropy additionally calls log_softmax first.
            # Testing them together as code can be reused.
            loss_functions = [
                torch.nn.functional.nll_loss,
                torch.nn.functional.cross_entropy,
            ]
            for shard_dim, reduction, loss_fn in itertools.product(
                shard_dims, reductions, loss_functions
            ):
                dist_x = distribute_tensor(x, device_mesh, [Shard(shard_dim)])
                y = loss_fn(x, target, reduction=reduction)
                if reduction == "none":
                    y.sum().backward()
                else:
                    y.backward()
                with comm_mode:
                    dist_y = loss_fn(dist_x, dist_target, reduction=reduction)
                    if shard_dim == channel_dim or reduction == "mean":
                        self.assertEqual(comm_mode.get_total_counts(), 1)
                        self.assertEqual(
                            comm_mode.get_comm_counts()[funcol.all_gather_into_tensor],
                            1,
                        )
                        self.assertTrue(dist_y.placements[0].is_replicate())
                        self.assertEqual(dist_y.to_local(), y)
                    else:
                        self.assertEqual(comm_mode.get_total_counts(), 0)
                        if reduction == "none":
                            output_shard_dim = (
                                shard_dim if shard_dim < channel_dim else shard_dim - 1
                            )
                            self.assertTrue(
                                dist_y.placements[0].is_shard(dim=output_shard_dim)
                            )
                        else:
                            self.assertTrue(dist_y.placements[0].is_partial())
                        self.assertEqual(dist_y.full_tensor(), y)

                    if reduction == "none":
                        dist_y.sum().backward()
                    else:
                        dist_y.backward()
                    if shard_dim == channel_dim:
                        self.assertTrue(dist_x.grad.placements[0].is_replicate())
                        self.assertEqual(dist_x.grad.to_local(), x.grad)
                    else:
                        self.assertTrue(
                            dist_x.grad.placements[0].is_shard(dim=shard_dim)
                        )
                        self.assertEqual(dist_x.grad.full_tensor(), x.grad)
                    x.grad.zero_()

    @with_comms
    @skip_unless_torch_gpu
    def test_nll_loss_weighted_mean_with_even_target_counts(self):
        if self.world_size < 2:
            self.skipTest("requires at least 2 ranks")

        device_mesh = self.build_device_mesh()
        samples_per_rank = 2
        batch = self.world_size * samples_per_rank
        x = torch.zeros(batch, 2, device=self.device_type)
        target = torch.empty(batch, device=self.device_type, dtype=torch.long)

        for rank in range(self.world_size):
            start = rank * samples_per_rank
            cls = rank % 2
            loss = 2.0 if cls == 0 else 4.0
            target[start : start + samples_per_rank] = cls
            x[start : start + samples_per_rank, cls] = -loss

        weight = torch.tensor([1.0, 10.0], device=self.device_type)
        dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dist_target = distribute_tensor(target, device_mesh, [Replicate()])
        dist_weight = distribute_tensor(weight, device_mesh, [Replicate()])

        y = torch.nn.functional.nll_loss(
            x,
            target,
            weight=weight,
            reduction="mean",
        )
        dist_y = torch.nn.functional.nll_loss(
            dist_x,
            dist_target,
            weight=dist_weight,
            reduction="mean",
        )
        self.assertTrue(dist_y.placements[0].is_replicate())
        self.assertEqual(dist_y.to_local(), y)

    @with_comms
    def test_shard_math_ops(self):
        mesh_shape = (2, self.world_size // 2)
        mesh = DeviceMesh(
            self.device_type,
            torch.arange(self.world_size).reshape(*mesh_shape),
        )
        global_tensor = torch.ones(4, 4)
        double_shard_tensor = distribute_tensor(
            global_tensor, mesh, [Shard(0), Shard(0)]
        )
        fully_shard_tensor = distribute_tensor(
            global_tensor, mesh, [Shard(0), Shard(1)]
        )

        # for op in [torch.add, torch.sub, torch.mul, torch.div]:
        for op in [torch.add, torch.sub, torch.mul, torch.div]:
            expect_rs = op(global_tensor, 2)
            double_shard_full_tensor = op(double_shard_tensor, 2).full_tensor()
            self.assertEqual(double_shard_full_tensor, expect_rs)

            fully_shard_full_tensor = op(fully_shard_tensor, 2).full_tensor()
            self.assertEqual(fully_shard_full_tensor, expect_rs)

    @with_comms
    def test_layer_norm_fwd(self):
        device_mesh = self.build_device_mesh()

        # NLP example from pytorch docs
        # https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
        batch, sentence_length, embedding_dim = 20, 5, 10
        x = torch.rand(batch, sentence_length, embedding_dim, device=self.device_type)
        norm_shape_idx_list = list(range(x.ndim))
        shard_dims = [-1, 0, 1, 2]
        elementwise_affine_list = [False, True]

        # Test RMSNorm as well if running on an accelerator
        norm_types = [torch.nn.LayerNorm]
        if self.device_type != "cpu" and hasattr(torch.nn, "RMSNorm"):
            norm_types.append(torch.nn.RMSNorm)

        test_config_list = list(
            itertools.product(
                norm_types, shard_dims, norm_shape_idx_list, elementwise_affine_list
            )
        )

        # normalized shape is a torch.Size object
        for norm_type, shard_dim, norm_idx, elementwise_affine in test_config_list:
            normalized_shape = x.shape[norm_idx:]
            layer_norm = norm_type(
                normalized_shape,
                elementwise_affine=elementwise_affine,
                device=self.device_type,
            )
            layer_norm_local = copy.deepcopy(layer_norm).to(self.device_type)

            def _replicate_fn(name, module, device_mesh):
                for name, param in module.named_parameters():
                    # RMSNorm only has weight, LayerNorm has both weight and bias
                    if name in ["weight", "bias"]:
                        param_dist = torch.nn.Parameter(
                            distribute_tensor(param, device_mesh, [Replicate()])
                        )
                        module.register_parameter(name, param_dist)

            layer_norm_dist = distribute_module(layer_norm, device_mesh, _replicate_fn)

            x_local = x
            x_dist = distribute_tensor(x, device_mesh, [Shard(shard_dim)])

            y_local = layer_norm_local(x_local)
            # make sure that forward layer norm does not introduce extra collectives
            comm_mode = CommDebugMode()
            with comm_mode:
                y_dist = layer_norm_dist(x_dist)

            self.assertLessEqual(
                comm_mode.get_total_counts(),
                1,  # TODO: This should be 0!
                lambda msg: f"{msg}\ncomm count={comm_mode.get_total_counts()}, norm_type={norm_type.__name__}, "
                f"shard_dim={shard_dim}, norm_shape={normalized_shape}, elem_affine={elementwise_affine}",
            )

            from torch.distributed.tensor._dtensor_spec import TensorMeta

            dtensor_meta = y_dist._spec.tensor_meta
            if not isinstance(dtensor_meta, TensorMeta):
                raise AssertionError(f"Expected TensorMeta, got {type(dtensor_meta)}")
            # make sure the right shape in sharding prop
            self.assertEqual(y_local.shape, dtensor_meta.shape)
            self.assertEqual(y_local, y_dist.full_tensor())

    @with_comms
    def test_layer_norm_bwd(self):
        device_mesh = self.build_device_mesh()

        # NLP example from pytorch docs
        # https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html
        batch, sentence_length, embedding_dim = 20, 5, 10
        norm_shape_idx_list = list(range(3))
        shard_dims = [0, 1, 2]
        elementwise_affine_list = [False, True]

        # Test both LayerNorm and RMSNorm (if on an accelerator)
        norm_types = [torch.nn.LayerNorm]
        if self.device_type != "cpu" and hasattr(torch.nn, "RMSNorm"):
            norm_types.append(torch.nn.RMSNorm)

        test_config_list = list(
            itertools.product(
                norm_types, shard_dims, norm_shape_idx_list, elementwise_affine_list
            )
        )

        # normalized shape is a torch.Size object
        for norm_type, shard_dim, norm_idx, elementwise_affine in test_config_list:
            x = torch.rand(
                batch,
                sentence_length,
                embedding_dim,
                device=self.device_type,
                requires_grad=True,
            )
            normalized_shape = x.shape[norm_idx:]
            layer_norm = norm_type(
                normalized_shape,
                elementwise_affine=elementwise_affine,
                device=self.device_type,
            )
            layer_norm_local = copy.deepcopy(layer_norm).to(self.device_type)

            def _replicate_fn(name, module, device_mesh):
                for name, param in module.named_parameters():
                    if name in ["weight", "bias"]:
                        param_dist = torch.nn.Parameter(
                            distribute_tensor(param, device_mesh, [Replicate()])
                        )
                        module.register_parameter(name, param_dist)

            layer_norm_dist = distribute_module(layer_norm, device_mesh, _replicate_fn)

            if elementwise_affine:
                self.assertEqual(
                    layer_norm_local.weight, layer_norm_dist.weight.full_tensor()
                )
                # RMSNorm doesn't have bias
                if hasattr(layer_norm_local, "bias"):
                    self.assertEqual(
                        layer_norm_local.bias, layer_norm_dist.bias.full_tensor()
                    )

            x_local = x.detach().clone().requires_grad_(True)
            x_dist = distribute_tensor(x, device_mesh, [Shard(shard_dim)])
            self.assertEqual(x_local, x_dist.full_tensor())

            y_local = layer_norm_local(x_local)
            # make sure that backward layer norm does not introduce extra collectives
            comm_mode = CommDebugMode()
            with comm_mode:
                y_dist = layer_norm_dist(x_dist)
                y_dist.sum().backward()

            expected_fwd_comm = 0 if shard_dim < norm_idx else 1

            self.assertEqual(
                sum(comm_mode.comm_module_counts["Global"]["forward"].values()),
                expected_fwd_comm,
                lambda msg: f"{msg}\ncomm count={comm_mode.get_total_counts()}, norm_type={norm_type.__name__}, "
                f"shard_dim={shard_dim}, norm_shape={normalized_shape}, elem_affine={elementwise_affine}",
            )

            self.assertEqual(y_local, y_dist.full_tensor())

            # backward step
            y_local.sum().backward()

            expected_bwd_comm = 0 if shard_dim < norm_idx else 1

            self.assertEqual(
                sum(comm_mode.comm_module_counts["Global"]["backward"].values()),
                expected_bwd_comm,
                lambda msg: f"{msg}\ncomm count={comm_mode.get_total_counts()}, norm_type={norm_type.__name__}, "
                f"shard_dim={shard_dim}, norm_shape={normalized_shape}, elem_affine={elementwise_affine}",
            )

            if elementwise_affine:
                # if input is sharded on any outer dimension, the gradient of weight
                # and bias should be Partial
                dim_map = x_dist._spec.dim_map
                outer_dims = range(norm_idx)
                needs_reduction = any(dim_map[d] >= 0 for d in outer_dims)
                self.assertEqual(
                    is_tensor_partial(layer_norm_dist.weight.grad._spec),
                    needs_reduction,
                )
                # RMSNorm doesn't have bias
                if hasattr(layer_norm_dist, "bias"):
                    self.assertEqual(
                        is_tensor_partial(layer_norm_dist.bias.grad._spec),
                        needs_reduction,
                    )
                self.assertEqual(
                    layer_norm_local.weight.grad,
                    layer_norm_dist.weight.grad.full_tensor(),
                )
                # RMSNorm doesn't have bias
                if hasattr(layer_norm_local, "bias"):
                    self.assertEqual(
                        layer_norm_local.bias.grad,
                        layer_norm_dist.bias.grad.full_tensor(),
                    )

            self.assertEqual(x_local.grad, x_dist.grad.full_tensor())

    @with_comms
    def test_layer_norm_bwd_req_grad(self):
        device_mesh = self.build_device_mesh()
        batch, seq_len, embedding_dim, vocab_size = 8, 8, 10, 32

        # Test both LayerNorm and RMSNorm (if on an accelerator)
        norm_types = [torch.nn.LayerNorm]
        if self.device_type != "cpu" and hasattr(torch.nn, "RMSNorm"):
            norm_types.append(torch.nn.RMSNorm)

        # build our subtest configurations and filter out invalid ones
        class SubTest(NamedTuple):
            norm_type: type
            multidim_norm: bool
            elementwise_affine: bool
            emb_req_grad: bool
            ln_req_grad: bool
            out_req_grad: bool

        subtest_fails = {}

        def valid_filter(cfg):
            return not (cfg.ln_req_grad and not cfg.elementwise_affine) and any(cfg[3:])

        subtest_cfgs = list(
            filter(
                valid_filter,
                [
                    SubTest(norm_type, *cfg)
                    for norm_type in norm_types
                    for cfg in itertools.product(*(((False, True),) * 5))
                ],
            )
        )

        for subtest_cfg in subtest_cfgs:
            try:
                (
                    norm_type,
                    multidim_norm,
                    elementwise_affine,
                    emb_req_grad,
                    ln_req_grad,
                    out_req_grad,
                ) = subtest_cfg
                normalized_shape = (
                    (seq_len, embedding_dim) if multidim_norm else (embedding_dim,)
                )

                # configure our local and parallelized models for this subtest
                class LnTpBlock(torch.nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.preln_embeddings = torch.nn.Embedding(
                            vocab_size, embedding_dim
                        )
                        self.layer_norm = norm_type(
                            normalized_shape, elementwise_affine=elementwise_affine
                        )
                        self.postln_linear = torch.nn.Linear(
                            embedding_dim, embedding_dim
                        )

                    def forward(self, tokens):
                        h = self.preln_embeddings(tokens)
                        h = self.layer_norm(h)
                        output = self.postln_linear(h)
                        return output

                parallel_plan = {
                    "preln_embeddings": RowwiseParallel(
                        input_layouts=Replicate(), output_layouts=Shard(1)
                    ),
                    "layer_norm": SequenceParallel(),
                    "postln_linear": ColwiseParallel(
                        input_layouts=Shard(1),
                        output_layouts=Replicate(),
                    ),
                }

                model = LnTpBlock()
                model_local = copy.deepcopy(model).to(device=self.device_type)
                model_dist = parallelize_module(model, device_mesh, parallel_plan)
                req_grad_map = {
                    "preln_embeddings": emb_req_grad,
                    "postln_linear": out_req_grad,
                    "layer_norm": ln_req_grad,
                }

                # apply the relevant `requires_grad` mask for this subtest to both models
                for target_model in [model_local, model_dist]:
                    for n, p in target_model.named_parameters():
                        if not req_grad_map.get(n.rpartition(".")[0], False):
                            p.requires_grad_(False)
                            if p.requires_grad:
                                raise AssertionError(
                                    f"Expected requires_grad to be False for {n}"
                                )
                        else:
                            if not p.requires_grad:
                                raise AssertionError(
                                    f"Expected requires_grad to be True for {n}"
                                )

                # forward step for both local and distributed models
                x = torch.randint(vocab_size, (batch, seq_len), device=self.device_type)
                x_local = x.detach().clone()
                output_local = model_local(x_local)

                with CommDebugMode() as comm_mode:
                    output_dist = model_dist(x)

                output_dist_cmp = (
                    output_dist.full_tensor()
                    if isinstance(output_dist, DTensor)
                    else output_dist
                )
                self.assertEqual(output_local, output_dist_cmp)

                # all requires_grad patterns should have the same forward comm counts
                expected_fwd_comm = {
                    funcol.reduce_scatter_tensor: 1,
                    funcol.all_gather_into_tensor: 2,
                }
                self.assertDictEqual(
                    comm_mode.comm_module_counts["Global"]["forward"], expected_fwd_comm
                )

                # backward step
                output_local.sum().backward()

                with CommDebugMode() as comm_mode:
                    output_dist.sum().backward()

                # ensure gradients (and parameters) remain equal between local and distributed models
                self._check_module(model_local, model_dist, check_grad=True)

                # different requires_grad patterns will have different bwd comm counts
                if out_req_grad and not any((emb_req_grad, ln_req_grad)):
                    expected_bwd_comm = {}
                elif ln_req_grad and not any((emb_req_grad, multidim_norm)):
                    expected_bwd_comm = {funcol.reduce_scatter_tensor: 1}
                elif multidim_norm:
                    expected_bwd_comm = {funcol.all_reduce: 1}
                    expected_bwd_comm[funcol.all_gather_into_tensor] = (
                        2 if emb_req_grad else 1
                    )
                else:
                    expected_bwd_comm = {
                        funcol.reduce_scatter_tensor: 1,
                        funcol.all_gather_into_tensor: 1,
                    }

                self.assertDictEqual(
                    comm_mode.comm_module_counts["Global"]["backward"],
                    expected_bwd_comm,
                )
                output_dist_cmp = (
                    output_dist.full_tensor()
                    if isinstance(output_dist, DTensor)
                    else output_dist
                )
                self.assertEqual(output_local, output_dist_cmp)

            except Exception as e:
                subtest_fails[subtest_cfg] = e
        # if any subtest fails, provide the failed subtests and report the overall failure
        if subtest_fails:
            raise AssertionError(
                f"{len(subtest_fails)}/{len(subtest_cfgs)} subtests failed: {pformat(subtest_fails)}"
            )

    @with_comms
    def test_topk(self):
        device_mesh = self.build_device_mesh()
        placement_combs = [Shard(0), Shard(1), Shard(2), Replicate()]

        comm_mode = CommDebugMode()

        tensor = torch.randn(12, 8, 8, requires_grad=True)
        global_topk = tensor.topk(3, dim=0)

        for placement in placement_combs:
            dtensor = distribute_tensor(tensor, device_mesh, (placement,))
            with comm_mode:
                out_dt = dtensor.topk(3, dim=0)
            if placement.is_shard(0):
                self.assertEqual(comm_mode.get_total_counts(), 1)
                self.assertEqual(
                    comm_mode.get_comm_counts()[funcol.all_gather_into_tensor],
                    1,
                )
            out_full_values = out_dt.values.full_tensor()
            self.assertEqual(global_topk.values, out_full_values)

    @with_comms
    def test_topk_backward(self):
        device_mesh = self.build_device_mesh()
        # Test backward for topk with various shard_dim / topk_dim combinations.
        # The fix in value_selecting_reduction_backward ensures that the zeros
        # tensor created during backward is properly dispatched through DTensor
        # (using new_zeros instead of at::zeros).
        topk_dims = [0, 1, -1]
        shard_dims = [0, 1, 2]
        for topk_dim, shard_dim in itertools.product(topk_dims, shard_dims):
            # Reference: plain (non-distributed) backward
            x = torch.randn(12, 8, 8, device=self.device_type, requires_grad=True)
            ref_topk = x.topk(3, dim=topk_dim)
            ref_topk.values.sum().backward()

            # Distributed backward
            dist_x = distribute_tensor(
                x.detach().clone().requires_grad_(True),
                device_mesh,
                [Shard(shard_dim)],
            )
            dist_topk = dist_x.topk(3, dim=topk_dim)
            dist_topk.values.sum().backward()

            # Verify gradient exists, has the right placement, and matches
            self.assertIsNotNone(
                dist_x.grad,
                msg=lambda msg: f"{msg}\ntopk_dim={topk_dim}, shard_dim={shard_dim}",
            )
            self.assertEqual(
                dist_x.grad.full_tensor(),
                x.grad,
                msg=lambda msg: f"{msg}\ntopk_dim={topk_dim}, shard_dim={shard_dim}",
            )
            x.grad.zero_()

    @with_comms
    def test_shard0_svd(self):
        device_mesh = self.build_device_mesh()
        torch.manual_seed(42)
        replicated_x = torch.randn((8, 8), device=self.device_type)
        sharded_x = distribute_tensor(replicated_x, device_mesh, (Shard(0),))
        with CommDebugMode() as comm_mode:
            U, S, V = torch.linalg.svd(sharded_x, full_matrices=False)
        ref_U, ref_S, ref_V = torch.linalg.svd(replicated_x, full_matrices=False)
        self.assertEqual(U.to_local(), ref_U)
        self.assertEqual(S.to_local(), ref_S)
        self.assertEqual(V.to_local(), ref_V)
        comm_counts = comm_mode.get_comm_counts()
        self.assertEqual(len(comm_counts), 1)
        self.assertEqual(comm_counts[funcol.all_gather_into_tensor], 1)

    def _pinv_inputs(self, batch):
        # Matrices with singular values [3, 2, 1, 0.5, 0.05], and per-matrix
        # tolerances that cut a different number of them in each batch entry.
        torch.manual_seed(0)
        q1, _ = torch.linalg.qr(torch.randn(batch, 5, 5, device=self.device_type))
        q2, _ = torch.linalg.qr(torch.randn(batch, 5, 5, device=self.device_type))
        s = torch.tensor([3.0, 2.0, 1.0, 0.5, 0.05], device=self.device_type)
        A = (q1 * s) @ q2.mT
        tols = {
            "atol": torch.linspace(0.0, 1.5, batch, device=self.device_type),
            "rtol": torch.linspace(0.0, 0.5, batch, device=self.device_type),
        }
        return A, tols

    @with_comms
    def test_linalg_pinv_batched_tolerance(self):
        # atol/rtol broadcast against A's batch dims, so they shard along with it.
        mesh = self.build_device_mesh()
        A, tols = self._pinv_inputs(2 * self.world_size)
        for name, tol in tols.items():
            # The second case takes its output batch dim from the tolerance alone.
            for a, a_placement in ((A, Shard(0)), (A[0], Replicate())):
                ref = torch.linalg.pinv(a, **{name: tol})
                da = distribute_tensor(a, mesh, [a_placement])
                dtol = distribute_tensor(tol, mesh, [Shard(0)])
                with CommDebugMode() as comm_mode:
                    out = torch.linalg.pinv(da, **{name: dtol})
                self.assertEqual(comm_mode.get_total_counts(), 0)
                self.assertEqual(out.placements, (Shard(0),))
                self.assertEqual(out.full_tensor(), ref)

    @with_comms
    def test_linalg_pinv_redistributes_tolerance(self):
        # atol/rtol are keyword-only inputs: they must be redistributed to the
        # placements the strategy picks, like positional args.
        mesh = self.build_device_mesh()
        A, tols = self._pinv_inputs(2 * self.world_size)

        def partial(t):
            # The pieces sum to t, but each one alone gives a different cutoff.
            local = map_local_for_rank(
                self.rank,
                lambda r: t / self.world_size + (r - (self.world_size - 1) / 2),
            )
            return DTensor.from_local(local, mesh, [Partial()], run_check=False)

        def replicate(t):
            return distribute_tensor(t, mesh, [Replicate()])

        for name, tol in tols.items():
            scalar = tol[len(tol) // 2]
            cases = [
                (A[0], Replicate(), scalar, partial),
                (A, Shard(0), scalar, partial),
                (A, Shard(0), tol, partial),
                (A, Shard(0), tol, replicate),
            ]
            for a, a_placement, t, make_tol in cases:
                ref = torch.linalg.pinv(a, **{name: t})
                da = distribute_tensor(a, mesh, [a_placement])
                # The second call hits the sharding cache, which skips building
                # the full OpSchema.
                for _ in range(2):
                    out = torch.linalg.pinv(da, **{name: make_tol(t)})
                    self.assertEqual(out.placements, (a_placement,))
                    self.assertEqual(out.full_tensor(), ref)

    @with_comms
    def test_vector_norm(self):
        device_mesh = self.build_device_mesh()

        grad = torch.randn(12, 8)

        sharded_grad = distribute_tensor(grad, device_mesh, [Shard(0)])

        # non-sharded op
        out = torch.ops.aten.linalg_vector_norm(grad, 2)

        # sharded op
        sharded_out = torch.ops.aten.linalg_vector_norm(sharded_grad, 2)

        self.assertEqual(sharded_out.full_tensor(), out)

    @with_comms
    def test_vector_norm_partial(self):
        device_mesh = self.build_device_mesh()

        all_ranks = list(range(self.world_size))

        local_grad = map_local_for_rank(
            self.rank, lambda rank: torch.tensor([rank, 1], dtype=torch.float32)
        )
        full_grad = torch.tensor([sum(all_ranks), self.world_size], dtype=torch.float32)

        partial_grad = DTensor.from_local(local_grad, device_mesh, [Partial()])

        # full result
        out = torch.ops.aten.linalg_vector_norm(full_grad, 2)

        # partial result
        partial_out = torch.ops.aten.linalg_vector_norm(partial_grad, 2)
        self.assertEqual(partial_out.full_tensor(), out)

    @with_comms
    def test_vector_norm_low_precision(self):
        # A shard norm of 256 squares past the fp16 max of 65504, so the
        # partial norm must be reduced in fp32 and cast back.
        device_mesh = self.build_device_mesh()
        n = 2 * self.world_size
        inputs = {
            "one 256": lambda dtype: torch.tensor(
                [256.0] + [0.0] * (n - 1), dtype=dtype
            ),
            "all 200": lambda dtype: torch.full((n,), 200.0, dtype=dtype),
        }
        for dtype in (torch.float16, torch.bfloat16):
            for name, make in inputs.items():
                with self.subTest(dtype=dtype, input=name):
                    grad = make(dtype)
                    out = torch.linalg.vector_norm(grad)
                    dgrad = distribute_tensor(grad, device_mesh, [Shard(0)])
                    with DebugMode(record_torchfunction=False) as debug_mode:
                        sharded_out = torch.linalg.vector_norm(dgrad)
                        full_out = sharded_out.full_tensor()
                    self.assertIn(
                        "_c10d_functional::all_reduce(t: f32[]",
                        debug_mode.debug_string(),
                    )
                    self.assertEqual(sharded_out.dtype, dtype)
                    self.assertEqual(full_out, out)

                    # clip_grad_norm_ must clip like one device, not zero the grad.
                    ref = torch.nn.Parameter(torch.zeros_like(grad))
                    ref.grad = grad.clone()
                    torch.nn.utils.clip_grad_norm_([ref], max_norm=1.0)
                    param = torch.nn.Parameter(
                        distribute_tensor(
                            torch.zeros_like(grad), device_mesh, [Shard(0)]
                        )
                    )
                    param.grad = distribute_tensor(grad, device_mesh, [Shard(0)])
                    torch.nn.utils.clip_grad_norm_([param], max_norm=1.0)
                    self.assertEqual(param.grad.full_tensor(), ref.grad)

    @with_comms
    def test_foreach_norm(self):
        device_mesh = self.build_device_mesh()

        # dtype is _foreach_norm.Scalar's third argument: (self, ord, dtype).
        for input_dtype, dtype in (
            (torch.float32, None),
            (torch.bfloat16, torch.float32),
        ):
            with self.subTest(input_dtype=input_dtype, dtype=dtype):
                grad0 = torch.randn(12, 8, dtype=input_dtype)
                grad1 = torch.randn(8, 8, dtype=input_dtype)

                sharded_grad0 = distribute_tensor(grad0, device_mesh, [Shard(0)])
                sharded_grad1 = distribute_tensor(grad1, device_mesh, [Shard(0)])

                # non-sharded op
                out = torch.ops.aten._foreach_norm([grad0, grad1], 2, dtype=dtype)

                # sharded op
                sharded_out = torch.ops.aten._foreach_norm(
                    [sharded_grad0, sharded_grad1], 2, dtype=dtype
                )

                for o, so in zip(out, sharded_out):
                    self.assertEqual(so.dtype, o.dtype)
                    self.assertEqual(so.full_tensor(), o)

    @with_comms
    def test_foreach_max_sharded(self):
        device_mesh = self.build_device_mesh()

        torch.manual_seed(42)
        tensors = [
            torch.randn(12, 8, device=self.device_type),
            torch.randn(8, 8, device=self.device_type),
        ]
        sharded_tensors = [
            distribute_tensor(tensor, device_mesh, [Shard(0)]) for tensor in tensors
        ]

        expected = torch._foreach_max(tensors)
        actual = torch._foreach_max(sharded_tensors)

        for expected_max, actual_max in zip(expected, actual):
            self.assertEqual(actual_max.placements, (Partial("max"),))
            self.assertEqual(actual_max.full_tensor(), expected_max)

    @with_comms
    def test_foreach_norm_partial(self):
        device_mesh = self.build_device_mesh()

        all_ranks = list(range(self.world_size))

        local_grad0 = map_local_for_rank(
            self.rank, lambda rank: torch.tensor([rank, 1], dtype=torch.float32)
        )
        local_grad1 = map_local_for_rank(
            self.rank, lambda rank: torch.tensor([rank + 1, 2], dtype=torch.float32)
        )

        grad0 = torch.tensor([sum(all_ranks), self.world_size], dtype=torch.float32)
        grad1 = torch.tensor(
            [sum(all_ranks) + self.world_size, 2 * self.world_size], dtype=torch.float32
        )

        partial_grad0 = DTensor.from_local(local_grad0, device_mesh, [Partial()])
        partial_grad1 = DTensor.from_local(local_grad1, device_mesh, [Partial()])

        # full result
        out = torch.ops.aten._foreach_norm([grad0, grad1], 2)

        # partial result
        partial_out = torch.ops.aten._foreach_norm([partial_grad0, partial_grad1], 2)

        for o, po in zip(out, partial_out):
            self.assertEqual(po.full_tensor(), o)

    @with_comms
    def test_powsum_sharded(self):
        """Test that linalg__powsum produces Partial(sum) placement for sharded input."""
        device_mesh = self.build_device_mesh()

        torch.manual_seed(42)
        grad = torch.randn(12, 8)
        sharded_grad = distribute_tensor(grad, device_mesh, [Shard(0)])

        # Test multiple ord values to validate output placements
        for ord in [1, 2, 3]:
            # powsum computes sum(|x|^ord) without the root
            sharded_out = torch.ops.aten.linalg__powsum(sharded_grad, ord)

            # The placement should be Partial("sum")
            self.assertEqual(sharded_out.placements, (Partial("sum"),))

            # Expected: sum(|x|^ord) over all elements
            expected = (grad.abs() ** ord).sum()
            self.assertEqual(sharded_out.full_tensor(), expected)

    @with_comms
    def test_vector_norm_special_norms_placement(self):
        """Test that inf/-inf/0/1 norms produce correct Partial placements."""
        device_mesh = self.build_device_mesh()

        torch.manual_seed(42)
        grad = torch.randn(12, 8).abs() + 0.1  # Ensure positive for proper test
        sharded_grad = distribute_tensor(grad, device_mesh, [Shard(0)])

        # Test inf norm -> Partial("max")
        out_inf = torch.ops.aten.linalg_vector_norm(sharded_grad, float("inf"))
        self.assertEqual(out_inf.full_tensor(), grad.max())
        self.assertTrue(out_inf.placements[0].is_partial())
        self.assertEqual(out_inf.placements[0].reduce_op, "max")

        # Test -inf norm -> Partial("min")
        out_neginf = torch.ops.aten.linalg_vector_norm(sharded_grad, float("-inf"))
        self.assertEqual(out_neginf.full_tensor(), grad.min())
        self.assertTrue(out_neginf.placements[0].is_partial())
        self.assertEqual(out_neginf.placements[0].reduce_op, "min")

        # Test 1-norm -> Partial("sum")
        out_1 = torch.ops.aten.linalg_vector_norm(sharded_grad, 1)
        self.assertEqual(out_1.full_tensor(), grad.abs().sum())
        self.assertTrue(out_1.placements[0].is_partial())
        self.assertEqual(out_1.placements[0].reduce_op, "sum")

        # Test 0-norm -> Partial("sum")
        out_0 = torch.ops.aten.linalg_vector_norm(sharded_grad, 0)
        self.assertEqual(out_0.full_tensor(), (grad != 0).sum().float())
        self.assertTrue(out_0.placements[0].is_partial())
        self.assertEqual(out_0.placements[0].reduce_op, "sum")

    @with_comms
    def test_inf_norm_of_pending_partial(self):
        # inf/-inf norms reduce a pending Partial("max"/"min") input first: abs
        # is not monotone, so norms of the local values can disagree with the
        # norm of the reduced input. E.g. Partial("max") with local values
        # [-9, 1] on rank 0 and [1, 2] on the other ranks: the input is [1, 2]
        # and its inf-norm is 2, but max(norm([-9, 1]), norm([1, 2])) = 9.
        device_mesh = self.build_device_mesh()
        inf = float("inf")
        rows = torch.tensor([[1.0, 2.0]], device=self.device_type).repeat(
            self.world_size, 1
        )
        rows[0] = torch.tensor([-9.0, 1.0])
        # Local value on rank r is rows[r]
        partial_max = distribute_tensor(rows, device_mesh, [Shard(0)]).amax(0)
        self.assertEqual(partial_max.placements, (Partial("max"),))
        full_max = partial_max.full_tensor()
        self.assertEqual(
            torch.linalg.vector_norm(partial_max, inf).full_tensor(),
            torch.linalg.vector_norm(full_max, inf),
        )
        self.assertEqual(
            torch._foreach_norm([partial_max], inf)[0].full_tensor(),
            torch._foreach_norm([full_max], inf)[0],
        )

        # Partial("min") of [-9, 4] and [1, 2]: the input is [-9, 2] and its
        # -inf-norm is 2, but min(norm([-9, 4]), norm([1, 2])) = 1.
        rows[0] = torch.tensor([-9.0, 4.0])
        partial_min = distribute_tensor(rows, device_mesh, [Shard(0)]).amin(0)
        self.assertEqual(partial_min.placements, (Partial("min"),))
        self.assertEqual(
            torch.linalg.vector_norm(partial_min, -inf).full_tensor(),
            torch.linalg.vector_norm(partial_min.full_tensor(), -inf),
        )

    @with_comms
    @parametrize("ord", [-1, -2.5, float("-inf"), float("inf")])
    def test_norm_without_identity_empty_shard(self, ord):
        # The norm kernels raise on an empty reduced dim for ord = inf and every
        # negative ord: these norms have no identity. Shard splits like
        # torch.chunk, so 2 * world_size - 2 rows leave the last rank none (6
        # rows on 4 ranks are split 2, 2, 2, 0). Such shards are gathered
        # first, while a reduction over the other dim stays sharded.
        device_mesh = self.build_device_mesh()
        ws = self.world_size
        torch.manual_seed(0)
        x = torch.randn(2 * ws - 2 if ws > 2 else 1, 5, device=self.device_type)
        dx = distribute_tensor(x, device_mesh, [Shard(0)])
        norms = [
            lambda t: torch.linalg.vector_norm(t, ord),
            lambda t: torch.linalg.vector_norm(t, ord, dim=0),
            lambda t: torch.linalg.norm(t, ord, dim=0),
            lambda t: torch.norm(t, ord),
            lambda t: torch._foreach_norm([t], ord)[0],
        ]
        for fn in norms:
            self.assertEqual(fn(dx).full_tensor(), fn(x))
        out = torch.linalg.vector_norm(dx, ord, dim=1)
        self.assertEqual(out.placements, (Shard(0),))
        self.assertEqual(out.full_tensor(), torch.linalg.vector_norm(x, ord, dim=1))

        # Uneven but non-empty shards keep the sharded strategy.
        y = torch.randn(2 * ws - 1, 5, device=self.device_type)
        dy = distribute_tensor(y, device_mesh, [Shard(0)])
        with CommDebugMode() as comm_mode:
            out = torch.linalg.vector_norm(dy, ord)
        self.assertTrue(out.placements[0].is_partial())
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(out.full_tensor(), torch.linalg.vector_norm(y, ord))

    @with_comms
    def test_foreach_powsum_sharded(self):
        """Test that _foreach_powsum produces correct values and placements for sharded input."""
        device_mesh = self.build_device_mesh()

        torch.manual_seed(42)
        grad0 = torch.randn(12, 8)
        grad1 = torch.randn(8, 8)

        sharded_grad0 = distribute_tensor(grad0, device_mesh, [Shard(0)])
        sharded_grad1 = distribute_tensor(grad1, device_mesh, [Shard(0)])

        # Test multiple ord values to validate output placements
        for ord in [1, 2, 3]:
            sharded_out = torch.ops.aten._foreach_powsum(
                [sharded_grad0, sharded_grad1], ord
            )

            # Output should be Partial("sum") since powsum computes sum(|x|^ord)
            self.assertEqual(sharded_out[0].placements, (Partial("sum"),))
            self.assertEqual(sharded_out[1].placements, (Partial("sum"),))

            # Check values: sum(|x|^ord) for each tensor
            expected0 = (grad0.abs() ** ord).sum()
            expected1 = (grad1.abs() ** ord).sum()

            self.assertEqual(sharded_out[0].full_tensor(), expected0)
            self.assertEqual(sharded_out[1].full_tensor(), expected1)

        # dtype sits where linalg__powsum has dim: _foreach_powsum.Scalar is (self, ord, dtype).
        low = [grad0.bfloat16(), grad1.bfloat16()]
        sharded_low = [distribute_tensor(t, device_mesh, [Shard(0)]) for t in low]
        out = torch.ops.aten._foreach_powsum(low, 2, dtype=torch.float32)
        sharded_out = torch.ops.aten._foreach_powsum(
            sharded_low, 2, dtype=torch.float32
        )
        for o, so in zip(out, sharded_out):
            self.assertEqual(so.placements, (Partial("sum"),))
            self.assertEqual(so.dtype, o.dtype)
            self.assertEqual(so.full_tensor(), o)

    @with_comms
    @parametrize("p", [1, 2, 3])
    def test_powsum_of_pending_partial(self, p):
        # |x|^p is not additive, pending Partial("sum") must be reduced first.
        device_mesh = self.build_device_mesh()
        rows = torch.zeros(self.world_size, 4, device=self.device_type)
        rows[0] = torch.tensor([1.0, -2.0, 3.0, 0.5])
        rows[1] = torch.tensor([-1.0, 4.0, -3.0, 2.0])
        # Local value on rank r is rows[r]
        partial = distribute_tensor(rows, device_mesh, [Shard(0)]).sum(0)
        self.assertEqual(partial.placements, (Partial("sum"),))
        full = partial.full_tensor()

        got = torch.ops.aten.linalg__powsum(partial, p)
        want = torch.ops.aten.linalg__powsum(full, p)
        self.assertEqual(got.full_tensor(), want)
        got = torch.ops.aten._foreach_powsum([partial], p)[0]
        want = torch.ops.aten._foreach_powsum([full], p)[0]
        self.assertEqual(got.full_tensor(), want)

    @with_comms
    def test_foreach_norm_different_mesh(self):
        mesh_shape = (2, self.world_size // 2)
        mesh_2d = init_device_mesh(
            self.device_type, mesh_shape, mesh_dim_names=("x", "y")
        )

        mesh_x = mesh_2d["x"]
        mesh_y = mesh_2d["y"]

        torch.manual_seed(0)

        grad0 = torch.randn(12, 8)
        grad1 = torch.randn(8, 8)

        replica_grad0 = DTensor.from_local(grad0, mesh_x, [Replicate()])
        replica_grad1 = DTensor.from_local(grad1, mesh_y, [Replicate()])

        # could run sharded op without error
        out_tuple = torch.ops.aten._foreach_norm([replica_grad0, replica_grad1], 2)

        grad0_norm = out_tuple[0]
        grad1_norm = out_tuple[1]
        self.assertEqual(grad0_norm.device_mesh, mesh_x)
        self.assertEqual(grad1_norm.device_mesh, mesh_y)

    @with_comms
    def test_norm_0_on_psum(self):
        # L0 norm on P(sum) should not propagate -> P(sum), should replicate
        device_mesh = self.build_device_mesh()
        t = torch.tensor([0, 1, 0, 3, 0, 5], device=self.device_type).float()
        dt = distribute_tensor(t, device_mesh, [Partial()])
        out = torch.ops.aten.linalg_vector_norm(dt, 0)
        self.assertEqual(out.full_tensor().item(), 3.0)
        self.assertEqual(out.placements, (Replicate(),))

    @with_comms
    def test_max_min_dim_sharded(self):
        """max.dim/min.dim on sharded tensors produce correct values and indices."""
        device_mesh = self.build_device_mesh()
        t = torch.randn(128, 64, device=self.device_type)

        for op in [torch.max, torch.min]:
            expected_vals, expected_idx = op(t, dim=1)

            # Shard on non-reduction dim: should work directly
            dt = distribute_tensor(t, device_mesh, [Shard(0)])
            dt_vals, dt_idx = op(dt, dim=1)
            self.assertEqual(dt_vals.full_tensor(), expected_vals)
            self.assertEqual(dt_idx.full_tensor(), expected_idx)

            # Shard on reduction dim: forces redistribute to Replicate
            dt = distribute_tensor(t, device_mesh, [Shard(1)])
            dt_vals, dt_idx = op(dt, dim=1)
            self.assertEqual(dt_vals.full_tensor(), expected_vals)
            self.assertEqual(dt_idx.full_tensor(), expected_idx)

            # Partial input: forces redistribute to Replicate
            dt = distribute_tensor(t, device_mesh, [Partial()])
            dt_vals, dt_idx = op(dt, dim=1)
            self.assertEqual(dt_vals.full_tensor(), expected_vals)
            self.assertEqual(dt_idx.full_tensor(), expected_idx)

    @with_comms
    @skip_if_lt_x_gpu(4)
    def test_foreach_add_different_mesh(self):
        mesh_shape = (2, self.world_size // 2)
        mesh_2d = init_device_mesh(
            self.device_type, mesh_shape, mesh_dim_names=("x", "y")
        )

        mesh_x = mesh_2d["x"]
        mesh_y = mesh_2d["y"]

        inp00 = torch.ones(4, 8) * 2
        inp01 = torch.ones(8, 8) * 3
        inp10 = torch.ones(4, 8) * 4
        inp11 = torch.ones(8, 8) * 3

        replica_inp00 = DTensor.from_local(inp00, mesh_x, [Shard(0)])
        replica_inp01 = DTensor.from_local(inp01, mesh_x, [Replicate()])
        replica_inp10 = DTensor.from_local(inp10, mesh_y, [Shard(0)])
        replica_inp11 = DTensor.from_local(inp11, mesh_y, [Replicate()])

        # zipped foreach, could run sharded op without error
        out_tuple = torch.ops.aten._foreach_add(
            [replica_inp00, replica_inp10], [replica_inp01, replica_inp11]
        )

        out0, out1 = out_tuple
        self.assertEqual(out0.device_mesh, mesh_x)
        self.assertEqual(out1.device_mesh, mesh_y)

        with self.assertRaisesRegex(RuntimeError, "Sharding propagation failed"):
            torch.ops.aten._foreach_add(
                [replica_inp00, replica_inp01], [replica_inp10, replica_inp11]
            )

    @with_comms
    def test_foreach_compose(self):
        """Test composing multiple foreach operations."""
        device_mesh = self.build_device_mesh()
        local_shards = tuple(torch.randn(4, 8) for _ in range(3))
        dt_inputs = tuple(
            distribute_tensor(shard, device_mesh, [Shard(0)]) for shard in local_shards
        )
        dt_abs = torch._foreach_abs(dt_inputs)
        dt_max = torch._foreach_max(dt_abs)

        abs = torch._foreach_abs(local_shards)
        expected_max = torch._foreach_max(abs)

        for max_val, expected in zip(dt_max, expected_max):
            self.assertEqual(max_val.full_tensor(), expected)

    @with_comms
    def test_linalg_eigh(self):
        A = torch.randn(2, 2, dtype=torch.float64)
        mesh = self.build_device_mesh()
        dtensor_A = distribute_tensor(A, device_mesh=mesh, placements=[Replicate()])
        dtensor_A = dtensor_A + dtensor_A.mT
        dtensor_L, dtensor_Q = torch.linalg.eigh(dtensor_A)

        # TODO: we need to convert A, L, Q to local because we don't have a
        # sharding strategy registered for aten.dist.default yet.
        local_A, local_L, local_Q = (
            dtensor_A.to_local(),
            dtensor_L.to_local(),
            dtensor_Q.to_local(),
        )
        distance = torch.dist(local_Q @ torch.diag(local_L) @ local_Q.mT, local_A)
        self.assertEqual(distance.item(), 0.0)

    @with_comms
    def test_upsampling(self):
        input = torch.arange(1, 5, dtype=torch.float32).view(1, 1, 2, 2)
        mesh = self.build_device_mesh()
        input_dtensor = distribute_tensor(
            input, device_mesh=mesh, placements=[Shard(0)]
        )

        upsample_m = [
            torch.nn.UpsamplingBilinear2d(scale_factor=2),
            torch.nn.UpsamplingNearest2d(scale_factor=2),
            torch.nn.Upsample(scale_factor=2, mode="bicubic"),
        ]
        for m in upsample_m:
            result = m(input)
            dtensor_result = m(input_dtensor)
            self.assertEqual(result, dtensor_result.full_tensor())

    @with_comms
    def test_cumsum(self):
        mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        inp = torch.rand(3, 5, device=self.device_type)

        shard_dim = 0
        input_dtensor = distribute_tensor(
            inp, device_mesh=mesh, placements=[Shard(shard_dim)]
        )

        cumsum_dims = [0, 1]
        for dim in cumsum_dims:
            output = torch.cumsum(inp, dim=dim)
            with comm_mode:
                output_dtensor = torch.cumsum(input_dtensor, dim=dim)
                if dim == shard_dim:
                    self.assertEqual(comm_mode.get_total_counts(), 1)
                    self.assertEqual(
                        comm_mode.get_comm_counts()[funcol.all_gather_into_tensor],
                        1,
                    )
                    self.assertTrue(output_dtensor.placements[0].is_replicate())
                else:
                    self.assertEqual(comm_mode.get_total_counts(), 0)
                    self.assertTrue(output_dtensor.placements[0].is_shard(shard_dim))
                self.assertEqual(output_dtensor.full_tensor(), output)

    @with_comms
    def test_scan_ops(self):
        mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        inp = torch.rand(3, 5, device=self.device_type)

        shard_dim = 0
        input_dtensor = distribute_tensor(
            inp, device_mesh=mesh, placements=[Shard(shard_dim)]
        )

        for op in [torch.cumprod, torch.logcumsumexp]:
            for dim in [0, 1]:
                output = op(inp, dim=dim)
                with comm_mode:
                    output_dtensor = op(input_dtensor, dim=dim)
                if dim == shard_dim:
                    self.assertTrue(output_dtensor.placements[0].is_replicate())
                else:
                    self.assertTrue(output_dtensor.placements[0].is_shard(shard_dim))
                self.assertEqual(output_dtensor.full_tensor(), output)

    @with_comms
    def test_scan_ops_backward(self):
        device_mesh = self.build_device_mesh()

        for op, placements in itertools.product(
            [torch.cumprod, torch.logcumsumexp],
            [[Shard(0)], [Shard(1)], [Replicate()]],
        ):
            for dim in [0, 1]:
                has_zero_cases = [False, True] if op is torch.cumprod else [False]
                for has_zero in has_zero_cases:
                    with self.subTest(
                        op=op.__name__,
                        placements=placements,
                        dim=dim,
                        has_zero=has_zero,
                    ):
                        x = torch.rand(12, 8, device=self.device_type).add_(0.1)
                        if has_zero:
                            x.select(dim, x.size(dim) // 2).zero_()
                        x.requires_grad_()
                        ref_out = op(x, dim=dim)
                        ref_out.sum().backward()

                        dist_x = distribute_tensor(
                            x.detach().clone().requires_grad_(True),
                            device_mesh,
                            placements,
                        )
                        dist_out = op(dist_x, dim=dim)
                        dist_out.sum().backward()

                        self.assertEqual(dist_out.full_tensor(), ref_out)
                        self.assertEqual(dist_x.grad.full_tensor(), x.grad)

    @with_comms
    def test_cumprod_backward_higher_order(self):
        device_mesh = self.build_device_mesh()
        dim = 0
        x = torch.rand(4, 3, device=self.device_type).add_(0.1)
        x.select(dim, x.size(dim) // 2).zero_()
        x.requires_grad_()

        ref_out = torch.cumprod(x, dim=dim)
        ref_grad = torch.autograd.grad(ref_out.sum(), x, create_graph=True)[0]
        ref_grad.sum().backward()

        dist_x = distribute_tensor(
            x.detach().clone().requires_grad_(True),
            device_mesh,
            [Shard(0)],
        )
        dist_out = torch.cumprod(dist_x, dim=dim)
        dist_grad = torch.autograd.grad(dist_out.sum(), dist_x, create_graph=True)[0]
        dist_grad.full_tensor().sum().backward()

        self.assertEqual(dist_out.full_tensor(), ref_out)
        self.assertEqual(dist_grad.full_tensor(), ref_grad)
        self.assertEqual(dist_x.grad.full_tensor(), x.grad)

    @with_comms
    def test_masked_cumprod_backward(self):
        device_mesh = self.build_device_mesh()
        row_idx = torch.arange(12, device=self.device_type).unsqueeze(1)
        col_idx = torch.arange(8, device=self.device_type).unsqueeze(0)
        mask = (row_idx + col_idx) % 2 == 0

        for placements, dim in itertools.product(
            [[Shard(0)], [Shard(1)], [Replicate()]],
            [0, 1],
        ):
            with self.subTest(placements=placements, dim=dim):
                x = torch.rand(12, 8, device=self.device_type).add_(0.1)
                x.requires_grad_()
                ref_out = torch.masked.cumprod(x, mask=mask, dim=dim)
                ref_out.sum().backward()

                dist_x = distribute_tensor(
                    x.detach().clone().requires_grad_(True),
                    device_mesh,
                    placements,
                )
                dist_mask = distribute_tensor(mask, device_mesh, [Replicate()])
                dist_out = torch.masked.cumprod(dist_x, mask=dist_mask, dim=dim)
                dist_out.sum().backward()

                self.assertEqual(dist_out.full_tensor(), ref_out)
                self.assertEqual(dist_x.grad.full_tensor(), x.grad)

    @with_comms
    def test_scan_ops_with_indices(self):
        mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        inp = torch.rand(12, 8, device=self.device_type)

        shard_dim = 0
        input_dtensor = distribute_tensor(
            inp, device_mesh=mesh, placements=[Shard(shard_dim)]
        )

        for op in [torch.cummax, torch.cummin]:
            for dim in [0, 1]:
                values, indices = op(inp, dim=dim)
                with comm_mode:
                    dt_values, dt_indices = op(input_dtensor, dim=dim)
                if dim == shard_dim:
                    self.assertTrue(dt_values.placements[0].is_replicate())
                else:
                    self.assertTrue(dt_values.placements[0].is_shard(shard_dim))
                self.assertEqual(dt_values.full_tensor(), values)

    @with_comms
    def test_scan_ops_with_indices_backward(self):
        device_mesh = self.build_device_mesh()

        for op, placements in itertools.product(
            [torch.cummax, torch.cummin],
            [[Shard(0)], [Shard(1)], [Replicate()]],
        ):
            for dim in [0, 1]:
                with self.subTest(op=op.__name__, placements=placements, dim=dim):
                    x = torch.randn(12, 8, device=self.device_type, requires_grad=True)
                    ref_values, ref_indices = op(x, dim=dim)
                    ref_values.sum().backward()

                    dist_x = distribute_tensor(
                        x.detach().clone().requires_grad_(True),
                        device_mesh,
                        placements,
                    )
                    dist_values, dist_indices = op(dist_x, dim=dim)
                    dist_values.sum().backward()

                    self.assertEqual(dist_values.full_tensor(), ref_values)
                    self.assertEqual(dist_indices.full_tensor(), ref_indices)
                    self.assertEqual(dist_x.grad.full_tensor(), x.grad)

    @with_comms
    def test_median(self):
        device_mesh = self.build_device_mesh()
        tensor = torch.randn(12, 8, device=self.device_type)
        dtensor = distribute_tensor(tensor, device_mesh, [Shard(0)])

        # Global median
        self.assertEqual(torch.median(dtensor).full_tensor(), torch.median(tensor))

        # nanmedian global
        self.assertEqual(
            torch.nanmedian(dtensor).full_tensor(), torch.nanmedian(tensor)
        )

    @with_comms
    def test_dim_reductions_with_indices(self):
        device_mesh = self.build_device_mesh()
        tensor = torch.randn(12, 8, device=self.device_type)
        shard_dim = 0
        dtensor = distribute_tensor(tensor, device_mesh, [Shard(shard_dim)])

        # nanmedian.dim
        for dim in range(tensor.ndim):
            vals, idxs = torch.nanmedian(tensor, dim=dim)
            dt_vals, dt_idxs = torch.nanmedian(dtensor, dim=dim)
            self.assertEqual(dt_vals.full_tensor(), vals)
            self.assertEqual(dt_idxs.full_tensor(), idxs)
            if dim == shard_dim:
                self.assertTrue(dt_vals.placements[0].is_replicate())
            else:
                self.assertTrue(dt_vals.placements[0].is_shard(shard_dim))

        # kthvalue: reduce along each dim
        for dim in range(tensor.ndim):
            vals, idxs = torch.kthvalue(tensor, 3, dim=dim)
            dt_vals, dt_idxs = torch.kthvalue(dtensor, 3, dim=dim)
            self.assertEqual(dt_vals.full_tensor(), vals)
            self.assertEqual(dt_idxs.full_tensor(), idxs)
            if dim == shard_dim:
                self.assertTrue(dt_vals.placements[0].is_replicate())
            else:
                self.assertTrue(dt_vals.placements[0].is_shard(shard_dim))

        # mode: reduce along each dim
        for dim in range(tensor.ndim):
            vals, idxs = torch.mode(tensor, dim=dim)
            dt_vals, dt_idxs = torch.mode(dtensor, dim=dim)
            self.assertEqual(dt_vals.full_tensor(), vals)
            self.assertEqual(dt_idxs.full_tensor(), idxs)
            if dim == shard_dim:
                self.assertTrue(dt_vals.placements[0].is_replicate())
            else:
                self.assertTrue(dt_vals.placements[0].is_shard(shard_dim))

    @with_comms
    def test_conj_complex_dtensor(self):
        mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        freqs_cis = torch.randn(
            1, 1, dtype=torch.complex64, requires_grad=False, device=self.device_type
        )
        freqs_cis_dt = distribute_tensor(
            freqs_cis, device_mesh=mesh, placements=[Replicate()]
        )

        local_result = freqs_cis.conj() + 1
        with comm_mode:
            dtensor_result = freqs_cis_dt.conj() + 1
            self.assertEqual(comm_mode.get_total_counts(), 0)

        self.assertEqual(local_result, dtensor_result.full_tensor())

    @with_comms
    def test_rotary_embedding_complex_ops(self):
        mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        def apply_rotary_emb(xq, freqs_cis):
            xq_ = torch.view_as_complex(xq)
            xq_out = torch.view_as_real(xq_ * freqs_cis)
            return xq_out

        xq = torch.randn(1, 1, 2, requires_grad=True, device=self.device_type)
        freqs_cis = torch.randn(
            1, 1, dtype=torch.complex64, requires_grad=False, device=self.device_type
        )

        xq_dt = distribute_tensor(xq, device_mesh=mesh, placements=[Replicate()])
        freqs_cis_dt = distribute_tensor(
            freqs_cis, device_mesh=mesh, placements=[Replicate()]
        )

        with comm_mode:
            xq_out_dt = apply_rotary_emb(xq_dt, freqs_cis_dt)
            xq_out_dt.sum().backward()
            self.assertEqual(comm_mode.get_total_counts(), 0)

        dtensor_grad = xq_dt.grad.full_tensor()

        xq.grad = None
        xq_out = apply_rotary_emb(xq, freqs_cis)
        xq_out.sum().backward()

        self.assertEqual(dtensor_grad, xq.grad)

    @with_comms
    def test_histc(self):
        # TODO - nicer to use parametrize here so its easy to run one sub-test by name,
        # but its too slow (10sec per process-group init) -> switch to MultiProcessContinuousTest
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        tensor = torch.randn(12, 8, 8, requires_grad=True)
        for min_max_specified in (True, False):
            for placement in [Shard(0), Shard(1), Shard(2), Replicate()]:
                min_ = tensor.min().item()
                max_ = tensor.max().item()
                global_bins = (
                    tensor.histc(min=min_, max=max_)
                    if min_max_specified
                    else tensor.histc()
                )

                dtensor = distribute_tensor(tensor, device_mesh, (placement,))
                with comm_mode:
                    out_dt = (
                        dtensor.histc(min=min_, max=max_)
                        if min_max_specified
                        else dtensor.histc()
                    )

                if placement.is_shard() and not min_max_specified:
                    self.assertEqual(comm_mode.get_total_counts(), 1)
                    self.assertEqual(
                        comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1
                    )
                else:
                    self.assertEqual(comm_mode.get_total_counts(), 0)

                out_full = out_dt.full_tensor()
                self.assertEqual(global_bins, out_full)

    @with_comms
    def test_logsumexp(self):
        mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()
        inp = torch.rand(3, 5, device=self.device_type)

        shard_dim = 0
        input_dtensor = distribute_tensor(
            inp, device_mesh=mesh, placements=[Shard(shard_dim)]
        )

        logsumexp_dims = [0, 1]
        for dim in logsumexp_dims:
            output = torch.logsumexp(inp, dim=dim)
            with comm_mode:
                output_dtensor = torch.logsumexp(input_dtensor, dim=dim)
                if dim == shard_dim:
                    self.assertEqual(comm_mode.get_total_counts(), 1)
                    self.assertEqual(
                        comm_mode.get_comm_counts()[funcol.all_gather_into_tensor],
                        1,
                    )
                    self.assertTrue(output_dtensor.placements[0].is_replicate())
                else:
                    self.assertEqual(comm_mode.get_total_counts(), 0)
                    self.assertTrue(output_dtensor.placements[0].is_shard(shard_dim))
                self.assertEqual(output_dtensor.full_tensor(), output)

    @with_comms
    def test_partial_reduction_ops(self):
        mesh = self.build_device_mesh()
        rank = dist.get_rank()

        torch.manual_seed(rank)
        local_tensor = torch.rand(3, dtype=torch.float32, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("sum")]
        )
        out_without_redistribute = torch.norm(dt)

        dt = dt.redistribute(dt.device_mesh, placements=[Replicate()])
        out_with_redistribute = torch.norm(dt)

        self.assertEqual(
            out_without_redistribute.full_tensor(), out_with_redistribute.full_tensor()
        )

        local_tensor = torch.rand(3, dtype=torch.float32, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("sum")]
        )
        out_without_redistribute = torch.max(dt)

        dt = dt.redistribute(dt.device_mesh, placements=[Replicate()])
        out_with_redistribute = torch.max(dt)

        self.assertEqual(
            out_without_redistribute.full_tensor(), out_with_redistribute.full_tensor()
        )

        local_tensor = torch.rand(3, dtype=torch.float32, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("sum")]
        )
        out_without_redistribute = torch.min(dt)

        dt = dt.redistribute(dt.device_mesh, placements=[Replicate()])
        out_with_redistribute = torch.min(dt)

        self.assertEqual(
            out_without_redistribute.full_tensor(), out_with_redistribute.full_tensor()
        )

    @with_comms
    def test_max_of_partial_max_reduces_input(self):
        # max does not pass a pending Partial("max") through: NCCL's all_reduce
        # MAX ignores NaN, so a NaN in one rank's local values would hide that
        # rank's other values. The input is reduced first.
        mesh = self.build_device_mesh()
        rank = dist.get_rank()

        torch.manual_seed(rank)
        local_tensor = torch.rand(3, dtype=torch.float32, device=self.device_type)
        dt = DTensor.from_local(
            local_tensor, device_mesh=mesh, placements=[Partial("max")]
        )
        out = torch.max(dt)

        self.assertTrue(out.placements[0].is_replicate())
        self.assertEqual(out.full_tensor(), torch.max(dt.full_tensor()))

    @with_comms
    @parametrize("rows", ["empty", "single", "uneven"])
    def test_reduction_without_identity_empty_shard(self, rows):
        # torch.chunk leaves trailing ranks empty: 2 * world_size - 2 rows give
        # the last rank none (6 rows on 4 ranks are split 2, 2, 2, 0), and one
        # row leaves all but the first rank empty. max and min have no identity,
        # so such shards are gathered instead of reduced locally, while uneven
        # non-empty shards, or any shard when only dim 1 is reduced, are not.
        device_mesh = self.build_device_mesh()
        ws = self.world_size
        num_rows = {
            "empty": 2 * ws - 2 if ws > 2 else 1,
            "single": 1,
            "uneven": 2 * ws - 1,
        }
        x = torch.randn(num_rows[rows], 5, device=self.device_type)
        dx = distribute_tensor(x, device_mesh, [Shard(0)])
        partial_reductions = [
            (torch.max, "max"),
            (torch.min, "min"),
            (torch.amax, "max"),
            (lambda t: torch.amin(t, 0), "min"),
            (lambda t: torch.ops.prims.amax(t, [0]), "max"),
            (lambda t: torch._foreach_max([t]), "max"),
        ]
        for fn, reduce_op in partial_reductions:
            with CommDebugMode() as comm_mode:
                out = fn(dx)
            expected = fn(x)
            if isinstance(expected, torch.Tensor):
                out, expected = [out], [expected]
            placement = Partial(reduce_op) if rows == "uneven" else Replicate()
            for o, e in zip(out, expected, strict=True):
                self.assertEqual(o.placements, (placement,))
                self.assertEqual(o.full_tensor(), e)
            comms = {} if rows == "uneven" else {funcol.all_gather_into_tensor: 1}
            self.assertEqual(comm_mode.get_comm_counts(), comms)
        with CommDebugMode() as comm_mode:
            out = torch.amax(dx, 1)
        self.assertEqual(out.placements, (Shard(0),))
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(out.full_tensor(), torch.amax(x, 1))

    @skip_if_lt_x_gpu(4)
    @with_comms
    def test_std(self):
        mesh = DeviceMesh(self.device_type, torch.arange(4).reshape(2, 2))
        rank = self.rank
        comm_mode = CommDebugMode()

        global_tensor = map_local_for_rank(
            rank,
            lambda rank: torch.tensor(
                [[-20.0, -18.0, -12.0, 0.0], [-20.0, -18.0, -8.0, 4.0]]
            ),
        )

        dt = distribute_tensor(global_tensor, mesh, [Shard(0), Shard(1)])

        with comm_mode:
            res = dt.std(dim=1)
        expected_answer = torch.tensor([9.0, 11.0])

        self.assertEqual(comm_mode.get_total_counts(), 1)
        self.assertEqual(comm_mode.get_comm_counts()[funcol.all_gather_into_tensor], 1)
        self.assertEqual(res.placements, [Shard(0), Replicate()])
        self.assertEqual(res.full_tensor(), expected_answer)

    @with_comms
    def test_prims_pointwise_ops(self):
        device_mesh = self.build_device_mesh()
        x = torch.randn(12, 8)
        y = torch.randn(12, 8)
        dtensor_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dtensor_y = distribute_tensor(y, device_mesh, [Shard(0)])

        for op in [
            torch.ops.prims.bessel_i0e,
            torch.ops.prims.bessel_i1,
            torch.ops.prims.bessel_i1e,
            torch.ops.prims.bessel_j0,
            torch.ops.prims.bessel_j1,
            torch.ops.prims.erfcx,
            torch.ops.prims.ndtri,
            torch.ops.prims.spherical_bessel_j0,
            torch.special.erfcx,
        ]:
            local_result = op(x.abs().clamp(0.1, 3.0))
            dtensor_result = op(dtensor_x.abs().clamp(0.1, 3.0))
            self.assertEqual(dtensor_result.full_tensor(), local_result)
            self.assertTrue(dtensor_result.placements[0].is_shard(dim=0))

        for op in [
            torch.ops.prims.div,
            torch.ops.prims.gcd,
            torch.ops.prims.ne,
            torch.ops.aten.ne,
            torch.ops.aten.gcd,
        ]:
            if op in [torch.ops.prims.gcd, torch.ops.aten.gcd]:
                local_result = op(x.int(), y.int())
                dtensor_result = op(dtensor_x.int(), dtensor_y.int())
            else:
                local_result = op(x, y)
                dtensor_result = op(dtensor_x, dtensor_y)
            self.assertEqual(dtensor_result.full_tensor(), local_result)

    @with_comms
    def test_prims_fma(self):
        from torch._inductor import inductor_prims

        device_mesh = self.build_device_mesh()
        a = torch.randn(12, 8)
        b = torch.randn(12, 8)
        c = torch.randn(12, 8)
        dt_a = distribute_tensor(a, device_mesh, [Shard(0)])
        dt_b = distribute_tensor(b, device_mesh, [Shard(0)])
        dt_c = distribute_tensor(c, device_mesh, [Shard(0)])

        # All DTensor inputs
        local_result = inductor_prims.fma(a, b, c)
        dtensor_result = inductor_prims.fma(dt_a, dt_b, dt_c)
        self.assertEqual(dtensor_result.full_tensor(), local_result)
        self.assertTrue(dtensor_result.placements[0].is_shard(dim=0))

        # Scalar tensor input (mimics the alpha argument in add_)
        scalar = torch.tensor(2.0)
        local_result = inductor_prims.fma(a, scalar, c)
        dtensor_result = inductor_prims.fma(dt_a, scalar, dt_c)
        self.assertEqual(dtensor_result.full_tensor(), local_result)
        self.assertTrue(dtensor_result.placements[0].is_shard(dim=0))

        # Replicate placement
        dt_a_rep = distribute_tensor(a, device_mesh, [Replicate()])
        dt_c_rep = distribute_tensor(c, device_mesh, [Replicate()])
        local_result = inductor_prims.fma(a, scalar, c)
        dtensor_result = inductor_prims.fma(dt_a_rep, scalar, dt_c_rep)
        self.assertEqual(dtensor_result.full_tensor(), local_result)
        self.assertTrue(dtensor_result.placements[0].is_replicate())

    @with_comms
    def test_prims_view_of(self):
        device_mesh = self.build_device_mesh()
        x = torch.randn(12, 8)
        dtensor = distribute_tensor(x, device_mesh, [Shard(0)])

        result = torch.ops.prims.view_of(dtensor)
        self.assertTrue(result.placements[0].is_shard(dim=0))
        self.assertEqual(result.full_tensor(), x)

    @with_comms
    def test_pooling_ops(self):
        device_mesh = self.build_device_mesh()

        # Single-output pooling
        inp_4d = torch.randn(8, 3, 16, 16, device=self.device_type)
        dt_4d = distribute_tensor(inp_4d, device_mesh, [Shard(0)])

        for op, args in [
            (torch.nn.functional.avg_pool2d, (3,)),
            (torch.nn.functional.adaptive_avg_pool2d, ((4, 4),)),
        ]:
            expected = op(inp_4d, *args)
            result = op(dt_4d, *args)
            self.assertEqual(result.full_tensor(), expected)
            self.assertTrue(result.placements[0].is_shard(0))

        # Dual-output pooling (values + indices)
        for op, args, kwargs in [
            (
                torch.nn.functional.adaptive_max_pool2d,
                ((4, 4),),
                {"return_indices": True},
            ),
        ]:
            exp_val, exp_idx = op(inp_4d, *args, **kwargs)
            dt_val, dt_idx = op(dt_4d, *args, **kwargs)
            self.assertEqual(dt_val.full_tensor(), exp_val)
            self.assertTrue(dt_val.placements[0].is_shard(0))

        # 3D pooling
        inp_5d = torch.randn(8, 3, 8, 8, 8, device=self.device_type)
        dt_5d = distribute_tensor(inp_5d, device_mesh, [Shard(0)])

        expected = torch.nn.functional.avg_pool3d(inp_5d, 3)
        result = torch.nn.functional.avg_pool3d(dt_5d, 3)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

    @with_comms
    @parametrize("name", list(POOL_BACKWARD_FNS))
    @parametrize("batched", [True, False])
    @parametrize("shard_dim", [0, 1])
    def test_pooling_backward(self, name, batched, shard_dim):
        spatial_rank, fn = POOL_BACKWARD_FNS[name]
        device_mesh = self.build_device_mesh()
        # Spatial size 9 keeps pooling windows misaligned with shard boundaries,
        # so wrongly sharding a spatial dim gives wrong results or errors.
        shape = (12,) * (2 if batched else 1) + (9,) * spatial_rank
        x = torch.randn(*shape, device=self.device_type, requires_grad=True)
        dt_x = distribute_tensor(x.detach(), device_mesh, [Shard(shard_dim)])
        dt_x.requires_grad_()

        out = fn(x)
        out[0].sum().backward()
        with CommDebugMode() as comm_mode:
            dt_out = fn(dt_x)
            dt_out[0].sum().backward()

        for o, dt_o in zip(out, dt_out, strict=True):
            self.assertEqual(dt_o.full_tensor(), o)
        self.assertEqual(dt_x.grad.full_tensor(), x.grad)
        # Unbatched dim 1 is spatial, so it must be redistributed.
        if batched or shard_dim == 0:
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertTrue(dt_out[0].placements[0].is_shard(shard_dim))
            self.assertTrue(dt_x.grad.placements[0].is_shard(shard_dim))

    @with_comms
    @parametrize("spatial_rank", [2, 3])
    @parametrize("batched", [True, False])
    @parametrize("shard_dim", [0, 1])
    def test_fractional_max_pool(self, spatial_rank, batched, shard_dim):
        device_mesh = self.build_device_mesh()
        pool = getattr(F, f"fractional_max_pool{spatial_rank}d")
        shape = (12,) * (2 if batched else 1) + (9,) * spatial_rank
        x = torch.randn(*shape, device=self.device_type, requires_grad=True)
        # _random_samples is (N, C, spatial_rank), or (1, C, spatial_rank) when
        # unbatched, so the channels are dim 1 of the samples either way.
        samples_shape = shape[:2] if batched else (1, shape[0])
        samples = torch.rand(*samples_shape, spatial_rank, device=self.device_type)
        samples_dim = shard_dim if batched else {0: 1}.get(shard_dim)
        samples_placement = Replicate() if samples_dim is None else Shard(samples_dim)
        dt_x = distribute_tensor(x.detach(), device_mesh, [Shard(shard_dim)])
        dt_x.requires_grad_()
        dt_samples = distribute_tensor(samples, device_mesh, [samples_placement])

        out = pool(x, 2, 4, _random_samples=samples, return_indices=True)
        out[0].sum().backward()
        with CommDebugMode() as comm_mode:
            dt_out = pool(dt_x, 2, 4, _random_samples=dt_samples, return_indices=True)
            dt_out[0].sum().backward()

        for o, dt_o in zip(out, dt_out, strict=True):
            self.assertEqual(dt_o.full_tensor(), o)
        self.assertEqual(dt_x.grad.full_tensor(), x.grad)
        # Unbatched dim 1 is spatial, so it must be redistributed.
        if batched or shard_dim == 0:
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertTrue(dt_out[0].placements[0].is_shard(shard_dim))
            self.assertTrue(dt_x.grad.placements[0].is_shard(shard_dim))

    @with_comms
    @parametrize("op_name", list(POOL_BACKWARD_PARTIAL_FNS))
    @parametrize("reduce_op", ["sum", "avg"])
    def test_pooling_backward_partial(self, op_name, reduce_op):
        spatial_rank, index_fn, fn, linear = POOL_BACKWARD_PARTIAL_FNS[op_name]
        device_mesh = self.build_device_mesh()
        size = 16 if spatial_rank == 2 else 8
        x = torch.randn(12, 12, *(size,) * spatial_rank, device=self.device_type)
        idx = index_fn(x)
        # Positions that share an index get the same value, so the reference
        # does not depend on which duplicate max_unpool happens to keep.
        values = torch.randn(12, 12, size**spatial_rank, device=self.device_type)
        g = values.gather(2, idx.flatten(2)).view_as(idx)
        # Every rank holds a different share; the shares reduce back to g.
        shares = torch.randn(self.world_size, *g.shape, device=self.device_type)
        total = g if reduce_op == "sum" else g * self.world_size
        shares[-1] = total - shares[:-1].sum(0)
        local_g = map_local_for_rank(self.rank, lambda rank: shares[rank])
        dt_g = DTensor.from_local(
            local_g, device_mesh, [Partial(reduce_op)], run_check=False
        )
        dt_x = distribute_tensor(x, device_mesh, [Replicate()])
        dt_idx = distribute_tensor(idx, device_mesh, [Replicate()])

        with CommDebugMode() as comm_mode:
            dt_out = fn(dt_g, dt_x, dt_idx)
        if linear:
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(dt_out.placements, (Partial(reduce_op),))
        else:
            self.assertEqual(comm_mode.get_total_counts(), 1)
            self.assertFalse(dt_out.placements[0].is_partial())
        self.assertEqual(dt_out.full_tensor(), fn(g, x, idx))

    @with_comms
    @parametrize("name", list(POOL_BACKWARD_FNS))
    @parametrize("batched", [True, False])
    @parametrize("channels", ["empty", "uneven"])
    def test_pooling_empty_channel_shard(self, name, batched, channels):
        # Most pooling kernels reject an empty dim other than the batch dim, and
        # torch.chunk can leave the last rank no channels, so every pooling op
        # gathers such shards, also where the kernel would accept them
        # (adaptive_avg_pool's forward, adaptive pooling of unbatched inputs),
        # while uneven non-empty shards stay sharded without communication.
        spatial_rank, fn = POOL_BACKWARD_FNS[name]
        device_mesh = self.build_device_mesh()
        num_channels = _channels_for(channels, self.world_size)
        shape = (2,) * batched + (num_channels,) + (9,) * spatial_rank
        channel_dim = 1 if batched else 0
        x = torch.randn(*shape, device=self.device_type, requires_grad=True)
        dt_x = distribute_tensor(x.detach(), device_mesh, [Shard(channel_dim)])
        dt_x.requires_grad_()

        out = fn(x)
        out[0].sum().backward()
        with CommDebugMode() as forward_comm_mode:
            dt_out = fn(dt_x)
        with CommDebugMode() as backward_comm_mode:
            dt_out[0].sum().backward()

        for o, dt_o in zip(out, dt_out, strict=True):
            self.assertEqual(dt_o.full_tensor(), o)
        self.assertEqual(dt_x.grad.full_tensor(), x.grad)
        if channels == "uneven":
            self.assertEqual(forward_comm_mode.get_total_counts(), 0)
            self.assertEqual(dt_out[0].placements, (Shard(channel_dim),))
            self.assertEqual(backward_comm_mode.get_total_counts(), 0)
            self.assertEqual(dt_x.grad.placements, (Shard(channel_dim),))
        else:
            one_gather = {funcol.all_gather_into_tensor: 1}
            self.assertEqual(forward_comm_mode.get_comm_counts(), one_gather)
            self.assertEqual(dt_out[0].placements, (Replicate(),))
            self.assertEqual(dt_x.grad.placements, (Replicate(),))

        if batched and channels == "empty":
            # Every pooling kernel accepts an empty batch dim, so a batch shard
            # that leaves the last rank no rows is kept and the forward runs
            # locally, unlike an empty channel shard.
            xb = torch.randn(num_channels, 2, *shape[2:], device=self.device_type)
            dt_xb = distribute_tensor(xb, device_mesh, [Shard(0)])
            with CommDebugMode() as batch_comm_mode:
                dt_outb = fn(dt_xb)
            self.assertEqual(dt_outb[0].full_tensor(), fn(xb)[0])
            self.assertEqual(dt_outb[0].placements, (Shard(0),))
            self.assertEqual(batch_comm_mode.get_total_counts(), 0)

    @with_comms
    @parametrize("spatial_rank", [2, 3])
    @parametrize("batched", [False, True])
    def test_pooling_out_empty_first_dim_shard(self, spatial_rank, batched):
        if self.world_size < 2:
            self.skipTest("Requires an empty shard on at least one rank")
        mesh = self.build_device_mesh()
        shape = (self.world_size - 1, *((2,) if batched else ()), *(4,) * spatial_rank)
        x = torch.randn(shape, device=self.device_type)
        pool = getattr(aten, f"avg_pool{spatial_rank}d")
        expected = pool.default(x, [2] * spatial_rank)
        dx = distribute_tensor(x, mesh, [Shard(0)])
        out = distribute_tensor(torch.zeros_like(expected), mesh, [Shard(0)])
        if not batched:
            with self.assertRaisesRegex(RuntimeError, "no valid sharding strategy"):
                pool.out(dx, [2] * spatial_rank, out=out)
            return
        with CommDebugMode() as comm_mode:
            result = pool.out(dx, [2] * spatial_rank, out=out)
        self.assertIs(result, out)
        self.assertEqual(out.placements, (Shard(0),))
        self.assertEqual(out.full_tensor(), expected)
        self.assertEqual(comm_mode.get_total_counts(), 0)

    @with_comms
    @parametrize("name", list(CHANNEL_SHARDED_FNS))
    @parametrize("channels", ["empty", "uneven"])
    def test_spatial_ops_empty_channel_shard(self, name, channels):
        # Like 2d and 3d pooling, 1d and fractional max pooling and upsampling
        # gather channel shards that leave the last rank empty, also the
        # upsampling backward ops, whose kernels would accept them, while
        # uneven non-empty shards stay sharded without communication.
        shape, fn = CHANNEL_SHARDED_FNS[name]
        device_mesh = self.build_device_mesh()
        num_channels = _channels_for(channels, self.world_size)
        shape = (shape[0], num_channels, *shape[2:])
        x = torch.randn(*shape, device=self.device_type)
        dt_x = distribute_tensor(x, device_mesh, [Shard(1)])

        with CommDebugMode() as comm_mode:
            dt_out = fn(dt_x)
        out = fn(x)
        if isinstance(out, torch.Tensor):
            out, dt_out = [out], [dt_out]
        for o, dt_o in zip(out, dt_out, strict=True):
            self.assertEqual(dt_o.full_tensor(), o)
        if channels == "uneven":
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(dt_out[0].placements, (Shard(1),))
        else:
            collectives = set(comm_mode.get_comm_counts())
            self.assertEqual(collectives, {funcol.all_gather_into_tensor})
            self.assertEqual(dt_out[0].placements, (Replicate(),))

    @with_comms
    @parametrize("spatial_rank", [2, 3])
    def test_fractional_max_pool_keeps_empty_batch_shard(self, spatial_rank):
        # Pooling kernels accept an empty batch dim, so a batch shard that leaves
        # the last rank no rows runs locally. Whether the call is batched comes
        # from the input: _random_samples (N, C, spatial_rank) is batched too.
        device_mesh = self.build_device_mesh()
        batch = _channels_for("empty", self.world_size)
        x = torch.randn(batch, 3, *(8,) * spatial_rank, device=self.device_type)
        samples = torch.rand(batch, 3, spatial_rank, device=self.device_type)
        pool = getattr(F, f"fractional_max_pool{spatial_rank}d")
        dt_x = distribute_tensor(x, device_mesh, [Shard(0)])
        dt_samples = distribute_tensor(samples, device_mesh, [Shard(0)])

        with CommDebugMode() as comm_mode:
            dt_out = pool(dt_x, 2, output_size=4, _random_samples=dt_samples)
        expected = pool(x, 2, output_size=4, _random_samples=samples)
        self.assertEqual(dt_out.full_tensor(), expected)
        self.assertEqual(dt_out.placements, (Shard(0),))
        self.assertEqual(comm_mode.get_total_counts(), 0)

    @with_comms
    @parametrize("spatial_rank", [2, 3])
    @parametrize("channels", ["empty", "uneven"])
    def test_max_unpool_empty_channel_shard(self, spatial_rank, channels):
        # max_unpool rejects an empty channel dim like pooling does. The pooled
        # values and indices are computed densely and sharded on the channel dim
        # here, so that max_unpool itself, not max_pool, sees an empty shard.
        device_mesh = self.build_device_mesh()
        num_channels = _channels_for(channels, self.world_size)
        shape = (2, num_channels) + (4,) * spatial_rank
        x = torch.randn(*shape, device=self.device_type)
        pool = getattr(F, f"max_pool{spatial_rank}d")
        unpool = getattr(F, f"max_unpool{spatial_rank}d")
        values, indices = pool(x, 2, return_indices=True)
        dt_values = distribute_tensor(values, device_mesh, [Shard(1)])
        dt_indices = distribute_tensor(indices, device_mesh, [Shard(1)])

        with CommDebugMode() as comm_mode:
            dt_out = unpool(dt_values, dt_indices, 2)
        self.assertEqual(dt_out.full_tensor(), unpool(values, indices, 2))
        if channels == "uneven":
            self.assertEqual(comm_mode.get_total_counts(), 0)
            self.assertEqual(dt_out.placements, (Shard(1),))
        else:
            two_gathers = {funcol.all_gather_into_tensor: 2}
            self.assertEqual(comm_mode.get_comm_counts(), two_gathers)
            self.assertEqual(dt_out.placements, (Replicate(),))

    @with_comms
    @parametrize("channels", ["empty", "uneven"])
    def test_batch_norm_empty_channel_shard(self, channels):
        # A strategy that leaves the last rank no input channels is replaced, in
        # every mode, by one that gives every rank channels. In training that
        # one must keep the running stats where they are, which is impossible
        # for stats sharded like the input channels: that raises. Uneven channel
        # shards keep their channel-sharded strategy.
        device_mesh = self.build_device_mesh()
        num_channels = _channels_for(channels, self.world_size)
        # The batch_norm strategy shards channels only if there are at least as
        # many as ranks, so on 2 ranks the single "empty" channel is already
        # replicated; only larger meshes select an empty shard.
        picks_empty = channels == "empty" and num_channels >= self.world_size
        uneven = channels == "uneven"
        msg = f"{channels=}, {num_channels=}"
        x = torch.randn(4, num_channels, 3, 3, device=self.device_type)
        mean = torch.randn(num_channels, device=self.device_type)
        var = torch.rand(num_channels, device=self.device_type) + 0.5
        dt_x = distribute_tensor(x, device_mesh, [Shard(1)])

        def train_bn(*args):
            return F.batch_norm(*args, training=True, momentum=0.5)

        ref_mean, ref_var = mean.clone(), var.clone()
        out = train_bn(x, ref_mean, ref_var)
        for stat_placements in [
            (Shard(0), Shard(0)),
            (Shard(0), Replicate()),
            (Replicate(), Replicate()),
        ]:
            stat_msg = f"{msg}, {stat_placements=}"
            dt_mean, dt_var = (
                distribute_tensor(t.clone(), device_mesh, [p])
                for t, p in zip((mean, var), stat_placements)
            )
            if picks_empty and Shard(0) in stat_placements:
                sharded = [
                    name
                    for name, p in zip(("running_mean", "running_var"), stat_placements)
                    if p == Shard(0)
                ]
                error = f"Replicate {' and '.join(sharded)}"
                # More channels help only if some strategy keeps both stats where
                # they are, which none does for (S(0), R), so the error suggests
                # them only for stats sharded like the channels.
                error += ", or give every rank" if len(sharded) == 2 else r"\.\n"
                with self.assertRaisesRegex(RuntimeError, error):
                    train_bn(dt_x, dt_mean, dt_var)
                continue
            with CommDebugMode() as comm_mode:
                dt_out = train_bn(dt_x, dt_mean, dt_var)
            self.assertEqual(dt_out.full_tensor(), out, msg=stat_msg)
            # For uneven channels, the strategy moves running stats that are not
            # sharded like the channels, which loses their update (a separate
            # issue), so the stats are only checked where they stay in place.
            aligned = stat_placements == (Shard(0), Shard(0))
            replicated = stat_placements == (Replicate(), Replicate())
            if (uneven and aligned) or (channels == "empty" and replicated):
                self.assertEqual(dt_mean.full_tensor(), ref_mean, msg=stat_msg)
                self.assertEqual(dt_var.full_tensor(), ref_var, msg=stat_msg)
            if uneven and aligned:
                self.assertEqual(comm_mode.get_total_counts(), 0, msg=stat_msg)

        no_stats = F.batch_norm(dt_x, None, None, training=True)
        expected = F.batch_norm(x, None, None, training=True)
        self.assertEqual(no_stats.full_tensor(), expected, msg=msg)

        dt_mean, dt_var = (
            distribute_tensor(t, device_mesh, [Shard(0)]) for t in (mean, var)
        )
        dt_out = F.batch_norm(dt_x, dt_mean, dt_var)
        self.assertEqual(dt_out.full_tensor(), F.batch_norm(x, mean, var), msg=msg)
        self.assertEqual(
            dt_out.placements, (Shard(1),) if uneven else (Replicate(),), msg=msg
        )

    @with_comms
    @parametrize("train", [True, False])
    def test_batch_norm_backward_empty_channel_shard(self, train):
        # Like the forward, native_batch_norm_backward never runs on 0 channels
        # of the input, on any device: channel shards that leave the last rank
        # none are gathered, for the output masks tested, in training and eval.
        device_mesh = self.build_device_mesh()
        num_channels = _channels_for("empty", self.world_size)
        dev = self.device_type
        activations = [torch.randn(4, num_channels, 3, 3, device=dev) for _ in range(2)]
        per_channel = [torch.rand(num_channels, device=dev) + 0.5 for _ in range(5)]
        tensors = activations + per_channel
        placements = [Shard(1)] * 2 + [Shard(0)] * 5
        dt_tensors = [
            distribute_tensor(t, device_mesh, [p]) for t, p in zip(tensors, placements)
        ]
        bn_backward = torch.ops.aten.native_batch_norm_backward.default
        for mask in ([True, True, True], [True, False, False]):
            expected = bn_backward(*tensors, train, 1e-5, mask)
            result = bn_backward(*dt_tensors, train, 1e-5, mask)
            for dt_grad, grad in zip(result, expected, strict=True):
                if grad is not None:
                    self.assertEqual(dt_grad.full_tensor(), grad, msg=f"{mask=}")
            self.assertEqual(result[0].placements, (Replicate(),))

    @with_comms
    @skip_if_lt_x_gpu(4)
    @parametrize("cudnn", [True, False])
    def test_batch_norm_empty_channel_shard_cuda(self, cudnn):
        # With cuDNN, F.batch_norm on CUDA reaches DTensor as cudnn_batch_norm,
        # whose strategy comes from its decomposition; without, as
        # native_batch_norm. Both kernels reject 0 channels in training, eval
        # and backward, so empty channel shards are gathered in each.
        if self.device_type != "cuda":
            self.skipTest("cuDNN and the CUDA kernels need CUDA")
        device_mesh = self.build_device_mesh()
        num_channels = _channels_for("empty", self.world_size)
        x = torch.randn(4, num_channels, 3, 3, device="cuda", requires_grad=True)
        weight = torch.rand(num_channels, device="cuda", requires_grad=True)
        bias = torch.randn(num_channels, device="cuda", requires_grad=True)
        mean = torch.zeros(num_channels, device="cuda")
        var = torch.ones(num_channels, device="cuda")
        with torch.backends.cudnn.flags(enabled=cudnn):
            for training, stat_placement in [(True, Replicate()), (False, Shard(0))]:
                ref_mean, ref_var = mean.clone(), var.clone()
                out = F.batch_norm(x, ref_mean, ref_var, weight, bias, training)
                grads = torch.autograd.grad(out.sum(), (x, weight, bias))
                dt_x = distribute_tensor(x.detach(), device_mesh, [Shard(1)])
                dt_w, dt_b = (
                    distribute_tensor(t.detach(), device_mesh, [Shard(0)])
                    for t in (weight, bias)
                )
                for t in (dt_x, dt_w, dt_b):
                    t.requires_grad_()
                dt_mean, dt_var = (
                    distribute_tensor(t.clone(), device_mesh, [stat_placement])
                    for t in (mean, var)
                )
                dt_out = F.batch_norm(dt_x, dt_mean, dt_var, dt_w, dt_b, training)
                self.assertEqual(dt_out.full_tensor(), out)
                dt_out.sum().backward()
                for t, grad in zip((dt_x, dt_w, dt_b), grads, strict=True):
                    self.assertEqual(t.grad.full_tensor(), grad)
                self.assertEqual(dt_mean.full_tensor(), ref_mean)
                self.assertEqual(dt_var.full_tensor(), ref_var)

    @with_comms
    @skip_unless_torch_gpu
    def test_nll_loss_backward_comm_counts(self):
        """Test backward comm counts for nll_loss/cross_entropy with Shard(0) inputs.

        When inputs are Shard(0), nll_loss_forward produces total_weight as
        Partial(sum). The backward strategy requires total_weight to be Replicate
        for reduction='mean' (where total_weight is used to normalize gradients),
        but NOT for reduction='sum' or 'none' (where total_weight is unused by
        the backward kernel). This test verifies that the unnecessary all-reduce
        is avoided for 'sum' and 'none' reductions.
        """
        device_mesh = self.build_device_mesh()
        comm_mode = CommDebugMode()

        channel_size = 16
        # Expected backward all-reduce counts per reduction mode:
        # - "sum": 0 (total_weight unused in backward)
        # - "none": 0 (total_weight unused in backward)
        # - "mean": 0 (forward forces distribution of mean to Replicate)
        expected_backward_allreduce = {"sum": 0, "none": 0, "mean": 0}

        for reduction, expected_allreduce_count in expected_backward_allreduce.items():
            x = torch.rand(8, channel_size, device=self.device_type, requires_grad=True)
            target = torch.randint(channel_size, (8,), device=self.device_type)

            dist_x = distribute_tensor(x, device_mesh, [Shard(0)])
            dist_target = distribute_tensor(target, device_mesh, [Shard(0)])

            dist_loss = torch.nn.functional.cross_entropy(
                dist_x, dist_target, reduction=reduction
            )

            with comm_mode:
                if reduction == "none":
                    dist_loss.sum().backward()
                else:
                    dist_loss.backward()

            allreduce_count = comm_mode.get_comm_counts().get(funcol.all_reduce, 0)
            self.assertEqual(
                allreduce_count,
                expected_allreduce_count,
                lambda msg: f"{msg}\nreduction='{reduction}': expected {expected_allreduce_count} "
                f"backward all-reduce(s), got {allreduce_count}. "
                f"Full comm counts: {pformat(dict(comm_mode.get_comm_counts()))}",
            )

            # Verify correctness
            local_loss = torch.nn.functional.cross_entropy(
                x, target, reduction=reduction
            )
            if reduction == "none":
                local_loss.sum().backward()
            else:
                local_loss.backward()
            self.assertEqual(dist_x.grad.full_tensor(), x.grad)

    @with_comms
    @skip_unless_torch_gpu
    def test_linalg_ops(self):
        device_mesh = DeviceMesh(self.device_type, list(range(self.world_size)))

        # Batched positive-definite matrix for ops that require it (cholesky, inv)
        A = torch.randn(8, 4, 4, device=self.device_type)
        spd = A @ A.mT + 4 * torch.eye(4, device=self.device_type)
        dt_spd = distribute_tensor(spd, device_mesh, [Shard(0)])

        # cholesky
        expected = torch.linalg.cholesky(spd)
        result = torch.linalg.cholesky(dt_spd)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

        # inv
        expected = torch.linalg.inv(spd)
        result = torch.linalg.inv(dt_spd)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

        # lu_factor
        B = torch.randn(8, 4, 4, device=self.device_type)
        dt_B = distribute_tensor(B, device_mesh, [Shard(0)])
        exp_LU, exp_piv = torch.linalg.lu_factor(B)
        res_LU, res_piv = torch.linalg.lu_factor(dt_B)
        self.assertEqual(res_LU.full_tensor(), exp_LU)
        self.assertTrue(res_LU.placements[0].is_shard(0))

        # eig
        expected_vals, expected_vecs = torch.linalg.eig(B)
        result_vals, result_vecs = torch.linalg.eig(dt_B)
        self.assertEqual(result_vals.full_tensor(), expected_vals)
        self.assertTrue(result_vals.placements[0].is_shard(0))

        # solve
        rhs = torch.randn(8, 4, 2, device=self.device_type)
        dt_rhs = distribute_tensor(rhs, device_mesh, [Shard(0)])
        expected = torch.linalg.solve(spd, rhs)
        result = torch.linalg.solve(dt_spd, dt_rhs)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

    @with_comms
    @skip_unless_torch_gpu
    def test_linalg_cross(self):
        device_mesh = DeviceMesh(self.device_type, list(range(self.world_size)))
        a = torch.randn(8, 4, 3, device=self.device_type)
        b = torch.randn(8, 4, 3, device=self.device_type)

        # Shard on batch dim (dim=0), cross on default dim=-1
        dt_a = distribute_tensor(a, device_mesh, [Shard(0)])
        dt_b = distribute_tensor(b, device_mesh, [Shard(0)])
        expected = torch.linalg.cross(a, b)
        result = torch.linalg.cross(dt_a, dt_b)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

        # Shard on dim=1, cross on dim=-1
        dt_a1 = distribute_tensor(a, device_mesh, [Shard(1)])
        dt_b1 = distribute_tensor(b, device_mesh, [Shard(1)])
        result1 = torch.linalg.cross(dt_a1, dt_b1)
        self.assertEqual(result1.full_tensor(), expected)
        self.assertTrue(result1.placements[0].is_shard(1))

    @with_comms
    def test_linalg_cross_broadcast(self):
        # A size-1 dim is broadcast, so it must stay whole instead of being sharded.
        device_mesh = self.build_device_mesh()
        torch.manual_seed(0)
        ws, dev = self.world_size, self.device_type
        a = torch.randn(ws, 1, 3, device=dev)
        b = torch.randn(1, ws, 3, device=dev)
        expected = torch.linalg.cross(a, b)
        placements = [Replicate(), Shard(0), Shard(1), Shard(2)]
        for pa, pb in itertools.product(placements, repeat=2):
            dt_a = distribute_tensor(a, device_mesh, [pa])
            dt_b = distribute_tensor(b, device_mesh, [pb])
            self.assertEqual(torch.linalg.cross(dt_a, dt_b).full_tensor(), expected)

    @with_comms
    def test_linalg_cross_dim_kwarg(self):
        # dim is part of the sharding cache key: same inputs, different cross dim.
        device_mesh = self.build_device_mesh()
        torch.manual_seed(0)
        a = torch.randn(3, 3, device=self.device_type)
        b = torch.randn(3, 3, device=self.device_type)
        dt_a = distribute_tensor(a, device_mesh, [Shard(1)])
        dt_b = distribute_tensor(b, device_mesh, [Shard(1)])
        for dim in (0, 1):
            result = torch.linalg.cross(dt_a, dt_b, dim=dim)
            self.assertEqual(result.full_tensor(), torch.linalg.cross(a, b, dim=dim))

    @with_comms
    @skip_unless_torch_gpu
    def test_linalg_solve_partial(self):
        device_mesh = DeviceMesh(self.device_type, list(range(self.world_size)))
        A = torch.randn(4, 4, device=self.device_type, dtype=torch.float64)
        A = A @ A.mT + 4 * torch.eye(4, device=self.device_type, dtype=torch.float64)
        B = torch.randn(4, 2, device=self.device_type, dtype=torch.float64)

        dt_A = distribute_tensor(A, device_mesh, [Replicate()])
        dt_B = distribute_tensor(B, device_mesh, [Partial()])
        expected = torch.linalg.solve(A, B)
        result = torch.linalg.solve(dt_A, dt_B)
        self.assertEqual(result.full_tensor(), expected)

    @with_comms
    @skip_unless_torch_gpu
    @parametrize(
        "op_name",
        [
            "solve_triangular",
            "cholesky_solve",
            "triangular_solve",
            "ldl_solve",
            "lu_solve",
            "solve",
        ],
    )
    @parametrize(
        "batch_case", ["same", "rhs_unbatched", "factor_unbatched", "size_one"]
    )
    def test_linalg_solve_broadcast_batch_dims(self, op_name, batch_case):
        # Batch dims broadcast, so Shard(0) on all inputs hits matrix dims and size-1 dims.
        if op_name == "ldl_solve" and batch_case == "size_one":
            self.skipTest("eager ldl_solve mishandles 2-D batch broadcasting")
        device_mesh = self.build_device_mesh()
        torch.manual_seed(0)
        ws, n, k = self.world_size, 3, 2
        batch_a, batch_b = {
            "same": ((ws,), (ws,)),
            "rhs_unbatched": ((ws,), ()),
            "factor_unbatched": ((), (ws,)),
            "size_one": ((ws, 1), (1, ws)),
        }[batch_case]
        eye = torch.eye(n, device=self.device_type)
        a = torch.randn(*batch_a, n, n, device=self.device_type)
        rhs = torch.randn(*batch_b, n, k, device=self.device_type)
        if op_name == "solve_triangular":
            fn = functools.partial(torch.linalg.solve_triangular, upper=True)
            inputs = (a.triu() + 4 * eye, rhs)
        elif op_name == "cholesky_solve":
            spd = a @ a.mT + n * eye
            fn, inputs = torch.cholesky_solve, (rhs, torch.linalg.cholesky(spd))
        elif op_name == "triangular_solve":
            fn, inputs = torch.triangular_solve, (rhs, a.triu() + 4 * eye)
        elif op_name == "ldl_solve":
            LD, pivots, _ = torch.linalg.ldl_factor_ex(a + a.mT + 2 * n * eye)
            fn, inputs = torch.linalg.ldl_solve, (LD, pivots, rhs)
        elif op_name == "solve":
            # (result, LU, pivots, info): LU, pivots and info only carry A's batch dims
            fn, inputs = torch.ops.aten._linalg_solve_ex, (a + 4 * eye, rhs)
        else:
            LU, pivots = torch.linalg.lu_factor(a + a.mT + 2 * n * eye)
            fn, inputs = torch.linalg.lu_solve, (LU, pivots, rhs)

        results = fn(*(distribute_tensor(t, device_mesh, [Shard(0)]) for t in inputs))
        expected = fn(*inputs)
        if isinstance(expected, torch.Tensor):
            results, expected = (results,), (expected,)
        for result, expect in zip(results, expected):
            self.assertEqual(result.full_tensor(), expect)
        if batch_case != "size_one":
            self.assertEqual(results[0].placements, (Shard(0),))

    @with_comms
    @skip_unless_torch_gpu
    def test_solve_triangular_replicated_batched_a(self):
        # Each rank solves its B shard against the matching slice of A, not all of A.
        device_mesh = self.build_device_mesh()
        torch.manual_seed(0)
        ws, dev = self.world_size, self.device_type
        A = torch.randn(ws, 3, 3, device=dev).triu() + 4 * torch.eye(3, device=dev)
        B = torch.randn(ws, 3, 2, device=dev)
        dt_A = distribute_tensor(A, device_mesh, [Replicate()])
        dt_B = distribute_tensor(B, device_mesh, [Shard(0)])
        result = torch.linalg.solve_triangular(dt_A, dt_B, upper=True)
        expected = torch.linalg.solve_triangular(A, B, upper=True)
        self.assertEqual(result.full_tensor(), expected)
        self.assertEqual(result.placements, (Shard(0),))

    @with_comms
    @skip_unless_torch_gpu
    def test_linalg_solve_vector_rhs(self):
        # B is a batch of vectors if it is 1-D or has A's shape without the last dim.
        device_mesh = self.build_device_mesh()
        torch.manual_seed(0)
        ws, dev = self.world_size, self.device_type
        A = torch.randn(ws, 3, 3, device=dev) + 4 * torch.eye(3, device=dev)
        dt_A = distribute_tensor(A, device_mesh, [Shard(0)])
        for b in (torch.randn(ws, 3, device=dev), torch.randn(3, device=dev)):
            result = torch.linalg.solve(
                dt_A, distribute_tensor(b, device_mesh, [Shard(0)])
            )
            self.assertEqual(result.full_tensor(), torch.linalg.solve(A, b))
            self.assertEqual(result.placements, (Shard(0),))

    @with_comms
    def test_integer_avg_pool_and_upsample_partial(self):
        # Integer avg_pool truncates and uint8 interpolation rounds, so
        # pooling/resizing each rank's piece and then summing is wrong.
        mesh = self.build_device_mesh()
        local = torch.tensor([0, 1], device=self.device_type).reshape(1, 1, 1, 2)
        local = local.repeat(1, 3, 1, 1)
        is_cpu = self.device_type == "cpu"
        # (name, input, fn, keeps_partial, cpu_only). Integer avg_pool and its
        # backward, and uint8 antialias / inter-area upsample, only have CPU
        # kernels; TestIntegerPartialStrategyGates covers their strategy gates
        # on every device.
        cases = [
            ("avg_pool2d_int64", local, lambda t: F.avg_pool2d(t, (1, 2)), False, True),
            (
                "avg_pool2d_float",
                local.float(),
                lambda t: F.avg_pool2d(t, (1, 2)),
                True,
                False,
            ),
            (
                "bilinear_aa_uint8",
                local.to(torch.uint8),
                lambda t: F.interpolate(
                    t, size=(1, 1), mode="bilinear", antialias=True
                ),
                False,
                True,
            ),
            (
                "nearest_uint8",
                local.to(torch.uint8),
                lambda t: F.interpolate(t, size=(2, 4), mode="nearest"),
                True,
                False,
            ),
            (
                "inter_area_uint8",
                local.to(torch.uint8),
                lambda t: F.interpolate(t, size=(1, 1), mode="inter-area"),
                False,
                True,
            ),
            (
                # Called directly: autograd never produces integer grads.
                "avg_pool2d_backward_int64",
                local,
                lambda g: aten.avg_pool2d_backward(
                    g, g, [1, 1], [1, 1], [0, 0], False, True, 2
                ),
                False,
                True,
            ),
        ]
        for name, x, fn, keeps_partial, cpu_only in cases:
            if cpu_only and not is_cpu:
                continue
            with self.subTest(name):
                partial = DTensor.from_local(x, mesh, [Partial("sum")])
                result = fn(partial)
                self.assertEqual(result.placements[0].is_partial(), keeps_partial)
                self.assertEqual(result.full_tensor(), fn(partial.full_tensor()))

    @with_comms
    @parametrize("spatial_rank", [1, 2, 3])
    @parametrize("mode", ["nearest", "nearest-exact"])
    def test_interpolation_nearest_empty_batch(self, spatial_rank, mode):
        device_mesh = self.build_device_mesh()
        x = torch.empty(0, 4, *(8,) * spatial_rank, device=self.device_type)
        kwargs = dict(size=(4,) * spatial_rank, mode=mode)
        dt_out = F.interpolate(distribute_tensor(x, device_mesh, [Shard(0)]), **kwargs)
        self.assertEqual(dt_out.full_tensor(), F.interpolate(x, **kwargs))

    @with_comms
    def test_pixel_shuffle_unshuffle(self):
        # The local kernel needs pixel_shuffle's local C to be a multiple of
        # r^2 and pixel_unshuffle's local H/W to be multiples of r, and the
        # rescaled output chunks must match torch.chunk's layout.
        mesh = self.build_device_mesh()
        ws = self.world_size
        r = 2
        unshuffle = lambda t: F.pixel_unshuffle(t, r)  # noqa: E731
        shuffle = lambda t: F.pixel_shuffle(t, r)  # noqa: E731
        # (fn, shape, shard dim, stays sharded)
        cases = [
            (unshuffle, (2 * ws - 1, 2, 4, 4), 0, True),  # uneven batch is fine
            (unshuffle, (1, ws, 4, 4), 1, True),
            (unshuffle, (1, 2, r * ws, 4), 2, True),
            (unshuffle, (1, 2, 4, r * ws), 3, True),
            (unshuffle, (1, ws + 1, 4, 4), 1, False),  # output chunks misalign
            (
                unshuffle,
                (1, 2, r * (ws + 1), 4),
                2,
                False,
            ),  # local H not a multiple of r
            (shuffle, (1, r * r * ws, 2, 2), 1, True),
            (
                shuffle,
                (1, r * r * (ws + 1), 2, 2),
                1,
                False,
            ),  # local C not a multiple of r^2
            (shuffle, (1, 4, ws, 2), 2, True),
            (shuffle, (1, 4, ws + 1, 2), 2, False),  # output chunks misalign
        ]
        for fn, shape, dim, stays_sharded in cases:
            x = (
                torch.arange(torch.Size(shape).numel(), device=self.device_type)
                .view(shape)
                .float()
            )
            dx = distribute_tensor(x, mesh, [Shard(dim)])
            with CommDebugMode() as comm_mode:
                out = fn(dx)
            self.assertEqual(out.full_tensor(), fn(x))
            self.assertEqual(out.placements == (Shard(dim),), stays_sharded)
            if stays_sharded:
                self.assertEqual(comm_mode.get_total_counts(), 0)

        partial = DTensor.from_local(
            torch.randn(1, 4, 2, 2, device=self.device_type), mesh, [Partial("max")]
        )
        out = shuffle(partial)
        self.assertEqual(out.placements, (Partial("max"),))
        self.assertEqual(out.full_tensor(), shuffle(partial.full_tensor()))

    @with_comms
    @parametrize("op_name", ["pixel_shuffle", "pixel_unshuffle"])
    @parametrize("shard_dim", [1, 2, 3])
    @parametrize("factor", [2, 3])
    def test_pixel_shuffle_out(self, op_name, shard_dim, factor):
        if self.world_size < 2:
            self.skipTest("Requires at least two ranks")
        mesh = self.build_device_mesh()
        if op_name == "pixel_shuffle":
            shape = [1, factor * factor, 2, 2]
            shape[shard_dim] = self.world_size * (
                factor * factor if shard_dim == 1 else 1
            )
        else:
            shape = [1, 1, factor * 2, factor * 2]
            shape[shard_dim] = self.world_size * (1 if shard_dim == 1 else factor)
        x = (
            torch.arange(torch.Size(shape).numel(), device=self.device_type)
            .reshape(shape)
            .float()
        )
        op = getattr(aten, op_name)
        expected = op.default(x, factor)
        dx = distribute_tensor(x, mesh, [Shard(shard_dim)])
        out = distribute_tensor(torch.zeros_like(expected), mesh, [Shard(shard_dim)])
        for _ in range(2):
            out.fill_(-1)
            with CommDebugMode() as comm_mode:
                result = op.out(dx, factor, out=out)
            self.assertIs(result, out)
            self.assertEqual(out.placements, (Shard(shard_dim),))
            self.assertEqual(out.full_tensor(), expected)
            self.assertEqual(comm_mode.get_total_counts(), 0)

    @with_comms
    @parametrize("op_name", ["pixel_shuffle", "pixel_unshuffle"])
    def test_pixel_shuffle_out_rejects_invalid_blocks(self, op_name):
        if self.world_size < 2:
            self.skipTest("Requires at least two ranks")
        mesh = self.build_device_mesh()
        factor = 2
        if op_name == "pixel_shuffle":
            shape, dim = (1, factor * factor * (2 * self.world_size - 1), 2, 2), 1
        else:
            shape, dim = (1, 1, factor * (self.world_size + 1), 4), 2
        x = torch.randn(shape, device=self.device_type)
        op = getattr(aten, op_name)
        expected = op.default(x, factor)
        dx = distribute_tensor(x, mesh, [Shard(dim)])
        out = distribute_tensor(torch.zeros_like(expected), mesh, [Shard(dim)])
        with self.assertRaisesRegex(RuntimeError, "no valid sharding strategy"):
            op.out(dx, factor, out=out)

    @with_comms
    def test_interpolation_upsample_ops(self):
        """Test forward and backward for F.interpolate with DTensor.

        Verifies output and gradient correctness for all interpolation modes
        across batch-shard, channel-shard, and replicate placements. Also
        checks that no communication occurs during forward or backward.
        """
        device_mesh = self.build_device_mesh()
        F = torch.nn.functional
        comm_mode = CommDebugMode()

        # Covers upsample forward and backward ops. "area" mode is excluded
        # here because it dispatches to adaptive_avg_pool2d (tested separately).
        test_configs = [
            # 1D: (N, C, L)
            ((8, 4, 16), dict(size=(8,), mode="linear", align_corners=True)),
            ((8, 4, 16), dict(size=(32,), mode="nearest")),
            # 2D: (N, C, H, W)
            ((8, 4, 8, 8), dict(size=(16, 16), mode="bilinear", align_corners=True)),
            ((8, 4, 8, 8), dict(size=(16, 16), mode="bilinear", antialias=True)),
            ((8, 4, 8, 8), dict(size=(16, 16), mode="bicubic", align_corners=True)),
            ((8, 4, 8, 8), dict(size=(16, 16), mode="bicubic", antialias=True)),
            ((8, 4, 8, 8), dict(size=(4, 4), mode="nearest")),
            # 3D: (N, C, D, H, W)
            (
                (8, 4, 4, 4, 4),
                dict(size=(8, 8, 8), mode="trilinear", align_corners=True),
            ),
        ]

        # lanczos is CPU-only; this branch is exercised when running without GPUs
        if self.device_type == "cpu":
            test_configs.append(
                ((8, 4, 8, 8), dict(size=(16, 16), mode="lanczos", antialias=True)),
            )

        placements_to_test = [[Shard(0)], [Shard(1)], [Replicate()]]

        for shape, kwargs in test_configs:
            for placements in placements_to_test:
                with self.subTest(shape=shape, placements=placements, **kwargs):
                    # Reference: plain tensor forward + backward
                    inp_ref = torch.randn(
                        shape, device=self.device_type, requires_grad=True
                    )
                    out_ref = F.interpolate(inp_ref, **kwargs)
                    out_ref.sum().backward()

                    # DTensor: forward + backward
                    inp = inp_ref.detach().clone().requires_grad_(True)
                    dt_inp = distribute_tensor(inp, device_mesh, placements)
                    with comm_mode:
                        dt_out = F.interpolate(dt_inp, **kwargs)
                        dt_out.sum().backward()
                    self.assertEqual(
                        comm_mode.get_total_counts(),
                        0,
                        lambda msg: f"{msg}\nUnexpected communication for "
                        f"{kwargs['mode']} with {placements}",
                    )

                    self.assertEqual(dt_out.full_tensor(), out_ref)
                    self.assertEqual(dt_out.placements, tuple(placements))
                    self.assertEqual(dt_inp.grad.full_tensor(), inp_ref.grad)

        # Forward-only tests for pooling ops (backward uses different ops)
        inp = torch.randn(8, 3, 16, 16, device=self.device_type)
        dt_inp = distribute_tensor(inp, device_mesh, [Shard(0)])

        # F.interpolate with area mode
        expected = F.interpolate(inp, size=(8, 8), mode="area")
        result = F.interpolate(dt_inp, size=(8, 8), mode="area")
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

        # F.adaptive_avg_pool2d
        expected = F.adaptive_avg_pool2d(inp, (4, 4))
        result = F.adaptive_avg_pool2d(dt_inp, (4, 4))
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

    @with_comms
    def test_normalization_ops(self):
        device_mesh = self.build_device_mesh()
        F = torch.nn.functional

        N, C, H, W = 8, 6, 4, 4
        inp = torch.randn(N, C, H, W, device=self.device_type)
        weight = torch.randn(C, device=self.device_type)
        bias = torch.randn(C, device=self.device_type)
        running_mean = torch.zeros(C, device=self.device_type)
        running_var = torch.ones(C, device=self.device_type)

        replicate = [Replicate()]
        dt_inp = distribute_tensor(inp, device_mesh, [Shard(0)])
        dt_weight = distribute_tensor(weight, device_mesh, replicate)
        dt_bias = distribute_tensor(bias, device_mesh, replicate)
        dt_running_mean = distribute_tensor(running_mean, device_mesh, replicate)
        dt_running_var = distribute_tensor(running_var, device_mesh, replicate)

        # batch_norm (eval mode) with batch-dim sharded input — falls back to replicate
        expected = F.batch_norm(inp, running_mean, running_var, weight, bias)
        result = F.batch_norm(
            dt_inp, dt_running_mean, dt_running_var, dt_weight, dt_bias
        )
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_replicate())

        # batch_norm with channel-dim sharding — forward + backward
        # Use C divisible by world_size for even channel sharding across ranks
        C_s = self.world_size * 2
        inp_s = torch.randn(N, C_s, H, W, device=self.device_type)
        weight_s = torch.randn(C_s, device=self.device_type)
        bias_s = torch.randn(C_s, device=self.device_type)

        ref_inp = inp_s.clone().detach().requires_grad_(True)
        ref_w = weight_s.clone().detach().requires_grad_(True)
        ref_b = bias_s.clone().detach().requires_grad_(True)
        dt_inp_c = distribute_tensor(
            inp_s.clone().detach().requires_grad_(True), device_mesh, [Shard(1)]
        )
        dt_w = distribute_tensor(
            weight_s.clone().detach().requires_grad_(True), device_mesh, [Shard(0)]
        )
        dt_b = distribute_tensor(
            bias_s.clone().detach().requires_grad_(True), device_mesh, [Shard(0)]
        )
        dt_rmean = distribute_tensor(
            torch.zeros(C_s, device=self.device_type), device_mesh, [Shard(0)]
        )
        dt_rvar = distribute_tensor(
            torch.ones(C_s, device=self.device_type), device_mesh, [Shard(0)]
        )

        expected_out = F.batch_norm(
            ref_inp,
            torch.zeros(C_s, device=self.device_type),
            torch.ones(C_s, device=self.device_type),
            ref_w,
            ref_b,
            training=True,
        )
        comm_mode = CommDebugMode()
        with comm_mode:
            result_out = F.batch_norm(
                dt_inp_c,
                dt_rmean,
                dt_rvar,
                dt_w,
                dt_b,
                training=True,
            )
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(result_out.full_tensor(), expected_out)
        self.assertEqual(result_out.placements, dt_inp_c.placements)

        expected_out.sum().backward()
        with comm_mode:
            result_out.sum().backward()
        self.assertEqual(comm_mode.get_total_counts(), 0)
        self.assertEqual(dt_inp_c.grad.full_tensor(), ref_inp.grad)
        self.assertEqual(dt_inp_c.grad.placements, dt_inp_c.placements)
        self.assertEqual(dt_w.grad.full_tensor(), ref_w.grad)
        self.assertEqual(dt_w.grad.placements, dt_w.placements)
        self.assertEqual(dt_b.grad.full_tensor(), ref_b.grad)
        self.assertEqual(dt_b.grad.placements, dt_b.placements)

        # group_norm with batch-dim sharding — scalar N/C/HxW args are adjusted
        num_groups = 3
        expected = F.group_norm(inp, num_groups, weight, bias)
        result = F.group_norm(dt_inp, num_groups, dt_weight, dt_bias)
        self.assertEqual(result.full_tensor(), expected)
        self.assertTrue(result.placements[0].is_shard(0))

        # group_norm with weight=None, bias=None (affine=False)
        expected_no_affine = F.group_norm(inp, num_groups)
        result_no_affine = F.group_norm(dt_inp, num_groups)
        self.assertEqual(result_no_affine.full_tensor(), expected_no_affine)
        self.assertTrue(result_no_affine.placements[0].is_shard(0))

        # Batch-sharded GroupNorm backward, including bias-only affine parameters.
        batch = self.world_size * 2
        group_input = torch.randn(batch, C, H, W, device=self.device_type)
        for use_weight, use_bias in [
            (True, True),
            (False, False),
            (False, True),
            (True, False),
        ]:
            with self.subTest(use_weight=use_weight, use_bias=use_bias):
                ref_input = group_input.detach().clone().requires_grad_(True)
                dt_input = distribute_tensor(
                    group_input.detach().clone().requires_grad_(True),
                    device_mesh,
                    [Shard(0)],
                )
                ref_weight = (
                    weight.detach().clone().requires_grad_(True) if use_weight else None
                )
                ref_bias = (
                    bias.detach().clone().requires_grad_(True) if use_bias else None
                )
                dt_weight_bwd = (
                    distribute_tensor(
                        ref_weight.detach().clone().requires_grad_(True),
                        device_mesh,
                        replicate,
                    )
                    if use_weight
                    else None
                )
                dt_bias_bwd = (
                    distribute_tensor(
                        ref_bias.detach().clone().requires_grad_(True),
                        device_mesh,
                        replicate,
                    )
                    if use_bias
                    else None
                )
                ref_output = F.group_norm(ref_input, num_groups, ref_weight, ref_bias)
                dt_output = F.group_norm(
                    dt_input, num_groups, dt_weight_bwd, dt_bias_bwd
                )
                self.assertEqual(dt_output.full_tensor(), ref_output)
                ref_output.sum().backward()
                dt_output.sum().backward()
                self.assertEqual(dt_input.grad.full_tensor(), ref_input.grad)
                if use_weight:
                    self.assertEqual(dt_weight_bwd.grad.full_tensor(), ref_weight.grad)
                if use_bias:
                    self.assertEqual(dt_bias_bwd.grad.full_tensor(), ref_bias.grad)


class TestIntegerPartialStrategyGates(TestCase):
    hw_classification = HardwareClassification.GENERIC

    @staticmethod
    def _partials(rules):
        return [r[0].reduce_op for r in rules if isinstance(r[0], Partial)]

    def test_integer_partial_gates(self):
        # Integer avg_pool (and its backward) truncates and integer
        # interpolation rounds, so Partial must not pass through them. Nearest
        # backward sums grads, and an integer average truncates per rank, so
        # integer grads keep only Partial("sum") (complex grads keep both).
        from torch.distributed.tensor._dtensor_spec import TensorMeta
        from torch.distributed.tensor._ops._math_ops import (
            interp_pool_1out_2in_strategy,
            interp_upsample_1out_1in_strategy,
            pooling_single_dim_strategy,
        )

        def meta(dtype):
            return TensorMeta(torch.Size([1, 3, 2, 2]), (12, 4, 2, 1), dtype)

        for dtype, expected in ((torch.int64, []), (torch.float32, ["sum", "avg"])):
            pool_args = (meta(dtype), [1, 2], [1, 2], [0, 0], False, True, None)
            rules = pooling_single_dim_strategy(aten.avg_pool2d.default, pool_args, {})
            self.assertEqual(self._partials(rules), expected, msg=str(dtype))
            bwd_args = (meta(dtype), meta(dtype), [1, 2], [1, 2], [0, 0])
            bwd_args += (False, True, None)
            rules = interp_pool_1out_2in_strategy(
                aten.avg_pool2d_backward.default, bwd_args, {}
            )
            self.assertEqual(self._partials(rules), expected, msg=str(dtype))

        for op, dtype, expected in (
            (aten.upsample_nearest2d_backward.default, torch.uint8, ["sum"]),
            (aten.upsample_nearest2d_backward.default, torch.float32, ["sum", "avg"]),
            # complex grads do not truncate, so Partial("avg") is kept
            (aten.upsample_nearest2d_backward.default, torch.complex64, ["sum", "avg"]),
            (aten.upsample_nearest2d.default, torch.complex64, ["sum", "avg"]),
            (aten.upsample_nearest2d.default, torch.uint8, ["sum", "avg"]),
            (aten.upsample_bilinear2d.default, torch.uint8, []),
            (aten.upsample_bilinear2d.default, torch.float32, ["sum", "avg"]),
        ):
            rules = interp_upsample_1out_1in_strategy(op, (meta(dtype), [4, 4]), {})
            self.assertEqual(self._partials(rules), expected, msg=f"{op} {dtype}")


class TestPointwiseLossRegistration(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_mean_backward_has_no_sharded_strategy(self):
        # The custom op handler rewrites "mean" backwards, so only direct sharding
        # propagation reaches this rule. It must keep them replicated: the kernel
        # divides by its input's numel, and on a shard that is the local numel.
        from torch.distributed.tensor._dtensor_spec import TensorMeta
        from torch.distributed.tensor._ops._math_ops import (
            pointwise_loss_single_dim_strategy as strategy,
        )

        def meta(*shape):
            return TensorMeta(torch.Size(shape), (1,) * len(shape), torch.float32)

        op = aten.mse_loss_backward.default
        args = (meta(), meta(8, 3), meta(8, 3))
        self.assertEqual(strategy(op, (*args, 1), {}), [])
        self.assertNotEqual(strategy(op, (*args, 2), {}), [])

    def test_squeeze_check_with_symbolic_shapes(self):
        # torch.compile(dynamic=True) passes symbolic shapes, which must not be
        # hashed, and unbacked ones must not be guarded on: equal shapes get the
        # same strategies as static ones, and ones that may differ replicate.
        from torch._dynamo.source import ConstantSource
        from torch.distributed.tensor._dtensor_spec import TensorMeta
        from torch.distributed.tensor._ops._math_ops import (
            pointwise_loss_single_dim_strategy as strategy,
        )
        from torch.fx.experimental.symbolic_shapes import ShapeEnv

        shape_env = ShapeEnv()
        n = shape_env.create_symintnode(
            shape_env.create_symbol(8, ConstantSource("n")), hint=8
        )

        def meta(*shape):
            return TensorMeta(torch.Size(shape), (1,) * len(shape), torch.float32)

        op = aten.binary_cross_entropy.default
        expected = repr(strategy(op, (meta(8, 3), meta(8, 3), None, 1), {}))
        self.assertIn("Partial(avg)", expected)
        symbolic = strategy(op, (meta(n, 3), meta(n, 3), None, 1), {})
        self.assertEqual(repr(symbolic), expected)
        self.assertEqual(strategy(op, (meta(n, 1), meta(n), None, 1), {}), [])
        u0, u1 = shape_env.create_unbacked_symint(), shape_env.create_unbacked_symint()
        self.assertEqual(strategy(op, (meta(u0, 3), meta(u1, 3), None, 1), {}), [])
        self.assertEqual(shape_env.guards, [])

    def test_overloads_registered(self):
        # Every overload has the full-mesh filter; only backward overloads get
        # the "mean" custom op handler.
        from torch.distributed.tensor._ops._math_ops import (
            _pointwise_loss_backward_handler,
            _pointwise_loss_full_mesh_strategy_filter,
        )

        strategies = (
            DTensor._op_dispatcher.sharding_propagator.op_single_dim_strategy_funcs
        )
        handlers = DTensor._op_dispatcher._custom_op_handlers
        packets = {
            aten.binary_cross_entropy: False,
            aten.binary_cross_entropy_with_logits: False,
            aten.huber_loss: False,
            aten.mse_loss: False,
            aten.smooth_l1_loss: False,
            aten.soft_margin_loss: False,
            aten.binary_cross_entropy_backward: True,
            aten.huber_loss_backward: True,
            aten.mse_loss_backward: True,
            aten.smooth_l1_loss_backward: True,
            aten.soft_margin_loss_backward: True,
        }
        for packet, is_backward in packets.items():
            for op in packet.op_overloads():
                self.assertIs(
                    strategies[op].full_mesh_strategy_filter,
                    _pointwise_loss_full_mesh_strategy_filter,
                    msg=str(op),
                )
                self.assertEqual(
                    handlers.get(op) is _pointwise_loss_backward_handler,
                    is_backward,
                    msg=str(op),
                )


instantiate_device_type_tests(DTensorBoolReductionTest, globals())
instantiate_device_type_tests(DTensorBoolReduction2DMeshTest, globals())
instantiate_device_type_tests(DTensorLogsumexpTest, globals())
instantiate_parametrized_tests(DistMathOpsTest)
DistMathOpsTestWithLocalTensor = create_local_tensor_test_class(
    DistMathOpsTest, base_class=LocalDTensorContinuousTestBase
)

if __name__ == "__main__":
    run_tests()
