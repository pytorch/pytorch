# Copyright (c) Meta Platforms, Inc. and affiliates
# Owner(s): ["oncall: distributed"]

import copy
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch._dynamo.utils import deepcopy_to_fake_tensor
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed._functional_collectives import all_gather_tensor
from torch.distributed._local_tensor import (
    _LocalContiguous,
    _without_torch_function_modes,
    local_tensor_mode,
    LocalIntNode,
    LocalRunnerMode,
    LocalTensor,
    LocalTensorMode,
    maybe_disable_local_tensor_mode,
    maybe_run_for_local_tensor,
    rank_map,
    tensor_map,
)
from torch.distributed.tensor import (
    DeviceMesh,
    distribute_tensor,
    DTensor,
    init_device_mesh,
    Partial,
    Replicate,
    Shard,
    zeros,
)
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp
from torch.overrides import TorchFunctionMode
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    subtest,
    TestCase,
)
from torch.testing._internal.distributed._tensor.common_dtensor import reduce_local_int
from torch.utils import _pytree as pytree


class _RejectPlainTensors(TorchFunctionMode):
    """
    Fails any torch function call that receives a plain (non-LocalTensor) tensor.

    Stands in for user modes that only know about user-visible tensors, e.g. a
    type checker that rejects tensors it has not annotated. LocalTensor's
    per-rank tensors are implementation details such a mode must never see.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        for arg in pytree.tree_leaves((args, kwargs)):
            if isinstance(arg, torch.Tensor) and not isinstance(arg, LocalTensor):
                raise AssertionError(f"TorchFunctionMode saw a plain tensor in {func}")
        return func(*args, **kwargs)


class _RecordCalls(TorchFunctionMode):
    """Records the name of every torch function call it sees."""

    def __init__(self):
        super().__init__()
        self.calls: list[str] = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        self.calls.append(str(func))
        return func(*args, **(kwargs or {}))


@torch.library.custom_op(
    "test_local_tensor::alloc_on_meta_with_inner_mode", mutates_args=()
)
def _alloc_on_meta_with_inner_mode(x: torch.Tensor) -> torch.Tensor:
    with torch.device("meta"):
        m = torch.empty(x.shape)
    inner = _RecordCalls()
    with inner:
        torch.zeros(1)
    return torch.tensor([int(m.device.type == "meta"), len(inner.calls)])


@_alloc_on_meta_with_inner_mode.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty(2, dtype=torch.int64)


class LocalTensorTestBase(TestCase):
    def assertEqual(self, lhs, rhs, **kwargs):
        mode = local_tensor_mode()
        with nullcontext() if mode is None else mode.disable():
            if isinstance(lhs, LocalTensor) and isinstance(rhs, LocalTensor):
                if not (isinstance(lhs, LocalTensor) and isinstance(rhs, LocalTensor)):
                    raise AssertionError("Expected both lhs and rhs to be LocalTensor")
                super().assertEqual(lhs._ranks, rhs._ranks)
                for r in lhs._ranks:
                    super().assertEqual(
                        lhs._local_tensors[r],
                        rhs._local_tensors[r],
                        lambda m: f"rank {r}: {m}",
                    )
            elif isinstance(lhs, LocalTensor) or isinstance(rhs, LocalTensor):
                lhs, rhs = (lhs, rhs) if isinstance(lhs, LocalTensor) else (rhs, lhs)
                for r in lhs._ranks:
                    super().assertEqual(
                        lhs._local_tensors[r], rhs, lambda m: f"rank {r}: {m}"
                    )
            else:
                return super().assertEqual(lhs, rhs, **kwargs)

    @property
    def world_size(self):
        raise NotImplementedError("override world-size in your subclass")

    def build_device_mesh(self) -> DeviceMesh:
        return init_device_mesh("cpu", (self.world_size,))


class LocalTensorRankTest(LocalTensorTestBase):
    def setUp(self):
        super().setUp()
        self._current_rank = 0

    def tearDown(self):
        super().tearDown()
        if dist.is_initialized():
            dist.destroy_process_group()

    def run(self, result=None):
        # save the original test method
        test_name = self.id().split(".")[-1]
        original_test = getattr(self, test_name)

        # replace the original test with new test that loops ranks
        def rank_loop_wrapper():
            for rank in range(self.world_size):
                if dist.is_initialized():
                    dist.destroy_process_group()
                torch.distributed.init_process_group(
                    "fake", rank=rank, world_size=self.world_size
                )
                self._current_rank = rank
            original_test()

        setattr(self, test_name, rank_loop_wrapper)
        return super().run(result)

    @property
    def rank(self):
        if not dist.is_initialized():
            raise AssertionError("Process group is not initialized!")
        # Can't use dist.get_rank() because it is patched inside LocalTensorMode
        # to return a multi-rank SymInt, which isn't hashable for dict indexing
        # (self._local_tensors[self.rank]).
        return self._current_rank


class LocalTensorWorldTest(LocalTensorTestBase):
    rank = 0

    def setUp(self):
        super().setUp()
        torch.distributed.init_process_group(
            "fake",
            rank=self.rank,
            world_size=self.world_size,
        )

    def tearDown(self):
        super().tearDown()
        try:
            dist.destroy_process_group()
        except AssertionError:
            pass


class TestLocalTensorDistribute(LocalTensorWorldTest):
    hw_classification = HardwareClassification.ACCELERATOR
    world_size = 4

    @parametrize("mesh_shape", [subtest((4,), "flat"), subtest((2, 2), "grid")])
    @parametrize("op", ["add_", "copy_", "add_out"])
    def test_replicate_plain_tensor_mutation(self, device, mesh_shape, op):
        initial = torch.zeros(4, 2, device=device)
        update = torch.ones_like(initial)
        with LocalTensorMode(self.world_size) as mode:
            mesh = init_device_mesh(self.device_type, mesh_shape)
            repl = [Replicate()] * mesh.ndim
            acc = distribute_tensor(initial, mesh, repl)
            sharded = [Shard(0)] + repl[1:]
            rhs = distribute_tensor(update, mesh, sharded).redistribute(placements=repl)
            if op == "add_out":
                result = torch.add(acc, rhs, out=acc)
            else:
                result = getattr(acc, op)(rhs)
            self.assertIs(result, acc)
            self.assertEqual(acc.to_local(), update)

            local = acc.to_local()
            self.assertIsInstance(local, LocalTensor)
            with mode.disable():
                local._local_tensors[0].add_(1)
                for rank in range(1, self.world_size):
                    self.assertEqual(local._local_tensors[rank], update)

    def test_replicate_plain_tensor_batch_norm(self, device):
        inp = torch.arange(32, device=device, dtype=torch.float32).reshape(4, 2, 2, 2)
        mean = torch.zeros(2, device=device)
        var = torch.ones(2, device=device)
        ref_mean, ref_var = mean.clone(), var.clone()
        expected = F.batch_norm(inp, ref_mean, ref_var, training=True, momentum=0.1)
        with LocalTensorMode(self.world_size):
            mesh = init_device_mesh(self.device_type, (self.world_size,))
            repl = [Replicate()]
            # Sharding creates LocalTensor locals so batch_norm runs once per rank.
            x = distribute_tensor(inp, mesh, [Shard(0)]).redistribute(placements=repl)
            dt_mean = distribute_tensor(mean, mesh, repl)
            dt_var = distribute_tensor(var, mesh, repl)
            result = F.batch_norm(x, dt_mean, dt_var, training=True, momentum=0.1)
            self.assertEqual(result.to_local(), expected)
            self.assertEqual(dt_mean.to_local(), ref_mean)
            self.assertEqual(dt_var.to_local(), ref_var)


instantiate_device_type_tests(TestLocalTensorDistribute, globals())


@instantiate_parametrized_tests
class TestLocalTensorWorld2(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 2

    def test_local_tensor_dtype_consistency(self):
        """Test that LocalTensor enforces dtype consistency."""
        shape = (2, 3)

        inconsistent_tensors = {
            0: torch.randn(shape, dtype=torch.float32),
            1: torch.randn(shape, dtype=torch.float64),  # Different dtype
        }

        with self.assertRaises(AssertionError):
            LocalTensor(inconsistent_tensors)

    def test_local_tensor_creation_fails_with_grad_tensors(self):
        """Test that LocalTensor creation fails when local tensors have requires_grad=True."""
        shape = (2, 3)
        dtype = torch.float32

        # Create sample local tensors for different ranks
        local_tensors = {
            0: torch.randn(shape, dtype=dtype, requires_grad=True),
            1: torch.randn(shape, dtype=dtype, requires_grad=True),
        }

        with self.assertRaises(AssertionError):
            LocalTensor(local_tensors)

    def test_local_tensor_mode(self):
        """Test LocalTensorMode functionality."""
        shape = (2, 3)
        dtype = torch.float32

        # Create identical local tensors for consistency tests
        base_tensor = torch.randn(shape, dtype=dtype)
        identical_local_tensors = {
            0: base_tensor.clone(),
            1: base_tensor.clone(),
        }

        lt = LocalTensor(identical_local_tensors)

        with LocalTensorMode(lt._ranks):
            result = lt + 1.0
            self.assertIsInstance(result, LocalTensor)

            regular = torch.ones(2, 2)
            regular_result = regular + 1.0
            self.assertIsInstance(regular, LocalTensor)
            self.assertIsInstance(regular_result, LocalTensor)

    def test_empty_local_tensors(self):
        """Test behavior with empty local tensors dict."""
        with self.assertRaises(ValueError):
            LocalTensor({})

    def test_scalar_mul_reduction_bug(self):
        with LocalTensorMode(self.world_size):
            mesh = self.build_device_mesh()

            tensor = torch.tensor([10, 10]).float()
            dt = distribute_tensor(tensor, device_mesh=mesh, placements=[Shard(0)])
            y = dt.sum() * 1  # noqa: F841

            tensor = torch.arange(10).reshape(10, 1).float().requires_grad_()
            dt = distribute_tensor(tensor, device_mesh=mesh, placements=[Shard(0)])

            print(dt.sum() * 1, dt.sum() * 2, dt.sum() * 3)

    def test_uneven_sharding_mean_bug(self):
        with LocalTensorMode(self.world_size):
            mesh = self.build_device_mesh()
            tensor = torch.arange(12).reshape(-1, 4).float()

            dt = distribute_tensor(tensor, device_mesh=mesh, placements=[Shard(0)])

            mean = dt.mean()
            self.assertEqual(mean.placements, [Replicate()])
            full = mean.full_tensor()
            self.assertEqual(tensor.mean(), full)

    def test_uneven_sharding_prod(self):
        with LocalTensorMode(self.world_size):
            mesh = self.build_device_mesh()
            tensor = (torch.arange(12) + 1).reshape(-1, 4).float()

            dt = distribute_tensor(tensor, device_mesh=mesh, placements=[Shard(0)])

            x = dt.prod()
            full = x.full_tensor()
            self.assertEqual(tensor.prod(), full)

    def test_even_sharding_mean_is_partial(self):
        with LocalTensorMode(self.world_size):
            mesh = self.build_device_mesh()
            tensor = torch.arange(16).reshape(4, 4).float()

            dt = distribute_tensor(tensor, device_mesh=mesh, placements=[Shard(0)])

            mean = dt.mean()
            full = mean.full_tensor()
            self.assertEqual(tensor.mean(), full)
            self.assertEqual(mean.placements, [Partial("avg")])

    def test_local_int_node_sym_min(self):
        node1 = LocalIntNode({0: 10, 1: 5})
        node2 = LocalIntNode({0: 7, 1: 8})
        result = node1.sym_min(node2)
        self.assertEqual(result._local_ints[0], 7)
        self.assertEqual(result._local_ints[1], 5)

    def test_local_int_node_le(self):
        node1 = LocalIntNode({0: 3, 1: 4})
        node2 = LocalIntNode({0: 10, 1: 10})
        result = node1.le(node2)
        self.assertTrue(bool(result))

    def test_local_int_node_has_no_hint(self):
        node = LocalIntNode({0: 3, 1: 5})
        self.assertFalse(node.has_hint())
        self.assertFalse(torch.SymInt(node).has_hint())

    @parametrize("full_slice", [False, True])
    @parametrize("leading_one", [False, True])
    def test_index_put_with_rank_varying_rows(self, full_slice, leading_one):
        """Indexed assignment whose value has a different row count per rank,
        optionally behind a constant size-1 leading dim (which gets stripped)."""
        values = {
            0: torch.arange(6.0).reshape(3, 2),
            1: torch.arange(10.0).reshape(5, 2),
        }
        indices = {0: torch.tensor([2, 0, 1]), 1: torch.tensor([4, 3, 2, 1, 0])}
        with LocalTensorMode(self.world_size):
            out = LocalTensor({r: torch.zeros_like(v) for r, v in values.items()})
            index = LocalTensor(indices)
            value = LocalTensor(values)
            if leading_one:
                value = value.unsqueeze(0)
            out[(index, slice(None)) if full_slice else index] = value
        for r, v in values.items():
            expected = torch.zeros_like(v)
            expected[indices[r]] = v
            self.assertEqual(out._local_tensors[r], expected)

    def test_per_rank_bookkeeping_hidden_from_torch_function_modes(self):
        """LocalTensor's simulator work (per-rank ops, comparing and copying the
        per-rank tensors, per-rank RNG state) must not expose per-rank tensors
        to user TorchFunctionModes. Each operation runs under a mode that
        rejects plain tensors and its result is checked outside the mode; a
        final positive control checks that the mode does fire on a leak."""
        replicated = {0: torch.tensor([1.0, 2.0]), 1: torch.tensor([1.0, 2.0])}
        rank_ints = {0: torch.tensor([1, 2]), 1: torch.tensor([3, 4])}
        mats = {
            0: torch.arange(6.0).reshape(2, 3),
            1: torch.arange(6.0).reshape(2, 3) + 10,
        }

        def enter_nested_mode():
            with LocalTensorMode(self.world_size):
                pass

        def check_deepcopy(out):
            self.assertEqual(out, lt_mats)
            for r, mat in mats.items():
                self.assertIsNot(out._local_tensors[r], mat)

        def check_contiguous(out):
            self.assertTrue(out.is_contiguous())
            self.assertEqual(out, LocalTensor({r: m.t() for r, m in mats.items()}))

        def check_reconcile(out):
            self.assertEqual(out, replicated[0])
            self.assertFalse(out.requires_grad)

        with LocalTensorMode(self.world_size):
            mesh = self.build_device_mesh()
            lt_replicated = LocalTensor(replicated)
            lt_ints = LocalTensor(rank_ints)
            lt_mats = LocalTensor(mats)
            lt_mats_copy = LocalTensor({r: m.clone() for r, m in mats.items()})
            cases = {
                "construct": (
                    lambda: LocalTensor(mats),
                    lambda out: self.assertEqual(out, lt_mats),
                ),
                "tolist_replicated": (
                    lt_replicated.tolist,
                    lambda out: self.assertEqual(out, [1.0, 2.0]),
                ),
                "tolist_per_rank_ints": (
                    lt_ints.tolist,
                    lambda out: self.assertEqual(
                        [x.node._local_ints for x in out],
                        [{0: 1, 1: 3}, {0: 2, 1: 4}],
                    ),
                ),
                "reconcile": (lt_replicated.reconcile, check_reconcile),
                "numpy": (
                    lt_replicated.numpy,
                    lambda out: self.assertEqual(out.tolist(), [1.0, 2.0]),
                ),
                "is_contiguous": (lt_mats.is_contiguous, self.assertTrue),
                "contiguous": (lambda: lt_mats.t().contiguous(), check_contiguous),
                "contiguous_kwargs": (
                    lambda: _LocalContiguous.apply(
                        lt_mats.t(), memory_format=torch.contiguous_format
                    ),
                    check_contiguous,
                ),
                "repr": (
                    lambda: repr(lt_mats),
                    lambda out: self.assertIn("LocalTensor(", out),
                ),
                "deepcopy": (lambda: copy.deepcopy(lt_mats), check_deepcopy),
                "sync_meta": (lt_mats._sync_meta, None),
                "manual_seed": (lambda: torch.manual_seed(0), None),
                "enter_mode": (enter_nested_mode, None),
                # The DTensor constructor reads storage_offset from C++, which
                # dispatches into LocalTensor without a torch function call, so
                # the user mode is still active inside __torch_dispatch__. The
                # Replicate broadcast writes into its input, hence the copy.
                "distribute_tensor": (
                    lambda: distribute_tensor(lt_mats_copy, mesh, [Replicate()]),
                    lambda out: self.assertEqual(
                        out.to_local(), LocalTensor(dict.fromkeys(mats, mats[0]))
                    ),
                ),
            }
            for name, (op, check) in cases.items():
                with self.subTest(op=name):
                    with _RejectPlainTensors():
                        out = op()
                    if check is not None:
                        check(out)

            with self.assertRaisesRegex(AssertionError, "saw a plain tensor"):
                with _RejectPlainTensors():
                    torch.add(mats[0], 1)

    def test_subclass_dispatch_hidden_from_torch_function_modes(self):
        """With no LocalTensorMode active, an op C++ issues without a torch
        function call (here the DTensor constructor reading storage_offset)
        goes through LocalTensor.__torch_dispatch__, which re-dispatches it
        under a LocalTensorMode. A user mode must see the same calls as when
        the DTensor wraps a plain tensor, as on a real rank."""
        mesh = self.build_device_mesh()
        plain = torch.arange(4.0)
        lt = LocalTensor({r: torch.arange(4.0) for r in range(self.world_size)})
        spec = DTensorSpec(
            mesh,
            (Replicate(),),
            tensor_meta=TensorMeta(plain.shape, plain.stride(), plain.dtype),
        )

        def construct_then_add(local):
            recorder = _RecordCalls()
            with recorder:
                dt = DTensor(local, spec, requires_grad=False)
                torch.add(local, 1)
            return dt, recorder.calls

        _, real_rank_calls = construct_then_add(plain)
        dt, calls = construct_then_add(lt)
        self.assertListEqual(calls, real_rank_calls)
        self.assertEqual(calls[-1], str(torch.add))
        self.assertIs(dt._local_tensor, lt)

    def test_mesh_coordinates_hidden_from_torch_function_modes(self):
        """LocalTensorMode computes every rank's mesh coordinates on first use,
        while a real rank reads its own from an attribute. A user mode must see
        the same calls as on a real rank, whether the mesh was built outside
        LocalTensorMode (plain rank map) or inside it (LocalTensor rank map)."""
        mesh_outside = self.build_device_mesh()
        recorder = _RecordCalls()
        with recorder:
            mesh_outside.get_coordinate()
        real_rank_calls = recorder.calls

        with LocalTensorMode(self.world_size) as lm:
            mesh_inside = self.build_device_mesh()
            for label, mesh in (("outside", mesh_outside), ("inside", mesh_inside)):
                with self.subTest(mesh_built=label):
                    # Both meshes map to the same coordinate cache entry, so
                    # without clearing it the second subtest would hit the
                    # cache and never compute the coordinates under test.
                    lm._coordinate_cache.clear()
                    recorder = _RecordCalls()
                    with recorder:
                        coords = mesh.get_coordinate()
                    self.assertListEqual(recorder.calls, real_rank_calls)
                    self.assertEqual(
                        [c.node._local_ints for c in coords], [{0: 0, 1: 1}]
                    )

    def test_rng_state_save_restore_hidden_from_torch_function_modes(self):
        """Running code once per rank saves and restores the RNG state around
        each rank's run, which on accelerator hosts constructs torch.device
        objects (CPU-only hosts make no visible calls either way). Each rank's
        run must show a user mode exactly what a real rank's run shows."""

        @maybe_run_for_local_tensor
        def add_one(x):
            return x + 1

        def record(fn):
            recorder = _RecordCalls()
            with recorder:
                out = fn()
            return out, recorder.calls

        plain = torch.zeros(2)
        lt = LocalTensor({r: torch.zeros(2) for r in range(self.world_size)})
        real_rank_calls = {
            "maybe_run_for_local_tensor": record(lambda: add_one(plain))[1],
            "manual_seed_per_rank": record(lambda: torch.manual_seed(1))[1],
            "initial_seed": record(torch.initial_seed)[1],
        }
        self.assertEqual(
            real_rank_calls["maybe_run_for_local_tensor"], [str(torch.Tensor.add)]
        )
        per_rank_seed = torch.SymInt(LocalIntNode({0: 1, 1: 2}))
        with LocalTensorMode(self.world_size):
            cases = {
                "maybe_run_for_local_tensor": (
                    lambda: add_one(lt),
                    lambda out: self.assertEqual(
                        out,
                        LocalTensor({r: torch.ones(2) for r in range(self.world_size)}),
                    ),
                ),
                "manual_seed_per_rank": (
                    lambda: torch.manual_seed(per_rank_seed),
                    None,
                ),
                "initial_seed": (
                    torch.initial_seed,
                    lambda out: self.assertEqual(out.node._local_ints, {0: 1, 1: 2}),
                ),
            }
            for name, (fn, check) in cases.items():
                with self.subTest(op=name):
                    out, calls = record(fn)
                    self.assertListEqual(calls, real_rank_calls[name] * self.world_size)
                    if check is not None:
                        check(out)

    def test_inner_torch_function_modes_work_inside_dispatched_ops(self):
        """Hiding outer TorchFunctionModes during dispatch must not disable
        inner modes (such as torch.device) or subclass __torch_function__,
        whether entered with an empty or non-empty outer mode stack."""
        expected = torch.tensor([1, 1])
        plain = torch.zeros(2, 3)
        self.assertEqual(_alloc_on_meta_with_inner_mode(plain), expected)

        lt = LocalTensor({r: torch.zeros(2, 3) for r in range(self.world_size)})
        for use_outer in (False, True):
            outer_ctx = _RejectPlainTensors if use_outer else nullcontext
            with self.subTest(path="LocalTensorMode_lt", outer_mode=use_outer):
                with LocalTensorMode(self.world_size), outer_ctx():
                    out = _alloc_on_meta_with_inner_mode(lt)
                self.assertEqual(out, expected)

            with self.subTest(path="subclass_dispatch", outer_mode=use_outer):
                with outer_ctx():
                    out = _alloc_on_meta_with_inner_mode(lt)
                self.assertEqual(out, expected)

        with self.subTest(path="LocalTensorMode_plain"):
            with LocalTensorMode(self.world_size):
                out = _alloc_on_meta_with_inner_mode(plain)
            self.assertEqual(out, expected)

        with self.subTest(path="LocalTensorMode_plain_with_outer_recorder"):
            recorder = _RecordCalls()
            with LocalTensorMode(self.world_size), recorder:
                out = _alloc_on_meta_with_inner_mode(plain)
            self.assertEqual(out, expected)
            self.assertEqual(len(recorder.calls), 1)

        op = torch.ops.test_local_tensor.alloc_on_meta_with_inner_mode.default
        with self.subTest(path="direct_LocalTensor_dispatch_with_outer_mode"):
            with _RejectPlainTensors():
                out = LocalTensor.__torch_dispatch__(op, (LocalTensor,), (lt,), {})
            self.assertEqual(out, expected)

        with self.subTest(path="direct_LocalTensorMode_dispatch_with_outer_mode"):
            with LocalTensorMode(self.world_size) as lm, _RejectPlainTensors():
                out = lm.__torch_dispatch__(op, (LocalTensor,), (lt,), {})
            self.assertEqual(out, expected)

        class _TrackSubclass(torch.Tensor):
            calls: list[str] = []

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                cls.calls.append(str(func))
                return super().__torch_function__(func, types, args, kwargs or {})

        with self.subTest(path="without_modes_stack_order_and_subclass"):
            outer1 = _RecordCalls()
            outer2 = _RecordCalls()
            sub = _TrackSubclass(torch.ones(2))
            _TrackSubclass.calls = []
            with outer1, outer2:
                with _without_torch_function_modes():
                    self.assertEqual(torch._C._len_torch_function_stack(), 0)
                    with torch.device("meta"):
                        meta_t = torch.empty(2)
                    inner = _RecordCalls()
                    with inner:
                        torch.zeros(1)
                    _ = sub + 1
                self.assertEqual(torch._C._len_torch_function_stack(), 2)
                self.assertIs(torch._C._get_function_stack_at(0), outer1)
                self.assertIs(torch._C._get_function_stack_at(1), outer2)
                with self.assertRaisesRegex(RuntimeError, "restore_check"):
                    with _without_torch_function_modes():
                        raise RuntimeError("restore_check")
                self.assertEqual(torch._C._len_torch_function_stack(), 2)
                self.assertIs(torch._C._get_function_stack_at(0), outer1)
                self.assertIs(torch._C._get_function_stack_at(1), outer2)
            self.assertEqual(meta_t.device.type, "meta")
            self.assertEqual(len(inner.calls), 1)
            self.assertEqual(len(_TrackSubclass.calls), 1)
            self.assertEqual(outer1.calls, [])
            self.assertEqual(outer2.calls, [])

    def test_deepcopy_to_fake_tensor_with_local_tensor(self):
        """LocalTensor.__deepcopy__ must cooperate with FakeCopyMode, preserve
        Parameter/Buffer metadata, aliasing, strides, memo identity, and
        mismatched rank sets, while hiding per-rank copies from user modes."""

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.buf_even = torch.nn.Buffer(
                    LocalTensor({0: torch.ones(4), 1: torch.ones(4) * 2})
                )
                self.register_buffer(
                    "buf_uneven",
                    LocalTensor({0: torch.ones(2, 3), 1: torch.ones(4, 3)}),
                )
                self.weight = torch.nn.Parameter(
                    LocalTensor({0: torch.ones(4), 1: torch.ones(4) * 3})
                )

            def forward(self, x):
                return x * self.buf_even + self.weight

        mod = Mod()
        fake_mode = FakeTensorMode()
        mod_fake = deepcopy_to_fake_tensor(mod, fake_mode)
        self.assertIsInstance(mod_fake.weight, torch.nn.Parameter)
        self.assertIsInstance(mod_fake.buf_even, torch.nn.Buffer)
        self.assertTrue(mod_fake.weight.requires_grad)
        self.assertTrue(mod_fake.weight.is_leaf)
        self.assertIsNone(mod_fake.weight.grad_fn)
        for name in ("buf_even", "buf_uneven", "weight"):
            t = getattr(mod_fake, name)
            self.assertIsInstance(t, LocalTensor)
            for r in t._ranks:
                self.assertIsInstance(t._local_tensors[r], FakeTensor)

        gm = symbolic_trace(mod)
        with fake_mode:
            ShapeProp(gm, fake_mode=fake_mode).propagate(torch.empty(4))

        lt_uneven = LocalTensor(
            {0: torch.ones(2, 3), 1: torch.ones(4, 3)}, requires_grad=True
        )
        with LocalTensorMode(self.world_size), _RejectPlainTensors():
            copied = copy.deepcopy(lt_uneven)
        self.assertEqual(copied, lt_uneven)
        self.assertTrue(copied.requires_grad)
        self.assertTrue(copied.is_leaf)
        self.assertIsNone(copied.grad_fn)
        for r in lt_uneven._ranks:
            self.assertIsNot(copied._local_tensors[r], lt_uneven._local_tensors[r])

        with _RejectPlainTensors():
            fake_under_reject = deepcopy_to_fake_tensor(lt_uneven, FakeTensorMode())
        for r in lt_uneven._ranks:
            self.assertIsInstance(fake_under_reject._local_tensors[r], FakeTensor)

        c1, c2 = copy.deepcopy([lt_uneven, lt_uneven])
        self.assertIs(c1, c2)
        f1, f2 = deepcopy_to_fake_tensor([lt_uneven, lt_uneven], FakeTensorMode())
        self.assertIs(f1, f2)
        self.assertIsNot(lt_uneven.__deepcopy__(None), lt_uneven)

        lt_sub = LocalTensor({0: torch.ones(2), 1: torch.ones(2) * 2})
        lt_all = LocalTensor({r: torch.ones(2) * r for r in range(4)})
        with LocalTensorMode(4):
            self.assertEqual(copy.deepcopy(lt_sub)._ranks, frozenset({0, 1}))
            f_sub = deepcopy_to_fake_tensor(lt_sub, FakeTensorMode())
            self.assertEqual(f_sub._ranks, frozenset({0, 1}))
            for r in f_sub._ranks:
                self.assertIsInstance(f_sub._local_tensors[r], FakeTensor)
        with LocalTensorMode(2):
            self.assertEqual(copy.deepcopy(lt_all)._ranks, frozenset(range(4)))
            f_all = deepcopy_to_fake_tensor(lt_all, FakeTensorMode())
            self.assertEqual(f_all._ranks, frozenset(range(4)))
            for r in f_all._ranks:
                self.assertIsInstance(f_all._local_tensors[r], FakeTensor)

        b0, b1 = torch.arange(6.0), torch.arange(6.0) + 10
        lt_a = LocalTensor({0: b0, 1: b1})
        lt_b = LocalTensor({0: b0[2:5], 1: b1[2:5]})
        ca, cb = copy.deepcopy((lt_a, lt_b))
        self.assertEqual(
            ca._local_tensors[0].untyped_storage()._cdata,
            cb._local_tensors[0].untyped_storage()._cdata,
        )
        self.assertEqual(cb._local_tensors[0].storage_offset(), 2)
        fa, fb = deepcopy_to_fake_tensor((lt_a, lt_b), FakeTensorMode())
        self.assertEqual(
            fa._local_tensors[0].untyped_storage()._cdata,
            fb._local_tensors[0].untyped_storage()._cdata,
        )
        self.assertEqual(fb._local_tensors[0].storage_offset(), 2)

        lt_exp = LocalTensor({0: torch.ones(1).expand(4), 1: torch.ones(1).expand(4)})
        self.assertEqual(copy.deepcopy(lt_exp)._local_tensors[0].stride(), (0,))

    def test_data_ptr_raises(self):
        """data_ptr() on a LocalTensor should raise instead of returning 0."""
        local_tensors = {
            0: torch.randn(4),
            1: torch.randn(4),
        }
        lt = LocalTensor(local_tensors)
        with self.assertRaises(RuntimeError):
            lt.data_ptr()

        # Native ops still work (dispatched per-rank via __torch_dispatch__)
        with LocalTensorMode(lt._ranks):
            result = lt + lt
            self.assertIsInstance(result, LocalTensor)

    def test_sym_and_sym_or(self):
        node1 = LocalIntNode({0: 3, 1: 4})
        node2 = LocalIntNode({0: 10, 1: 10})
        sym_true = torch.SymBool(node1.le(node2))
        self.assertTrue(bool(sym_true & True))
        self.assertFalse(bool(sym_true & False))
        self.assertTrue(bool(sym_true | False))

    def test_standalone_rank_map_and_tensor_map(self):
        with LocalTensorMode(self.world_size):
            lt = rank_map(lambda r: torch.full((2, 3), float(r)))
            scaled = tensor_map(lt, lambda r, t: t * 2)
        for r in range(self.world_size):
            self.assertEqual(lt._local_tensors[r], torch.full((2, 3), float(r)))
            self.assertEqual(scaled._local_tensors[r], torch.full((2, 3), float(r) * 2))

    def test_maybe_run_for_local_tensor_nested_result(self):
        # Nested results with the same structure on every rank are combined leaf
        # by leaf.
        @maybe_run_for_local_tensor
        def nested(rank):
            return rank, ((rank * 2, 5), (torch.full((2,), float(rank)),))

        with LocalTensorMode(self.world_size):
            rank, ((doubled, five), (tensor,)) = nested(dist.get_rank())
        self.assertEqual(rank.node._local_ints, {0: 0, 1: 1})
        self.assertEqual(doubled.node._local_ints, {0: 0, 1: 2})
        self.assertEqual(five, 5)
        self.assertIsInstance(tensor, LocalTensor)
        for r in range(self.world_size):
            self.assertEqual(tensor._local_tensors[r], torch.full((2,), float(r)))

    def test_chunk_pads_empty_ranks_with_their_own_shape(self):
        # Under LocalTensor, torch.chunk becomes a per-rank split, which gives
        # rank 1 (empty on dim 0) a single chunk. Its padding chunk must keep
        # rank 1's sizes on the other dims.
        lt = LocalTensor({0: torch.zeros(4, 2, 4), 1: torch.zeros(0, 0, 4)})
        with LocalTensorMode(lt._ranks):
            chunks = torch.chunk(lt, 2)
        self.assertEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertEqual(chunk._local_tensors[0].shape, (2, 2, 4))
            self.assertEqual(chunk._local_tensors[1].shape, (0, 0, 4))


class TestLocalTensorRankWorld2(LocalTensorRankTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 2

    def test_standalone_rank_map_and_tensor_map(self):
        # Real-dist path: rank_map should call cb with dist.get_rank()
        t = rank_map(lambda r: torch.full((2, 3), float(r)))
        self.assertNotIsInstance(t, LocalTensor)
        self.assertEqual(t, torch.full((2, 3), float(self.rank)))
        t2 = tensor_map(t, lambda r, t: t + 1)
        self.assertEqual(t2, torch.full((2, 3), float(self.rank) + 1))

    def test_flatten_unflatten(self):
        """Test that LocalTensor can be flattened and unflattened correctly."""
        dtype = torch.float32
        # test samples
        test_cases = [
            {i: torch.randn(2, 3, dtype=dtype) for i in range(self.world_size)},
            {
                0: torch.randn(2, 3, dtype=dtype),
                1: torch.randn(3, 3, dtype=dtype),
            },
        ]

        for local_tensors in test_cases:
            lt = LocalTensor(local_tensors)
            attrs, spec = lt.__tensor_flatten__()
            inner_tensors = {attr: getattr(lt, attr) for attr in attrs}
            lt_reconstruct = LocalTensor.__tensor_unflatten__(
                inner_tensors, spec, lt.size(), lt.stride()
            )

            self.assertEqual(
                lt._local_tensors[self.rank], lt_reconstruct._local_tensors[self.rank]
            )

    def test_basic_arithmetic_operations(self):
        """Test basic arithmetic operations on LocalTensors."""
        shape = (2, 3)
        dtype = torch.float32

        # Create identical local tensors for consistency tests
        base_tensor = torch.randn(shape, dtype=dtype)
        identical_local_tensors = {
            0: base_tensor.clone(),
            1: base_tensor.clone(),
        }

        lt1 = LocalTensor(identical_local_tensors)
        lt2 = LocalTensor(identical_local_tensors)

        # Test addition
        result_add = lt1 + lt2
        self.assertIsInstance(result_add, LocalTensor)
        self.assertEqual(len(result_add._local_tensors), 2)

        # Verify the operation was applied to each local tensor
        expected = (
            identical_local_tensors[self.rank] + identical_local_tensors[self.rank]
        )
        self.assertEqual(result_add._local_tensors[self.rank], expected)

        # Test multiplication
        result_mul = lt1 * 2.0
        self.assertIsInstance(result_mul, LocalTensor)
        expected = identical_local_tensors[self.rank] * 2.0
        self.assertEqual(result_mul._local_tensors[self.rank], expected)

    def test_view_ops(self):
        """Test that view operations work correctly on LocalTensor (standard subclass style)."""
        base_tensor = torch.arange(8).reshape(2, 4).float()
        local_tensors = {
            0: base_tensor.clone(),
            1: base_tensor.clone(),
        }
        lt = LocalTensor(local_tensors)

        test_cases = [
            (torch.flip, (lt,), {"dims": [1]}),
            (torch.fliplr, (lt,), {}),
            (torch.flipud, (lt,), {}),
            (torch.flatten, (lt,), {}),
            (torch.ravel, (lt,), {}),
            (torch.reshape, (lt, (8,)), {}),
            (torch.transpose, (lt, 0, 1), {}),
            (torch.t, (lt,), {}),
            (torch.squeeze, (lt,), {}),
            (torch.unsqueeze, (lt, 0), {}),
        ]

        for op_func, args, kwargs in test_cases:
            with self.subTest(op=op_func.__name__):
                result = op_func(*args, **kwargs)
                self.assertIsInstance(result, LocalTensor)

                ref_args = tuple(
                    local_tensors[self.rank] if a is lt else a for a in args
                )
                expected = op_func(*ref_args, **kwargs)
                self.assertEqual(result._local_tensors[self.rank], expected)

    def test_mixed_operations_with_regular_tensors(self):
        """Test operations between LocalTensors and regular tensors."""
        shape = (2, 3)
        dtype = torch.float32

        # Create identical local tensors for consistency tests
        base_tensor = torch.randn(shape, dtype=dtype)
        identical_local_tensors = {
            0: base_tensor.clone(),
            1: base_tensor.clone(),
        }

        lt = LocalTensor(identical_local_tensors)
        regular_tensor = torch.ones_like(identical_local_tensors[0])

        # Test LocalTensor + regular tensor
        result = lt + regular_tensor
        self.assertIsInstance(result, LocalTensor)

        expected = identical_local_tensors[self.rank] + regular_tensor
        self.assertEqual(result._local_tensors[self.rank], expected)

    def test_collectives_within_local_tensor_mode(self):
        """Test that collective operations work within LocalTensorMode context."""
        test_tensors = {
            0: torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            1: torch.tensor([[5.0, 6.0], [7.0, 8.0]]),
        }
        lt = LocalTensor(test_tensors)
        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        with LocalTensorMode(lt._ranks):
            # Test all_reduce within mode
            lt_sum = LocalTensor({k: v.clone() for k, v in test_tensors.items()})
            dist.all_reduce(lt_sum, group=fake_pg)

            expected_sum = torch.tensor([[6.0, 8.0], [10.0, 12.0]])
            self.assertEqual(lt_sum._local_tensors[self.rank], expected_sum)

            # Test broadcast within mode
            lt_broadcast = LocalTensor({k: v.clone() for k, v in test_tensors.items()})
            dist.broadcast(lt_broadcast, src=self.rank, group=fake_pg)

            # test current rank to other ranks.
            for _rank in test_tensors:
                if _rank == self.rank:
                    continue
                self.assertEqual(
                    lt_broadcast._local_tensors[_rank], test_tensors[self.rank]
                )

            # Test that regular operations still work
            result = lt + 1.0
            self.assertIsInstance(result, LocalTensor)


@instantiate_parametrized_tests
class TestLocalTensorRankWorld3(LocalTensorRankTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 3

    def test_collective_reduction_operations(self):
        """Test different reduction operations for all_reduce."""
        # Create different tensors for each rank with simple values for testing
        test_tensors = {
            0: torch.tensor([[1.0, 4.0], [2.0, 5.0]]),
            1: torch.tensor([[2.0, 1.0], [3.0, 6.0]]),
            2: torch.tensor([[3.0, 2.0], [1.0, 4.0]]),
        }

        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        # Test SUM reduction
        lt_sum = LocalTensor({k: v.clone() for k, v in test_tensors.items()})
        dist.all_reduce(lt_sum, op=dist.ReduceOp.SUM, group=fake_pg)
        expected_sum = torch.tensor([[6.0, 7.0], [6.0, 15.0]])  # Sum of all tensors
        self.assertEqual(lt_sum._local_tensors[self.rank], expected_sum)

        # Test MAX reduction
        lt_max = LocalTensor({k: v.clone() for k, v in test_tensors.items()})
        dist.all_reduce(lt_max, op=dist.ReduceOp.MAX, group=fake_pg)
        expected_max = torch.tensor([[3.0, 4.0], [3.0, 6.0]])  # Max across all tensors
        self.assertEqual(lt_max._local_tensors[self.rank], expected_max)

        # Test MIN reduction
        lt_min = LocalTensor({k: v.clone() for k, v in test_tensors.items()})
        dist.all_reduce(lt_min, op=dist.ReduceOp.MIN, group=fake_pg)
        expected_min = torch.tensor([[1.0, 1.0], [1.0, 4.0]])  # Min across all tensors
        self.assertEqual(lt_min._local_tensors[self.rank], expected_min)

    def test_all_reduce_collective(self):
        """Test that all_reduce collective operation works correctly with LocalTensor."""
        # Create different tensors for each rank
        different_tensors = {
            0: torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            1: torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]),
            2: torch.tensor([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]]),
        }

        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        # Test all_reduce with SUM (default)
        lt_sum = LocalTensor({k: v.clone() for k, v in different_tensors.items()})
        lt_sum = lt_sum + 1
        dist.all_reduce(lt_sum, group=fake_pg)

        # Verify all ranks have the sum of all tensors (after adding 1 to each)
        expected_sum = torch.tensor([[114.0, 225.0, 336.0], [447.0, 558.0, 669.0]])
        self.assertEqual(lt_sum._local_tensors[self.rank], expected_sum)

    def test_broadcast_collective(self):
        """Test that broadcast collective operation works correctly with LocalTensor."""
        # Create different tensors for each rank
        different_tensors = {
            0: torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            1: torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]),
            2: torch.tensor([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]]),
        }

        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        # Test broadcast from current rank
        lt_broadcast = LocalTensor({k: v.clone() for k, v in different_tensors.items()})
        dist.broadcast(lt_broadcast, src=self.rank, group=fake_pg)

        # Verify all other ranks have current rank's original tensor
        expected_broadcast = different_tensors[self.rank]
        for rank in different_tensors:
            if rank == self.rank:
                continue
            self.assertEqual(lt_broadcast._local_tensors[rank], expected_broadcast)

    def test_all_gather_collective(self):
        """Test that all_gather collective operation works correctly with LocalTensor."""
        # Create different tensors for each rank
        different_tensors = {
            0: torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            1: torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]),
            2: torch.tensor([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]]),
        }

        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        # Test all_gather
        lt_gather = LocalTensor(different_tensors)
        tensor_list = [torch.zeros_like(lt_gather) for _ in range(3)]

        dist.all_gather(tensor_list, lt_gather, group=fake_pg)

        # Verify each position in tensor_list contains the corresponding rank's tensor
        self.assertEqual(tensor_list[self.rank], different_tensors[self.rank])

    def test_all_to_all_single_collective(self):
        """Test that all_to_all_single collective operation works correctly with LocalTensor."""
        from torch.distributed._functional_collectives import all_to_all_single

        # Create different tensors for each rank
        # Each rank will split its tensor and send parts to other ranks
        different_tensors = {
            0: torch.tensor(
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            ),  # rank 0 sends [0,0], [0,0], [0,0] to ranks 0,1,2
            1: torch.tensor(
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
            ),  # rank 1 sends [1,1], [1,1], [1,1] to ranks 0,1,2
            2: torch.tensor(
                [2.0, 2.0, 2.0, 2.0, 2.0, 2.0]
            ),  # rank 2 sends [2,2], [2,2], [2,2] to ranks 0,1,2
        }

        # Each rank splits its input into 3 parts of size 2 each
        input_split_sizes = [2, 2, 2]
        # Each rank receives 3 parts of size 2 each from all ranks
        output_split_sizes = [2, 2, 2]

        with LocalTensorMode(self.world_size):
            lt_input = LocalTensor(different_tensors)

            # Test all_to_all_single using functional collectives API
            result = all_to_all_single(
                lt_input,
                output_split_sizes=output_split_sizes,
                input_split_sizes=input_split_sizes,
                group=torch.distributed.distributed_c10d._get_default_group(),
            )

            result = result.wait()
            # Verify result is a LocalTensor
            self.assertIsInstance(result, LocalTensor)

            # After all_to_all_single:
            # rank 0 receives: [0,0] from rank 0, [1,1] from rank 1, [2,2] from rank 2 = [0,0,1,1,2,2]
            # rank 1 receives: [0,0] from rank 0, [1,1] from rank 1, [2,2] from rank 2 = [0,0,1,1,2,2]
            # rank 2 receives: [0,0] from rank 0, [1,1] from rank 1, [2,2] from rank 2 = [0,0,1,1,2,2]
            expected_output = torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
            self.assertEqual(result._local_tensors[self.rank], expected_output)

    def test_all_to_all_single_uneven_splits(self):
        """all_to_all_single with unequal per-source sections (gh-177371)."""
        # Rank src holds world_size sections of output_split_sizes[src] rows and
        # sends one to each destination, so every section it sends matches the
        # section every destination declares for src.
        output_split_sizes = list(range(1, self.world_size + 1))
        different_tensors = {
            src: torch.arange(
                self.world_size * output_split_sizes[src] * 4, dtype=torch.float
            ).reshape(-1, 4)
            + src * 100
            for src in range(self.world_size)
        }

        with LocalTensorMode(self.world_size):
            lt_output = torch.empty(sum(output_split_sizes), 4)
            dist.all_to_all_single(
                lt_output,
                LocalTensor(different_tensors),
                output_split_sizes=output_split_sizes,
                group=torch.distributed.distributed_c10d._get_default_group(),
            )

        for dst in range(self.world_size):
            expected = torch.cat(
                [
                    different_tensors[src].chunk(self.world_size)[dst]
                    for src in range(self.world_size)
                ]
            )
            self.assertEqual(lt_output._local_tensors[dst], expected)

    @parametrize(
        "input_split_sizes,output_split_sizes",
        [
            # Ranks 0, 1 and 2 receive 9, 6 and 3 rows but each declares 6.
            ([3, 2, 1], [2, 2, 2]),
            # Rows received and rows declared are both 6, but the per-source
            # sections disagree: rank 0 sends 2 rows into a 3 row section.
            ([2, 2, 2], [3, 2, 1]),
        ],
    )
    def test_all_to_all_single_mismatched_splits_error(
        self, input_split_sizes, output_split_sizes
    ):
        """Split sizes that do not describe a valid exchange raise, not reshape."""
        with LocalTensorMode(self.world_size):
            lt_input = LocalTensor(
                {r: torch.zeros(6, 4) for r in range(self.world_size)}
            )
            lt_output = torch.zeros(6, 4)

            with self.assertRaisesRegex(
                ValueError, "input split from rank 0 to rank 0"
            ):
                dist.all_to_all_single(
                    lt_output,
                    lt_input,
                    output_split_sizes=output_split_sizes,
                    input_split_sizes=input_split_sizes,
                    group=torch.distributed.distributed_c10d._get_default_group(),
                )


@instantiate_parametrized_tests
class TestLocalTensorWorld3(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 3

    def test_reduce_scatter_tensor_collective(self):
        """Test that reduce_scatter_tensor collective operation works correctly with LocalTensor."""
        # Create different tensors for each rank
        different_tensors = {
            0: torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
            1: torch.tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]]),
            2: torch.tensor([[100.0, 200.0], [300.0, 400.0], [500.0, 600.0]]),
        }

        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        # Test reduce_scatter_tensor
        with LocalTensorMode(self.world_size):
            lt_reduce_scatter = LocalTensor(different_tensors)
            lt_reduce_scatter_size = lt_reduce_scatter.size()
            lt_output_tensor = torch.zeros(
                lt_reduce_scatter_size[0] // fake_pg.size(),
                *lt_reduce_scatter_size[1:],
                dtype=lt_reduce_scatter.dtype,
                device=lt_reduce_scatter.device,
            )

            dist.reduce_scatter_single(
                lt_output_tensor, lt_reduce_scatter, group=fake_pg
            )

            expected_output = LocalTensor(
                {
                    0: torch.tensor([[111.0, 222.0]]),
                    1: torch.tensor([[333.0, 444.0]]),
                    2: torch.tensor([[555.0, 666.0]]),
                }
            )
            print(lt_output_tensor)
            self.assertEqual(lt_output_tensor, expected_output)

    @parametrize(
        "factor,expected",
        [
            (3.0, 18.0),  # 3 * (1+2+3) = 18
            (torch.tensor([5.0]), 30.0),  # 5 * (1+2+3) = 30
        ],
    )
    def test_premul_sum_all_reduce(self, factor, expected):
        """PREMUL_SUM all_reduce: scalar and 1-element tensor factors."""
        fake_pg = torch.distributed.distributed_c10d._get_default_group()
        shards = {
            0: torch.tensor([1.0]),
            1: torch.tensor([2.0]),
            2: torch.tensor([3.0]),
        }
        with LocalTensorMode(self.world_size):
            lt = LocalTensor({k: v.clone() for k, v in shards.items()})
            dist.all_reduce(lt, op=dist.ReduceOp.PREMUL_SUM(factor), group=fake_pg)
            self.assertEqual(lt, torch.tensor([expected]))
            self.assertEqual(lt.dtype, torch.float32)

    def test_premul_sum_all_reduce_0dim(self):
        """0-dim shards must not fail copy_ when the factor is a scalar."""
        fake_pg = torch.distributed.distributed_c10d._get_default_group()
        shards = {
            0: torch.tensor(1.0),
            1: torch.tensor(2.0),
            2: torch.tensor(3.0),
        }
        with LocalTensorMode(self.world_size):
            lt = LocalTensor({k: v.clone() for k, v in shards.items()})
            # 3 * (1+2+3) = 18
            dist.all_reduce(lt, op=dist.ReduceOp.PREMUL_SUM(3.0), group=fake_pg)
            self.assertEqual(lt, torch.tensor(18.0))
            self.assertEqual(lt.dim(), 0)
            self.assertEqual(lt.dtype, torch.float32)

    def test_premul_sum_reduce_scatter_single(self):
        """PREMUL_SUM reduce_scatter_single: factor * sum, then scatter."""
        fake_pg = torch.distributed.distributed_c10d._get_default_group()
        shards = {
            0: torch.tensor([1.0, 2.0, 3.0]),
            1: torch.tensor([10.0, 20.0, 30.0]),
            2: torch.tensor([100.0, 200.0, 300.0]),
        }
        with LocalTensorMode(self.world_size):
            lt_in = LocalTensor({k: v.clone() for k, v in shards.items()})
            lt_out = torch.zeros(
                lt_in.size(0) // fake_pg.size(),
                dtype=lt_in.dtype,
                device=lt_in.device,
            )
            # 2 * [111,222,333] = [222,444,666], then scatter
            dist.reduce_scatter_single(
                lt_out,
                lt_in,
                op=dist.ReduceOp.PREMUL_SUM(2.0),
                group=fake_pg,
            )
            self.assertEqual(
                lt_out,
                LocalTensor(
                    {
                        0: torch.tensor([222.0]),
                        1: torch.tensor([444.0]),
                        2: torch.tensor([666.0]),
                    }
                ),
            )

    def test_premul_sum_all_reduce_coalesced(self):
        """PREMUL_SUM through all_reduce_coalesced (_local_allreduce_coalesced_)."""
        fake_pg = torch.distributed.distributed_c10d._get_default_group()
        shards = {
            0: torch.tensor([1.0]),
            1: torch.tensor([2.0]),
            2: torch.tensor([3.0]),
        }
        with LocalTensorMode(self.world_size):
            lt = LocalTensor({k: v.clone() for k, v in shards.items()})
            # 3 * (1+2+3) = 18
            dist.all_reduce_coalesced(
                [lt], op=dist.ReduceOp.PREMUL_SUM(3.0), group=fake_pg
            )
            self.assertEqual(lt, torch.tensor([18.0]))
            self.assertEqual(lt.dtype, torch.float32)

    def test_premul_sum_reduce_scatter_tensor_coalesced(self):
        """PREMUL_SUM through reduce_scatter_tensor_coalesced."""
        fake_pg = torch.distributed.distributed_c10d._get_default_group()
        shards = {
            0: torch.tensor([1.0, 2.0, 3.0]),
            1: torch.tensor([10.0, 20.0, 30.0]),
            2: torch.tensor([100.0, 200.0, 300.0]),
        }
        with LocalTensorMode(self.world_size):
            lt_in = LocalTensor({k: v.clone() for k, v in shards.items()})
            lt_out = torch.zeros(
                lt_in.size(0) // fake_pg.size(),
                dtype=lt_in.dtype,
                device=lt_in.device,
            )
            opts = dist.ReduceScatterOptions()
            opts.reduceOp = dist.ReduceOp.PREMUL_SUM(2.0)
            # 2 * [111,222,333] = [222,444,666], then scatter
            fake_pg.reduce_scatter_tensor_coalesced([lt_out], [lt_in], opts)
            self.assertEqual(
                lt_out,
                LocalTensor(
                    {
                        0: torch.tensor([222.0]),
                        1: torch.tensor([444.0]),
                        2: torch.tensor([666.0]),
                    }
                ),
            )

    def test_all_gather_into_tensor_collective(self):
        """Test that all_gather_into_tensor collective operation works correctly with LocalTensor."""
        # Create different tensors for each rank
        different_tensors = {
            0: torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            1: torch.tensor([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]]),
            2: torch.tensor([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]]),
        }

        fake_pg = torch.distributed.distributed_c10d._get_default_group()

        # Test all_gather_into_tensor
        with LocalTensorMode(self.world_size):
            lt_gather = LocalTensor(different_tensors)
            lt_gather_size = lt_gather.size()
            lt_output_tensor = torch.zeros(
                lt_gather_size[0] * fake_pg.size(),
                *lt_gather_size[1:],
                dtype=lt_gather.dtype,
                device=lt_gather.device,
            )

            dist.all_gather_single(lt_output_tensor, lt_gather, group=fake_pg)

            expected_output = torch.cat(list(different_tensors.values()))

            self.assertEqual(lt_output_tensor, expected_output)


@instantiate_parametrized_tests
class TestLocalTensorWorld4(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 4

    def test_dist_get_rank_default_group(self):
        with LocalTensorMode(self.world_size):
            rank = dist.get_rank()
            self.assertIsInstance(rank, torch.SymInt)
            self.assertIsInstance(rank.node, LocalIntNode)
            for r in range(self.world_size):
                self.assertEqual(rank.node._local_ints[r], r)

    def test_dist_get_rank_sub_group(self):
        sub_ranks = [0, 2]
        sub_pg = dist.new_group(ranks=sub_ranks)
        with LocalTensorMode(self.world_size):
            rank = dist.get_rank(sub_pg)
            self.assertIsInstance(rank, torch.SymInt)
            self.assertIsInstance(rank.node, LocalIntNode)
            # All ranks should be present — LocalTensorMode sims the entire
            # mesh, so complement groups [1,3] also need group-local ranks.
            self.assertEqual(
                set(rank.node._local_ints.keys()), set(range(self.world_size))
            )
            # sub_pg=[0,2]: rank 0 -> local 0, rank 2 -> local 1
            # complement=[1,3]: rank 1 -> local 0, rank 3 -> local 1
            self.assertEqual(rank.node._local_ints[0], 0)
            self.assertEqual(rank.node._local_ints[1], 0)
            self.assertEqual(rank.node._local_ints[2], 1)
            self.assertEqual(rank.node._local_ints[3], 1)

    def test_dist_get_rank_unpatched_outside_mode(self):
        # Verify that dist.get_rank is restored after exiting
        orig_get_rank = dist.get_rank
        with LocalTensorMode(self.world_size):
            pass
        self.assertIs(dist.get_rank, orig_get_rank)

    def test_dtensor_cat(self):
        with LocalTensorMode(self.world_size):
            device_mesh = self.build_device_mesh()

            t1 = torch.arange(16).view(4, 4).float()
            d1 = distribute_tensor(t1, device_mesh, [Replicate()])
            t2 = (torch.arange(16) + 16).view(4, 4).float()
            d2 = distribute_tensor(t2, device_mesh, [Shard(0)])

            local_res = torch.cat([t1, t2], dim=-1)
            dist_res = torch.cat([d1, d2], dim=-1)
            full_tensor = dist_res.full_tensor()
            self.assertEqual(full_tensor, local_res)

    def test_compile_all_gather(self):
        fake_pg = dist.distributed_c10d._get_default_group()

        @torch.compile(backend="eager", fullgraph=True)
        def my_func(x):
            return all_gather_tensor(x, gather_dim=0, group=fake_pg)

        different_tensors = {r: torch.randn(2, 3) + r for r in range(self.world_size)}
        with LocalTensorMode(self.world_size):
            lt = LocalTensor(different_tensors)
            result = my_func(lt)
            self.assertEqual(result.shape, torch.Size([8, 3]))

    @parametrize(
        "op_name",
        ["all_gather", "reduce_scatter", "all_to_all_single", "shard_dim_alltoall"],
    )
    def test_functional_collective_with_pg_compile_on_one_rank(self, op_name):
        # Under compile_on_one_rank=True, _group_or_group_name passes the
        # ProcessGroup straight through to the functional collective op, so the
        # LocalTensorMode implementations must accept either a string group
        # name or a ProcessGroup. Covers the four handlers that share the
        # widened group-name signature. See pytorch/pytorch#184746.
        import torch.compiler.config as compiler_config
        from torch.distributed._functional_collectives import (
            all_to_all_single,
            reduce_scatter_tensor,
        )

        fake_pg = dist.distributed_c10d._get_default_group()
        ws = self.world_size

        if op_name == "all_gather":
            per_rank = {r: torch.full((2, 3), float(r)) for r in range(ws)}
            expected_shape = torch.Size([2 * ws, 3])
            expected_per_rank = {
                r: torch.cat([per_rank[i] for i in range(ws)], dim=0) for r in range(ws)
            }
            run = lambda lt: all_gather_tensor(lt, gather_dim=0, group=fake_pg)  # noqa: E731
        elif op_name == "reduce_scatter":
            # Each rank contributes the same input so the reduction sum is
            # deterministic regardless of which rank ran the op.
            input_tensor = torch.arange(2 * ws * 3, dtype=torch.float32).reshape(
                2 * ws, 3
            )
            per_rank = {r: input_tensor.clone() for r in range(ws)}
            chunks = input_tensor.chunk(ws, dim=0)
            expected_shape = torch.Size([2, 3])
            expected_per_rank = {r: chunks[r] * ws for r in range(ws)}
            run = lambda lt: reduce_scatter_tensor(  # noqa: E731
                lt, "sum", scatter_dim=0, group=fake_pg
            )
        elif op_name == "all_to_all_single":
            # Each rank's input row r is "rank * world + r"; after all-to-all,
            # rank r should see contributions from every other rank stacked.
            per_rank = {
                r: torch.tensor([float(r * ws + i) for i in range(ws)]).reshape(ws, 1)
                for r in range(ws)
            }
            expected_shape = torch.Size([ws, 1])
            expected_per_rank = {
                r: torch.tensor(
                    [float(sender * ws + r) for sender in range(ws)]
                ).reshape(ws, 1)
                for r in range(ws)
            }
            run = lambda lt: all_to_all_single(lt, None, None, group=fake_pg)  # noqa: E731
        elif op_name == "shard_dim_alltoall":
            per_rank = {
                r: torch.arange(ws, dtype=torch.float32).reshape(1, ws) * 100 + r
                for r in range(ws)
            }
            expected_shape = torch.Size([ws, 1])
            expected_per_rank = {
                r: (torch.arange(ws, dtype=torch.float32) + 100 * r).reshape(ws, 1)
                for r in range(ws)
            }
            run = lambda lt: torch.ops._dtensor.shard_dim_alltoall(  # noqa: E731
                lt, 0, 1, fake_pg
            )
        else:
            raise ValueError(f"Unknown op_name: {op_name}")

        with (
            LocalTensorMode(ws),
            compiler_config.patch(compile_on_one_rank=True),
        ):
            lt = LocalTensor(per_rank)
            result = run(lt)
            if hasattr(result, "wait"):
                result = result.wait()
            self.assertIsInstance(result, LocalTensor)
            self.assertEqual(result.shape, expected_shape)
            for r in range(ws):
                self.assertEqual(result._local_tensors[r], expected_per_rank[r])

    def test_compile_on_one_rank_e2e_torch_compile(self):
        # End-to-end coverage: under LocalTensorMode + compile_on_one_rank=True,
        # a torch.compile'd graph that issues a functional collective should
        # both (a) survive the ProcessGroup-as-group_name path through
        # LocalTensorMode's _local_functional_* handlers and (b) return a
        # LocalTensor whose per-rank shards are the correct concatenation.
        import torch.compiler.config as compiler_config

        fake_pg = dist.distributed_c10d._get_default_group()

        @torch.compile(backend="eager", fullgraph=True)
        def f(x):
            return all_gather_tensor(x, gather_dim=0, group=fake_pg)

        ws = self.world_size
        per_rank = {r: torch.full((2, 3), float(r)) for r in range(ws)}
        with (
            LocalTensorMode(ws),
            compiler_config.patch(compile_on_one_rank=True),
        ):
            lt = LocalTensor(per_rank)
            result = f(lt)
            if hasattr(result, "wait"):
                result = result.wait()
            self.assertIsInstance(result, LocalTensor)
            self.assertEqual(result.shape, torch.Size([2 * ws, 3]))
            expected = torch.cat([per_rank[i] for i in range(ws)], dim=0)
            for r in range(ws):
                self.assertEqual(result._local_tensors[r], expected)

    @parametrize("call_style", ["positional", "kwargs"])
    def test_runtime_compute_coordinate_on_dim_per_rank(self, call_style):
        # Under LocalTensorMode the device_mesh op must return per-rank
        # coordinates wrapped in a LocalIntNode-backed SymInt, instead of
        # falling back to dist.get_rank() (which is always 0 under the fake
        # backend). The override binds arguments via the op schema so it must
        # also accept keyword call sites. See pytorch/pytorch#184746.
        from torch.distributed._ops import device_mesh as _dm_ops  # noqa: F401

        with LocalTensorMode(self.world_size):
            mesh = self.build_device_mesh()
            full_mesh = mesh._layout.remap_to_tensor(mesh._rank_map)
            if call_style == "positional":
                coord = torch.ops.device_mesh._runtime_compute_coordinate_on_dim(
                    full_mesh, 0
                )
            else:
                coord = torch.ops.device_mesh._runtime_compute_coordinate_on_dim(
                    full_mesh=full_mesh, index=0
                )

        self.assertIsInstance(coord, torch.SymInt)
        self.assertIsInstance(coord.node, LocalIntNode)
        expected = {r: r for r in range(self.world_size)}
        self.assertEqual(coord.node._local_ints, expected)


class TestLocalTensorWorld12(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 12

    def test_dist_get_rank_permuted_row(self):
        # 3x4 mesh row with caller order; siblings mirror the same permutation.
        sub_ranks = [0, 3, 1, 2]
        sub_pg = dist.new_group(ranks=sub_ranks, sort_ranks=False)
        self.assertEqual(dist.get_process_group_ranks(sub_pg), sub_ranks)
        with LocalTensorMode(self.world_size):
            rank = dist.get_rank(sub_pg)
            self.assertEqual(
                set(rank.node._local_ints.keys()), set(range(self.world_size))
            )
            # Fibers [0,3,1,2], [4,7,5,6], [8,11,9,10]
            expected = {
                0: 0,
                3: 1,
                1: 2,
                2: 3,
                4: 0,
                7: 1,
                5: 2,
                6: 3,
                8: 0,
                11: 1,
                9: 2,
                10: 3,
            }
            self.assertEqual(rank.node._local_ints, expected)

    def test_allgather_permuted_row(self):
        sub_ranks = [0, 3, 1, 2]
        sub_pg = dist.new_group(ranks=sub_ranks, sort_ranks=False)
        shards = {r: torch.tensor([float(r)]) for r in range(self.world_size)}
        with LocalTensorMode(self.world_size):
            lt = LocalTensor(shards)
            out = torch.zeros(len(sub_ranks), dtype=torch.float32)
            dist.all_gather_single(out, lt, group=sub_pg)
            self.assertEqual(out._local_tensors[0].tolist(), [0.0, 3.0, 1.0, 2.0])
            self.assertEqual(out._local_tensors[4].tolist(), [4.0, 7.0, 5.0, 6.0])
            self.assertEqual(out._local_tensors[8].tolist(), [8.0, 11.0, 9.0, 10.0])

    def test_reduce_scatter_permuted_row(self):
        sub_ranks = [0, 3, 1, 2]
        sub_pg = dist.new_group(ranks=sub_ranks, sort_ranks=False)
        with LocalTensorMode(self.world_size):
            lt_in = LocalTensor(
                {
                    r: torch.tensor([float(100 * r + i) for i in range(len(sub_ranks))])
                    for r in range(self.world_size)
                }
            )
            lt_out = torch.zeros(1)
            dist.reduce_scatter_single(lt_out, lt_in, group=sub_pg)
            for fiber, base in zip(
                ((0, 3, 1, 2), (4, 7, 5, 6), (8, 11, 9, 10)),
                (600.0, 2200.0, 3800.0),
            ):
                for i, r in enumerate(fiber):
                    self.assertEqual(lt_out._local_tensors[r].item(), base + 4 * i)

    def test_all_to_all_permuted_row(self):
        sub_ranks = [0, 3, 1, 2]
        sub_pg = dist.new_group(ranks=sub_ranks, sort_ranks=False)
        with LocalTensorMode(self.world_size):
            lt_in = LocalTensor(
                {
                    r: torch.tensor([float(100 * r + i) for i in range(len(sub_ranks))])
                    for r in range(self.world_size)
                }
            )
            lt_out = torch.zeros(len(sub_ranks), dtype=torch.float32)
            dist.all_to_all_single(lt_out, lt_in, group=sub_pg)
            for fiber in ((0, 3, 1, 2), (4, 7, 5, 6), (8, 11, 9, 10)):
                for i, dst in enumerate(fiber):
                    self.assertEqual(
                        lt_out._local_tensors[dst].tolist(),
                        [100.0 * src + i for src in fiber],
                    )

    def test_broadcast_permuted_row(self):
        # Global src=3 -> group-local 1 on [0,3,1,2]; siblings use local 1 (7, 11).
        sub_ranks = [0, 3, 1, 2]
        sub_pg = dist.new_group(ranks=sub_ranks, sort_ranks=False)
        shards = {r: torch.tensor([float(r)]) for r in range(self.world_size)}
        with LocalTensorMode(self.world_size):
            lt = LocalTensor({r: t.clone() for r, t in shards.items()})
            dist.broadcast(lt, src=3, group=sub_pg)
            for r in (0, 3, 1, 2):
                self.assertEqual(lt._local_tensors[r].item(), 3.0)
            for r in (4, 7, 5, 6):
                self.assertEqual(lt._local_tensors[r].item(), 7.0)
            for r in (8, 11, 9, 10):
                self.assertEqual(lt._local_tensors[r].item(), 11.0)

    def test_scatter_permuted_row(self):
        # Global src=3 -> group-local 1 on [0,3,1,2]; siblings use local 1 (7, 11).
        from torch.distributed._local_tensor._c10d import _local_scatter_

        sub_ranks = [0, 3, 1, 2]
        sub_pg = dist.new_group(ranks=sub_ranks, sort_ranks=False)
        with LocalTensorMode(self.world_size):
            scatter_list = [
                LocalTensor(
                    {
                        r: torch.tensor([float(100 * r + i)])
                        for r in range(self.world_size)
                    }
                )
                for i in range(len(sub_ranks))
            ]
            out = LocalTensor({r: torch.zeros(1) for r in range(self.world_size)})
            _local_scatter_([out], [scatter_list], sub_pg, root_rank=1)
            for r, i in zip((0, 3, 1, 2), range(4)):
                self.assertEqual(out._local_tensors[r].item(), 300.0 + i)
            for r, i in zip((4, 7, 5, 6), range(4)):
                self.assertEqual(out._local_tensors[r].item(), 700.0 + i)
            for r, i in zip((8, 11, 9, 10), range(4)):
                self.assertEqual(out._local_tensors[r].item(), 1100.0 + i)

    def test_broadcast_strided_group(self):
        sub_pg = dist.new_group(ranks=[0, 4, 8])
        with LocalTensorMode(self.world_size):
            lt = LocalTensor(
                {r: torch.tensor([float(r)]) for r in range(self.world_size)}
            )
            dist.broadcast(lt, src=4, group=sub_pg)
            for fiber in ((0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11)):
                for r in fiber:
                    self.assertEqual(lt._local_tensors[r].item(), float(fiber[1]))

    def test_scatter_strided_group(self):
        from torch.distributed._local_tensor._c10d import _local_scatter_

        sub_pg = dist.new_group(ranks=[0, 4, 8])
        with LocalTensorMode(self.world_size):
            scatter_list = [
                LocalTensor(
                    {
                        r: torch.tensor([float(100 * r + i)])
                        for r in range(self.world_size)
                    }
                )
                for i in range(3)
            ]
            out = LocalTensor({r: torch.zeros(1) for r in range(self.world_size)})
            _local_scatter_([out], [scatter_list], sub_pg, root_rank=1)
            for fiber in ((0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11)):
                for i, r in enumerate(fiber):
                    self.assertEqual(out._local_tensors[r].item(), 100.0 * fiber[1] + i)


class TestLocalTensorWorld12Rank4(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 12
    rank = 4

    def test_broadcast_nonzero_offset_group(self):
        sub_pg = dist.new_group(ranks=[4, 5, 6, 7])
        with LocalTensorMode(self.world_size):
            lt = LocalTensor(
                {r: torch.tensor([float(r)]) for r in range(self.world_size)}
            )
            dist.broadcast(lt, src=5, group=sub_pg)
            for fiber in ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)):
                for r in fiber:
                    self.assertEqual(lt._local_tensors[r].item(), float(fiber[1]))

    def test_scatter_nonzero_offset_group(self):
        from torch.distributed._local_tensor._c10d import _local_scatter_

        sub_pg = dist.new_group(ranks=[4, 5, 6, 7])
        with LocalTensorMode(self.world_size):
            scatter_list = [
                LocalTensor(
                    {
                        r: torch.tensor([float(100 * r + i)])
                        for r in range(self.world_size)
                    }
                )
                for i in range(4)
            ]
            out = LocalTensor({r: torch.zeros(1) for r in range(self.world_size)})
            _local_scatter_([out], [scatter_list], sub_pg, root_rank=1)
            for fiber in ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)):
                for i, r in enumerate(fiber):
                    self.assertEqual(out._local_tensors[r].item(), 100.0 * fiber[1] + i)

    def test_broadcast_permuted_nonzero_offset_group(self):
        sub_pg = dist.new_group(ranks=[4, 7, 5, 6], sort_ranks=False)
        with LocalTensorMode(self.world_size):
            lt = LocalTensor(
                {r: torch.tensor([float(r)]) for r in range(self.world_size)}
            )
            dist.broadcast(lt, src=7, group=sub_pg)
            for r in (0, 3, 1, 2):
                self.assertEqual(lt._local_tensors[r].item(), 3.0)
            for r in (4, 7, 5, 6):
                self.assertEqual(lt._local_tensors[r].item(), 7.0)
            for r in (8, 11, 9, 10):
                self.assertEqual(lt._local_tensors[r].item(), 11.0)

    def test_scatter_permuted_nonzero_offset_group(self):
        from torch.distributed._local_tensor._c10d import _local_scatter_

        sub_pg = dist.new_group(ranks=[4, 7, 5, 6], sort_ranks=False)
        with LocalTensorMode(self.world_size):
            scatter_list = [
                LocalTensor(
                    {
                        r: torch.tensor([float(100 * r + i)])
                        for r in range(self.world_size)
                    }
                )
                for i in range(4)
            ]
            out = LocalTensor({r: torch.zeros(1) for r in range(self.world_size)})
            _local_scatter_([out], [scatter_list], sub_pg, root_rank=1)
            for r, i in zip((0, 3, 1, 2), range(4)):
                self.assertEqual(out._local_tensors[r].item(), 300.0 + i)
            for r, i in zip((4, 7, 5, 6), range(4)):
                self.assertEqual(out._local_tensors[r].item(), 700.0 + i)
            for r, i in zip((8, 11, 9, 10), range(4)):
                self.assertEqual(out._local_tensors[r].item(), 1100.0 + i)

    def test_prepare_collective_groups_rejects_misaligned_group(self):
        from torch.distributed._local_tensor._c10d import _prepare_collective_groups

        sub_pg = dist.new_group(ranks=[1, 2, 3, 4])
        with self.assertRaisesRegex(
            AssertionError, r"\[1, 2, 3, 4\].*are not a fiber of the global mesh"
        ):
            _prepare_collective_groups(sub_pg)


class TestLocalTensorWorld8(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 8

    def test_dtensor_addmm(self):
        with LocalTensorMode(self.world_size):
            device_mesh = self.build_device_mesh()

            shard_spec = [Shard(0)]
            replica_spec = [Replicate()]

            tensor_to_shard = torch.randn(12, 8)
            mat1 = distribute_tensor(tensor_to_shard, device_mesh, shard_spec)
            tensor_to_replicate = torch.randn(8, 4)
            mat2 = distribute_tensor(tensor_to_replicate, device_mesh, replica_spec)
            input_tensor = torch.randn(4)
            input = distribute_tensor(input_tensor, device_mesh, replica_spec)

            dist_res = torch.addmm(input, mat1, mat2)
            local_res = torch.addmm(input_tensor, tensor_to_shard, tensor_to_replicate)
            full_tensor = dist_res.full_tensor()
            self.assertEqual(full_tensor, local_res)

    def test_redistribute_uneven_with_empty_shards(self):
        # (1, 1, 4) [S1, S1, S0] on 2x2x2 leaves some ranks empty on dim 0 while
        # dim 1 is gathered; this raised "narrow unexpectedly changed concrete size".
        with LocalTensorMode(self.world_size):
            mesh = init_device_mesh("cpu", (2, 2, 2))
            x = torch.arange(4.0).reshape(1, 1, 4)
            dt = distribute_tensor(x, mesh, [Shard(1), Shard(1), Shard(0)])
            out = dt.redistribute(mesh, [Replicate(), Replicate(), Shard(0)])
            self.assertEqual(out.full_tensor(), x)
            self.assertEqual(
                out.to_local(), distribute_tensor(x, mesh, out.placements).to_local()
            )


from torch.distributed._local_tensor._c10d import local_p2p_op, wait_all


class TestLocalRunner(LocalTensorWorldTest):
    hw_classification = HardwareClassification.GENERIC
    world_size = 6

    @staticmethod
    def _get_pp_peer(pp_index, mesh, dim, dir):
        with maybe_disable_local_tensor_mode():
            pp_meshes = mesh._get_all_submeshes(dim)
            pp_ret = {}
            for pp_mesh in pp_meshes:
                global_rank = pp_mesh.mesh[pp_index].item()
                global_peer = pp_mesh.mesh[(pp_index + dir) % pp_mesh.size()].item()
                pp_ret[global_rank] = global_peer

            return torch.SymInt(LocalIntNode(pp_ret))

    def _run_dp_pp(
        self,
        mesh: DeviceMesh,
        pp_index: int,
        actual: list[torch.Tensor | None],
        expected: list[torch.Tensor | None],
    ) -> None:
        ltm = LocalTensorMode(mesh.size())
        with ltm:
            dp_mesh = mesh["dp"]
            pp_mesh = mesh["pp"]

            x = torch.rand(2, 4)
            xd = distribute_tensor(x, dp_mesh, [Shard(0)])
            xd = xd * 2
            x = x * 2

            yd = zeros(*xd.shape, device_mesh=dp_mesh, placements=[Shard(0)])

            if pp_index != pp_mesh.size(0) - 1:
                # Send to next pp rank
                pp_next_rank = TestLocalRunner._get_pp_peer(pp_index, mesh, "pp", +1)
                local_p2p_op(pp_next_rank, xd, dist.isend)
                expected[pp_index + 1] = ltm.tensor_map(
                    x,
                    lambda r, t: t
                    if reduce_local_int(pp_next_rank, lambda vals: r in vals.values())
                    else torch.zeros_like(t),
                )

            if pp_index != 0:
                # Receive from prev pp rank
                pp_prev_rank = TestLocalRunner._get_pp_peer(pp_index, mesh, "pp", -1)
                rw = local_p2p_op(pp_prev_rank, yd, dist.irecv)
                wait_all(rw)

                y = yd.full_tensor()
                actual[pp_index] = y

    def test_dp_pp(self):
        pp_size = 3
        mesh = init_device_mesh(
            "cpu", (self.world_size // pp_size, pp_size), mesh_dim_names=("dp", "pp")
        )
        actual: list[torch.Tensor | None] = [None] * pp_size
        expected: list[torch.Tensor | None] = [None] * pp_size
        with LocalRunnerMode(
            self.world_size,
            pp_size,
            lambda pp_index: self._run_dp_pp(mesh, pp_index, actual, expected),
        ):
            pass

        self.assertEqual(actual, expected)


if __name__ == "__main__":
    run_tests()
