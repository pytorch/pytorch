# Owner(s): ["oncall: distributed"]

import os
import socket
import sys
import threading
from datetime import timedelta
from unittest import mock

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch._C._distributed_c10d import FakeWork
from torch.distributed._backends import hybrid_fake as hybrid_fake_module
from torch.distributed._backends.fake import FakeProcessGroup
from torch.distributed._backends.hybrid_fake import (
    _DeferredWork,
    HybridFakeProcessGroup,
    init_hybrid_fake_process_group,
)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.nn.parallel import DistributedDataParallel
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


if not dist.is_available():
    print("Distributed not available, skipping tests", file=sys.stderr)
    sys.exit(0)

W = 6
_TIMEOUT = timedelta(seconds=60)


def donors(members, real_ranks, policy="round_robin"):
    real = [i for i, g in enumerate(members) if g in real_ranks]
    fakes = [i for i in range(len(members)) if i not in real]
    donor = list(range(len(members)))
    for j, i in enumerate(fakes):
        donor[i] = real[j % len(real)] if policy == "round_robin" else real[0]
    return donor


def value(v, dtype=torch.float64, device="cpu"):
    return torch.arange(4, dtype=dtype, device=device) + 10 * v + 1


def split_rows(src, dst):
    return 1 + (src + dst) % 3


def a2a_input(v, size=W):
    return torch.cat(
        [torch.full((split_rows(v, j), 2), 1000.0 * v + j) for j in range(size)]
    )


def a2a_rows(v, j, n, device="cpu"):
    # The n rows rank v sends to rank j, each distinct so tiling order shows.
    rows = 1000.0 * v + 10.0 * j + torch.arange(n, dtype=torch.float32, device=device)
    return rows.view(n, 1, 1) + torch.arange(6.0, device=device).view(1, 2, 3)


def a2a_send_rows(v, j):
    return (v + 2 * j) % 4


def copy_and_gather_always(out_counts, src_counts, donor, unit_bytes):
    # Stands in for _copy_and_gather_plan to force _copy_and_gather.
    seg_counts = [src_counts[k] for k in donor]
    return hybrid_fake_module._slot_kinds(out_counts, seg_counts)


def tiled(seg, n):
    # A slot of n rows filled from `seg` the way a simulated rank's slot is.
    if seg.size(0) == 0:
        return seg.new_zeros((n, *seg.shape[1:]))
    reps = -(-n // seg.size(0))
    return seg.repeat(reps, *[1] * (seg.dim() - 1))[:n]


def reduce_ref(tensors, op):
    stacked = torch.stack(tensors)
    if op == dist.ReduceOp.SUM:
        return stacked.sum(0)
    if op == dist.ReduceOp.AVG:
        return stacked.sum(0) / len(tensors)
    if op == dist.ReduceOp.MIN:
        return stacked.min(0).values
    if op == dist.ReduceOp.MAX:
        return stacked.max(0).values
    if op == dist.ReduceOp.PRODUCT:
        return stacked.prod(0)
    out = tensors[0].clone()
    for t in tensors[1:]:
        if op == dist.ReduceOp.BAND:
            out &= t
        elif op == dist.ReduceOp.BOR:
            out |= t
        else:
            out ^= t
    return out


def make_backend(rank, members, real_ranks, policy="round_robin", device_types=None):
    opts = HybridFakeProcessGroup.Options()
    opts.real_ranks = real_ranks
    opts.donor_policy = policy
    return HybridFakeProcessGroup._create_internal(
        rank, members, opts, device_types, dist.HashStore(), _TIMEOUT, "test"
    )


def model_input(v):
    return torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10 + v


def make_mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(4, 12), torch.nn.Tanh(), torch.nn.Linear(12, 6)
    )


def shard(p, i, n):
    return p.chunk(n)[i]


def mlp_grads(params, x):
    # Gradients of `make_mlp()` with `params` swapped in, on input `x`.
    model = make_mlp()
    with torch.no_grad():
        for p, q in zip(model.parameters(), params):
            p.copy_(q)
    model(x).sum().backward()
    return [p.grad for p in model.parameters()]


def collective_fn(x, group):
    gathered = funcol.all_gather_tensor(x, 0, group)
    scattered = funcol.reduce_scatter_tensor(gathered * 2, "sum", 0, group)
    return funcol.all_reduce(scattered + 1, "sum", group)


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def launch_worker(process_rank, real_ranks, port):
    os.environ.update(
        RANK=str(process_rank),
        WORLD_SIZE=str(len(real_ranks)),
        LOCAL_RANK=str(process_rank),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
    )
    init_hybrid_fake_process_group(
        W, real_ranks, device_types=("cpu",), timeout=_TIMEOUT
    )
    try:
        me = real_ranks[process_rank]
        if dist.get_rank() != me:
            raise AssertionError(dist.get_rank())
        if dist.get_world_size() != W:
            raise AssertionError(dist.get_world_size())
        donor = donors(list(range(W)), real_ranks)
        t = value(me)
        dist.all_reduce(t)
        torch.testing.assert_close(t, sum(value(d) for d in donor))
        members = [0, 1, 2, 3]
        group = dist.new_group(members)
        if me in members:
            sub_donor = donors(members, real_ranks)
            t = value(me)
            dist.all_reduce(t, group=group)
            torch.testing.assert_close(t, sum(value(members[d]) for d in sub_donor))
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestHybridFakeTopology(TestCase):
    hw_classification = HardwareClassification.CPU

    def test_round_robin_donors_and_weights(self):
        pg = make_backend(0, list(range(W)), [0, 2, 5])
        self.assertEqual(pg._donor, [0, 0, 2, 2, 5, 5])
        self.assertEqual(pg._weight, 2)
        self.assertEqual(pg._inner_rank, {0: 0, 2: 1, 5: 2})

    def test_first_policy(self):
        pg = make_backend(2, list(range(W)), [0, 2, 5], policy="first")
        self.assertEqual(pg._donor, [0, 0, 2, 0, 0, 5])
        self.assertEqual(pg._weight, 1)

    def test_subgroup_members(self):
        pg = make_backend(2, [3, 4, 5], [0, 2, 5])
        self.assertEqual(pg._real, [2])
        self.assertEqual(pg._donor, [2, 2, 2])
        self.assertEqual(pg._weight, 3)
        self.assertEqual(pg._real_process_ranks, [2])

    def test_rank_must_be_real(self):
        with self.assertRaisesRegex(ValueError, "not in real_ranks"):
            make_backend(1, list(range(W)), [0, 2])

    def test_real_ranks_sorted_unique(self):
        with self.assertRaisesRegex(ValueError, "sorted and unique"):
            make_backend(0, list(range(W)), [2, 0])

    def test_split_leaves_caller_options_untouched(self):
        pg = make_backend(0, list(range(W)), [0, 2, 5])
        opts = HybridFakeProcessGroup.Options()
        opts.group_name = "child"
        child = pg.split(dist.HashStore(), [0, 1, 2], opts)
        self.assertIsNone(opts.real_ranks)
        self.assertEqual(child.options.real_ranks, [0, 2, 5])
        self.assertEqual(child._real, [0, 2])

    def test_split_inherits_donor_policy(self):
        pg = make_backend(0, list(range(W)), [0, 2, 5], policy="first")
        opts = HybridFakeProcessGroup.Options()
        opts.group_name = "child"
        child = pg.split(dist.HashStore(), [0, 1, 2, 3], opts)
        self.assertIsNone(opts.donor_policy)
        self.assertEqual(child.options.donor_policy, "first")
        self.assertEqual(child._donor, [0, 0, 2, 0])

    def test_unbound_device_creates_no_inner(self):
        pg = make_backend(0, list(range(4)), [0, 2])
        # Bound after creation, which would otherwise create NCCL over [0, 2].
        pg._device_types = ("cuda",)
        t = value(0)
        with self.assertRaisesRegex(RuntimeError, r"bound to \['cuda'\], not cpu"):
            pg.allreduce([t])
        opts = dist.ReduceOptions()
        opts.rootRank = 0
        with self.assertRaisesRegex(RuntimeError, r"bound to \['cuda'\], not cpu"):
            pg.reduce([t], opts)
        # Rank 0 stands for two ranks; its tensor must not be left scaled.
        self.assertEqual(t, value(0))
        self.assertEqual(pg._inners, {})

    def test_errors_name_the_group(self):
        pg = make_backend(0, list(range(W)), [0])
        t = torch.zeros(2)
        with self.assertRaisesRegex(RuntimeError, "^HybridFakeProcessGroup::alltoall"):
            pg.alltoall([t] * (W - 1), [t] * W)

    def test_inner_without_work(self):
        # A blocking collective on NCCL returns no work; the post-step must
        # still run.
        class SyncInner:
            supports_coalescing = False

            def all_gather_single(self, output, input, opts):
                output.copy_(input.repeat(2))

        pg = make_backend(0, list(range(4)), [0, 2])
        pg._inners["cpu"] = SyncInner()
        out = torch.zeros(16, dtype=torch.float64)
        work = pg.all_gather_single(out, value(0))
        self.assertTrue(work.is_completed())
        self.assertEqual(out, value(0).repeat(4))

    def test_deferred_post_step_runs_once(self):
        # Two threads wait on one work: the post-step runs once, and neither
        # returns before it has written the output.
        out = torch.zeros(4)
        calls = []
        entered, second_waiting = threading.Event(), threading.Event()

        def post():
            calls.append(None)
            entered.set()
            second_waiting.wait(timeout=60)
            out.fill_(1.0)

        work = _DeferredWork([FakeWork()], post, [], [out])
        seen = []

        def waiter(signal=None):
            if signal is not None:
                signal.set()
            work.wait()
            seen.append(out.clone())

        threads = [threading.Thread(target=waiter)]
        threads[0].start()
        self.assertTrue(entered.wait(timeout=60))
        threads.append(threading.Thread(target=waiter, args=(second_waiting,)))
        threads[1].start()
        for t in threads:
            t.join(timeout=60)
            self.assertFalse(t.is_alive())
        self.assertEqual(len(calls), 1)
        self.assertEqual(seen, [torch.ones(4)] * 2)

    def test_direct_construction_rejected(self):
        with self.assertRaises(TypeError):
            HybridFakeProcessGroup(0, 1)

    def test_default_timeout_follows_replaced_backend(self):
        c10d = dist.distributed_c10d
        for backend in ("cpu:hybrid_fake", "cpu:hybrid_fake,cuda:hybrid_fake"):
            self.assertEqual(
                c10d._get_default_timeout(backend), dist.constants.default_pg_timeout
            )
        nccl_timeout = dist.constants.default_pg_nccl_timeout
        if not isinstance(nccl_timeout, timedelta):
            self.skipTest("NCCL support is not compiled")
        self.assertEqual(c10d._get_default_timeout("cuda:hybrid_fake"), nccl_timeout)


class TestHybridFakeSingleRealParity(TestCase):
    """With one real rank in a group the backend must match FakeProcessGroup
    under simulate_uniform_ranks bit for bit."""

    hw_classification = HardwareClassification.CPU

    def _pair(self, rank):
        fake_opts = FakeProcessGroup.Options()
        fake_opts.simulate_uniform_ranks = True
        fake = FakeProcessGroup._create_internal(rank, W, fake_opts)
        hybrid = make_backend(rank, list(range(W)), [rank])
        return fake, hybrid

    def _check(self, fn, *tensors):
        for rank in (0, 3):
            fake, hybrid = self._pair(rank)
            expected = [t.clone() for t in tensors]
            actual = [t.clone() for t in tensors]
            fn(fake, rank, *expected)
            fn(hybrid, rank, *actual)
            for e, a in zip(expected, actual):
                self.assertEqual(a, e, atol=0, rtol=0)

    def test_allreduce_all_ops(self):
        floats = value(1)
        ints = torch.arange(4, dtype=torch.int64) + 3
        for op in (
            dist.ReduceOp.SUM,
            dist.ReduceOp.AVG,
            dist.ReduceOp.MIN,
            dist.ReduceOp.MAX,
            dist.ReduceOp.PRODUCT,
        ):
            opts = dist.AllreduceOptions()
            opts.reduceOp = op
            self._check(lambda pg, r, t: pg.allreduce([t], opts), floats)
        for op in (dist.ReduceOp.BAND, dist.ReduceOp.BOR, dist.ReduceOp.BXOR):
            opts = dist.AllreduceOptions()
            opts.reduceOp = op
            self._check(lambda pg, r, t: pg.allreduce([t], opts), ints)
        opts = dist.AllreduceOptions()
        opts.reduceOp = dist._make_nccl_premul_sum(0.5)
        self._check(lambda pg, r, t: pg.allreduce([t], opts), floats)
        coalesced = dist.AllreduceCoalescedOptions()
        self._check(
            lambda pg, r, a, b: pg.allreduce_coalesced([a, b], coalesced),
            floats,
            value(2),
        )

    def test_broadcast_reduce(self):
        def broadcast(pg, r, t):
            opts = dist.BroadcastOptions()
            opts.rootRank = 4
            pg.broadcast([t], opts)

        def reduce(pg, r, t, u):
            own = dist.ReduceOptions()
            own.rootRank = r
            pg.reduce([t], own)
            other = dist.ReduceOptions()
            other.rootRank = (r + 1) % W
            pg.reduce([u], other)

        self._check(broadcast, value(1))
        self._check(reduce, value(1), value(2))

    def test_gathers(self):
        def allgather(pg, r, t, *outs):
            pg.allgather([list(outs)], [t])

        def all_gather_single(pg, r, t, out):
            pg.all_gather_single(out, t)

        def all_gather_single_inplace(pg, r, out):
            pg.all_gather_single(out, out.chunk(W)[r])

        def coalesced(pg, r, a, b, out_a, out_b):
            pg.all_gather_single_coalesced([out_a, out_b], [a, b])

        def gather(pg, r, t, *outs):
            opts = dist.GatherOptions()
            opts.rootRank = r
            pg.gather([list(outs)], [t], opts)

        self._check(allgather, value(1), *[torch.zeros(4, dtype=torch.float64)] * W)
        self._check(
            all_gather_single, value(1), torch.zeros(4 * W, dtype=torch.float64)
        )
        self._check(all_gather_single_inplace, torch.arange(4.0 * W))
        self._check(
            coalesced,
            value(1),
            value(2),
            torch.zeros(4 * W, dtype=torch.float64),
            torch.zeros(4 * W, dtype=torch.float64),
        )
        self._check(gather, value(1), *[torch.zeros(4, dtype=torch.float64)] * W)

    def test_scatter_and_reduce_scatters(self):
        def scatter(pg, r, out, *ins):
            opts = dist.ScatterOptions()
            opts.rootRank = r
            pg.scatter([out], [list(ins)], opts)

        def reduce_scatter(pg, r, out, *ins):
            pg.reduce_scatter([out], [list(ins)])

        def reduce_scatter_single(pg, r, out, inp):
            opts = dist.ReduceScatterOptions()
            opts.reduceOp = dist.ReduceOp.AVG
            pg.reduce_scatter_single(out, inp, opts)

        def reduce_scatter_coalesced(pg, r, out_a, out_b, a, b):
            pg.reduce_scatter_single_coalesced([out_a, out_b], [a, b])

        chunks = [value(j) for j in range(W)]
        self._check(scatter, torch.zeros(4, dtype=torch.float64), *chunks)
        self._check(reduce_scatter, torch.zeros(4, dtype=torch.float64), *chunks)
        self._check(
            reduce_scatter_single,
            torch.zeros(4, dtype=torch.float64),
            torch.cat(chunks),
        )
        self._check(
            reduce_scatter_coalesced,
            torch.zeros(4, dtype=torch.float64),
            torch.zeros(4, dtype=torch.float64),
            torch.cat(chunks),
            torch.cat(chunks) * 2,
        )

    def test_all_to_alls(self):
        def a2a(in_splits, out_splits):
            def fn(pg, r, out, inp):
                pg.all_to_all_single(out, inp, out_splits, in_splits)

            return fn

        def alltoall(pg, r, *tensors):
            pg.alltoall(list(tensors[:W]), list(tensors[W:]))

        inp = torch.arange(24.0).reshape(12, 2)
        self._check(a2a([], []), torch.zeros(12, 2), inp)
        # Real backends exchange channels_last rows in storage order.
        nchw = torch.arange(12 * 3 * 2 * 2.0).reshape(12, 3, 2, 2)
        nhwc = nchw.contiguous(memory_format=torch.channels_last)
        self._check(a2a([], []), torch.zeros(12, 3, 2, 2), nhwc)
        self._check(a2a([], []), torch.zeros_like(nhwc), nchw)
        self._check(a2a([1, 2, 3, 1, 2, 3], [2] * W), torch.zeros(12, 3, 2, 2), nhwc)
        self._check(
            a2a([1, 2, 3, 1, 2, 3], [2, 2, 2, 2, 2, 2]), torch.zeros(12, 2), inp
        )
        self._check(a2a([2] * W, [1, 3, 0, 4, 2, 2]), torch.zeros(12, 2), inp)
        self._check(a2a([0] * W, [2] * W), torch.zeros(12, 2), torch.zeros(0, 2))
        self._check(
            alltoall,
            *[torch.zeros(3) for _ in range(W)],
            *[torch.full((2,), float(j)) for j in range(W)],
        )


class TestHybridFakeSingleRealInit(TestCase):
    hw_classification = HardwareClassification.CPU

    def tearDown(self):
        super().tearDown()
        if dist.is_initialized():
            dist.destroy_process_group()

    def test_init_and_subgroup_inheritance(self):
        init_hybrid_fake_process_group(
            W, [0], device_types=("cpu",), rank=0, store=dist.HashStore()
        )
        self.assertEqual(dist.get_world_size(), W)
        self.assertEqual(dist.get_backend(), "cpu:hybrid_fake")
        self.assertEqual(dist.group.WORLD._device_types, [torch.device("cpu")])
        t = value(0)
        dist.all_reduce(t)
        self.assertEqual(t, value(0) * W)
        group = dist.new_group([0, 1, 2])
        backend = dist.get_backend_impl(group, torch.device("cpu"))
        self.assertIsInstance(backend, HybridFakeProcessGroup)
        self.assertEqual(backend.options.real_ranks, [0])
        self.assertEqual(backend._device_types, ("cpu",))
        t = value(0)
        dist.all_reduce(t, group=group)
        self.assertEqual(t, value(0) * 3)
        self.assertEqual(dist.new_group([3, 4, 5]), dist.GroupMember.NON_GROUP_MEMBER)

    def test_world_size_must_match_real_ranks(self):
        env = {"RANK": "0", "WORLD_SIZE": "3"}
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "must equal the number of real"):
                init_hybrid_fake_process_group(W, [0, 3], device_types=("cpu",))
        self.assertFalse(dist.is_initialized())

    def test_cuda_binding_has_no_cpu_backend(self):
        # Like a group with backend "nccl": a CPU tensor has no backend.
        init_hybrid_fake_process_group(
            W, [0], device_types=("cuda",), rank=0, store=dist.HashStore()
        )
        self.assertEqual(dist.get_backend(), "cuda:hybrid_fake")
        self.assertEqual(dist.group.WORLD._device_types, [torch.device("cuda")])
        with self.assertRaisesRegex(
            RuntimeError, "No backend type associated with device type cpu"
        ):
            dist.all_reduce(value(0))

    def test_cpu_subgroup_of_cuda_bound_world(self):
        init_hybrid_fake_process_group(
            W, [0], device_types=("cuda",), rank=0, store=dist.HashStore()
        )
        group = dist.new_group(backend="cpu:hybrid_fake")
        backend = dist.get_backend_impl(group, torch.device("cpu"))
        self.assertEqual(backend._device_types, ("cpu",))
        t = value(0)
        dist.all_reduce(t, group=group)
        self.assertEqual(t, value(0) * W)

    def test_mixed_backend_binds_only_its_devices(self):
        options = HybridFakeProcessGroup.Options()
        options.real_ranks = [0]
        dist.init_process_group(
            backend="cpu:gloo,cuda:hybrid_fake",
            rank=0,
            world_size=1,
            store=dist.HashStore(),
            pg_options=options,
        )
        backend = dist.get_backend_impl(dist.group.WORLD, torch.device("cuda"))
        self.assertIsInstance(backend, HybridFakeProcessGroup)
        self.assertEqual(backend._device_types, ("cuda",))

    def test_device_types_validated(self):
        for device_types in ((), ("cpu", "mtia")):
            with self.assertRaisesRegex(ValueError, "device_types must be"):
                init_hybrid_fake_process_group(
                    W, [0], device_types=device_types, rank=0, store=dist.HashStore()
                )
        self.assertFalse(dist.is_initialized())

    def test_torchrun_env_launch(self):
        real_ranks = [0, 3]
        torch.multiprocessing.spawn(
            launch_worker, args=(real_ranks, free_port()), nprocs=len(real_ranks)
        )

    def test_subgroup_options_inherit_unset_fields(self):
        init_hybrid_fake_process_group(
            W,
            [0],
            device_types=("cpu",),
            rank=0,
            store=dist.HashStore(),
            donor_policy="first",
        )
        partial = HybridFakeProcessGroup.Options()
        partial.real_ranks = [0]
        for opts in (HybridFakeProcessGroup.Options(), partial):
            group = dist.new_group([0, 1, 2], pg_options=opts)
            backend = dist.get_backend_impl(group, torch.device("cpu"))
            self.assertEqual(backend.options.real_ranks, [0])
            self.assertEqual(backend.options.donor_policy, "first")
            self.assertEqual(backend._device_types, ("cpu",))
            self.assertIsNone(opts.donor_policy)
        with self.assertRaisesRegex(TypeError, "got Options"):
            dist.new_group([0, 1, 2], pg_options=FakeProcessGroup.Options())

    def test_init_errors(self):
        with mock.patch.dict(os.environ):
            for name in ("RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
                os.environ.pop(name, None)
            with self.assertRaisesRegex(ValueError, "variable RANK is not set"):
                init_hybrid_fake_process_group(W, [0], device_types=("cpu",))
            with self.assertRaisesRegex(ValueError, "variable MASTER_ADDR is not set"):
                init_hybrid_fake_process_group(W, [0], device_types=("cpu",), rank=0)
        with self.assertRaisesRegex(ValueError, "donor_policy must be one of"):
            init_hybrid_fake_process_group(
                W, [0], device_types=("cpu",), rank=0, donor_policy="last"
            )
        with mock.patch.dict(os.environ, {"TORCH_DIST_INIT_BARRIER": "1"}):
            with self.assertRaisesRegex(ValueError, "TORCH_DIST_INIT_BARRIER"):
                init_hybrid_fake_process_group(
                    W, [0], device_types=("cpu",), rank=0, store=dist.HashStore()
                )
        self.assertFalse(dist.is_initialized())

    def test_options_required(self):
        with self.assertRaisesRegex(
            ValueError, "requires HybridFakeProcessGroup.Options"
        ):
            dist.init_process_group(
                backend="hybrid_fake", rank=0, world_size=W, store=dist.HashStore()
            )

    def test_bad_donor_policy_rejected_by_backend(self):
        options = HybridFakeProcessGroup.Options()
        options.real_ranks = [0]
        options.donor_policy = "last"
        with self.assertRaisesRegex(ValueError, "donor_policy"):
            dist.init_process_group(
                backend="cpu:hybrid_fake",
                rank=0,
                world_size=W,
                store=dist.HashStore(),
                pg_options=options,
            )
        self.assertFalse(dist.is_initialized())

    def test_init_barrier_and_detail_rejected_by_backend(self):
        options = HybridFakeProcessGroup.Options()
        options.real_ranks = [0]
        barrier = mock.patch.dict(os.environ, {"TORCH_DIST_INIT_BARRIER": "1"})
        detail = mock.patch.object(
            dist, "get_debug_level", return_value=dist.DebugLevel.DETAIL
        )
        for patch in (barrier, detail):
            with patch, self.assertRaisesRegex(ValueError, "TORCH_DIST_INIT_BARRIER"):
                dist.init_process_group(
                    backend="cpu:hybrid_fake",
                    rank=0,
                    world_size=W,
                    store=dist.HashStore(),
                    pg_options=options,
                )
            self.assertFalse(dist.is_initialized())


class TestCopyAndGatherPlan(TestCase):
    """The uneven all-to-all fill the selection rule picks where one was
    clearly faster on A100 (median ms in the comments)."""

    hw_classification = HardwareClassification.CPU

    def plan(self, out_counts, seg_counts, unit_bytes=4):
        donor = [v % len(seg_counts) for v in range(len(out_counts))]
        return hybrid_fake_module._copy_and_gather_plan(
            out_counts, seg_counts, donor, unit_bytes
        )

    def test_small_fills(self):
        # 64K units in 8 slots: half odd, gather 0.26 vs 0.35; all copies,
        # gather 0.25 vs 0.05.
        self.assertIsNone(self.plan([8192 - v % 2 for v in range(8)], [8192] * 8))
        self.assertEqual(self.plan([8192] * 8, [8192] * 8), (list(range(8)), [], []))

    def test_large_fills(self):
        # 64M units in 1024 slots: all copies, gather 6.4 vs 0.86; all odd,
        # gather 6.0 vs 7.2.
        seg = [60000 + 1000 * k for k in range(8)]
        copies = [seg[v % 8] for v in range(1024)]
        self.assertEqual(self.plan(copies, seg), (list(range(1024)), [], []))
        self.assertIsNone(self.plan([n + 1 for n in copies], seg))

    def test_many_small_slots(self):
        # 4M units in 1024 slots, 99% copies: gather 0.57 vs 1.2, as each
        # copied slot costs host time.
        out = [4095 if v % 100 == 8 else 4096 for v in range(1024)]
        self.assertIsNone(self.plan(out, [4096] * 8))

    def test_rows(self):
        # 256-byte units: 4M in 8 slots, half odd, gather 2.1 vs 3.2; 1M in 64
        # slots, all copies, gather 0.60 vs 0.48.
        half_odd = [(1 << 19) - v % 2 for v in range(8)]
        self.assertIsNone(self.plan(half_odd, [1 << 19] * 8, 256))
        kinds = self.plan([1 << 14] * 64, [1 << 14] * 8, 256)
        self.assertEqual(kinds, (list(range(64)), [], []))

    def test_empty_segment(self):
        # 64M units in 64 slots, those of donor 7 empty and the others odd:
        # gather 7.5 vs 5.8, as a gather over all slots masks every unit.
        seg = [1 << 20] * 7 + [0]
        out = [(1 << 20) + (v % 8 != 7) for v in range(64)]
        odd = [v for v in range(64) if v % 8 != 7]
        self.assertEqual(self.plan(out, seg), ([], list(range(7, 64, 8)), odd))


class _HybridSetup:
    real_ranks: list[int] = []

    @classmethod
    def device_type(cls) -> str:
        return "cpu"

    @classmethod
    def _init_pg(cls, rank, world_size, rdvz_file):
        init_hybrid_fake_process_group(
            W,
            cls.real_ranks,
            device_types=("cpu",),
            rank=cls.real_ranks[rank],
            store=dist.FileStore(rdvz_file, world_size),
            timeout=_TIMEOUT,
        )

    @property
    def me(self):
        return dist.get_rank()


class _HybridCollectiveTests(_HybridSetup):
    """Runs on the real processes of a W-rank virtual world and checks the
    collectives whose result depends on the donor layout against the
    donor-rule reference."""

    hw_classification = HardwareClassification.CPU

    @property
    def donor(self):
        return donors(list(range(W)), self.real_ranks)

    def modeled(self, fn):
        return [fn(self.donor[v]) for v in range(W)]

    def test_all_reduce(self):
        for op in (
            dist.ReduceOp.SUM,
            dist.ReduceOp.AVG,
            dist.ReduceOp.MIN,
            dist.ReduceOp.MAX,
            dist.ReduceOp.PRODUCT,
        ):
            t = value(self.me)
            dist.all_reduce(t, op=op)
            self.assertEqual(t, reduce_ref(self.modeled(value), op), msg=str(op))
        for op in (dist.ReduceOp.BAND, dist.ReduceOp.BOR, dist.ReduceOp.BXOR):
            t = value(self.me, dtype=torch.int64)
            dist.all_reduce(t, op=op)
            expected = reduce_ref(self.modeled(lambda v: value(v, torch.int64)), op)
            self.assertEqual(t, expected, msg=str(op))
        t = value(self.me)
        dist.all_reduce(t, op=dist._make_nccl_premul_sum(0.5))
        self.assertEqual(t, 0.5 * reduce_ref(self.modeled(value), dist.ReduceOp.SUM))

    def test_all_reduce_coalesced(self):
        backend = dist.get_backend_impl(None, torch.device("cpu"))
        a, b = value(self.me), value(self.me) * 2
        backend.allreduce_coalesced([a, b], dist.AllreduceCoalescedOptions()).wait()
        expected = reduce_ref(self.modeled(value), dist.ReduceOp.SUM)
        self.assertEqual(a, expected)
        self.assertEqual(b, expected * 2)

    def test_broadcast(self):
        for root in range(W):
            t = value(self.me)
            dist.broadcast(t, src=root)
            self.assertEqual(t, value(self.donor[root]), msg=f"root {root}")

    def test_all_gather(self):
        outs = [torch.zeros(4, dtype=torch.float64) for _ in range(W)]
        dist.all_gather(outs, value(self.me))
        self.assertEqual(outs, self.modeled(value))

    def test_multidim_reduce_scatter(self):
        inp = torch.cat([value(self.me).reshape(2, 2) + 100 * j for j in range(W)])
        rs = torch.zeros(2, 2, dtype=torch.float64)
        dist.reduce_scatter_tensor(rs, inp)
        mine = self.modeled(lambda v: value(v).reshape(2, 2) + 100 * self.me)
        self.assertEqual(rs, reduce_ref(mine, dist.ReduceOp.SUM))

    def test_reduce_scatter(self):
        chunks = [value(self.me) + 100 * j for j in range(W)]
        mine = self.modeled(lambda v: value(v) + 100 * self.me)
        for op in (dist.ReduceOp.SUM, dist.ReduceOp.AVG, dist.ReduceOp.MAX):
            out = torch.zeros(4, dtype=torch.float64)
            dist.reduce_scatter_tensor(out, torch.cat(chunks), op=op)
            self.assertEqual(out, reduce_ref(mine, op), msg=str(op))
        out = torch.zeros(4, dtype=torch.float64)
        dist.reduce_scatter(out, [c.clone() for c in chunks])
        self.assertEqual(out, reduce_ref(mine, dist.ReduceOp.SUM))

    def test_all_to_all_fill(self):
        me, d = self.me, self.donor
        out = torch.zeros(2 * W, 2, 3)
        dist.all_to_all_single(out, torch.cat([a2a_rows(me, j, 2) for j in range(W)]))
        self.assertEqual(out, torch.cat([a2a_rows(d[v], me, 2) for v in range(W)]))

        # A simulated slot tiles or truncates its donor's rows, and is zeroed
        # when the donor sends none.
        in_splits = [a2a_send_rows(me, j) for j in range(W)]
        out_splits = [
            a2a_send_rows(v, me) if d[v] == v else (v + me) % 4 + 1 for v in range(W)
        ]
        inp = torch.cat([a2a_rows(me, j, n) for j, n in enumerate(in_splits)])
        out = torch.zeros(sum(out_splits), 2, 3)
        dist.all_to_all_single(out, inp, out_splits, in_splits)
        expected = [
            tiled(a2a_rows(d[v], me, a2a_send_rows(d[v], me)), n)
            for v, n in enumerate(out_splits)
        ]
        self.assertEqual(out, torch.cat(expected))

        # Gloo needs equal sizes, so each rank sends c elements to each rank; a
        # simulated slot of 1 or 7 elements truncates or tiles its donor's, and
        # is zeroed when c is 0.
        for c in (2, 0):
            sizes = [c if d[v] == v else 1 + 6 * ((v + me) % 2) for v in range(W)]
            outs = [torch.full((n,), -1.0) for n in sizes]
            dist.all_to_all(
                outs, [10.0 * me + j + torch.arange(float(c)) for j in range(W)]
            )
            expected = [
                tiled(10.0 * d[v] + me + torch.arange(float(c)), n)
                for v, n in enumerate(sizes)
            ]
            self.assertEqual(outs, expected)

    def test_rooted(self):
        for root in range(W):
            t = value(self.me)
            dist.reduce(t, dst=root)
            if root == self.me:
                self.assertEqual(t, reduce_ref(self.modeled(value), dist.ReduceOp.SUM))
            elif root not in self.real_ranks:
                self.assertEqual(t, value(self.me))

            gather_list = (
                [torch.zeros(4, dtype=torch.float64) for _ in range(W)]
                if root == self.me
                else None
            )
            dist.gather(value(self.me), gather_list, dst=root)
            if root == self.me:
                self.assertEqual(gather_list, self.modeled(value))

            out = torch.full((4,), -1.0, dtype=torch.float64)
            scatter_list = (
                [value(100 * root + j) for j in range(W)] if root == self.me else None
            )
            dist.scatter(out, scatter_list, src=root)
            if root in self.real_ranks:
                self.assertEqual(out, value(100 * root + self.me))
            else:
                self.assertEqual(out, torch.full((4,), -1.0, dtype=torch.float64))

    def test_p2p_and_barrier(self):
        first, last = self.real_ranks[0], self.real_ranks[-1]
        fake = next(v for v in range(W) if v not in self.real_ranks)
        if self.me == first:
            dist.send(value(first), dst=last)
            dist.send(value(first), dst=fake)
        elif self.me == last:
            t = torch.zeros(4, dtype=torch.float64)
            dist.recv(t, src=first)
            self.assertEqual(t, value(first))
            untouched = torch.full((4,), -1.0, dtype=torch.float64)
            dist.recv(untouched, src=fake)
            self.assertEqual(untouched, torch.full((4,), -1.0, dtype=torch.float64))
        peer = {first: last, last: first}.get(self.me)
        if peer is not None:
            recv = torch.zeros(4, dtype=torch.float64)
            ops = [
                dist.P2POp(dist.isend, value(self.me), peer),
                dist.P2POp(dist.irecv, recv, peer),
            ]
            for work in dist.batch_isend_irecv(ops):
                work.wait()
            self.assertEqual(recv, value(peer))
        dist.barrier()

    def _check_fsdp(self, model, params, shard_rank, shard_size, mean_grad):
        lr = 0.1
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        model(model_input(self.me)).sum().backward()
        opt.step()
        for i, (p, p0) in enumerate(zip(model.parameters(), params)):
            expected = shard(p0.detach() - lr * mean_grad[i], shard_rank, shard_size)
            self.assertEqual(p.to_local().detach(), expected, msg=f"param {i}")
        return [p.full_tensor().detach() for p in model.parameters()]


class TestHybridFakeTwoReal(_HybridCollectiveTests, MultiProcContinuousTest):
    hw_classification = HardwareClassification.CPU

    world_size = 2
    real_ranks = [0, 3]

    def test_hsdp_single_real_shard_groups(self):
        # Each shard group has one real rank, so every slot of its unsharded
        # parameter is shard 0; the replicate group {0, 3} averages ranks 0
        # and 3.
        params = list(make_mlp().parameters())
        effective = [torch.cat([shard(p.detach(), 0, 3)] * 3) for p in params]
        grads = {k: mlp_grads(effective, model_input(k)) for k in self.real_ranks}
        mean_grad = [(grads[0][i] + grads[3][i]) / 2 for i in range(len(params))]
        mesh = init_device_mesh("cpu", (2, 3), mesh_dim_names=("replicate", "shard"))
        model = make_mlp()
        for layer in (model[0], model[2], model):
            fully_shard(layer, mesh=mesh)
        self._check_fsdp(model, params, 0, 3, mean_grad)


class TestHybridFakeThreeReal(_HybridCollectiveTests, MultiProcContinuousTest):
    """Also runs the tests whose result does not depend on the donor layout."""

    hw_classification = HardwareClassification.CPU

    world_size = 3
    real_ranks = [0, 2, 5]

    @property
    def weights(self):
        return {k: self.donor.count(k) for k in self.real_ranks}

    def test_all_gather_deferred(self):
        out = torch.full((4 * W,), -1.0, dtype=torch.float64)
        work = dist.all_gather_into_tensor(out, value(self.me), async_op=True)
        fakes = [v for v in range(W) if v not in self.real_ranks]
        for v in fakes:
            self.assertEqual(
                out[4 * v : 4 * v + 4], torch.full((4,), -1.0, dtype=torch.float64)
            )
        work.wait()
        self.assertEqual(out, torch.cat(self.modeled(value)))
        out = torch.zeros(4 * W, dtype=torch.float64)
        work = dist.all_gather_into_tensor(out, value(self.me), async_op=True)
        work.get_future().wait()
        self.assertEqual(out, torch.cat(self.modeled(value)))
        out = torch.zeros(4 * W, dtype=torch.float64)
        work = dist.all_gather_into_tensor(out, value(self.me), async_op=True)
        while not work.is_completed():
            pass
        self.assertEqual(out, torch.cat(self.modeled(value)))
        work.wait()

    def test_all_to_all_fill_coprime_splits(self):
        # Donors are [0, 0, 2, 2, 5, 5]. In one call slot 1 tiles a 1-element
        # segment to 37, slot 3 truncates 5 elements to 3, and slot 4 tiles 4
        # elements to 11.
        me, d = self.me, self.donor
        seg = {0: 1, 2: 5, 5: 4}
        out_splits = [1, 37, 5, 3, 11, 4]

        def sent(k, j):
            return 1000.0 * k + 100.0 * j + torch.arange(float(seg[k]))

        out = torch.zeros(sum(out_splits))
        inp = torch.cat([sent(me, j) for j in range(W)])
        dist.all_to_all_single(out, inp, out_splits, [seg[me]] * W)
        expected = [tiled(sent(d[v], me), n) for v, n in enumerate(out_splits)]
        self.assertEqual(out, torch.cat(expected))

    def test_coalesced_gathers_and_reduce_scatters(self):
        outs = [torch.zeros(4 * W, dtype=torch.float64) for _ in range(2)]
        with dist._coalescing_manager():
            dist.all_gather_into_tensor(outs[0], value(self.me))
            dist.all_gather_into_tensor(outs[1], value(self.me) * 2)
        self.assertEqual(outs[0], torch.cat(self.modeled(value)))
        self.assertEqual(outs[1], torch.cat(self.modeled(value)) * 2)
        inp = torch.cat([value(self.me) + 100 * j for j in range(W)])
        rs = [torch.zeros(4, dtype=torch.float64) for _ in range(2)]
        with dist._coalescing_manager():
            dist.reduce_scatter_tensor(rs[0], inp)
            dist.reduce_scatter_tensor(rs[1], inp * 3)
        expected = reduce_ref(
            self.modeled(lambda v: value(v) + 100 * self.me), dist.ReduceOp.SUM
        )
        self.assertEqual(rs[0], expected)
        self.assertEqual(rs[1], expected * 3)

    def test_coalesced_work_future_value(self):
        out = torch.zeros(4 * W, dtype=torch.float64)
        cpu = torch.device("cpu")
        with dist._coalescing_manager(device=cpu, async_ops=True) as cm:
            dist.all_gather_into_tensor(out, value(self.me))
        expected = [torch.cat(self.modeled(value))]
        self.assertEqual(cm.works[0].get_future().wait(), expected)

    def test_large_row_copies(self):
        with mock.patch.object(hybrid_fake_module, "_COPY_ROW_BYTES", 0):
            self.test_coalesced_gathers_and_reduce_scatters()
            self.test_reduce_scatter()
            self.test_all_gather()

    def test_large_row_all_to_alls(self):
        me, d = self.me, self.donor
        with mock.patch.object(hybrid_fake_module, "_COPY_ROW_BYTES", 0):
            self.test_all_to_all_fill()
            outs = [torch.zeros(3) for _ in range(W)]
            dist.all_to_all(outs, [10.0 * me + j + torch.arange(3.0) for j in range(W)])
        self.assertEqual(outs, [10.0 * d[v] + me + torch.arange(3.0) for v in range(W)])

    def test_chunked_all_to_all_fills(self):
        # Several gather passes per uneven fill.
        gather_all = mock.patch.object(
            hybrid_fake_module, "_copy_and_gather_plan", return_value=None
        )
        with gather_all, mock.patch.object(hybrid_fake_module, "_GATHER_CHUNK", 3):
            self.test_all_to_all_fill()
            self.test_all_to_all_fill_coprime_splits()

    def test_hybrid_all_to_all_fills(self):
        # Slots as long as their donor segment copied, the others gathered.
        plan = copy_and_gather_always
        with (
            mock.patch.object(hybrid_fake_module, "_copy_and_gather_plan", plan),
            mock.patch.object(hybrid_fake_module, "_GATHER_CHUNK", 3),
        ):
            self.test_all_to_all_fill()
            self.test_all_to_all_fill_coprime_splits()
            self.test_functional_all_to_all_single()

    def test_recv_any_source(self):
        first, last = self.real_ranks[0], self.real_ranks[-1]
        if self.me == last:
            dist.send(value(last), dst=first)
        elif self.me == first:
            t = torch.zeros(4, dtype=torch.float64)
            self.assertEqual(dist.recv(t), last)
            self.assertEqual(t, value(last))
        dist.barrier()

    def test_gloo_created_with_group(self):
        # Creating Gloo rendezvouses every real rank of the group, so a send
        # between two of them as the group's first op must not wait for the
        # others.
        group = dist.new_group(list(range(W)))
        self.assertIn("cpu", group._get_backend(torch.device("cpu"))._inners)
        first, last = self.real_ranks[0], self.real_ranks[-1]
        if self.me == first:
            dist.send(value(first), dst=last, group=group)
        elif self.me == last:
            t = torch.zeros(4, dtype=torch.float64)
            dist.recv(t, src=first, group=group)
            self.assertEqual(t, value(first))
        dist.barrier()

    def test_object_collectives(self):
        objs = [None] * W
        dist.all_gather_object(objs, {"rank": self.me})
        self.assertEqual(objs, [{"rank": self.donor[v]} for v in range(W)])
        # A simulated root's donor runs the non-root branch, so only real roots
        # broadcast a meaningful object.
        for root in self.real_ranks:
            obj = [{"rank": self.me}]
            dist.broadcast_object_list(obj, src=root)
            self.assertEqual(obj, [{"rank": root}])

    def _check_group(self, group):
        members = dist.get_process_group_ranks(group)
        donor = donors(members, self.real_ranks)
        t = value(self.me)
        dist.all_reduce(t, group=group)
        self.assertEqual(
            t, reduce_ref([value(members[d]) for d in donor], dist.ReduceOp.SUM)
        )
        out = torch.zeros(4 * len(members), dtype=torch.float64)
        dist.all_gather_into_tensor(out, value(self.me), group=group)
        self.assertEqual(out, torch.cat([value(members[d]) for d in donor]))

    def test_new_group(self):
        groups = [
            dist.new_group([0, 1, 2]),
            dist.new_group([3, 4, 5]),
            dist.new_group([4, 0, 5]),
        ]
        for group in groups:
            if group != dist.GroupMember.NON_GROUP_MEMBER:
                self._check_group(group)

    def test_device_mesh(self):
        mesh = init_device_mesh("cpu", (2, 3), mesh_dim_names=("dp", "tp"))
        for dim in ("dp", "tp"):
            self._check_group(mesh.get_group(dim))

    def test_functional_all_to_all_single(self):
        group = dist.group.WORLD
        in_splits = [split_rows(self.me, j) for j in range(W)]
        out_splits = [split_rows(self.donor[v], self.me) for v in range(W)]
        out = funcol.all_to_all_single(a2a_input(self.me), out_splits, in_splits, group)
        expected = torch.cat(
            [
                torch.full((out_splits[v], 2), 1000.0 * self.donor[v] + self.me)
                for v in range(W)
            ]
        )
        self.assertEqual(funcol.wait_tensor(out), expected)

    def test_compile_functional_collectives(self):
        group = dist.group.WORLD
        x = value(self.me)
        expected = collective_fn(x, group)
        for backend in ("aot_eager", "inductor"):
            torch._dynamo.reset()
            compiled = torch.compile(collective_fn, backend=backend, fullgraph=True)
            self.assertEqual(compiled(x, group), expected, msg=backend)
        # Every real rank gathers the same tensor, so rank r's reduce-scatter
        # chunk is W copies of 2 * value(r).
        self.assertEqual(expected, sum(2 * W * value(d) + 1 for d in self.donor))

    def test_ddp(self):
        lr = 0.1
        model = DistributedDataParallel(make_mlp())
        opt = torch.optim.SGD(model.parameters(), lr=lr)
        model(model_input(self.me)).sum().backward()
        opt.step()

        params = list(make_mlp().parameters())
        grads = {k: mlp_grads(params, model_input(k)) for k in self.real_ranks}
        for i, (p, p0) in enumerate(zip(model.parameters(), params)):
            mean = sum(c * grads[k][i] for k, c in self.weights.items()) / W
            self.assertEqual(p.detach(), p0.detach() - lr * mean)

    def test_fsdp2(self):
        params = list(make_mlp().parameters())
        # The unsharded parameter every real rank computes with: slot v is the
        # shard of v's donor.
        effective = [
            torch.cat([shard(p.detach(), self.donor[v], W) for v in range(W)])
            for p in params
        ]
        grads = {k: mlp_grads(effective, model_input(k)) for k in self.real_ranks}
        mean_grad = [
            sum(c * grads[k][i] for k, c in self.weights.items()) / W
            for i in range(len(params))
        ]
        mesh = init_device_mesh("cpu", (W,))
        model = make_mlp()
        for layer in (model[0], model[2], model):
            fully_shard(layer, mesh=mesh)
        full = self._check_fsdp(model, params, self.me, W, mean_grad)
        lr = 0.1
        for i, p0 in enumerate(params):
            new = p0.detach() - lr * mean_grad[i]
            expected = torch.cat([shard(new, self.donor[v], W) for v in range(W)])
            self.assertEqual(full[i], expected, msg=f"full param {i}")


class TestHybridFakeAllReal(_HybridSetup, MultiProcContinuousTest):
    """Every rank real: results must equal a plain Gloo group's."""

    hw_classification = HardwareClassification.CPU

    world_size = W
    real_ranks = list(range(W))

    def test_matches_gloo(self):
        gloo = dist.new_group(backend="gloo")
        for op in (dist.ReduceOp.SUM, dist.ReduceOp.AVG, dist.ReduceOp.MAX):
            a, b = value(self.me), value(self.me)
            dist.all_reduce(a, op=op)
            dist.all_reduce(b, op=op, group=gloo)
            self.assertEqual(a, b)
        a = torch.zeros(4 * W, dtype=torch.float64)
        b = torch.zeros(4 * W, dtype=torch.float64)
        dist.all_gather_into_tensor(a, value(self.me))
        dist.all_gather_into_tensor(b, value(self.me), group=gloo)
        self.assertEqual(a, b)
        # Every rank has weight 1, so a non-root reduce and a list reduce_scatter
        # hand their inputs to Gloo uncopied.
        a, b = value(self.me), value(self.me)
        dist.reduce(a, dst=0)
        dist.reduce(b, dst=0, group=gloo)
        if self.me == 0:
            self.assertEqual(a, b)
        chunks = [value(self.me) + 100 * j for j in range(W)]
        a = torch.zeros(4, dtype=torch.float64)
        b = torch.zeros(4, dtype=torch.float64)
        dist.reduce_scatter(a, [c.clone() for c in chunks])
        dist.reduce_scatter(b, [c.clone() for c in chunks], group=gloo)
        self.assertEqual(a, b)


if __name__ == "__main__":
    run_tests()
