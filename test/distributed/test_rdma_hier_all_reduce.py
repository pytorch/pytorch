# Owner(s): ["oncall: distributed"]

# Tests of a hierarchical all_reduce that uses torch.distributed._symmetric_memory
# in a node and GPU-initiated RDMA (torch.distributed._rdma) between nodes. The
# kernels are in rdma/hier_all_reduce and use the CuTe DSL. On one host, a
# layout gives each rank a node name, and ranks of different nodes use the
# network through the local NICs.

import itertools
import mmap
import os
import sys
import time
import unittest
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist


if not dist.is_available():
    print("torch.distributed is not available, skipping tests", file=sys.stderr)
    sys.exit(0)

import torch.distributed._rdma as rdma
import torch.distributed._symmetric_memory as symm_mem
from torch.distributed._rdma import mlx5
from torch.testing._internal.common_distributed import MultiProcContinuousTest
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


try:
    import cutlass  # noqa: F401

    HAS_CUTE_DSL = True
except ImportError:
    HAS_CUTE_DSL = False

if HAS_CUTE_DSL:
    from rdma.hier_all_reduce import (
        HierAllReduce,
        HierAllReduceError,
        NetConfig,
        ReduceOp,
        testing as T,
    )
    from rdma.hier_all_reduce._comm import discover, part_bounds
    from rdma.hier_all_reduce._net import layout as net_layout, windows


# Settings of the fabric under test, as in test_rdma.py.
TRAFFIC_CLASS = int(os.environ.get("TORCH_RDMA_TEST_TC", "0"))
GID_INDEX = os.environ.get("TORCH_RDMA_TEST_GID_INDEX")

# Layout: (world size, NVLS, ranks of each node).
LAYOUTS = {
    "node": (2, False, 2),
    "node_nvls": (2, True, 2),
    "node_per_rank": (2, False, 1),
    "node_of_three": (3, False, 3),
    "three_nodes": (3, False, 1),
    "two_by_two": (4, False, 2),
    "two_by_two_nvls": (4, True, 2),
    "four_nodes": (4, False, 1),
}
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
SIZES = (
    1,
    2,
    3,
    1000,
    4096,
    32769,
    65537,
    300_000,
    1 << 20,
    3 << 20,
    9 << 20,
    17 << 20,
    33 << 20,
    67_108_871,
)
SMALL_SIZES = (1, 3, 1000, 65537, 300_000, 1 << 20, 3 << 20)
# Small parts and chunks, so that small tensors use all the pipeline stages.
SLICED = {
    "part_bytes": 1 << 20,
    "max_part_bytes": 2 << 20,
    "net_chunk_bytes": 256 << 10,
}
# torch.cuda._sleep cycles for about 1 ms at 2 GHz.
MS = 2_000_000
GUARD = 256
CANARY = 0x5A


def _skip_reason(world_size: int) -> str | None:
    if not HAS_CUTE_DSL:
        return "needs the CuTe DSL (nvidia-cutlass-dsl)"
    if torch.cuda.device_count() < 2:
        return "needs 2 GPUs"
    return None


def _has_network() -> bool:
    return mlx5.is_available() and bool(rdma.nearest_devices(0))


def _has_multicast() -> bool:
    return torch._C._distributed_c10d._SymmetricMemory.has_multicast_support(
        torch._C._autograd.DeviceType.CUDA, 0
    )


def _make(rank: int, n: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(7919 * rank + 31 * n + seed)
    return torch.randn(n, generator=gen, device="cuda").to(dtype)


def _guarded(x: torch.Tensor, offset: int) -> torch.Tensor:
    buf = torch.empty(x.numel() + offset + 2 * GUARD, dtype=x.dtype, device=x.device)
    buf.view(torch.uint8).fill_(CANARY)
    view = buf[GUARD + offset : GUARD + offset + x.numel()]
    view.copy_(x)
    return view


def _guards_intact(view: torch.Tensor) -> bool:
    whole = torch.empty(0, dtype=torch.uint8, device=view.device)
    whole.set_(view.untyped_storage())
    start = view.storage_offset() * view.element_size()
    end = start + view.numel() * view.element_size()
    return bool((torch.cat([whole[:start], whole[end:]]) == CANARY).all())


class _HierAllReduceTestBase(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls, device: str) -> str:
        return "gloo"

    def _comm(self, layout: str, **kwargs: Any) -> "HierAllReduce":
        size, nvls, per_node = LAYOUTS[layout]
        if size != self.world_size:
            raise AssertionError(f"layout {layout} needs {size} ranks")
        if per_node < size and not _has_network():
            self.skipTest("needs an active mlx5 RDMA device")
        if nvls and not _has_multicast():
            self.skipTest("needs multicast (NVLS)")
        if per_node > torch.cuda.device_count():
            # Lets symmetric memory put 2 ranks of a node on one GPU. It also
            # turns off multicast.
            os.environ["TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES"] = "1"
        torch.cuda.set_device(self.rank % torch.cuda.device_count())
        config = NetConfig(
            traffic_class=TRAFFIC_CLASS,
            gid_index=None if GID_INDEX is None else int(GID_INDEX),
        )
        kwargs.setdefault("timeout", timedelta(seconds=60))
        c = HierAllReduce(
            node=f"node{self.rank // per_node}", nvls=nvls, config=config, **kwargs
        )
        self.addCleanup(c.close)
        return c

    def _inputs(
        self, c: "HierAllReduce", n: int, dtype: torch.dtype, seed: int
    ) -> list[torch.Tensor]:
        return [_make(r, n, dtype, seed) for r in range(c.world_size)]

    def _expect(
        self, c: "HierAllReduce", xs: list[torch.Tensor], op: "ReduceOp"
    ) -> torch.Tensor:
        return T.contract_levels([[xs[r] for r in g] for g in c.nodes], op)

    def _check(
        self, c: "HierAllReduce", name: str, out: torch.Tensor, want: torch.Tensor
    ) -> str | None:
        torch.cuda.synchronize()
        err = c.error()
        digests: list[Any] = [None] * c.world_size
        dist.all_gather_object(digests, T.digest(out))
        guards = _guards_intact(out) if out.storage_offset() >= GUARD else True
        mismatch = T.first_mismatch(out, want)
        agree = len(set(digests)) == 1
        if mismatch is None and err is None and agree and guards:
            return None
        return f"{name}: {mismatch=} {err=} {agree=} {guards=}"

    def _assert_all_pass(self, failures: list[str | None]) -> None:
        bad = [f for f in failures if f is not None]
        head = f"{len(bad)} of {len(failures)} cases failed"
        self.assertFalse(bad, "\n".join([head, *bad[:4]]))

    def _cases(self, layout, sizes, dtypes, **kwargs) -> None:
        c = self._comm(layout, **kwargs)
        failures = []
        for dtype, op, n in itertools.product(dtypes, ReduceOp, sizes):
            xs = self._inputs(c, n, dtype, int(op))
            offset = (self.rank + n) % 3
            x = _guarded(xs[self.rank], offset)
            c.all_reduce(x, op)
            name = f"{dtype} {op.name} n={n} +{offset}"
            failures.append(self._check(c, name, x, self._expect(c, xs, op)))
        self._assert_all_pass(failures)

    def _graphs(self, layout: str, sizes: tuple[int, ...], replays: int) -> None:
        c = self._comm(layout, **SLICED)
        failures = []
        for n in sizes:
            x = torch.zeros(n, dtype=torch.bfloat16, device=c.device)
            c.all_reduce(x)
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                c.all_reduce(x)
            torch.cuda.synchronize()
            for step in range(replays):
                xs = self._inputs(c, n, torch.bfloat16, 1000 + step)
                x.copy_(xs[self.rank])
                graph.replay()
                want = self._expect(c, xs, ReduceOp.SUM)
                failures.append(self._check(c, f"graph n={n} {step}", x, want))
        self._assert_all_pass(failures)

    def _run_ahead(
        self, layout: str, sizes: tuple[int, ...], calls: int, **kwargs: Any
    ) -> None:
        """
        Enqueues ``calls`` all_reduces with no host synchronization. Rank 1
        starts late, so the other ranks run ahead.
        """
        c = self._comm(layout, **kwargs)
        failures = []
        for n in sizes:
            xss = [self._inputs(c, n, torch.float32, 100 + k) for k in range(calls)]
            xs = [xss[k][self.rank].clone() for k in range(calls)]
            torch.cuda.synchronize()
            dist.barrier()
            if self.rank == 1:
                torch.cuda._sleep(20 * MS)
            for x in xs:
                c.all_reduce(x)
            for k, x in enumerate(xs):
                want = self._expect(c, xss[k], ReduceOp.SUM)
                failures.append(self._check(c, f"run ahead n={n} {k}", x, want))
        self._assert_all_pass(failures)

    def _delayed(
        self,
        layout: str,
        delays: dict[int, tuple[int, int]],
        sleeper: int,
        sizes: tuple[int, ...],
        **kwargs: Any,
    ) -> None:
        """
        ``delays`` maps a rank to (phase, ns): that rank waits before the
        phase in the kernels. ``sleeper`` starts every other call late.
        """
        c = self._comm(layout, **kwargs)
        if self.rank in delays:
            c._debug_delay = delays[self.rank]
        failures = []
        for n in sizes:
            for call in range(4):
                xs = self._inputs(c, n, torch.bfloat16, 50 + call)
                x = xs[self.rank].clone()
                if self.rank == sleeper and call % 2 == 0:
                    torch.cuda._sleep(30 * MS)
                c.all_reduce(x)
                want = self._expect(c, xs, ReduceOp.SUM)
                failures.append(self._check(c, f"delayed n={n} {call}", x, want))
        self._assert_all_pass(failures)


@unittest.skipIf(_skip_reason(2) is not None, _skip_reason(2))
class HierAllReduceTest(_HierAllReduceTestBase):
    hw_classification = HardwareClassification.CUDA
    world_size = 2

    @parametrize("layout", ["node", "node_nvls", "node_per_rank"])
    def test_all_reduce_matches_contract(self, layout: str) -> None:
        self._cases(layout, SIZES, DTYPES)

    @parametrize("layout", ["node", "node_nvls", "node_per_rank"])
    def test_all_reduce_of_256_mib(self, layout: str) -> None:
        self._cases(layout, (128 << 20,), (torch.bfloat16,))

    @parametrize("layout", ["node", "node_nvls", "node_per_rank"])
    def test_cuda_graph_replays_new_inputs(self, layout: str) -> None:
        self._graphs(layout, (2048, 3 << 20, 5 << 20), 100)

    @parametrize("layout", ["node", "node_nvls", "node_per_rank"])
    def test_run_ahead_without_sync(self, layout: str) -> None:
        self._run_ahead(layout, (1000, 1 << 20, 3 << 20), 50, **SLICED)

    @parametrize("layout", ["node", "node_nvls"])
    def test_symmetric_input_skips_the_copies(self, layout: str) -> None:
        c = self._comm(layout)
        failures = []
        for n in (4096, 1 << 20, 8 << 20):
            for _ in range(3):
                xs = self._inputs(c, n, torch.bfloat16, 7 + n)
                x = c.empty(n, torch.bfloat16)
                x.copy_(xs[self.rank])
                c.all_reduce(x)
                want = self._expect(c, xs, ReduceOp.SUM)
                failures.append(self._check(c, f"symmetric n={n}", x, want))
        self._assert_all_pass(failures)

    @parametrize(
        "case",
        [
            ("node", 4096, "NVLink barrier"),
            ("node_nvls", 1 << 20, "NVLink barrier"),
            ("node_per_rank", 4096, "small-message data from rank 1"),
            ("node_per_rank", 4 << 20, "network data from rank 1"),
        ],
        name_fn=lambda case: f"{case[0]}_{case[1]}",
    )
    def test_missing_rank_gives_an_error(self, case: tuple[str, int, str]) -> None:
        layout, n, text = case
        c = self._comm(layout, timeout=timedelta(seconds=2))
        x = torch.ones(n, device=c.device)
        if self.rank == 0:
            start = time.monotonic()
            c.all_reduce(x)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            self.assertIn(text, str(c.error()))
            self.assertIn("rank 1", str(c.error()))
            self.assertGreater(elapsed, 1.5)
            self.assertLess(elapsed, 10)
            with self.assertRaises(HierAllReduceError):
                c.all_reduce(x)
        dist.barrier()

    @parametrize("layout", ["node", "node_nvls"])
    def test_copy_barrier_waits_for_a_slow_copy(self, layout: str) -> None:
        self._delayed(layout, {1: (0, 30 * MS)}, -1, (1 << 20, 3 << 20))

    def test_gather_barrier_waits_for_slow_stores(self) -> None:
        self._delayed("node_nvls", {1: (2, 30 * MS)}, -1, (1 << 20, 3 << 20))

    @parametrize("lag", [0, 1, 4])
    def test_network_with_a_slow_peer(self, lag: int) -> None:
        sizes = (1000, 32769, 65537, 1 << 20, 3 << 20)
        kwargs = {"net_chunk_bytes": 64 << 10, "net_lag": lag}
        self._delayed("node_per_rank", {}, 1, sizes, **kwargs)

    def test_ll_late_reader_keeps_its_buffer(self) -> None:
        c = self._comm("node_per_rank")
        if self.rank == 0:
            c._debug_delay = (3, 5 * MS)
        failures = []
        for n in (1000, 32769, 131072):
            xss = [self._inputs(c, n, torch.bfloat16, 300 + k) for k in range(8)]
            xs = [xss[k][self.rank].clone() for k in range(8)]
            torch.cuda.synchronize()
            dist.barrier()
            for x in xs:
                c.all_reduce(x)
            for k, x in enumerate(xs):
                want = self._expect(c, xss[k], ReduceOp.SUM)
                failures.append(self._check(c, f"late reader n={n} {k}", x, want))
        self._assert_all_pass(failures)

    def test_multicast_stores_land_before_the_signal(self) -> None:
        self._run_ahead("node_nvls", (512, 2048, 16384, 8 << 20), 50)

    def _node_buffer(self, nbytes: int):
        torch.cuda.set_device(self.rank)
        if symm_mem.get_backend(torch.device("cuda", self.rank)) != "CUDA":
            symm_mem.set_backend("CUDA")
        buf = symm_mem.empty(nbytes, dtype=torch.uint8, device=self.rank)
        buf.zero_()
        return buf, symm_mem.rendezvous(buf, dist.group.WORLD)

    def test_barrier_publishes_remote_stores(self) -> None:
        buf, handle = self._node_buffer(2 * T.PUSH_BLOCKS * T.PUSH_THREADS * 8)
        timeout_ns = int(timedelta(seconds=60).total_seconds() * 1e9)
        errors, stopped = T.push_through_barrier(handle, self.rank, 10000, timeout_ns)
        self.assertEqual((errors, stopped), (0, False))

    def test_symmetric_memory_has_a_multicast_address(self) -> None:
        if not _has_multicast():
            self.skipTest("needs multicast (NVLS)")
        _, handle = self._node_buffer(1 << 20)
        self.assertNotEqual(handle.multicast_ptr, 0)
        self.assertEqual(len(handle.buffer_ptrs), 2)

    def test_rdma_registers_the_symmetric_buffer(self) -> None:
        if not _has_network():
            self.skipTest("needs an active mlx5 RDMA device")
        buf, handle = self._node_buffer(4 << 20)
        ctx = rdma.open_device(rdma.nearest_devices(self.rank)[0])
        self.addCleanup(ctx.close)
        pd = ctx.alloc_pd()
        self.addCleanup(pd.close)
        whole = rdma.register_cuda_memory(pd, buf)
        self.addCleanup(whole.close)
        part = rdma.register_cuda_memory(pd, buf[3 * mmap.PAGESIZE + 16 :][:100])
        self.addCleanup(part.close)
        self.assertEqual((whole.iova, whole.length), (buf.data_ptr(), buf.numel()))
        self.assertEqual(part.iova, buf.data_ptr() + 3 * mmap.PAGESIZE + 16)
        self.assertEqual(handle.buffer_ptrs[self.rank], buf.data_ptr())


@unittest.skipIf(_skip_reason(4) is not None, _skip_reason(4))
class HierAllReduceFourRankTest(_HierAllReduceTestBase):
    hw_classification = HardwareClassification.CUDA
    world_size = 4

    @parametrize("layout", ["two_by_two", "two_by_two_nvls", "four_nodes"])
    def test_all_reduce_on_four_ranks(self, layout: str) -> None:
        dtypes = (torch.bfloat16, torch.float32)
        self._cases(layout, SMALL_SIZES, dtypes, **SLICED)

    @parametrize("layout", ["two_by_two", "two_by_two_nvls"])
    def test_cuda_graph_with_parts(self, layout: str) -> None:
        self._graphs(layout, (2048, 3 << 20), 20)

    @parametrize("layout", ["two_by_two", "two_by_two_nvls"])
    def test_run_ahead_with_parts(self, layout: str) -> None:
        self._run_ahead(layout, (1000, 3 << 20), 10, **SLICED)

    @parametrize("layout", ["two_by_two", "two_by_two_nvls"])
    def test_reduce_barrier_protects_the_input_of_the_next_part(
        self, layout: str
    ) -> None:
        self._delayed(layout, {1: (1, 30 * MS)}, -1, (3 << 20,), **SLICED)

    @parametrize("layout", ["two_by_two", "two_by_two_nvls"])
    def test_gather_barrier_waits_for_the_network(self, layout: str) -> None:
        self._delayed(layout, {}, 3, (1000, 1 << 20, 3 << 20), **SLICED)


@unittest.skipIf(_skip_reason(3) is not None, _skip_reason(3))
class HierAllReduceThreeRankTest(_HierAllReduceTestBase):
    hw_classification = HardwareClassification.CUDA
    world_size = 3

    @parametrize("layout", ["node_of_three", "three_nodes"])
    def test_all_reduce_on_three_ranks(self, layout: str) -> None:
        self._cases(layout, SMALL_SIZES, DTYPES, **SLICED)


@unittest.skipIf(not HAS_CUTE_DSL, "needs the CuTe DSL (nvidia-cutlass-dsl)")
class HierAllReduceUnitTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_discover_orders_nodes_by_their_first_rank(self) -> None:
        self.assertEqual(discover(["b", "a", "b", "a"]), ((0, 2), (1, 3)))
        self.assertEqual(discover(["x", "x", "y", "y"]), ((0, 1), (2, 3)))

    def test_discover_gives_each_rank_a_node_when_the_nodes_differ(self) -> None:
        self.assertEqual(discover(["a", "a", "b"]), ((0,), (1,), (2,)))

    @parametrize("itemsize", [2, 4])
    @parametrize("local_size", [2, 4])
    @parametrize(
        "nbytes", [1 << 10, 31 << 20, 64 << 20, 100 << 20, 256 << 20, 700 << 20]
    )
    def test_part_bounds_cover_the_tensor(
        self, nbytes: int, local_size: int, itemsize: int
    ) -> None:
        align = local_size * 16 // itemsize
        n = -(-nbytes // itemsize // align) * align
        bounds = part_bounds(n, itemsize, local_size, 32 << 20, 64 << 20)
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(sum(c for _, c in bounds), n)
        for (s, c), (t, _) in itertools.pairwise(bounds):
            self.assertEqual(s + c, t)
        for _, c in bounds:
            self.assertEqual(c % align, 0)
            self.assertLessEqual(c * itemsize, 64 << 20)
        nbytes = n * itemsize
        parts = max(min(4, nbytes // (32 << 20)), -(-nbytes // (64 << 20)), 1)
        self.assertEqual(len(bounds), parts)

    @parametrize("nodes", [2, 3])
    @parametrize("nbytes", [16, 4096, 1 << 20, 9 << 20, (33 << 20) + 48])
    def test_windows_fit_the_slots(self, nodes: int, nbytes: int) -> None:
        lay = net_layout(nodes, 4 << 20, 256 << 10, 4, 0)
        wlen, split, sub = windows(nbytes, nodes, 16, lay.piece)
        self.assertEqual((split * nodes, sub * 16), (wlen, split))
        self.assertEqual(sub % 16, 0)
        self.assertLessEqual(split, lay.piece)
        self.assertGreaterEqual(-(-nbytes // wlen) * wlen, nbytes)

    def test_oracle_rounds_once_for_each_level(self) -> None:
        one = torch.tensor([1.0], dtype=torch.bfloat16)
        tiny = torch.tensor([2.0**-9], dtype=torch.bfloat16)
        groups = [[one, tiny], [tiny, tiny]]
        self.assertEqual(T.contract_levels(groups, ReduceOp.SUM).item(), 1.0)
        flat = T.contract([one, tiny, tiny, tiny], ReduceOp.SUM)
        self.assertEqual(flat.item(), 1.0078125)

    def test_oracle_sums_the_nodes_in_node_order(self) -> None:
        big = torch.tensor([2.0**24], dtype=torch.float32)
        one = torch.tensor([1.0], dtype=torch.float32)
        minus = torch.tensor([-(2.0**24)], dtype=torch.float32)
        forward = T.contract_levels([[big], [one], [one], [minus]], ReduceOp.SUM)
        backward = T.contract_levels([[minus], [one], [one], [big]], ReduceOp.SUM)
        self.assertEqual((forward.item(), backward.item()), (0.0, 2.0))


instantiate_parametrized_tests(HierAllReduceTest)
instantiate_parametrized_tests(HierAllReduceFourRankTest)
instantiate_parametrized_tests(HierAllReduceThreeRankTest)
instantiate_parametrized_tests(HierAllReduceUnitTest)


if __name__ == "__main__":
    run_tests()
