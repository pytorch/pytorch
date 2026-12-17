# Owner(s): ["oncall: distributed"]

# Tests of a reduce-scatter of a list of tensors as one collective (as
# ncclReduceScatterMulti), with torch.distributed._symmetric_memory in a node
# and GPU-initiated RDMA (torch.distributed._rdma) between nodes. The kernels
# are in rdma/hier_all_reduce and use the CuTe DSL. On one host, a layout gives
# each rank a node name, and ranks of different nodes use the network through
# the local NICs.

import itertools
import os
import sys
import unittest
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist


if not dist.is_available():
    print("torch.distributed is not available, skipping tests", file=sys.stderr)
    sys.exit(0)

import torch.distributed._rdma as rdma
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
        HierReduceScatter,
        NetConfig,
        ReduceOp,
        testing as T,
    )
    from rdma.hier_all_reduce._pack import END, table


TRAFFIC_CLASS = int(os.environ.get("TORCH_RDMA_TEST_TC", "0"))
GID_INDEX = os.environ.get("TORCH_RDMA_TEST_GID_INDEX")

# Layout: (world size, ranks of each node).
LAYOUTS = {
    "node": (2, 2),
    "node_per_rank": (2, 1),
    "node_of_three": (3, 3),
    "three_nodes": (3, 1),
    "two_by_two": (4, 2),
    "four_nodes": (4, 1),
}
DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# The output shapes of each list. Each output is a multiple of 16 bytes in all
# dtypes. The input of an output of shape (n, ...) has shape (world * n, ...).
LISTS = {
    "one": [(8, 128)],
    "small_64": [(8, 128)] * 64,
    "mixed": [(512,), (256, 64), (8,), (0,), (1024, 32), (64,), (8, 8)],
    "large": [(3 << 20,), (4096,), (1 << 20,)],
}
# Small parts, so that a few MiB use many parts and both streams.
SLICED = {"part_bytes": 256 << 10}
MS = 2_000_000
GUARD = 256
CANARY = 0x5A


def _skip_reason() -> str | None:
    if not HAS_CUTE_DSL:
        return "needs the CuTe DSL (nvidia-cutlass-dsl)"
    if torch.cuda.device_count() < 2:
        return "needs 2 GPUs"
    return None


def _has_network() -> bool:
    return mlx5.is_available() and bool(rdma.nearest_devices(0))


def _make(rank: int, shape: tuple[int, ...], dtype: torch.dtype, seed: int):
    gen = torch.Generator(device="cuda").manual_seed(7919 * rank + 31 * seed)
    return torch.randn(shape, generator=gen, device="cuda").to(dtype)


def _guarded(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    n = 1
    for d in shape:
        n *= d
    buf = torch.empty(n + 2 * GUARD, dtype=dtype, device="cuda")
    buf.view(torch.uint8).fill_(CANARY)
    return buf[GUARD : GUARD + n].view(shape)


def _guards_intact(view: torch.Tensor) -> bool:
    whole = torch.empty(0, dtype=torch.uint8, device=view.device)
    whole.set_(view.untyped_storage())
    start = view.storage_offset() * view.element_size()
    end = start + view.numel() * view.element_size()
    return bool((torch.cat([whole[:start], whole[end:]]) == CANARY).all())


class _ReduceScatterTestBase(MultiProcContinuousTest):
    @classmethod
    def backend_str(cls, device: str) -> str:
        return "gloo"

    def _comm(self, layout: str, **kwargs: Any) -> "HierReduceScatter":
        size, per_node = LAYOUTS[layout]
        if size != self.world_size:
            raise AssertionError(f"layout {layout} needs {size} ranks")
        if per_node < size and not _has_network():
            self.skipTest("needs an active mlx5 RDMA device")
        if per_node > torch.cuda.device_count():
            os.environ["TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES"] = "1"
        torch.cuda.set_device(self.rank % torch.cuda.device_count())
        config = NetConfig(
            traffic_class=TRAFFIC_CLASS,
            gid_index=None if GID_INDEX is None else int(GID_INDEX),
        )
        kwargs.setdefault("timeout", timedelta(seconds=60))
        c = HierReduceScatter(
            node=f"node{self.rank // per_node}", config=config, **kwargs
        )
        self.addCleanup(c.close)
        return c

    def _inputs(
        self, c: "HierReduceScatter", shapes: list, dtype: torch.dtype, seed: int
    ) -> list[list[torch.Tensor]]:
        """``xs[r][i]``: input i of rank r."""
        w = c.world_size
        return [
            [
                _make(r, (w * s[0], *s[1:]), dtype, seed + i)
                for i, s in enumerate(shapes)
            ]
            for r in range(w)
        ]

    def _expect(
        self, c: "HierReduceScatter", xs: list[list[torch.Tensor]], op: "ReduceOp"
    ) -> list[torch.Tensor]:
        w = c.world_size
        want = []
        for i, x in enumerate(xs[self.rank]):
            shard = (x.shape[0] // w, *x.shape[1:])
            groups = [[xs[r][i].view(w, -1)[self.rank] for r in g] for g in c.nodes]
            want.append(T.contract_levels(groups, op).view(shard))
        return want

    def _check(
        self,
        c: "HierReduceScatter",
        name: str,
        outs: list[torch.Tensor],
        want: list[torch.Tensor],
        ins: list[torch.Tensor] | None = None,
        kept: list[torch.Tensor] | None = None,
    ) -> str | None:
        torch.cuda.synchronize()
        err = c.error()
        found = [
            (i, T.first_mismatch(o, w)) for i, (o, w) in enumerate(zip(outs, want))
        ]
        bad = [(i, m) for i, m in found if m is not None]
        guards = all(_guards_intact(o) for o in outs)
        inputs = kept is None or all(torch.equal(x, k) for x, k in zip(ins, kept))
        if not bad and err is None and guards and inputs:
            return None
        return f"{name}: mismatch {bad[:2]} {err=} {guards=} {inputs=}"

    def _assert_all_pass(self, failures: list[str | None]) -> None:
        bad = [f for f in failures if f is not None]
        head = f"{len(bad)} of {len(failures)} cases failed"
        self.assertFalse(bad, "\n".join([head, *bad[:4]]))

    def _cases(self, layout: str, lists: tuple[str, ...], dtypes, **kwargs) -> None:
        c = self._comm(layout, **kwargs)
        failures = []
        for dtype, op, name in itertools.product(dtypes, ReduceOp, lists):
            shapes = LISTS[name]
            xs = self._inputs(c, shapes, dtype, int(op))
            ins = xs[self.rank]
            kept = [x.clone() for x in ins]
            outs = [_guarded(s, dtype) for s in shapes]
            c.reduce_scatter_multi(outs, ins, op)
            want = self._expect(c, xs, op)
            case = f"{dtype} {op.name} {name}"
            failures.append(self._check(c, case, outs, want, ins, kept))
        self._assert_all_pass(failures)

    def _graphs(self, layout: str, replays: int) -> None:
        c = self._comm(layout, **SLICED)
        failures = []
        for name in ("mixed", "large"):
            shapes = LISTS[name]
            xs = self._inputs(c, shapes, torch.bfloat16, 0)
            ins = [x.clone() for x in xs[self.rank]]
            outs = [_guarded(s, torch.bfloat16) for s in shapes]
            c.reduce_scatter_multi(outs, ins)
            torch.cuda.synchronize()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                c.reduce_scatter_multi(outs, ins)
            torch.cuda.synchronize()
            for step in range(replays):
                xs = self._inputs(c, shapes, torch.bfloat16, 1000 + step)
                for x, new in zip(ins, xs[self.rank]):
                    x.copy_(new)
                graph.replay()
                want = self._expect(c, xs, ReduceOp.SUM)
                failures.append(self._check(c, f"graph {name} {step}", outs, want))
        self._assert_all_pass(failures)

    def _run_ahead(self, layout: str, calls: int, **kwargs: Any) -> None:
        """
        Enqueues ``calls`` reduce-scatters with no host synchronization. Rank 1
        starts late, so the other ranks run ahead.
        """
        c = self._comm(layout, **kwargs)
        failures = []
        for name in ("one", "mixed", "large"):
            shapes = LISTS[name]
            xss = [
                self._inputs(c, shapes, torch.float32, 100 + k) for k in range(calls)
            ]
            outss = [[_guarded(s, torch.float32) for s in shapes] for _ in range(calls)]
            torch.cuda.synchronize()
            dist.barrier()
            if self.rank == 1:
                torch.cuda._sleep(20 * MS)
            for xs, outs in zip(xss, outss):
                c.reduce_scatter_multi(outs, xs[self.rank])
            for k, (xs, outs) in enumerate(zip(xss, outss)):
                want = self._expect(c, xs, ReduceOp.SUM)
                failures.append(self._check(c, f"run ahead {name} {k}", outs, want))
        self._assert_all_pass(failures)

    def _delayed(self, layout: str, phase: int, ms: int, **kwargs: Any) -> None:
        """
        Rank 1 waits ``ms`` before ``phase`` in each part: 0, the writes of
        level 1 to the peers; 1, the reduce of level 1; 2, the reduce of level
        2. The other ranks do not wait for the checks, so they run ahead.
        """
        c = self._comm(layout, **kwargs)
        if self.rank == 1:
            c._debug_delay = (phase, ms * 1_000_000)
        failures = []
        for call in range(3):
            shapes = LISTS["large"]
            xs = self._inputs(c, shapes, torch.bfloat16, 50 + call)
            outs = [_guarded(s, torch.bfloat16) for s in shapes]
            c.reduce_scatter_multi(outs, xs[self.rank])
            want = self._expect(c, xs, ReduceOp.SUM)
            failures.append(self._check(c, f"delayed {call}", outs, want))
        self._assert_all_pass(failures)


@unittest.skipIf(_skip_reason() is not None, _skip_reason())
class ReduceScatterMultiTest(_ReduceScatterTestBase):
    hw_classification = HardwareClassification.CUDA
    world_size = 2

    @parametrize("layout", ["node", "node_per_rank"])
    def test_matches_contract(self, layout: str) -> None:
        self._cases(layout, tuple(LISTS), DTYPES)

    @parametrize("layout", ["node", "node_per_rank"])
    def test_matches_contract_with_parts(self, layout: str) -> None:
        self._cases(layout, ("mixed", "large"), (torch.float32,), **SLICED)

    @parametrize("layout", ["node", "node_per_rank"])
    def test_cuda_graph_replays_new_inputs(self, layout: str) -> None:
        self._graphs(layout, 20)

    @parametrize("layout", ["node", "node_per_rank"])
    def test_run_ahead_without_sync(self, layout: str) -> None:
        self._run_ahead(layout, 20, **SLICED)

    def test_push_barrier_waits_for_a_slow_peer(self) -> None:
        self._delayed("node", 0, 30, **SLICED)

    def test_reduce_barrier_protects_the_inbox_of_the_next_part(self) -> None:
        self._delayed("node", 1, 30, **SLICED)

    def test_network_keeps_the_receive_area_of_a_slow_reader(self) -> None:
        self._delayed("node_per_rank", 2, 5, **SLICED)

    def test_rejects_lists_it_cannot_do(self) -> None:
        c = self._comm("node")
        w = c.world_size
        f32 = torch.float32
        x = torch.zeros(w * 8, device="cuda")
        cases = {
            "length": ([torch.zeros(8, device="cuda")], [x, x], ValueError),
            "size": ([torch.zeros(4, device="cuda")], [x], ValueError),
            "16 bytes": (
                [torch.zeros(3, dtype=torch.bfloat16, device="cuda")],
                [torch.zeros(3 * w, dtype=torch.bfloat16, device="cuda")],
                ValueError,
            ),
            "aligned": ([torch.zeros(9, device="cuda")[1:]], [x], ValueError),
            "in place": ([x[:8]], [x], ValueError),
            "dtype": (
                [torch.zeros(8, dtype=torch.float16, device="cuda")],
                [x],
                TypeError,
            ),
            "int": (
                [torch.zeros(8, dtype=torch.int32, device="cuda")],
                [torch.zeros(8 * w, dtype=torch.int32, device="cuda")],
                TypeError,
            ),
            "cpu": ([torch.zeros(8)], [torch.zeros(8 * w)], ValueError),
        }
        for name, (outs, ins, error) in cases.items():
            with self.subTest(name), self.assertRaises(error):
                c.reduce_scatter_multi(outs, ins)
        c.reduce_scatter_multi([], [])
        out = torch.zeros(0, dtype=f32, device="cuda")
        c.reduce_scatter_multi([out], [torch.zeros(0, dtype=f32, device="cuda")])


@unittest.skipIf(_skip_reason() is not None, _skip_reason())
class ReduceScatterMultiFourRankTest(_ReduceScatterTestBase):
    hw_classification = HardwareClassification.CUDA
    world_size = 4

    @parametrize("layout", ["two_by_two", "four_nodes"])
    def test_matches_contract_on_four_ranks(self, layout: str) -> None:
        self._cases(layout, tuple(LISTS), (torch.bfloat16, torch.float32))

    @parametrize("layout", ["two_by_two", "four_nodes"])
    def test_cuda_graph_with_parts(self, layout: str) -> None:
        self._graphs(layout, 10)

    @parametrize("layout", ["two_by_two", "four_nodes"])
    def test_run_ahead_with_parts(self, layout: str) -> None:
        self._run_ahead(layout, 10, **SLICED)


@unittest.skipIf(_skip_reason() is not None, _skip_reason())
class ReduceScatterMultiThreeRankTest(_ReduceScatterTestBase):
    hw_classification = HardwareClassification.CUDA
    world_size = 3

    @parametrize("layout", ["node_of_three", "three_nodes"])
    def test_matches_contract_on_three_ranks(self, layout: str) -> None:
        self._cases(layout, ("one", "mixed", "large"), DTYPES)


@unittest.skipIf(not HAS_CUTE_DSL, "needs the CuTe DSL (nvidia-cutlass-dsl)")
class ReduceScatterMultiUnitTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_table_packs_the_shards_rank_major(self) -> None:
        outs = [torch.empty(8), torch.empty(0), torch.empty(12)]
        ins = [torch.empty(16), torch.empty(0), torch.empty(24)]
        rows, total = table(outs, ins)
        self.assertEqual(total, 5)
        self.assertEqual(rows[2::4], [0, 2, 2, END])
        self.assertEqual(rows[3::4], [2, 0, 3, 0])
        self.assertEqual(rows[0:2], [ins[0].data_ptr(), outs[0].data_ptr()])


instantiate_parametrized_tests(ReduceScatterMultiTest)
instantiate_parametrized_tests(ReduceScatterMultiFourRankTest)
instantiate_parametrized_tests(ReduceScatterMultiThreeRankTest)


if __name__ == "__main__":
    run_tests()
