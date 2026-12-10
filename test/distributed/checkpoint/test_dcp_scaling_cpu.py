# Owner(s): ["oncall: distributed"]

from collections.abc import Iterator
from contextlib import contextmanager, ExitStack
import shutil
import sys
import tempfile
import traceback
from typing import Any
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed._shard import sharded_tensor
from torch.distributed._shard.sharding_spec import ChunkShardingSpec
from torch.distributed.checkpoint import (
    default_planner as dp,
    filesystem as fs,
    format_utils as fu,
    state_dict_loader as sl,
    utils as dcp_u,
)
from torch.distributed.checkpoint.api import CheckpointException
from torch.testing._internal import common_utils
from torch.testing._internal.common_utils import HardwareClassification
from torch.testing._internal.common_distributed import MultiProcContinuousTest


if common_utils.TEST_WITH_DEV_DBG_ASAN:
    sys.exit(0)


def _forbid_object_collectives() -> ExitStack:
    stack = ExitStack()
    fns = "all_gather_object gather_object scatter_object_list broadcast_object_list"
    for fn in fns.split():
        stack.enter_context(patch.object(dist, fn, side_effect=AssertionError(fn)))
    return stack


class TestDistWrapperNoDist(common_utils.TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_all_execute_no_dist(self) -> None:
        dw = dcp_u._DistWrapper(None, False, 0)
        self.assertEqual(dw.all_execute("ok", lambda: 42), 42)
        with self.assertRaises(CheckpointException) as cm:
            dw.all_execute("fail", lambda: (_ for _ in ()).throw(ValueError("no_dist")))
        self.assertEqual(set(cm.exception.failures), {0})
        exc, tb = cm.exception.failures[0]
        self.assertIsInstance(exc, ValueError)
        self.assertIsInstance(tb, traceback.StackSummary)

    def test_requires_global_plan_subclass_detection(self) -> None:
        noop = lambda self, plans: plans  # noqa: E731
        self.assertFalse(dp._EmptyStateDictLoadPlanner._requires_global_plan)
        for base, meth in [
            (dp.DefaultLoadPlanner, "create_global_plan"),
            (fs.FileSystemReader, "prepare_global_plan"),
            (fu.BroadcastingTorchSaveReader, "prepare_global_plan"),
        ]:
            sub, over = type("Sub", (base,), {}), type("Over", (base,), {meth: noop})
            self.assertFalse(base._requires_global_plan)
            self.assertFalse(sub._requires_global_plan)
            self.assertTrue(over._requires_global_plan)
            self.assertTrue(type("Child", (over,), {})._requires_global_plan)


class TestDCPScalingCPU(MultiProcContinuousTest):
    hw_classification = HardwareClassification.CPU
    world_size = 4

    @classmethod
    def backend_str(cls, device: str | None = None) -> str:
        return "gloo"

    @contextmanager
    def _temp_dir(self) -> Iterator[str]:
        paths = [tempfile.mkdtemp() if self.rank == 0 else ""]
        dist.broadcast_object_list(paths, src=0)
        try:
            yield paths[0]
        finally:
            dist.barrier()
            if self.rank == 0:
                shutil.rmtree(paths[0], ignore_errors=True)
            dist.barrier()

    def _make_sd(self, fill: float) -> dict[str, Any]:
        spec = ChunkShardingSpec(dim=0, placements=[f"rank:{r}/cpu" for r in range(4)])
        st = sharded_tensor.empty(spec, 8, 4, dtype=torch.float32)
        for shard in st.local_shards():
            shard.tensor.fill_(fill + self.rank)
        return {"s": st, "r": torch.full((4, 4), fill), "m": {"k": int(fill)}}

    def test_all_execute_happy_and_failures(self) -> None:
        dw = dcp_u._DistWrapper(None, True, 0)
        with _forbid_object_collectives():
            self.assertEqual(dw.all_execute("ok", lambda: self.rank + 1), self.rank + 1)

        def _fail(ranks: set[int], cls: type[Exception], tag: str) -> int:
            if self.rank in ranks:
                raise cls(f"{tag}_{self.rank}")
            return self.rank

        for coord, ranks, cls, tag in [
            (0, {2}, ValueError, "single"),
            (0, {0, 3}, RuntimeError, "multi"),
            (1, {3}, ValueError, "coord1"),
        ]:
            w = dcp_u._DistWrapper(None, True, coord)
            with self.assertRaises(CheckpointException) as cm:
                w.all_execute(tag, lambda r=ranks, e=cls, t=tag: _fail(r, e, t))
            self.assertEqual(set(cm.exception.failures), ranks)
            for r in ranks:
                exc, tb = cm.exception.failures[r]
                self.assertIsInstance(exc, cls)
                self.assertIn(f"{tag}_{r}", str(exc))
                self.assertGreater(len(tb), 0)

        pg_lo, pg_hi = dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])
        if self.rank in (0, 1):
            with _forbid_object_collectives():
                out = dcp_u._DistWrapper(pg_lo, True, 0).all_execute(
                    "s", lambda: self.rank
                )
            self.assertEqual(out, self.rank)
        else:
            w_hi = dcp_u._DistWrapper(pg_hi, True, 1)
            with self.assertRaises(CheckpointException) as cm:
                w_hi.all_execute("f", lambda: _fail({3}, ValueError, "s"))
            self.assertEqual(set(cm.exception.failures), {1})

    def test_dcp_load_default_custom_and_errors(self) -> None:
        P, R = dp.DefaultLoadPlanner, fs.FileSystemReader
        with self._temp_dir() as path:
            saved = self._make_sd(7.0)
            dcp.save(saved, storage_writer=fs.FileSystemWriter(path))
            loaded, empty = self._make_sd(0.0), {}
            with _forbid_object_collectives():
                dcp.load(loaded, storage_reader=R(path), planner=P())
                sub_r = type("SubFS", (R,), {})(path)
                sl._load_state_dict(
                    empty, storage_reader=sub_r, planner=dp._EmptyStateDictLoadPlanner()
                )
            for a, b in zip(saved["s"].local_shards(), loaded["s"].local_shards()):
                self.assertEqual(a.tensor, b.tensor)
            for sd in (loaded, empty):
                self.assertEqual(sd["r"], saved["r"])
                self.assertEqual(sd["m"], saved["m"])
            self.assertEqual(empty["s"].shape, torch.Size([8, 4]))

            p_marks, r_marks, mp_lens = [], [], []

            def _mk(base: type, gm: str, hm: str, attr: str, out: list[Any]) -> type:
                def _g(s: Any, ps: list[Any]) -> list[Any]:
                    for i, p in enumerate(ps):
                        setattr(p, attr, f"{attr}_{i}_{len(ps)}")
                    return ps

                def _h(s: Any, p: Any, *a: Any) -> Any:
                    out.append(getattr(p, attr))
                    return getattr(base, hm)(s, p, *a)

                return type("C", (base,), {gm: _g, hm: _h})

            cp = _mk(P, "create_global_plan", "finish_plan", "planner_data", p_marks)()
            cr = _mk(R, "prepare_global_plan", "read_data", "storage_data", r_marks)(
                path
            )
            mp = P()
            mp.create_global_plan = lambda ps: (mp_lens.append(len(ps)), ps)[1]  # type: ignore[method-assign]
            for pl, rdr in [(cp, R(path)), (P(), cr), (mp, R(path))]:
                self.assertTrue(sl._needs_global_load_plan(pl, rdr))
                sd = self._make_sd(0.0)
                dcp.load(sd, storage_reader=rdr, planner=pl)
                self.assertEqual(sd["r"], saved["r"])
            self.assertEqual(p_marks, [f"planner_data_{self.rank}_4"])
            self.assertEqual(r_marks, [f"storage_data_{self.rank}_4"])
            self.assertEqual(mp_lens, [4] if self.rank == 0 else [])

            for m, fr in [("read_data", 3), ("read_metadata", 2)]:

                def _boom(s: Any, *a: Any, m: str = m, fr: int = fr, **kw: Any) -> Any:
                    if dist.get_rank() == fr:
                        raise RuntimeError(f"{m}_fail_{fr}")
                    return getattr(R, m)(s, *a, **kw)

                rdr = type(f"Fail_{m}", (R,), {m: _boom})(path)
                self.assertFalse(sl._needs_global_load_plan(P(), rdr))
                with self.assertRaises(CheckpointException) as cm:
                    dcp.load(self._make_sd(0.0), storage_reader=rdr)
                self.assertEqual(set(cm.exception.failures), {fr})
                self.assertIn(f"{m}_fail_{fr}", str(cm.exception.failures[fr][0]))

    def test_assert_same_keys_fast_path_and_mismatch(self) -> None:
        r, ks = self.rank, ["a", "b", "c", "d"]
        with _forbid_object_collectives():
            dcp_u._assert_same_keys(dict.fromkeys(ks[r:] + ks[:r], 0))
            dcp_u._assert_same_keys({})
        for sd, pat in [
            ({"k": 1, "x": 2} if r == 0 else {"k": 1}, None if r == 0 else "x"),
            ({"k": 1} if r == 1 else {"k": 1, "m": 2}, "m" if r == 1 else None),
            ({"a": 1, "bc": 2}, "ab") if r < 2 else ({"ab": 1, "c": 2}, "bc"),
            ({"a": 1, 2: 3} if r == 0 else {"a": 1}, None if r == 0 else "2"),
        ]:
            if pat is None:
                dcp_u._assert_same_keys(sd)  # type: ignore[arg-type]
            else:
                with self.assertRaisesRegex(AssertionError, pat):
                    dcp_u._assert_same_keys(sd)  # type: ignore[arg-type]
        dcp_u._assert_same_keys({1: "a", 2: "b"})  # type: ignore[arg-type]


if __name__ == "__main__":
    common_utils.run_tests()
