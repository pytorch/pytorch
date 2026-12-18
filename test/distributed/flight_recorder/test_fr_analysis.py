# Owner(s): ["oncall: distributed"]

import copy
import math
import os
import pickle
import tempfile
from typing import Any

from torch.distributed.flight_recorder.components.builder import build_db
from torch.distributed.flight_recorder.components.config_manager import JobConfig
from torch.distributed.flight_recorder.components.types import (
    COLLECTIVES,
    MatchInfo,
    MatchState,
    Op,
)
from torch.distributed.flight_recorder.components.utils import match_one_event
from torch.distributed.flight_recorder.fr_trace import main as analyze_trace
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


def create_one_event(
    collective_name,
    pg_info,
    input_sizes,
    output_sizes,
    state="scheduled",
    collective_seq_id=0,
    p2p_seq_id=0,
    output_dtypes="float32",
    input_dtypes="float32",
    backend="gloo",
):
    return {
        "profiling_name": f"{backend}:{collective_name}",
        "state": state,
        "process_group": pg_info,
        "input_sizes": input_sizes,
        "output_sizes": output_sizes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "collective_seq_id": str(collective_seq_id),
        "p2p_seq_id": str(p2p_seq_id),
        "time_created_ns": 0,
        "frames": [],
    }


class FlightRecorderEventTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_match_one_event(self):
        e1 = create_one_event(
            "all_reduce", ("0", "default"), [[4, 4]], [[4, 4]], "scheduled", 1
        )
        membership = {"0": {0, 1}}
        self.assertEqual(
            match_one_event(e1, e1, membership, "0").state, MatchState.FULLY_MATCHED
        )

        e2 = create_one_event(
            "all_gather", ("0", "default"), [[4, 4]], [[4, 4]], "scheduled", 1
        )
        self.assertEqual(
            match_one_event(e1, e2, membership, "0").state,
            MatchState.COLLECTIVE_TYPE_MISMATCH,
        )

        e3 = create_one_event(
            "all_to_all", ("0", "default"), [[4, 4]], [[4, 4]], "scheduled", 1
        )
        e4 = create_one_event(
            "all_to_all", ("0", "default"), [[4, 4]], [[4, 4]], "scheduled", 1
        )
        self.assertEqual(
            match_one_event(e3, e4, membership, "0").state, MatchState.UNDECIDED
        )

        e5 = create_one_event(
            "all_reduce", ("0", "default"), [[5, 4]], [[4, 4]], "scheduled", 1, 1
        )
        self.assertEqual(
            match_one_event(e1, e5, membership, "0").state,
            MatchState.SIZE_OR_SYNTAX_MISMATCH,
        )

        e6 = create_one_event(
            "all_reduce", ("0", "default"), [[4, 4]], [[5, 4]], "scheduled", 1, 2
        )
        self.assertEqual(
            match_one_event(e1, e6, membership, "0").state,
            MatchState.SIZE_OR_SYNTAX_MISMATCH,
        )

        e7 = create_one_event(
            "all_reduce", ("0", "default"), [[4, 4]], [[5, 4]], "scheduled", 2
        )
        self.assertEqual(
            match_one_event(e7, e7, membership, "0").state,
            MatchState.SIZE_OR_SYNTAX_MISMATCH,
        )

        e9 = create_one_event(
            "all_reduce", ("0", "default"), [[4, 4]], [[4, 4]], "completed", 1
        )
        self.assertEqual(
            match_one_event(e1, e9, membership, "0").state,
            MatchState.COLLECTIVE_STATE_MISMATCH,
        )

        e10 = create_one_event(
            "all_reduce",
            ("0", "default"),
            [[4, 4]],
            [[4, 4]],
            "completed",
            1,
            output_dtypes="float16",
        )
        self.assertEqual(
            match_one_event(e10, e9, membership, "0").state,
            MatchState.COLLECTIVE_DTYPE_MISMATCH,
        )

        e11 = create_one_event(
            "gather",
            ("0", "default"),
            [[4, 4]],
            [[4, 4], [4, 4]],
            "completed",
            1,
            output_dtypes="float32",
        )
        e12 = create_one_event(
            "gather",
            ("0", "default"),
            [[4, 4]],
            [[]],
            "completed",
            1,
            output_dtypes="",
        )
        self.assertEqual(
            match_one_event(e11, e12, membership, "0").state,
            MatchState.FULLY_MATCHED,
        )
        e13 = create_one_event(
            "gather",
            ("0", "default"),
            [[4, 4]],
            [[4, 4]],
            "completed",
            1,
            output_dtypes="",
        )
        self.assertEqual(
            match_one_event(e11, e13, membership, "0").state,
            MatchState.FULLY_MATCHED,
        )

    def test_all_events(self):
        for collective in sorted(COLLECTIVES):
            input_sizes = [[4, 4]]
            output_sizes = [[4, 4]]
            expectedState = MatchState.FULLY_MATCHED
            if collective in [
                "reduce_scatter",
                "_reduce_scatter_base",
                "reduce_scatter_tensor_coalesced",
            ]:
                input_sizes = [[4, 4]]
                output_sizes = [[input_sizes[0][0] * 2]]
            if collective in [
                "all_gather",
                "_all_gather_base",
                "all_gather_into_tensor_coalesced",
            ]:
                output_sizes = [[math.prod(input_sizes[0]) * 2]]
            if collective in ["all_to_all", "all_to_all_single"]:
                expectedState = MatchState.UNDECIDED
            event = create_one_event(
                collective, ("0", "default"), input_sizes, output_sizes, "scheduled", 1
            )
            membership = {"0": {0, 1}}
            result = match_one_event(event, event, membership, "0").state
            self.assertEqual(result, expectedState)

    def test_collective_variants_are_distinct_types(self):
        # c10d's FlightRecorderHook used to record every allgather variant as
        # "all_gather" and both alltoalls as "all_to_all", so a rank calling
        # one could match a peer calling the other.
        membership = {"0": {0, 1}}
        for a, b in (
            ("all_gather", "_all_gather_base"),
            ("all_reduce", "allreduce_coalesced"),
            ("reduce_scatter", "_reduce_scatter_base"),
            ("all_to_all", "all_to_all_single"),
        ):
            ea = create_one_event(a, ("0", "default"), [[8]], [[8]], "scheduled", 1)
            eb = create_one_event(b, ("0", "default"), [[8]], [[8]], "scheduled", 1)
            self.assertEqual(
                match_one_event(ea, eb, membership, "0").state,
                MatchState.COLLECTIVE_TYPE_MISMATCH,
                msg=f"{a} vs {b}",
            )

    def test_all_gather_base_numel_is_checked(self):
        # The rule was spelled "all_gather_base"; no producer has ever written
        # that, so the branch never ran and a flattened all-gather with the
        # wrong output numel passed.
        membership = {"0": {0, 1}}
        good = create_one_event(
            "_all_gather_base", ("0", "default"), [[8]], [[16]], "scheduled", 1
        )
        bad = create_one_event(
            "_all_gather_base", ("0", "default"), [[8]], [[24]], "scheduled", 1
        )
        self.assertEqual(
            match_one_event(good, good, membership, "0").state,
            MatchState.FULLY_MATCHED,
        )
        self.assertEqual(
            match_one_event(bad, bad, membership, "0").state,
            MatchState.SIZE_OR_SYNTAX_MISMATCH,
        )

    def test_all_to_all_single_uneven_splits_are_not_a_mismatch(self):
        # alltoall_base with uneven splits gives each rank a different buffer
        # size, so only the summed numel across the group can be checked --
        # the same treatment "all_to_all" gets, which is why it is not folded
        # into the per-rank size comparison.
        membership = {"0": {0, 1}}
        e0 = create_one_event(
            "all_to_all_single", ("0", "default"), [[8]], [[12]], "scheduled", 1
        )
        e1 = create_one_event(
            "all_to_all_single", ("0", "default"), [[12]], [[8]], "scheduled", 1
        )
        self.assertEqual(
            match_one_event(e0, e1, membership, "0").state, MatchState.UNDECIDED
        )

    def test_recv_any_source_has_no_peer(self):
        # recv_any_source names no peer. Reading it as rank -1 made
        # _init_global_src_dst index the group's rank list from the end and
        # pin the recv on the highest-ranked member.
        membership = {"0": {2, 5}}
        recv = create_one_event(
            "recv 1<-?", ("0", "default"), [[8]], [[8]], "scheduled", 0, 1
        )
        op = Op(recv, membership, "0")
        self.assertIsNone(op.src)
        self.assertIsNone(op._src_g)
        self.assertEqual((op.dst, op._dst_g), (1, 5))
        # ... and it matches whichever rank actually sent to it.
        send = create_one_event(
            "send 0->1", ("0", "default"), [[8]], [[8]], "scheduled", 0, 1
        )
        self.assertEqual(
            match_one_event(send, recv, membership, "0").state,
            MatchState.FULLY_MATCHED,
        )
        self.assertEqual(
            match_one_event(recv, send, membership, "0").state,
            MatchState.FULLY_MATCHED,
        )
        # A genuine size mismatch is still caught.
        short = create_one_event(
            "send 0->1", ("0", "default"), [[4]], [[4]], "scheduled", 0, 1
        )
        self.assertEqual(
            match_one_event(short, recv, membership, "0").state,
            MatchState.SIZE_OR_SYNTAX_MISMATCH,
        )


class FlightRecorderOpBackendTest(TestCase):
    """Tests that the Op class accepts all supported backend prefixes."""

    hw_classification = HardwareClassification.GENERIC

    def _make_event(self, backend: str, collective: str = "all_reduce"):
        return {
            "profiling_name": f"{backend}:{collective}",
            "state": "completed",
            "process_group": ("0", "default"),
            "input_sizes": [[4, 4]],
            "output_sizes": [[4, 4]],
            "input_dtypes": "float32",
            "output_dtypes": "float32",
            "collective_seq_id": "1",
            "p2p_seq_id": "0",
            "time_created_ns": 0,
            "frames": [],
        }

    def test_nccl_backend(self):
        op = Op(self._make_event("nccl"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_ncclx_backend(self):
        op = Op(self._make_event("ncclx"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_gloo_backend(self):
        op = Op(self._make_event("gloo"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_xccl_backend(self):
        op = Op(self._make_event("xccl"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_nccl2_backend(self):
        # c10d's FlightRecorderHook writes the backend's own name, so a group
        # running nccl2 produces "nccl2:<op>".
        op = Op(self._make_event("nccl2"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_c10d_backend(self):
        # Fallback name the hook writes when it cannot identify the backend.
        op = Op(self._make_event("c10d"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_nccl2_backend_p2p(self):
        send = self._make_event("nccl2", "send 0->1")
        op = Op(send, {"0": {0, 1}}, "0")
        self.assertEqual((op.type, op.src, op.dst), ("send", 0, 1))
        recv = self._make_event("nccl2", "recv 1<-0")
        op = Op(recv, {"0": {0, 1}}, "0")
        self.assertEqual((op.type, op.src, op.dst), ("recv", 0, 1))

    def test_unsupported_backend_is_not_fatal(self):
        # The hook attaches to any backend and records under whatever name it
        # reports, so an unknown comm library must not cost us the collective.
        op = Op(self._make_event("unknown_backend"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_backend_name_with_colon(self):
        # A stray colon in the comm library name must not eat the op name.
        op = Op(self._make_event("weird:backend"), {"0": {0, 1}}, "0")
        self.assertEqual(op.type, "all_reduce")

    def test_missing_colon_raises(self):
        with self.assertRaises(AssertionError):
            Op(
                {**self._make_event("nccl"), "profiling_name": "all_reduce"},
                {"0": {0, 1}},
                "0",
            )


class FlightMatchInfoTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_match_info(self):
        m1 = MatchInfo(MatchState.FULLY_MATCHED, "rank 0")
        m2 = MatchInfo(MatchState.FULLY_MATCHED, "rank 1")
        self.assertEqual(m1.state, MatchState.FULLY_MATCHED)
        self.assertEqual(m1.state, m2.state)
        self.assertEqual(str(m1), "Error type: FULLY_MATCHED, rank 0")
        self.assertEqual(str(m2), "Error type: FULLY_MATCHED, rank 1")


LOADED_FR_DETAIL_TEMPLATE: dict[str, dict[str, Any]] = {
    "dump_file_rank_0": {
        "entries": [],
        "pg_config": {
            "0": {"name": "0", "desc": "default_pg", "ranks": "[0, 1]"},
            "1": {"name": "1", "desc": "sub_pg", "ranks": "[0]"},
        },
        "rank": 0,
    },
    "dump_file_rank_1": {
        "entries": [],
        "pg_config": {
            "0": {"name": "0", "desc": "default_pg", "ranks": "[0, 1]"},
            "1": {"name": "1", "desc": "sub_pg", "ranks": "[1]"},
        },
        "rank": 1,
    },
}


def create_one_entry(
    record_id,
    collective_name,
    input_sizes,
    output_sizes,
    state="completed",
    collective_seq_id=0,
    p2p_seq_id=0,
    output_dtypes="float32",
    pg_info=("0", "default"),
    input_dtypes="float32",
    backend="gloo",
):
    event = create_one_event(
        collective_name,
        pg_info,
        input_sizes,
        output_sizes,
        state,
        collective_seq_id,
        p2p_seq_id,
        output_dtypes,
        input_dtypes,
        backend,
    )
    event.update({"record_id": record_id})
    event.update({"is_p2p": False})
    return event


class FlightRecorderE2ETest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def testBuildDB(self):
        config = JobConfig()
        args = config.parse_args([])
        version = "2.8"  # Same as the version in FlightRecorder.hpp
        LOADED_FR_DETAIL_TEMPLATE["dump_file_rank_0"]["version"] = version
        LOADED_FR_DETAIL_TEMPLATE["dump_file_rank_1"]["version"] = version
        # Test case 1: matched all_reduce case.
        details1 = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        details1["dump_file_rank_0"]["entries"].append(
            create_one_entry(0, "all_reduce", [[4, 4]], [[4, 4]])
        )
        details1["dump_file_rank_1"]["entries"].append(
            create_one_entry(0, "all_reduce", [[4, 4]], [[4, 4]])
        )
        details1["dump_file_rank_0"]["entries"].append(
            create_one_entry(
                1, "all_reduce", [[5, 5]], [[5, 5]], pg_info=("1", "sub_pg")
            )
        )
        details1["dump_file_rank_1"]["entries"].append(
            create_one_entry(
                1, "all_reduce", [[5, 5]], [[5, 5]], pg_info=("1", "sub_pg")
            )
        )
        db = build_db(details1, args, version)
        self.assertEqual(len(db.collectives), 3)
        self.assertEqual(db.collectives[0].record_id, 0)
        self.assertEqual(db.collectives[0].collective_name, "gloo:all_reduce")
        self.assertEqual(db.collectives[0].pass_check, True)
        self.assertEqual(db.collectives[1].record_id, 1)
        self.assertEqual(db.collectives[1].collective_name, "gloo:all_reduce")
        self.assertEqual(db.collectives[1].pass_check, True)
        self.assertEqual(db.collectives[2].pass_check, True)
        # Test case 2: matched allreduce_coalesced case.
        details2 = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        details2["dump_file_rank_0"]["entries"].append(
            create_one_entry(0, "allreduce_coalesced", [[4, 4]], [[4, 4]])
        )
        details2["dump_file_rank_1"]["entries"].append(
            create_one_entry(0, "allreduce_coalesced", [[4, 4]], [[4, 4]])
        )
        db = build_db(details2, args, version)
        self.assertEqual(len(db.collectives), 1)
        self.assertEqual(db.collectives[0].record_id, 0)
        self.assertEqual(db.collectives[0].collective_name, "gloo:allreduce_coalesced")
        self.assertEqual(db.collectives[0].pass_check, True)
        # Test case 3: matched slow path, two broadcast coalesce case.
        details3 = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        # sequence ID should not increase for coalesced collectives
        details3["dump_file_rank_0"]["entries"].append(
            create_one_entry(0, "broadcast", [[4, 4]], [[4, 4]])
        )
        details3["dump_file_rank_0"]["entries"].append(
            create_one_entry(1, "broadcast", [[4, 4]], [[4, 4]])
        )
        details3["dump_file_rank_0"]["entries"].append(
            create_one_entry(2, "coalesced", [[]], [[]])
        )
        details3["dump_file_rank_1"]["entries"].append(
            create_one_entry(0, "broadcast", [[4, 4]], [[4, 4]])
        )
        details3["dump_file_rank_1"]["entries"].append(
            create_one_entry(1, "broadcast", [[4, 4]], [[4, 4]])
        )
        details3["dump_file_rank_1"]["entries"].append(
            create_one_entry(2, "coalesced", [[]], [[]])
        )
        db = build_db(details3, args, version)
        self.assertEqual(len(db.collectives), 1)
        self.assertEqual(db.collectives[0].record_id, 2)
        self.assertEqual(db.collectives[0].collective_name, "gloo:coalesced")
        self.assertEqual(db.collectives[0].pass_check, True)
        # Test case 4: mis-matched uneven all-gather case.
        details4 = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        # sequence ID should not increase for coalesced collectives
        details4["dump_file_rank_0"]["entries"].append(
            create_one_entry(0, "_broadcast_oop", [[4, 4]], [[4, 4]])
        )
        details4["dump_file_rank_0"]["entries"].append(
            create_one_entry(1, "_broadcast_oop", [[5, 5]], [[5, 5]])
        )
        details4["dump_file_rank_0"]["entries"].append(
            create_one_entry(2, "ALLGATHER_coalesced", [[]], [[]])
        )
        details4["dump_file_rank_1"]["entries"].append(
            create_one_entry(0, "_broadcast_oop", [[4, 4]], [[4, 4]])
        )
        details4["dump_file_rank_1"]["entries"].append(
            create_one_entry(1, "_broadcast_oop", [[4, 4]], [[4, 4]])
        )
        details4["dump_file_rank_1"]["entries"].append(
            create_one_entry(2, "ALLGATHER_coalesced", [[]], [[]])
        )
        db = build_db(details4, args, version)
        self.assertEqual(len(db.collectives), 1)
        self.assertEqual(db.collectives[0].record_id, 1)
        self.assertEqual(db.collectives[0].collective_name, "gloo:_broadcast_oop")
        self.assertEqual(db.collectives[0].pass_check, False)
        # Test case 5: matched uneven reduce scatter case.
        details5 = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        # sequence ID should not increase for coalesced collectives
        details5["dump_file_rank_0"]["entries"].append(
            create_one_entry(0, "_reduce_oop", [[4, 4]], [[4, 4]])
        )
        details5["dump_file_rank_0"]["entries"].append(
            create_one_entry(1, "_reduce_oop", [[4, 4]], [[4, 4]])
        )
        details5["dump_file_rank_0"]["entries"].append(
            create_one_entry(2, "REDUCE_SCATTER_coalesced", [[]], [[]])
        )
        details5["dump_file_rank_1"]["entries"].append(
            create_one_entry(0, "_reduce_oop", [[4, 4]], [[4, 4]])
        )
        details5["dump_file_rank_1"]["entries"].append(
            create_one_entry(1, "_reduce_oop", [[4, 4]], [[4, 4]])
        )
        details5["dump_file_rank_1"]["entries"].append(
            create_one_entry(2, "REDUCE_SCATTER_coalesced", [[]], [[]])
        )
        db = build_db(details5, args, version)
        self.assertEqual(len(db.collectives), 1)
        self.assertEqual(db.collectives[0].record_id, 2)
        self.assertEqual(
            db.collectives[0].collective_name, "gloo:REDUCE_SCATTER_coalesced"
        )
        self.assertEqual(db.collectives[0].pass_check, True)
        # Test case 6: empty coalesced call on rank 0 case.
        details6 = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        # sequence ID should not increase for coalesced collectives
        details6["dump_file_rank_0"]["entries"].append(
            create_one_entry(0, "all_reduce", [[4, 4]], [[4, 4]])
        )
        details6["dump_file_rank_1"]["entries"].append(
            create_one_entry(0, "all_reduce", [[4, 4]], [[4, 4]])
        )
        details6["dump_file_rank_1"]["entries"].append(
            create_one_entry(1, "_reduce_oop", [[4, 4]], [[4, 4]])
        )
        details6["dump_file_rank_1"]["entries"].append(
            create_one_entry(2, "_reduce_oop", [[4, 4]], [[4, 4]])
        )
        details6["dump_file_rank_1"]["entries"].append(
            create_one_entry(3, "REDUCE_SCATTER_coalesced", [[]], [[]])
        )
        db = build_db(details6, args, version)
        self.assertEqual(len(db.collectives), 2)
        self.assertEqual(db.collectives[1].collective_name, "gloo:_reduce_oop")
        self.assertEqual(db.collectives[1].record_id, 1)
        self.assertEqual(db.collectives[1].pass_check, True)


class FlightRecorderIncompleteRanksTest(TestCase):
    hw_classification = HardwareClassification.GENERIC

    version = "2.8"

    @staticmethod
    def _entry(
        record_id=0,
        seq=0,
        state="scheduled",
        name="all_reduce",
        line=None,
        backend="gloo",
    ):
        entry = create_one_entry(
            record_id,
            name,
            [[8]],
            [[8]],
            state=state,
            collective_seq_id=seq,
            pg_info=("0", "default_pg"),
            backend=backend,
            input_dtypes=["Float"],
            output_dtypes=["Float"],
        )
        if line is not None:
            entry["frames"] = [
                {"name": "all_reduce", "filename": "distributed_c10d.py", "line": 1},
                {"name": "_train_step", "filename": "recipe.py", "line": line},
            ]
        return entry

    def _details(
        self,
        ranks=(0, 1, 2),
        expected=(0, 1, 2, 3),
        entries_by_rank=None,
        num_entries=12,
        version=None,
    ):
        ver = version or self.version
        pg = {"0": {"name": "0", "desc": "default_pg", "ranks": str(list(expected))}}
        default_entries = (
            [self._entry(i, i, "completed") for i in range(num_entries)]
            if entries_by_rank is None
            else None
        )
        return {
            f"rank_{r}": {
                "rank": r,
                "version": ver,
                "entries": (
                    entries_by_rank[r]
                    if entries_by_rank is not None
                    else copy.deepcopy(default_entries)
                ),
                "pg_config": copy.deepcopy(pg),
            }
            for r in ranks
        }

    def _analyze(self, details, version=None):
        args = JobConfig().parse_args(["--allow-incomplete-ranks"])
        with self.assertLogs("Flight Recorder", level="INFO") as logs:
            db = build_db(details, args, version or self.version)
        return db, "\n".join(logs.output)

    def test_missing_rank_and_present_mismatch(self):
        with self.subTest("missing_rank_marks_group_incomplete"):
            details = self._details()
            pg1 = {"name": "1", "desc": "sub_pg", "ranks": "[0, 1, 2]"}
            for dump in details.values():
                dump["pg_config"]["1"] = dict(pg1)
                e = self._entry(12, 0, "completed")
                e["process_group"] = ("1", "sub_pg")
                dump["entries"].append(e)
            db, logs = self._analyze(details)
            self.assertNotIn("Too many mismatches", logs)
            self.assertIn("Incomplete dump matching:", logs)
            self.assertNotIn("We cannot decide what's wrong", logs)
            inc = [c for c in db.collectives if c.pg_desc == "0:default_pg"]
            self.assertEqual(len(inc), 12)
            self.assertTrue(
                all(not c.pass_check and c.missing_ranks == {3} for c in inc)
            )
            self.assertEqual(
                [c.pass_check for c in db.collectives if c.pg_desc == "1:sub_pg"],
                [True],
            )
            self.assertEqual(len(db.ncclcalls), 39)
            self.assertEqual(sum(c.collective_id is None for c in db.ncclcalls), 36)

        with self.subTest("present_rank_mismatch_with_missing_rank"):
            mm_details = self._details(ranks=(0, 1), expected=(0, 1, 2))
            mm_details["rank_1"]["entries"][-1]["profiling_name"] = "gloo:broadcast"
            db_mm, logs_mm = self._analyze(mm_details)
            for token in ("COLLECTIVE_TYPE_MISMATCH", "all_reduce", "broadcast"):
                self.assertIn(token, logs_mm)
            self.assertIn("Incomplete dump matching: 11", logs_mm)
            self.assertNotIn("Too many mismatches", logs_mm)
            self.assertEqual(len(db_mm.collectives), 12)
            row = db_mm.collectives[-1]
            self.assertFalse(row.pass_check)
            self.assertEqual(row.missing_ranks, {2})
            mm = row.mismatch_collectives[1]
            self.assertEqual(mm.collective_name, "gloo:broadcast")
            self.assertEqual(
                mm.type_of_mismatch.state, MatchState.COLLECTIVE_TYPE_MISMATCH
            )

        with self.subTest("mixed_missing_dump_and_not_joined"):
            mixed = self._details(ranks=(0, 1, 2), expected=(0, 1, 2, 3))
            mixed["rank_2"]["entries"].pop()
            db_mixed, logs_mixed = self._analyze(mixed)
            self.assertEqual(db_mixed.collectives[-1].missing_ranks, {2, 3})
            self.assertIn("ranks ([2]) did not join", logs_mixed)
            self.assertIn("missed FR dumps from ranks ([3])", logs_mixed)

    def _non_p2p_batch(self, mismatch):
        entries_by_rank = {}
        for rank in (0, 1):
            s = self._entry(1, 0, "completed", "_broadcast_oop")
            if mismatch and rank == 1:
                s["input_sizes"] = s["output_sizes"] = [[9]]
            m = self._entry(2, 0, "completed", "ALLGATHER_coalesced")
            m["input_sizes"] = m["output_sizes"] = [[]]
            entries_by_rank[rank] = [
                self._entry(0, 0, "completed", "_broadcast_oop"),
                s,
                m,
            ]
        return self._details((0, 1), (0, 1, 2), entries_by_rank=entries_by_rank)

    def test_non_p2p_coalesced_after_missing_dump(self):
        with self.subTest("matching_with_missing_dump"):
            db_ok, logs_ok = self._analyze(self._non_p2p_batch(False))
            self.assertEqual([r.record_id for r in db_ok.collectives], [0, 1, 2])
            self.assertIn("Incomplete dump matching: 1", logs_ok)
            self.assertNotIn("SIZE_OR_SYNTAX_MISMATCH", logs_ok)

        with self.subTest("size_mismatch_with_missing_dump"):
            db_bad, logs_bad = self._analyze(self._non_p2p_batch(True))
            self.assertIn("SIZE_OR_SYNTAX_MISMATCH", logs_bad)
            st = db_bad.collectives[1].mismatch_collectives[1].type_of_mismatch.state
            self.assertEqual(st, MatchState.SIZE_OR_SYNTAX_MISMATCH)
            self.assertNotIn("Incomplete dump matching:", logs_bad)

        with self.subTest("unequal_batch_length_keeps_subsequent_matching"):
            unequal = self._non_p2p_batch(False)
            for rank, dump in enumerate(unequal.values()):
                later = self._entry(3, 1, "completed")
                if rank == 1:
                    dump["entries"].pop(1)
                    later["input_sizes"] = later["output_sizes"] = [[9]]
                dump["entries"].append(later)
            db_u, logs_u = self._analyze(unequal)
            self.assertIn("SIZE_OR_SYNTAX_MISMATCH", logs_u)
            later = [r for r in db_u.collectives if r.collective_seq_id == "1"]
            self.assertEqual(len(later), 1)
            st_u = later[0].mismatch_collectives[1].type_of_mismatch.state
            self.assertEqual(st_u, MatchState.SIZE_OR_SYNTAX_MISMATCH)

    def _p2p_details(self, ops_by_rank, expected=(0, 1), version=None):
        entries_by_rank = {}
        for rank, ops in ops_by_rank.items():
            entries = []
            for i, spec in enumerate(ops):
                name, extra = (spec, {}) if isinstance(spec, str) else spec
                entry = self._entry(i, 0, "completed", name, backend="nccl")
                entry["is_p2p"] = True
                entry.update(extra)
                entries.append(entry)
            if entries:
                entries.append(
                    self._entry(
                        len(entries), 0, "completed", "coalesced", backend="nccl"
                    )
                )
            entries_by_rank[rank] = entries
        return self._details(
            tuple(ops_by_rank),
            expected,
            entries_by_rank=entries_by_rank,
            version=version,
        )

    def test_p2p_coalesced_matching_and_missing_peer(self):
        for ver in ("2.8", "2.6"):
            with self.subTest("present_pair_matches", version=ver):
                db, logs = self._analyze(
                    self._p2p_details(
                        {0: ["send 0->1"], 1: ["recv 1<-0"]}, (0, 1, 2), version=ver
                    ),
                    version=ver,
                )
                self.assertEqual([c.pass_check for c in db.collectives], [True])
                self.assertEqual([c.collective_id for c in db.ncclcalls], [0, 0])
                self.assertNotIn("MISMATCH", logs)

            with self.subTest("missing_peer_incomplete", version=ver):
                ops = (
                    {0: ["send 0->2"], 1: []}
                    if ver == "2.8"
                    else {0: ["send 0->1", "send 0->2"], 1: ["recv 1<-0"]}
                )
                db, logs = self._analyze(
                    self._p2p_details(ops, (0, 1, 2), version=ver),
                    version=ver,
                )
                self.assertEqual(db.collectives, [])
                self.assertIn("Incomplete dump matching: 1", logs)
                self.assertNotIn("MISMATCH", logs)
                self.assertEqual(
                    [c.collective_id for c in db.ncclcalls],
                    [None] * (1 if ver == "2.8" else 2),
                )

        for case, ops, exp, versions in (
            (
                "size_mismatch_with_missing_peer",
                {
                    0: ["send 0->2", "send 0->1"],
                    1: [("recv 1<-0", {"output_sizes": [[9]]})],
                },
                (0, 1, 2),
                ("2.8", "2.6"),
            ),
            (
                "p2p_vs_collective",
                {0: ["send 0->2"], 1: [("all_reduce", {"is_p2p": False})]},
                (0, 1, 2),
                ("2.8",),
            ),
            (
                "unmatched_extra_send",
                {0: ["send 0->1"], 1: ["recv 1<-0", "send 1->0"]},
                (0, 1),
                ("2.8", "2.6"),
            ),
        ):
            for ver in versions:
                with self.subTest(case, version=ver):
                    db_bad, logs_bad = self._analyze(
                        self._p2p_details(ops, exp, version=ver), version=ver
                    )
                    self.assertEqual(db_bad.collectives, [])
                    self.assertEqual(
                        [c.collective_id for c in db_bad.ncclcalls], [None, None]
                    )
                    self.assertIn("MISMATCH", logs_bad)
                    self.assertNotIn("Incomplete dump matching:", logs_bad)

    def test_strict_error_identifies_missing_and_skipped_files(self):
        pat = r"Missing readable dump files from ranks.*3.*--allow-incomplete-ranks"
        with self.assertRaisesRegex(AssertionError, pat):
            build_db(
                self._details(num_entries=1), JobConfig().parse_args([]), self.version
            )
        with tempfile.TemporaryDirectory() as trace_dir:
            for name, dump in self._details((0, 1), (0, 1, 2), num_entries=1).items():
                with open(os.path.join(trace_dir, name), "wb") as out:
                    pickle.dump(dump, out)
            open(os.path.join(trace_dir, "rank_2"), "wb").close()
            pat_skipped = r"ranks \{2\}.*unreadable.*rank_2.*--allow-incomplete-ranks"
            with self.assertRaisesRegex(AssertionError, pat_skipped):
                analyze_trace([trace_dir, "-p", "rank_"])

    def _analyze_entries(self, entry_by_rank, drop=()):
        expected = tuple(sorted(entry_by_rank))
        present = tuple(r for r in expected if r not in drop)
        details = self._details(
            present, expected, entries_by_rank={r: [entry_by_rank[r]] for r in present}
        )
        _, joined = self._analyze(details)
        return joined, [line for line in joined.splitlines() if "error msg:" in line]

    def test_culprit_and_state_only_reporting(self):
        with self.subTest("type_mismatch_separates_state_only_rank"):
            st = {
                0: self._entry(state="completed", line=132),
                1: self._entry(state="completed", name="broadcast", line=130),
                2: self._entry(state="completed", line=132),
                3: self._entry(state="scheduled", line=132),
            }
            logs_st, (err_st,) = self._analyze_entries(st)
            self.assertIn(
                "Culprit rank 1; Error type: COLLECTIVE_TYPE_MISMATCH", err_st
            )
            self.assertNotIn("rank 3", err_st)
            for tok in (
                "reference rank: 0",
                "collective stack trace (reference rank 0)",
                "_train_step at recipe.py:132",
                "state differs only",
                "rank 3; Error type: COLLECTIVE_STATE_MISMATCH",
                "culprit rank 1 entry: 'gloo:broadcast'",
                "culprit rank 1 stack trace",
                "_train_step at recipe.py:130",
            ):
                self.assertIn(tok, logs_st)
            self.assertNotIn("culprit rank 3", logs_st)

        with self.subTest("solo_state_mismatch_is_culprit"):
            solo = {r: self._entry(state="completed", line=132) for r in (0, 1, 2)}
            solo[3] = self._entry(state="scheduled", line=140)
            solo_logs, _ = self._analyze_entries(solo)
            self.assertIn(
                "Culprit rank 3; Error type: COLLECTIVE_STATE_MISMATCH", solo_logs
            )
            self.assertNotIn("state differs only", solo_logs)
            self.assertIn("_train_step at recipe.py:140", solo_logs)

    def test_reference_rank_in_the_minority_is_the_culprit(self):
        with self.subTest("two_distinct_outliers"):
            last5 = {r: self._entry(line=132) for r in (1, 2, 3)}
            last5[0] = self._entry(name="broadcast", line=130)
            last5[4] = self._entry(name="all_gather", line=135)
            logs5, (err5,) = self._analyze_entries(last5)
            for tok in (
                "Culprit rank 0; Error type: COLLECTIVE_TYPE_MISMATCH",
                "the majority of readable dumps (ranks [1, 2, 3])",
                "Culprit rank 4;",
                "gloo:all_gather",
                "Float",
            ):
                self.assertIn(tok, err5)
            self.assertNotIn("Culprit rank 1", err5)
            self.assertIn("_train_step at recipe.py:130", logs5)
            self.assertIn("majority rank 1 stack trace", logs5)
            self.assertIn("culprit rank 4 stack trace", logs5)

        with self.subTest("agreeing_ref_minority_pair"):
            pair = {r: self._entry(line=132) for r in (2, 3, 4)}
            pair[0] = self._entry(name="scatter", line=130)
            pair[0]["input_sizes"], pair[0]["input_dtypes"] = [[8]] * 5, ["Float"] * 5
            pair[1] = self._entry(name="scatter", line=131)
            pair[1]["input_sizes"], pair[1]["input_dtypes"] = [[]], []
            logs_p, (err_p,) = self._analyze_entries(pair)
            self.assertIn("Culprit rank 0; Error type: COLLECTIVE_TYPE_MISMATCH", err_p)
            self.assertIn("Culprit rank 1; Error type: COLLECTIVE_TYPE_MISMATCH", err_p)
            self.assertIn("in=[[]]([])", err_p)
            self.assertIn("culprit rank 1 entry: 'gloo:scatter' in=[[]]([])", logs_p)
            self.assertIn("culprit rank 1 stack trace", logs_p)
            self.assertIn("_train_step at recipe.py:131", logs_p)
            self.assertIn("majority rank 2 stack trace", logs_p)

        with self.subTest("state_only_suppressed_for_ref_minority"):
            sup = {r: self._entry(line=132) for r in (1, 2, 3)}
            sup[0] = self._entry(state="completed", name="broadcast", line=130)
            sup[4] = self._entry(state="scheduled", name="broadcast", line=130)
            sup_logs, (sup_err,) = self._analyze_entries(sup)
            self.assertIn("Culprit rank 0;", sup_err)
            self.assertIn("Culprit rank 4;", sup_err)
            self.assertNotIn("state differs only", sup_logs)

        with self.subTest("scatter_asymmetric_majority"):
            sc = {r: self._entry(name="scatter", line=132) for r in (1, 2, 3, 4)}
            sc[1]["input_sizes"], sc[1]["input_dtypes"] = [[8]] * 5, ["Float"] * 5
            for r in (2, 3, 4):
                sc[r]["input_sizes"], sc[r]["input_dtypes"] = [[]], []
            sc[0] = self._entry(name="broadcast", line=130)
            _, (sc_err,) = self._analyze_entries(sc)
            self.assertIn(
                "Culprit rank 0; Error type: COLLECTIVE_TYPE_MISMATCH", sc_err
            )
            self.assertNotIn("Culprit rank 1", sc_err)

    def test_no_majority_and_self_invalid_collectives(self):
        with self.subTest("partial_1v1_split"):
            last = {r: self._entry(line=132) for r in (0, 2, 3)}
            last[1] = self._entry(name="broadcast", line=130)
            logs, (err,) = self._analyze_entries(last, drop=(2, 3))
            self.assertNotIn("Culprit rank", err)
            for tok in (
                "No culprit named: the readable dumps disagree without a majority",
                "Ranks [0] recorded 'gloo:all_reduce'",
                "rank 1 recorded 'gloo:broadcast'",
                "dumps from more ranks would decide it",
            ):
                self.assertIn(tok, err)
            self.assertIn("differing rank 1 stack trace", logs)
            self.assertIn("_train_step at recipe.py:130", logs)

        with self.subTest("complete_2v1v1_split"):
            split = {0: self._entry(line=132), 2: self._entry(line=132)}
            split[1] = self._entry(name="broadcast", line=130)
            split[3] = self._entry(name="all_gather", line=131)
            _, (split_err,) = self._analyze_entries(split)
            self.assertIn("No culprit named", split_err)
            self.assertNotIn("dumps from more ranks would decide it", split_err)
            self.assertLess(split_err.index("rank 1"), split_err.index("rank 3"))

        with self.subTest("all_identical_self_invalid_collective"):
            inv = {}
            for r in (0, 1, 2):
                e = self._entry(name="all_gather", line=132)
                e["output_sizes"] = [[17]]
                inv[r] = e
            inv_logs, (inv_err,) = self._analyze_entries(inv)
            self.assertIn("All readable ranks ([0, 1, 2]) recorded an invalid", inv_err)
            self.assertIn("SIZE_OR_SYNTAX_MISMATCH", inv_err)
            self.assertNotIn("disagree without a majority", inv_err)
            self.assertNotIn("differing rank", inv_logs)


class FlightRecorderHookShapeTest(TestCase):
    """Analysis of traces written by c10d's FlightRecorderHook.

    The hook records the tensors the dispatcher hands it. For the in-place
    collectives that is the same buffer on both sides, and for the list-form
    all_gather / reduce_scatter it is one shard-shaped buffer per rank rather
    than the single flattened buffer a native backend records. Both spellings
    have to analyze with no mismatch, or a real desync ends up buried under
    fabricated ones.
    """

    hw_classification = HardwareClassification.GENERIC

    version = "2.8"  # Same as the version in FlightRecorder.hpp

    def _entry(self, record_id, collective_name, input_sizes, output_sizes, seq):
        return create_one_entry(
            record_id,
            collective_name,
            input_sizes,
            output_sizes,
            state="scheduled",
            collective_seq_id=seq,
            input_dtypes=["Float"] * len(input_sizes),
            output_dtypes=["Float"] * len(output_sizes),
            backend="nccl2",
        )

    def _build_db(self, entries_per_rank):
        details = copy.deepcopy(LOADED_FR_DETAIL_TEMPLATE)
        for rank, entries in enumerate(entries_per_rank):
            details[f"dump_file_rank_{rank}"]["version"] = self.version
            details[f"dump_file_rank_{rank}"]["entries"] = entries
        return build_db(details, JobConfig().parse_args([]), self.version)

    def _build_db_symmetric(self, entries):
        # Both ranks recorded the same thing, so anything build_db reports is
        # the analyzer misreading the shape, not a desync.
        return self._build_db([copy.deepcopy(entries), copy.deepcopy(entries)])

    def _match(self, entry):
        membership = {"0": {0, 1}}
        return match_one_event(entry, copy.deepcopy(entry), membership, "0").state

    def test_matcher_accepts_hook_shapes(self):
        for name, input_sizes, output_sizes in (
            ("all_reduce", [[8]], [[8]]),
            ("allreduce_coalesced", [[8], [4]], [[8], [4]]),
            ("reduce", [[8]], [[8]]),
            ("all_gather", [[8]], [[8], [8]]),
            ("reduce_scatter", [[8], [8]], [[8]]),
        ):
            entry = self._entry(0, name, input_sizes, output_sizes, 1)
            self.assertEqual(self._match(entry), MatchState.FULLY_MATCHED, msg=name)

    def test_hook_shaped_run_has_no_mismatch(self):
        db = self._build_db_symmetric(
            [
                self._entry(0, "all_reduce", [[8]], [[8]], 1),
                self._entry(1, "reduce", [[8]], [[8]], 2),
                self._entry(2, "all_gather", [[8]], [[8], [8]], 3),
                self._entry(3, "reduce_scatter", [[8], [8]], [[8]], 4),
                self._entry(4, "allreduce_coalesced", [[8], [4]], [[8], [4]], 5),
            ]
        )
        self.assertEqual(
            [c.collective_name for c in db.collectives],
            [
                "nccl2:all_reduce",
                "nccl2:reduce",
                "nccl2:all_gather",
                "nccl2:reduce_scatter",
                "nccl2:allreduce_coalesced",
            ],
        )
        self.assertEqual([c.pass_check for c in db.collectives], [True] * 5)

    def test_list_form_all_gather_mismatch_is_caught(self):
        # The list form must not become a blanket accept: one buffer per rank
        # is the whole point, so a list of the wrong length is still wrong.
        db = self._build_db_symmetric(
            [self._entry(0, "all_gather", [[8]], [[8], [8], [8]], 1)]
        )
        self.assertEqual([c.pass_check for c in db.collectives], [False])

    def test_list_form_reduce_scatter_mismatch_is_caught(self):
        db = self._build_db_symmetric(
            [self._entry(0, "reduce_scatter", [[8], [8], [8]], [[8]], 1)]
        )
        self.assertEqual([c.pass_check for c in db.collectives], [False])

    def test_flattened_form_mismatch_is_still_caught(self):
        # Native shapes keep their old verdict.
        for name, input_sizes, output_sizes in (
            ("all_gather", [[8]], [[17]]),
            ("reduce_scatter", [[17]], [[8]]),
        ):
            db = self._build_db_symmetric(
                [self._entry(0, name, input_sizes, output_sizes, 1)]
            )
            self.assertEqual([c.pass_check for c in db.collectives], [False], msg=name)


if __name__ == "__main__":
    run_tests()
