# Owner(s): ["oncall: distributed"]

import copy
import math
import os
import pickle
import tempfile
from typing import Any
from unittest.mock import patch

import torch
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
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


device_type = acc.type if (acc := torch.accelerator.current_accelerator()) else "cpu"
backend = torch.distributed.get_default_backend_for_device(device_type)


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
    backend=backend,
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
    backend=backend,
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
        self.assertEqual(db.collectives[0].collective_name, f"{backend}:all_reduce")
        self.assertEqual(db.collectives[0].pass_check, True)
        self.assertEqual(db.collectives[1].record_id, 1)
        self.assertEqual(db.collectives[1].collective_name, f"{backend}:all_reduce")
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
        self.assertEqual(
            db.collectives[0].collective_name, f"{backend}:allreduce_coalesced"
        )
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
        self.assertEqual(db.collectives[0].collective_name, f"{backend}:coalesced")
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
        self.assertEqual(db.collectives[0].collective_name, f"{backend}:_broadcast_oop")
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
            db.collectives[0].collective_name, f"{backend}:REDUCE_SCATTER_coalesced"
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
        self.assertEqual(db.collectives[1].collective_name, f"{backend}:_reduce_oop")
        self.assertEqual(db.collectives[1].record_id, 1)
        self.assertEqual(db.collectives[1].pass_check, True)


class FlightRecorderIncompleteRanksTest(TestCase):
    version = "2.8"

    def _entry(self, record_id, seq, state="scheduled", name="all_reduce"):
        entry = create_one_entry(
            record_id,
            name,
            [[8]],
            [[8]],
            state=state,
            collective_seq_id=seq,
            pg_info=("0", "default_pg"),
            backend="gloo",
            input_dtypes=["Float"],
            output_dtypes=["Float"],
        )
        entry["retired"] = state == "completed"
        return entry

    def _details(self, ranks=(0, 1, 2), expected=(0, 1, 2, 3)):
        details = {}
        for rank in ranks:
            # Many completed entries used to exhaust the mismatch cap before
            # the analyzer reached the unfinished collective.
            entries = [self._entry(i, i, state="completed") for i in range(12)]
            entries += [self._entry(12, 12), self._entry(13, 13)]
            details[f"rank_{rank}"] = {
                "rank": rank,
                "version": self.version,
                "entries": entries,
                "pg_config": {
                    "0": {
                        "name": "0",
                        "desc": "default_pg",
                        "ranks": str(list(expected)),
                    }
                },
            }
        return details

    def _analyze(self, details, version=None):
        args = JobConfig().parse_args(["--allow-incomplete-ranks"])
        with self.assertLogs("Flight Recorder", level="INFO") as logs:
            db = build_db(details, args, version or self.version)
        return db, "\n".join(logs.output)

    def test_missing_rank_is_not_a_mismatch(self):
        details = self._details()
        details["rank_1"]["entries"][12]["state"] = "started"
        db, logs = self._analyze(details)
        self.assertNotIn("Too many mismatches", logs)
        self.assertIn("Incomplete dump matching:", logs)
        self.assertNotIn("We cannot decide what's wrong", logs)
        self.assertEqual(len(db.collectives), 14)
        self.assertTrue(all(not collective.pass_check for collective in db.collectives))
        self.assertTrue(all(c.missing_ranks == {3} for c in db.collectives))
        self.assertEqual(len(db.ncclcalls), 42)
        self.assertTrue(all(call.collective_id is None for call in db.ncclcalls))

    def test_missing_ranks_fail_without_allow_incomplete_ranks(self):
        with self.assertRaisesRegex(
            AssertionError,
            r"Missing readable dump files from ranks.*3.*--allow-incomplete-ranks",
        ):
            build_db(self._details(), JobConfig().parse_args([]), self.version)

    def test_complete_groups_are_analyzed_with_incomplete_groups(self):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        for dump in details.values():
            dump["pg_config"]["1"] = {
                "name": "1",
                "desc": "sub_pg",
                "ranks": "[0, 1]",
            }
            dump["entries"].append(
                create_one_entry(
                    14,
                    "all_reduce",
                    [[8]],
                    [[8]],
                    pg_info=("1", "sub_pg"),
                    collective_seq_id=0,
                    backend="gloo",
                )
            )
        db, logs = self._analyze(details)
        complete = [c for c in db.collectives if c.pg_desc == "1:sub_pg"]
        self.assertEqual(len(complete), 1)
        self.assertTrue(complete[0].pass_check)
        self.assertEqual(len(db.ncclcalls), 30)

    def test_complete_dump_results_are_unchanged_by_opt_in(self):
        details = self._details(ranks=(0, 1, 2), expected=(0, 1, 2))
        strict = build_db(
            copy.deepcopy(details), JobConfig().parse_args([]), self.version
        )
        partial = build_db(
            copy.deepcopy(details),
            JobConfig().parse_args(["--allow-incomplete-ranks"]),
            self.version,
        )
        self.assertEqual(strict, partial)
        self.assertEqual(len(strict.collectives), 14)
        self.assertTrue(all(c.pass_check for c in strict.collectives))

    def test_present_rank_mismatch_after_missing_dump_entries_is_preserved(self):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        details["rank_1"]["entries"][-1]["profiling_name"] = "gloo:broadcast"
        db, logs = self._analyze(details)
        self.assertIn("COLLECTIVE_TYPE_MISMATCH", logs)
        self.assertIn("all_reduce", logs)
        self.assertIn("broadcast", logs)
        self.assertIn("Incomplete dump matching: 13", logs)
        self.assertNotIn("Too many mismatches", logs)
        self.assertEqual(len(db.collectives), 14)
        row = db.collectives[-1]
        self.assertFalse(row.pass_check)
        self.assertEqual(row.missing_ranks, {2})
        self.assertEqual(row.mismatch_collectives[1].collective_name, "gloo:broadcast")
        self.assertEqual(
            row.mismatch_collectives[1].type_of_mismatch.state,
            MatchState.COLLECTIVE_TYPE_MISMATCH,
        )

    def test_actual_mismatches_still_hit_the_cap(self):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        for entry in details["rank_1"]["entries"]:
            entry["profiling_name"] = "gloo:broadcast"
        db, logs = self._analyze(details)
        self.assertIn("COLLECTIVE_TYPE_MISMATCH", logs)
        self.assertIn("Too many mismatches", logs)
        self.assertEqual(len(db.collectives), 11)

    def _non_p2p_batches(self, count, mismatch):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        for rank, dump in enumerate(details.values()):
            entries = []
            for seq in range(count):
                first = self._entry(3 * seq, seq, "completed", "_broadcast_oop")
                second = self._entry(3 * seq + 1, seq, "completed", "_broadcast_oop")
                if mismatch and rank == 1:
                    second["input_sizes"] = second["output_sizes"] = [[9]]
                marker = self._entry(
                    3 * seq + 2, seq, "completed", "ALLGATHER_coalesced"
                )
                marker["input_sizes"] = marker["output_sizes"] = [[]]
                entries.extend((first, second, marker))
            dump["entries"] = entries
        return details

    @parametrize("mismatch", [False, True])
    def test_non_p2p_coalesced_checks_after_missing_dump(self, mismatch):
        db, logs = self._analyze(self._non_p2p_batches(1, mismatch))
        self.assertEqual([row.record_id for row in db.collectives], [0, 1, 2])
        if mismatch:
            self.assertIn("SIZE_OR_SYNTAX_MISMATCH", logs)
            self.assertEqual(
                db.collectives[1].mismatch_collectives[1].type_of_mismatch.state,
                MatchState.SIZE_OR_SYNTAX_MISMATCH,
            )
            self.assertNotIn("Incomplete dump matching:", logs)
        else:
            self.assertIn("Incomplete dump matching: 1", logs)
            self.assertNotIn("SIZE_OR_SYNTAX_MISMATCH", logs)

    def test_non_p2p_coalesced_mismatches_hit_the_cap(self):
        db, logs = self._analyze(self._non_p2p_batches(12, True))
        self.assertIn("Too many mismatches", logs)
        self.assertEqual(
            sum(bool(row.mismatch_collectives) for row in db.collectives), 11
        )
        self.assertNotIn("Incomplete dump matching:", logs)

    def test_non_p2p_coalesced_keeps_multiple_later_mismatches(self):
        details = self._non_p2p_batches(1, True)
        for rank, dump in enumerate(details.values()):
            third = self._entry(2, 0, "completed", "_broadcast_oop")
            if rank == 1:
                third["input_sizes"] = third["output_sizes"] = [[10]]
            dump["entries"][-1]["record_id"] = 3
            dump["entries"].insert(2, third)
        db, logs = self._analyze(details)
        self.assertEqual([row.record_id for row in db.collectives], [0, 1, 2, 3])
        self.assertEqual(
            sum(bool(row.mismatch_collectives) for row in db.collectives), 2
        )
        self.assertNotIn("Incomplete dump matching:", logs)

    def test_incomplete_unequal_batches_keep_the_next_collective(self):
        details = self._non_p2p_batches(1, False)
        for rank, dump in enumerate(details.values()):
            if rank == 1:
                dump["entries"].pop(1)
            later = self._entry(3, 1, "completed")
            if rank == 1:
                later["input_sizes"] = later["output_sizes"] = [[9]]
            dump["entries"].append(later)
        db, logs = self._analyze(details)
        self.assertIn("SIZE_OR_SYNTAX_MISMATCH", logs)
        later = [row for row in db.collectives if row.collective_seq_id == "1"]
        self.assertEqual(len(later), 1)
        self.assertEqual(
            later[0].mismatch_collectives[1].type_of_mismatch.state,
            MatchState.SIZE_OR_SYNTAX_MISMATCH,
        )

    def _p2p_batch(self, peer):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        for rank, dump in enumerate(details.values()):
            if rank == 1 and peer == 2:
                dump["entries"] = []
                continue
            name = f"send 0->{peer}" if rank == 0 else "recv 1<-0"
            entry = self._entry(0, 0, state="completed", name=name)
            entry["is_p2p"] = True
            dump["entries"] = [
                entry,
                self._entry(1, 0, state="completed", name="coalesced"),
            ]
        return details

    def test_matched_batch_after_a_mismatch_points_at_no_collective(self):
        # After a mismatch in the PG a matching p2p batch gets no collective
        # row, so its NCCL calls must not point at the mismatched collective's.
        details = self._details(ranks=(0, 1), expected=(0, 1))
        for rank, dump in enumerate(details.values()):
            dump["version"] = "2.6"
            first = self._entry(0, 0, state="completed")
            if rank == 1:
                first["input_sizes"] = first["output_sizes"] = [[9]]
            name = "send 0->1" if rank == 0 else "recv 1<-0"
            p2p = self._entry(1, 1, state="completed", name=name)
            p2p["is_p2p"] = True
            p2p["p2p_seq_id"] = "1"
            marker = self._entry(2, 1, state="completed", name="coalesced")
            marker["profiling_name"] = "nccl:coalesced"
            dump["entries"] = [first, p2p, marker]
        with patch(
            "torch.distributed.flight_recorder.components.utils.tabulate",
            lambda rows: str(rows),
            create=True,
        ):
            db, logs = self._analyze(details, "2.6")
        self.assertIn("SIZE_OR_SYNTAX_MISMATCH", logs)
        self.assertEqual(len(db.collectives), 1)
        batch = [c for c in db.ncclcalls if "send" in c.collective_type]
        self.assertEqual(len(batch), 2)
        self.assertTrue(all(call.collective_id is None for call in batch))

    @parametrize("version", ["2.6", "2.8"])
    def test_p2p_batch_with_all_peers_present_is_still_matched(self, version):
        details = self._p2p_batch(peer=1)
        for dump in details.values():
            dump["version"] = version
            if version == "2.6":
                dump["entries"][-1]["profiling_name"] = "nccl:coalesced"
        with patch(
            "torch.distributed.flight_recorder.components.utils.tabulate",
            lambda rows: str(rows),
            create=True,
        ):
            db, logs = self._analyze(details, version)
        self.assertEqual(len(db.collectives), 1)
        self.assertTrue(db.collectives[0].pass_check)
        self.assertEqual(len(db.ncclcalls), 2)
        self.assertTrue(all(call.collective_id == 0 for call in db.ncclcalls))
        self.assertNotIn("Too many mismatches", logs)

    def test_p2p_batch_with_missing_peer_is_not_a_match(self):
        db, logs = self._analyze(self._p2p_batch(peer=2))
        self.assertFalse(any(c.pass_check for c in db.collectives))
        self.assertIn("Incomplete dump matching: 1", logs)
        self.assertNotIn("Too many mismatches", logs)
        self.assertEqual(len(db.ncclcalls), 1)
        self.assertTrue(all(call.collective_id is None for call in db.ncclcalls))

    def test_p2p_batch_still_reports_present_peer_mismatch(self):
        details = self._p2p_batch(peer=1)
        missing = self._entry(0, 0, state="completed", name="send 0->2")
        present = self._entry(1, 0, state="completed", name="send 0->1")
        missing["is_p2p"] = present["is_p2p"] = True
        details["rank_0"]["entries"] = [
            missing,
            present,
            self._entry(2, 0, state="completed", name="coalesced"),
        ]
        details["rank_1"]["entries"][0]["output_sizes"] = [[9]]
        with patch(
            "torch.distributed.flight_recorder.components.utils.tabulate",
            lambda rows: str(rows),
            create=True,
        ):
            db, logs = self._analyze(details)
        self.assertIn("MISMATCH", logs)
        self.assertFalse(any(c.pass_check for c in db.collectives))
        self.assertNotIn("Incomplete dump matching:", logs)

    def test_many_p2p_batches_with_missing_source_do_not_hit_cap(self):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        details["rank_1"]["entries"] = []
        entries = []
        for seq in range(12):
            receive = self._entry(2 * seq, seq, state="completed", name="recv 0<-2")
            receive["is_p2p"] = True
            receive["p2p_seq_id"] = str(seq)
            entries.extend(
                [
                    receive,
                    self._entry(2 * seq + 1, seq, state="completed", name="coalesced"),
                ]
            )
        details["rank_0"]["entries"] = entries
        db, logs = self._analyze(details)
        self.assertIn("Incomplete dump matching: 12", logs)
        self.assertNotIn("Too many mismatches", logs)
        self.assertEqual(len(db.ncclcalls), 12)
        self.assertFalse(any(c.pass_check for c in db.collectives))

    @parametrize("multiple", [False, True])
    def test_completed_coalesced_disagreement_is_reported(self, multiple):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        for rank, dump in enumerate(details.values()):
            name = "_broadcast_oop" if multiple else "allreduce_coalesced"
            early = self._entry(0, 1, state="completed", name=name)
            if rank == 1:
                early["input_sizes"] = early["output_sizes"] = [[9]]
            history = [early]
            if multiple:
                marker = self._entry(1, 1, "completed", "ALLGATHER_coalesced")
                marker["input_sizes"] = marker["output_sizes"] = [[]]
                history.append(marker)
            dump["entries"] = history + [self._entry(2, 2)]
        _, logs = self._analyze(details)
        self.assertIn("SIZE_OR_SYNTAX_MISMATCH", logs)

    def test_strict_error_identifies_skipped_files(self):
        details = self._details(ranks=(0, 1), expected=(0, 1, 2))
        with tempfile.TemporaryDirectory() as trace_dir:
            for filename, dump in details.items():
                with open(os.path.join(trace_dir, filename), "wb") as output:
                    pickle.dump(dump, output)
            with open(os.path.join(trace_dir, "rank_2"), "wb"):
                pass
            with self.assertRaises(AssertionError) as error:
                analyze_trace([trace_dir, "-p", "rank_"])
        message = str(error.exception)
        self.assertIn("ranks {2}", message)
        self.assertIn("--allow-incomplete-ranks", message)
        self.assertIn("skipped as unreadable", message)
        self.assertIn("rank_2", message)


instantiate_parametrized_tests(FlightRecorderIncompleteRanksTest)


class FlightRecorderCulpritReportTest(TestCase):
    """What fr_trace prints about a mismatched collective: who, what, and where."""

    version = "2.8"

    @staticmethod
    def _frames(line):
        return [
            {"name": "all_reduce", "filename": "distributed_c10d.py", "line": 1},
            {"name": "_train_step", "filename": "recipe.py", "line": line},
        ]

    def _entry(self, seq, name="all_reduce", state="completed", line=132):
        entry = create_one_entry(
            seq,
            name,
            [[8]],
            [[8]],
            state=state,
            collective_seq_id=seq,
            pg_info=("0", "default_pg"),
            backend="gloo",
            input_dtypes=["Float"],
            output_dtypes=["Float"],
        )
        entry["frames"] = self._frames(line)
        entry["retired"] = state == "completed"
        return entry

    def _details(self, last):
        # Two completed all_reduces, then rank-specific entries at sequence 2.
        details = {}
        ranks = str(sorted(last))
        for rank in sorted(last):
            entries = [self._entry(0), self._entry(1), last[rank]]
            details[f"rank_{rank}"] = {
                "rank": rank,
                "version": self.version,
                "entries": entries,
                "pg_config": {"0": {"name": "0", "desc": "default_pg", "ranks": ranks}},
            }
        return details

    def _analyze(self, details):
        with self.assertLogs("Flight Recorder", level="INFO") as logs:
            build_db(
                details,
                JobConfig().parse_args(["--allow-incomplete-ranks"]),
                self.version,
            )
        return "\n".join(logs.output)

    def test_culprit_entry_and_stack_are_printed(self):
        last = {r: self._entry(2, state="scheduled") for r in (0, 1, 3)}
        last[2] = self._entry(2, name="broadcast", state="scheduled", line=130)
        logs = self._analyze(self._details(last))
        self.assertIn("Culprit rank 2; Error type: COLLECTIVE_TYPE_MISMATCH", logs)
        self.assertIn("reference rank: 0", logs)
        self.assertIn("collective stack trace (reference rank 0)", logs)
        self.assertIn("_train_step at recipe.py:132", logs)
        self.assertIn("culprit rank 2 entry: gloo:broadcast, state scheduled", logs)
        self.assertIn("culprit rank 2 stack trace", logs)
        self.assertIn("_train_step at recipe.py:130", logs)
        self.assertNotIn("state differs only", logs)

    def test_state_only_difference_is_not_a_culprit_next_to_a_type_mismatch(self):
        # Rank 0 completed its all_reduce, rank 1 issued a broadcast instead, and
        # rank 3's all_reduce is still 'scheduled' behind it.
        last = {r: self._entry(2) for r in (0, 2)}
        last[1] = self._entry(2, name="broadcast", line=130)
        last[3] = self._entry(2, state="scheduled")
        logs = self._analyze(self._details(last))
        error_lines = [line for line in logs.splitlines() if "error msg:" in line]
        self.assertEqual(len(error_lines), 1)
        self.assertIn(
            "Culprit rank 1; Error type: COLLECTIVE_TYPE_MISMATCH", error_lines[0]
        )
        self.assertNotIn("rank 3", error_lines[0])
        self.assertIn(
            "state differs only (likely a consequence of the mismatch above): rank 3; "
            "Error type: COLLECTIVE_STATE_MISMATCH",
            logs,
        )
        self.assertIn("culprit rank 1 stack trace", logs)
        self.assertNotIn("culprit rank 3", logs)

    def test_state_only_differences_are_still_culprits_on_their_own(self):
        last = {r: self._entry(2) for r in (0, 1, 2)}
        last[3] = self._entry(2, state="scheduled", line=140)
        logs = self._analyze(self._details(last))
        self.assertIn("Culprit rank 3; Error type: COLLECTIVE_STATE_MISMATCH", logs)
        self.assertNotIn("state differs only", logs)
        self.assertIn("_train_step at recipe.py:140", logs)

    def test_reference_rank_in_the_minority_is_the_culprit(self):
        # Rank 0 (the reference: its dump loads first) is the one that issued a
        # broadcast; ranks 1-3 agree on all_reduce. Blaming 1-3 would be wrong.
        last = {r: self._entry(2, state="scheduled") for r in (1, 2, 3)}
        last[0] = self._entry(2, name="broadcast", state="scheduled", line=130)
        logs = self._analyze(self._details(last))
        error_line = next(line for line in logs.splitlines() if "error msg:" in line)
        self.assertIn(
            "Culprit rank 0; Error type: COLLECTIVE_TYPE_MISMATCH", error_line
        )
        self.assertIn("the majority of readable dumps (ranks [1, 2, 3])", error_line)
        self.assertNotIn("Culprit rank 1", error_line)
        self.assertIn("_train_step at recipe.py:130", logs)  # reference = culprit stack
        self.assertIn("majority rank 1 stack trace", logs)

    def test_state_only_rank_on_the_culprit_side_is_named_once(self):
        # Ranks 2-4 agree on a broadcast; the reference rank 0 and rank 1 (its
        # all_reduce only still 'scheduled') are the side that diverged. Rank 1
        # is a culprit, not also a consequence.
        last = {r: self._entry(2, name="broadcast", line=130) for r in (2, 3, 4)}
        last[0] = self._entry(2)
        last[1] = self._entry(2, state="scheduled")
        logs = self._analyze(self._details(last))
        error_line = next(line for line in logs.splitlines() if "error msg:" in line)
        self.assertIn("Culprit rank 0;", error_line)
        self.assertIn("Culprit rank 1;", error_line)
        self.assertIn("the majority of readable dumps (ranks [2, 3, 4])", error_line)
        self.assertNotIn("state differs only", logs)

    def test_even_split_names_no_culprit(self):
        # Two dumps (ranks 2 and 3 have none), and they disagree.
        last = {r: self._entry(2, state="scheduled") for r in (0, 2, 3)}
        last[1] = self._entry(2, name="broadcast", state="scheduled", line=130)
        details = self._details(last)
        for missing in ("rank_2", "rank_3"):
            details.pop(missing)
        logs = self._analyze(details)
        error_line = next(line for line in logs.splitlines() if "error msg:" in line)
        self.assertNotIn("Culprit rank", error_line)
        self.assertIn(
            "No culprit named: the readable dumps disagree without a majority",
            error_line,
        )
        self.assertIn("Ranks [0] recorded 'gloo:all_reduce'", error_line)
        self.assertIn("rank 1 recorded 'gloo:broadcast'", error_line)
        self.assertIn("differing rank 1 stack trace", logs)
        self.assertIn("_train_step at recipe.py:130", logs)

    def test_majority_needs_agreement_among_the_differing_ranks(self):
        # Ranks 1-3 all differ from rank 0, but not in the same way: no majority.
        last = {0: self._entry(2, state="scheduled")}
        last[1] = self._entry(2, name="broadcast", state="scheduled")
        last[2] = self._entry(2, name="broadcast", state="scheduled")
        last[3] = self._entry(2, name="all_gather", state="scheduled")
        logs = self._analyze(self._details(last))
        error_line = next(line for line in logs.splitlines() if "error msg:" in line)
        self.assertIn("No culprit named", error_line)

    def test_culprits_are_listed_in_rank_order(self):
        last = {r: self._entry(2, state="scheduled") for r in (0, 2)}
        last[1] = self._entry(2, name="broadcast", state="scheduled", line=130)
        last[3] = self._entry(2, name="all_gather", state="scheduled", line=131)
        logs = self._analyze(self._details(last))
        error_line = next(line for line in logs.splitlines() if "error msg:" in line)
        # 2 vs 2: no culprit is named, and the differing ranks are listed in rank order.
        self.assertIn("No culprit named", error_line)
        self.assertLess(
            error_line.index("rank 1 recorded"), error_line.index("rank 3 recorded")
        )

    def test_culprit_after_an_earlier_mismatch_in_the_group(self):
        # Rank 1's sequence-1 size mismatch makes the matcher file matching
        # ranks as candidates from then on; rank 3 is still the culprit.
        last = {r: self._entry(2, state="scheduled") for r in (0, 1, 2)}
        last[3] = self._entry(2, name="broadcast", state="scheduled", line=130)
        details = self._details(last)
        early = details["rank_1"]["entries"][1]
        early["input_sizes"] = early["output_sizes"] = [[9]]
        logs = self._analyze(details)
        error_lines = [line for line in logs.splitlines() if "error msg:" in line]
        self.assertEqual(len(error_lines), 2)
        self.assertIn(
            "Culprit rank 1; Error type: SIZE_OR_SYNTAX_MISMATCH", error_lines[0]
        )
        self.assertIn(
            "Culprit rank 3; Error type: COLLECTIVE_TYPE_MISMATCH", error_lines[1]
        )
        self.assertNotIn("No culprit named", logs)


class FlightRecorderHookShapeTest(TestCase):
    """Analysis of traces written by c10d's FlightRecorderHook.

    The hook records the tensors the dispatcher hands it. For the in-place
    collectives that is the same buffer on both sides, and for the list-form
    all_gather / reduce_scatter it is one shard-shaped buffer per rank rather
    than the single flattened buffer a native backend records. Both spellings
    have to analyze with no mismatch, or a real desync ends up buried under
    fabricated ones.
    """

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
