# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import math
import os
from enum import auto, Enum
from typing import Any, Generic, get_type_hints, NamedTuple, TypeVar

from torch.distributed.flight_recorder.components.fr_logger import FlightRecorderLogger


__all__ = [
    "Ref",
    "TypeInfo",
    "MatchState",
    "MatchInfo",
    "Group",
    "Membership",
    "Traceback",
    "Collective",
    "NCCLCall",
    "Database",
    "EntryState",
    "Op",
    "MatchStateRecord",
]


class _ReferenceMinority(NamedTuple):
    outliers: list[int]
    majority: list[int]
    error_kinds: dict[int, str]


class _NoMajority(NamedTuple):
    agreeing: list[int]
    differing: list[int]


_CulpritAttribution = _ReferenceMinority | _NoMajority


logger: FlightRecorderLogger = FlightRecorderLogger()

T = TypeVar("T", bound=NamedTuple)


class Ref(Generic[T]):
    pass


class TypeInfo(NamedTuple):
    name: str
    fields: list[tuple[str, type]]  # type: ignore[type-arg]

    @classmethod
    def from_type(cls, c: T) -> "TypeInfo":
        if hasattr(c, "__name__"):
            name = c.__name__
        else:
            name = str(c)
        return cls(
            name,
            [(f, t) for f, t in get_type_hints(c).items() if f in c._fields],
        )


class MatchState(Enum):
    """
    Enum representing the possible states of matching for collective operations.

    - FULLY_MATCHED: Indicates that all aspects of the collective operations match.
    - COLLECTIVE_TYPE_MISMATCH: The types of the collective operations differ.
    - SIZE_OR_SYNTAX_MISMATCH: There is a mismatch in input/output sizes or violation of collective syntax.
    - COLLECTIVE_STATE_MISMATCH:
        The states of the collective not same, such as one finished while another just started or scheduled.
    - COLLECTIVE_DTYPE_MISMATCH: The data types of the collective input/output differ.
    - UNDECIDED:
        The match status is ambiguous or cannot be determined, e.g., we might need to check all ranks for alltoall_base.
    """

    FULLY_MATCHED = auto()
    COLLECTIVE_TYPE_MISMATCH = auto()
    SIZE_OR_SYNTAX_MISMATCH = auto()
    COLLECTIVE_STATE_MISMATCH = auto()
    COLLECTIVE_DTYPE_MISMATCH = auto()
    UNDECIDED = auto()


class MatchInfo:
    """
    Aside from the match state, we also store some dynamic info for the match such as the culprit rank
    or collective state that caused the mismatch.
    """

    def __init__(self, state: MatchState, culprit: str | None = None) -> None:
        self._state = state
        self.culprit = culprit

    def __str__(self) -> str:
        details = f", {self.culprit}" if getattr(self, "culprit", None) else ""
        return f"Error type: {self._state.name}{details}"

    @property
    def state(self) -> MatchState:
        return self._state


def _partition_errors(
    errors: set[tuple[int, MatchInfo]],
) -> tuple[list[tuple[int, MatchInfo]], list[tuple[int, MatchInfo]]]:
    """Partition a collective's errors into non-state mismatches and state-only
    differences, each sorted by rank."""
    ordered = sorted(errors, key=lambda e: (e[0], e[1].state.value))
    non_state = [
        e for e in ordered if e[1].state != MatchState.COLLECTIVE_STATE_MISMATCH
    ]
    state_only = [
        e for e in ordered if e[1].state == MatchState.COLLECTIVE_STATE_MISMATCH
    ]
    return non_state, state_only


"""
Schema for flat DB

TODO schemas not yet implemented
# threads as recorded at termination of process
Threads
    id: int
    traceback_id: int
    process_id: int

Process:
    id: int # Same as world groups RANK
    pid: int
    hostname: str

NCCLOp:
    # nccl op implementation details (sends/recv)
    id: int
    nccl_call_id: int

"""


class Group(NamedTuple):
    id: str
    desc: str
    size: int


class Membership(NamedTuple):
    group_id: str
    global_rank: int


class Traceback(NamedTuple):
    id: int
    frames: str


class Collective(NamedTuple):
    id: int
    group_id: str
    pass_check: bool
    collective_seq_id: int
    p2p_seq_id: int
    record_id: int
    pg_desc: str
    collective_name: str
    input_sizes: list[list[int]]
    output_sizes: list[list[int]]
    expected_ranks: set[int]
    collective_state: str
    collective_frames: list[dict[str, str]]
    input_numel: int | None = None
    output_numel: int | None = None
    missing_ranks: set[int] | None = None
    # Ranks differing from the reference rank (see _attribute_culprits).
    mismatch_collectives: dict[int, "Collective"] | None = None
    type_of_mismatch: MatchInfo | None = None


class NCCLCall(NamedTuple):
    id: int
    # pyrefly: ignore [bad-specialization]
    collective_id: Ref[Collective]
    group_id: str
    global_rank: int  # technically Ref[Process] once we have it
    # pyrefly: ignore [bad-specialization]
    traceback_id: Ref[Traceback]
    collective_type: str
    sizes: list[list[int]]


class Database(NamedTuple):
    groups: list[Group]
    memberships: list[Membership]
    tracebacks: list[Traceback]
    collectives: list[Collective]
    ncclcalls: list[NCCLCall]


# TODO: We need to add a schema for the following
types = [
    TypeInfo.from_type(t)  # type: ignore[type-var]
    for t in [Database, NCCLCall, Collective, Traceback, Membership, Group]
    if (
        isinstance(t, type)
        and issubclass(t, tuple)
        and hasattr(t, "_fields")
        and t is not TypeInfo
    )
]

"""
Stacktrace cache
TODO
"""


"""
Collective Matching logic

NOTE: For now, these collectives need to be supported by NCCL,
https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html.
"""
COLLECTIVES = {
    "broadcast",
    "_broadcast_oop",
    "reduce",
    "_reduce_oop",
    "all_gather",
    "all_gather_single",
    "all_gather_v",
    "all_reduce",
    "_all_gather_base",
    "all_gather_into_tensor_coalesced",
    "reduce_scatter",
    "reduce_scatter_single",
    "reduce_scatter_v",
    "reduce_scatter_tensor_coalesced",
    "_reduce_scatter_base",
    "gather",
    "scatter",
    "all_to_all",
    "all_to_all_single",
    "all_to_all_v_single",
    "all_reduce_barrier",
    "barrier",
    "split",
    "new_window",
    "allreduce_coalesced",
    "allgather_coalesced",
    "ALLGATHER_coalesced",
    "REDUCE_SCATTER_coalesced",
}

# Collectives whose per-rank buffers legitimately differ in size, so only the
# summed input/output numel across the group can be checked (see
# check_size_alltoall). c10d's FlightRecorderHook records alltoall_base as
# "all_to_all_single"; the native backends spell it "all_to_all", which is in
# here too.
_UNEVEN_COLLECTIVES = {"all_to_all", "all_to_all_single"}

P2P = {
    "send",
    "recv",
}


def _fmt_op_fields(
    name: Any,
    input_sizes: Any,
    input_dtypes: Any,
    output_sizes: Any,
    output_dtypes: Any,
) -> str:
    return (
        f"'{name}' in={input_sizes}({input_dtypes}) out={output_sizes}({output_dtypes})"
    )


def _fmt_op(entry: dict[str, Any]) -> str:
    return _fmt_op_fields(
        entry.get("profiling_name"),
        entry.get("input_sizes"),
        entry.get("input_dtypes"),
        entry.get("output_sizes"),
        entry.get("output_dtypes"),
    )


class EntryState:
    """
    Util class to keep track of the state of an entry and standardize the way we
    log the error info during analysis.
    """

    def __init__(self, entry: dict[str, Any], expected_ranks: set[int]) -> None:
        self.pg_name = entry["process_group"][0]
        self.desc = entry["process_group"][1]
        self.pg_desc = (
            f"{self.pg_name}:{self.desc}" if self.desc != "undefined" else self.pg_name
        )
        self.profiling_name = entry["profiling_name"]
        self.collective_seq_id = entry["collective_seq_id"]
        self.p2p_seq_id = entry["p2p_seq_id"]
        self.record_id = entry["record_id"]
        self.input_sizes = entry["input_sizes"]
        self.output_sizes = entry["output_sizes"]
        self.input_dtypes = entry.get("input_dtypes")
        self.output_dtypes = entry.get("output_dtypes")
        self.collective_state = entry["state"]
        self.collective_frames = entry.get("frames", [])
        self.expected_ranks = expected_ranks
        self.missing_ranks: set[int]
        self.input_numel: int
        self.output_numel: int
        self.errors: set[tuple[int, MatchInfo]]

    def log(
        self,
        logger: FlightRecorderLogger,
        logger_msg: str,
        frame_formatter: Any,
        total_numel: tuple[int, int] | None = None,
        errors: set[tuple[int, MatchInfo]] | None = None,
        missing_ranks: set[int] | None = None,
        reference_rank: int | None = None,
        culprit_entries: dict[int, dict[str, Any]] | None = None,
        attribution: _CulpritAttribution | None = None,
    ) -> None:
        logger.info(
            logger_msg,
            self.collective_seq_id,
        )
        if reference_rank is not None:
            logger.info("reference rank: %s", reference_rank)
        logger.info("internal record id: %s", self.record_id)
        logger.info("group info: %s", self.pg_desc)
        logger.info("collective: %s", self.profiling_name)
        if missing_ranks:
            self.missing_ranks = missing_ranks
            logger.info("missing ranks: %s", missing_ranks)
        if total_numel:
            self.input_numel = total_numel[0]
            self.output_numel = total_numel[1]
            logger.info("total input numel: %d", total_numel[0])
            logger.info("total output numel: %d", total_numel[1])
        logger.info("input sizes: %s", self.input_sizes)
        logger.info("output sizes: %s", self.output_sizes)
        logger.info("world size: %d", len(self.expected_ranks))
        logger.info("expected ranks: %s", self.expected_ranks)
        logger.info("collective state: %s", self.collective_state)
        state_only: list[tuple[int, MatchInfo]] = []
        is_ref_minority = isinstance(attribution, _ReferenceMinority)
        is_no_majority = isinstance(attribution, _NoMajority)
        if errors:
            self.errors = errors
            non_state, state_only = _partition_errors(errors)
            culprits, state_only = (
                (non_state, state_only) if non_state else (state_only, [])
            )
            ref_op = _fmt_op_fields(
                self.profiling_name,
                self.input_sizes,
                self.input_dtypes,
                self.output_sizes,
                self.output_dtypes,
            )
            if isinstance(attribution, _ReferenceMinority):
                majority = attribution.majority
                entries = culprit_entries or {}
                major = entries.get(majority[0], {})
                error_msg = ", ".join(
                    f"Culprit rank {r}; Error type: {attribution.error_kinds[r]}, "
                    f"the majority of readable dumps (ranks {majority}) recorded "
                    f"{_fmt_op(major)}, this rank recorded "
                    f"{_fmt_op(entries[r]) if r in entries else ref_op}"
                    for r in attribution.outliers
                )
            elif isinstance(attribution, _NoMajority):
                entries = culprit_entries or {}
                differing_ranks = set(attribution.differing)
                differing = "; ".join(
                    f"rank {r} recorded {_fmt_op(entries.get(r, {}))} ({info})"
                    for r, info in culprits
                    if r in differing_ranks
                )
                more = (
                    "; dumps from more ranks would decide it"
                    if len(attribution.agreeing) + len(attribution.differing)
                    < len(self.expected_ranks)
                    else ""
                )
                error_msg = (
                    "No culprit named: the readable dumps disagree without a majority. "
                    f"Ranks {attribution.agreeing} recorded {ref_op}; {differing}. "
                    f"Either side may have diverged{more}."
                )
            else:
                error_msg = ", ".join(
                    f"Culprit rank {error[0]}; {str(error[1])}" for error in culprits
                )
            logger.info("error msg: %s", error_msg)
            if state_only and not is_ref_minority:
                logger.info(
                    "state differs only (likely a consequence of the mismatch above): %s",
                    ", ".join(f"rank {r}; {str(info)}" for r, info in state_only),
                )
        logger.info(
            "collective stack trace%s: \n %s",
            f" (reference rank {reference_rank})" if reference_rank is not None else "",
            frame_formatter(self.collective_frames),
        )
        if errors and culprit_entries:
            majority_ranks = (
                set(attribution.majority)
                if isinstance(attribution, _ReferenceMinority)
                else set()
            )
            state_only_ranks = set() if is_ref_minority else {r for r, _ in state_only}
            groups: dict[tuple[Any, ...], tuple[dict[str, Any], list[int]]] = {}
            for rank in sorted(culprit_entries):
                if rank in state_only_ranks:
                    continue
                entry = culprit_entries[rank]
                frames = entry.get("frames") or []
                sig = (
                    entry.get("profiling_name"),
                    entry.get("state"),
                    repr(entry.get("input_sizes")),
                    repr(entry.get("output_sizes")),
                    repr(entry.get("input_dtypes")),
                    repr(entry.get("output_dtypes")),
                    tuple(
                        (f.get("name"), f.get("filename"), f.get("line"))
                        for f in frames
                    ),
                )
                groups.setdefault(sig, (entry, []))[1].append(rank)
            for entry, group_ranks in groups.values():
                rank, others = group_ranks[0], group_ranks[1:]
                label = (
                    "majority"
                    if rank in majority_ranks
                    else ("differing" if is_no_majority else "culprit")
                )
                also = (
                    f" (same on {len(others)} other rank(s): "
                    f"{others[:8]}{'...' if len(others) > 8 else ''})"
                    if others
                    else ""
                )
                logger.info(
                    "%s rank %s entry: %s, state %s, input sizes %s, output sizes %s%s",
                    label,
                    rank,
                    entry.get("profiling_name"),
                    entry.get("state"),
                    entry.get("input_sizes"),
                    entry.get("output_sizes"),
                    also,
                )
                logger.info(
                    "%s rank %s stack trace: \n %s",
                    label,
                    rank,
                    frame_formatter(entry.get("frames") or [])
                    or "<no frames recorded>",
                )

    def to_collective(
        self,
        id: int,
        errors: set[tuple[int, MatchInfo]] | None = None,
        idx_map: dict[int, int] | None = None,
        all_entries: dict[int, list[dict[str, Any]]] | None = None,
    ) -> Collective:
        if not errors:
            return Collective(
                id=id,
                group_id=self.pg_name,
                record_id=self.record_id,
                pg_desc=self.pg_desc,
                pass_check=True,
                collective_seq_id=self.collective_seq_id,
                p2p_seq_id=self.p2p_seq_id,
                collective_name=self.profiling_name,
                input_sizes=self.input_sizes,
                output_sizes=self.output_sizes,
                expected_ranks=self.expected_ranks,
                collective_state=self.collective_state,
                collective_frames=self.collective_frames,
                missing_ranks=getattr(self, "missing_ranks", None),
            )
        else:
            if idx_map is None:
                raise AssertionError("idx_map is None")
            if all_entries is None:
                raise AssertionError("all_entries is None")
            mismatch_collectives = {}
            for rank, error in errors:
                idx = idx_map[rank]
                entry = all_entries[rank][idx]
                desc = entry["process_group"][1]
                pg_name = entry["process_group"][0]
                mismatch_collectives[rank] = Collective(
                    id=id,
                    group_id=entry["process_group"][0],
                    record_id=entry["record_id"],
                    pg_desc=f"{pg_name}:{desc}" if desc != "undefined" else pg_name,
                    pass_check=False,
                    collective_seq_id=entry["collective_seq_id"],
                    p2p_seq_id=entry["p2p_seq_id"],
                    collective_name=entry["profiling_name"],
                    input_sizes=entry["input_sizes"],
                    output_sizes=entry["output_sizes"],
                    expected_ranks=self.expected_ranks,
                    collective_state=entry["state"],
                    collective_frames=entry.get("frames", []),
                    type_of_mismatch=error,
                )
            return Collective(
                id=id,
                group_id=self.pg_name,
                record_id=self.record_id,
                pg_desc=self.pg_desc,
                pass_check=False,
                collective_seq_id=self.collective_seq_id,
                p2p_seq_id=self.p2p_seq_id,
                collective_name=self.profiling_name,
                input_sizes=self.input_sizes,
                output_sizes=self.output_sizes,
                expected_ranks=self.expected_ranks,
                collective_state=self.collective_state,
                collective_frames=self.collective_frames,
                input_numel=self.input_numel if hasattr(self, "input_numel") else None,
                output_numel=self.output_numel
                if hasattr(self, "output_numel")
                else None,
                missing_ranks=self.missing_ranks
                if hasattr(self, "missing_ranks")
                else None,
                mismatch_collectives=mismatch_collectives,
            )

    def to_nccl_call(
        self,
        all_entries: dict[int, list[dict[str, Any]]],
        idx_map: dict[int, int],
        nccl_call_id: int,
        collective_id: Any,
    ) -> list[NCCLCall]:
        result = []
        for i, k in idx_map.items():
            all_entries[i].pop(k)
            result.append(
                NCCLCall(
                    id=nccl_call_id,
                    collective_id=collective_id,
                    group_id=self.pg_name,  # type: ignore[arg-type]
                    global_rank=i,
                    traceback_id=0,  # type: ignore[arg-type]
                    collective_type=self.profiling_name,
                    sizes=self.input_sizes,
                )
            )
            nccl_call_id += 1
        return result


class Op:
    """Parses relevant info about operation out of 'event' dict

    examples of supported `profiling_name`s:
        nccl:broadcast
        nccl2:all_reduce
        nccl:send 1->2
        nccl:recv 3<-0
        gloo:recv 3<-?   (recv_any_source: the peer is unknown)
    """

    def __init__(
        self, event: dict[Any, Any], memberships: dict[str, set[Any]], pg_name: str
    ):
        self.profiling_name = event["profiling_name"]
        # Split from the right: the op name never contains a colon, but the
        # comm library field is a backend name and an unsanitized one might,
        # and losing the op name is much worse than losing the library name.
        comm_lib_backend, sep, name = self.profiling_name.rpartition(":")
        if not sep:
            raise AssertionError(
                f"name formatting error? {self.profiling_name} is not '<comm_lib>:<op>'"
            )
        _SUPPORTED_BACKENDS = {
            "nccl",
            "ncclx",
            "nccl2",
            "nccl-lazy",
            "xccl",
            "gloo",
            "rccl",
            "rcclx",
            "mccl",
            "hccl",
            # Fallback written by c10d's FlightRecorderHook when it cannot
            # identify the backend of the group it is attached to.
            "c10d",
        }
        if comm_lib_backend not in _SUPPORTED_BACKENDS:
            # Not fatal. The hook records under whatever name the backend
            # reports, so every custom backend lands here, and the op name --
            # validated below -- is what the analysis actually consumes.
            # Rejecting the entry would silently drop the collective from every
            # rank's timeline over a purely informational field.
            logger.warning(
                "unrecognized comm library '%s' in profiling name '%s'",
                comm_lib_backend,
                self.profiling_name,
            )
        parts = name.split(" ")
        type = parts[0]
        meta = parts[1] if len(parts) == 2 else None
        self.state = event["state"]
        # Store the hashed pg_name for accessing memberships, and original pg info for display
        self.pg_name = pg_name  # This is the hashed version used for memberships lookup
        self.original_pg_name, self.pg_desc = event["process_group"]
        if type not in COLLECTIVES | P2P | {"coalesced"}:
            raise AssertionError(f"{type} is not a supported operation")
        self.type = type
        # None only for recv_any_source, which names no peer.
        self._src: int | None
        self._dst: int
        if type == "send":
            if not isinstance(meta, str):
                raise AssertionError
            s, d = meta.split("->")
            self._src, self._dst = int(s), int(d)
        elif type == "recv":
            if not isinstance(meta, str):
                raise AssertionError
            d, s = meta.split("<-")
            # recv_any_source has no peer: the producer writes "?" because the
            # source is only known once a message arrives. Leave it unknown --
            # resolving it to a rank here would silently blame a group member
            # that never sent anything.
            self._dst, self._src = int(d), None if s == "?" else int(s)
        else:
            self._src, self._dst = -1, -1
        self._init_global_src_dst(memberships[pg_name])
        self.pg_size = len(memberships[pg_name])
        if type in P2P | COLLECTIVES:
            self.input_sizes = event["input_sizes"]
            self.output_sizes = event["output_sizes"]
        else:
            self.input_sizes, self.output_sizes = None, None
        self.collective_seq_id = event["collective_seq_id"]
        self.stack_id = event.get("stack_id", -1)
        self.p2p_seq_id = event["p2p_seq_id"]
        self.input_dtypes = event["input_dtypes"]
        self.output_dtypes = event["output_dtypes"]
        self.time_created_ns = event["time_created_ns"]
        self.collective_frames = event.get("frames", [])
        self.is_verbose = os.getenv("FR_TRACE_VERBOSE_OUTPUT", "0") == "1"

    def _init_global_src_dst(self, pg_ranks: set[Any]) -> None:
        pg_ranks_sorted = sorted(pg_ranks)
        self._src_g = pg_ranks_sorted[self._src] if self._src is not None else None
        self._dst_g = pg_ranks_sorted[self._dst] if self._dst is not None else None

    @property
    def src(self) -> int | None:
        if self.type not in P2P:
            raise AssertionError("can't get src of non-p2p op")
        return self._src

    @property
    def dst(self) -> int:
        if self.type not in P2P:
            raise AssertionError("can't get dst of non-p2p op")
        return self._dst

    def __repr__(self) -> str:
        p2p_info = ""
        if self.type in P2P:
            p2p_info = f"s={self._src_g} d={self._dst_g}"
        if self.is_verbose:
            verbose_info = (
                f"timestamp_created={self.time_created_ns}",
                p2p_info,
                f"input_sizes={self.input_sizes}",
                f"output_sizes={self.output_sizes}",
                f"input_dtypes={self.input_dtypes}",
                f"output_dtypes={self.output_dtypes}",
                "collective_seq_id | p2p_seq_id="
                f"{self.p2p_seq_id if self.type in P2P else self.collective_seq_id}",
                f"pg_name={self.pg_name}",
                f"pg_description={self.pg_desc}",
                f"pg_size={self.pg_size}",
                f"stack_id={self.stack_id}",
                f"state={self.state}",
            )
            return f"{self.type}(%s)" % ", ".join(s for s in verbose_info if s)
        return f"{self.type}(%sinput_sizes={self.input_sizes}, state={self.state})" % (
            f"{p2p_info}, " if p2p_info else ""
        )

    def dtype_mismatch(self, other: "Op") -> bool:
        if (
            (
                self.type not in ["scatter", "gather", "broadcast"]
                and set(self.input_dtypes) != set(self.output_dtypes)
                and self.input_sizes[0]
                and self.output_sizes[0]
            )
            or (
                self.type not in ["scatter", "broadcast"]
                and set(self.input_dtypes) != set(other.input_dtypes)
                and self.input_sizes[0]
                and other.input_sizes[0]
            )
            or (
                self.type != "gather"
                and set(self.output_dtypes) != set(other.output_dtypes)
                and self.output_sizes[0]
                and other.output_sizes[0]
            )
        ):
            return True
        return False

    def _gathered_numel_matches(
        self, gathered: list[list[int]], shard: list[list[int]]
    ) -> bool:
        # Whether a gathered buffer holds pg_size copies of a shard. Native
        # backends flatten it into one buffer per shard tensor, which is the
        # first form. c10d's FlightRecorderHook instead records the caller's
        # own list -- one shard-shaped buffer per rank -- because that is what
        # the dispatcher hands it and no flattened tensor exists to record.
        if math.prod(gathered[0]) == math.prod(shard[0]) * self.pg_size:
            return True
        gathered_numel = sum(math.prod(s) for s in gathered)
        shard_numel = sum(math.prod(s) for s in shard)
        return (
            len(gathered) == self.pg_size * len(shard)
            and gathered_numel == shard_numel * self.pg_size
        )

    def match(self, other: "Op") -> MatchInfo:
        # TODO: I think this can validly not match,
        # e.g. if one PG was used for p2p ops between only some of the peers?
        # if self.seq_id != other.seq_id:
        # return False

        # A recv_any_source names no peer (self._src is None), so its src
        # matches whatever the send side says.
        src_matches = self._src is None or other._src is None or self._src == other._src
        if self.type == "send":
            # TODO: We need more states for p2p ops.
            return (
                MatchInfo(MatchState.FULLY_MATCHED)
                if (
                    other.type == "recv"
                    and src_matches
                    and self.dst == other.dst
                    and self.input_sizes == other.output_sizes
                )
                else MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH)
            )
        elif self.type == "recv":
            return (
                MatchInfo(MatchState.FULLY_MATCHED)
                if (
                    other.type == "send"
                    and src_matches
                    and self.dst == other.dst
                    and self.output_sizes == other.input_sizes
                )
                else MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH)
            )
        elif self.type in COLLECTIVES:
            if self.type != other.type:
                return MatchInfo(
                    MatchState.COLLECTIVE_TYPE_MISMATCH,
                    f"Expected collective type: '{self.type}' does not match found collective type: '{other.type}'",
                )
            if (
                self.type not in _UNEVEN_COLLECTIVES | {"scatter"}
                and self.input_sizes != other.input_sizes
            ):
                return MatchInfo(
                    MatchState.SIZE_OR_SYNTAX_MISMATCH,
                    f"Expected input sizes: '{self.input_sizes}' does not match found input sizes: "
                    f"'{other.input_sizes}'",
                )
            if (
                self.type not in _UNEVEN_COLLECTIVES | {"gather"}
                and self.output_sizes != other.output_sizes
            ):
                return MatchInfo(
                    MatchState.SIZE_OR_SYNTAX_MISMATCH,
                    f"Expected output sizes: '{self.output_sizes}' does not match found output sizes: "
                    f"'{other.output_sizes}'",
                )
            if (
                self.type in ["all_reduce", "allreduce_coalesced"]
                and self.input_sizes != other.output_sizes
            ):
                return MatchInfo(
                    MatchState.SIZE_OR_SYNTAX_MISMATCH,
                    f"Expected input sizes: '{self.input_sizes}' does not match found output sizes: '{other.output_sizes}'",
                )
            # "_all_gather_base", not "all_gather_base": no producer has ever
            # written the latter, and it is not in COLLECTIVES either, so Op()
            # would have rejected the entry before reaching here. The typo made
            # this branch dead for every backend.
            if self.type in [
                "all_gather",
                "_all_gather_base",
                "all_gather_into_tensor_coalesced",
            ] and not self._gathered_numel_matches(
                other.output_sizes, self.input_sizes
            ):
                return MatchInfo(
                    MatchState.SIZE_OR_SYNTAX_MISMATCH,
                    f"Found input numel '{math.prod(other.input_sizes[0])} * pg size {self.pg_size}' "
                    f"does not match output numel '{math.prod(other.output_sizes[0])}'",
                )
            if self.type in [
                "reduce_scatter",
                "_reduce_scatter_base",
                "reduce_scatter_tensor_coalesced",
            ] and not self._gathered_numel_matches(
                other.input_sizes, self.output_sizes
            ):
                return MatchInfo(
                    MatchState.SIZE_OR_SYNTAX_MISMATCH,
                    f"Found input numel '{math.prod(other.input_sizes[0])}' does not match output numel "
                    f"'{math.prod(other.output_sizes[0])} * pg size {self.pg_size}'",
                )
            if self.dtype_mismatch(other):
                return MatchInfo(
                    MatchState.COLLECTIVE_DTYPE_MISMATCH,
                    f"Expected dtypes: '{set(self.input_dtypes)}' does not "
                    f"match found dtype: '{set(self.output_dtypes)}/"
                    f"{set(other.input_dtypes)}/{set(other.output_dtypes)}'",
                )
            if self.state != other.state:
                # MatchState()
                return MatchInfo(
                    MatchState.COLLECTIVE_STATE_MISMATCH,
                    f"Expected state: '{self.state}' does not match found state: '{other.state}'",
                )
            if self.type in _UNEVEN_COLLECTIVES:
                return MatchInfo(MatchState.UNDECIDED)
        elif self.type in [
            "coalesced",
            "ALLGATHER_coalesced",
            "REDUCE_SCATTER_coalesced",
        ]:
            return (
                MatchInfo(MatchState.FULLY_MATCHED)
                if (other.type == self.type)
                else MatchInfo(MatchState.SIZE_OR_SYNTAX_MISMATCH)
            )
        return MatchInfo(MatchState.FULLY_MATCHED)


class MatchStateRecord:
    def __init__(
        self,
        expected_ranks: set[int],
        other_ranks: list[int],
        entry_state: EntryState,
        candidate_ranks: set[int],
        candidate_idx: dict[int, int],
        found_ranks: set[int],
        found_idx: dict[int, int],
        errors: set[tuple[int, MatchInfo]],
    ) -> None:
        self.expected_ranks = expected_ranks
        self.other_ranks = other_ranks
        self.entry_state = entry_state
        self.candidate_ranks = candidate_ranks
        self.candidate_idx = candidate_idx
        self.found_ranks = found_ranks
        self.found_idx = found_idx
        self.errors = errors
        self.has_undecided_case = False

    def reset_for_coalesced(
        self, entry_state: EntryState, candidate_ranks: set[int]
    ) -> None:
        self.entry_state = entry_state
        self.candidate_ranks = candidate_ranks
        self.candidate_idx = {}
        self.found_ranks = set()
        self.found_idx = {}
        self.errors = set()
