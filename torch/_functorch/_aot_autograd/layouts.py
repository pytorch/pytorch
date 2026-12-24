"""
Structured segment layouts for AOTAutograd graph and wrapper boundaries.

Replaces implicit segment ordering and fragile negative-index slicing with
explicit canonical enums, verified non-negative prefix-sum slices, and
stage-specific layout constructors. Layout objects are compile-time / wrapper
bookkeeping only; codegen resolves slices to plain integer literals.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar, Generic, TYPE_CHECKING, TypeVar

from .schemas import MutationType


if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Self

    from .schemas import SubclassMeta, ViewAndMutationMeta


__all__ = [
    "PARTITIONER_SAVED_COUNTS_META_KEY",
    "FwIn",
    "FwOut",
    "BwIn",
    "BwOut",
    "SegmentNotInLayoutError",
    "SegmentSlice",
    "SegmentLayout",
    "ForwardInputLayout",
    "ForwardOutputLayout",
    "BackwardInputLayout",
    "BackwardOutputLayout",
    "compiled_fw_in_layout",
    "compiled_fw_out_layout",
    "runtime_fw_out_layout",
    "raw_returns_layout",
    "compiled_bw_in_layout",
    "compiled_bw_out_layout",
    "bw_out_trailing_counts",
]


PARTITIONER_SAVED_COUNTS_META_KEY = "aot_partitioner_saved_counts"

S = TypeVar("S", bound=Enum)
T = TypeVar("T")


class FwIn(Enum):
    FW_TOKENS = "fw_tokens"
    PRIMALS = "primals"
    GRAPHSAFE_RNG = "graphsafe_rng"
    RNG_SEED_OFFSET = "rng_seed_offset"


class FwOut(Enum):
    FW_TOKENS = "fw_tokens"
    MUTATED_INPUTS = "mutated_inputs"
    USER_OUTPUTS = "user_outputs"
    INTERMEDIATE_BASES = "intermediate_bases"
    RNG_OFFSET = "rng_offset"
    SAVED_TENSORS_VC = "saved_tensors_vc"
    SAVED_TENSORS_NO_VC = "saved_tensors_no_vc"
    SAVED_OPAQUE = "saved_opaque"
    SAVED_SYMINTS = "saved_symints"


class BwIn(Enum):
    SAVED_SYMINTS = "saved_symints"
    SAVED_TENSORS_VC = "saved_tensors_vc"
    SAVED_TENSORS_NO_VC = "saved_tensors_no_vc"
    SAVED_OPAQUE = "saved_opaque"
    TANGENTS = "tangents"
    BW_TOKENS = "bw_tokens"
    RNG_SEED_OFFSET = "rng_seed_offset"
    BACKWARD_STATE = "backward_state"
    GRAPHSAFE_RNG = "graphsafe_rng"


class BwOut(Enum):
    GRAD_INPUTS = "grad_inputs"
    RNG_OFFSET = "rng_offset"
    BW_TOKENS = "bw_tokens"


class SegmentNotInLayoutError(LookupError):
    """Raised when querying a segment that is not part of this stage's layout."""


@dataclass(frozen=True, slots=True)
class SegmentSlice(Generic[S]):
    segments: tuple[S, ...]
    start: int
    stop: int

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("SegmentSlice requires at least one segment")
        if (
            isinstance(self.start, bool)
            or not isinstance(self.start, int)
            or isinstance(self.stop, bool)
            or not isinstance(self.stop, int)
        ):
            raise TypeError(
                f"SegmentSlice bounds must be int, got ({type(self.start).__name__}, "
                f"{type(self.stop).__name__})"
            )
        if self.start < 0 or self.stop < self.start:
            raise ValueError(
                f"Invalid SegmentSlice bounds [{self.start}, {self.stop}) for {self.name!r}"
            )

    @property
    def name(self) -> str:
        return "+".join(s.value for s in self.segments)

    @property
    def slice(self) -> slice:
        return slice(self.start, self.stop)

    @property
    def slice_src(self) -> str:
        """Literal slice text for PySourceBuilder, e.g. '4:6'."""
        return f"{self.start}:{self.stop}"

    def __len__(self) -> int:
        return self.stop - self.start

    def __bool__(self) -> bool:
        return self.stop > self.start

    def indices(self) -> range:
        return range(self.start, self.stop)

    def index(self, offset: int) -> int:
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError(
                f"SegmentSlice offset must be int, got {type(offset).__name__}"
            )
        count = len(self)
        if not (0 <= offset < count):
            raise IndexError(
                f"Offset {offset} out of range for segment {self.name!r} (len={count})"
            )
        return self.start + offset

    def single_index(self) -> int:
        if len(self) != 1:
            raise AssertionError(
                f"Expected segment {self.name!r} to have length 1, got {len(self)}"
            )
        return self.start


class SegmentLayout(Generic[S]):
    _enum_cls: ClassVar[type[Enum]]
    _canonical_order: ClassVar[dict[Enum, int]]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        enum_cls = getattr(cls, "_enum_cls", None)
        if enum_cls is not None:
            cls._canonical_order = {member: i for i, member in enumerate(enum_cls)}

    def __init__(self, segments: Sequence[tuple[S, int]]) -> None:
        enum_cls = getattr(type(self), "_enum_cls", None)
        if enum_cls is None:
            raise TypeError(
                f"{type(self).__name__} cannot be instantiated directly; "
                "use a typed layout subclass"
            )

        slices: dict[S, SegmentSlice[S]] = {}
        pos: dict[S, int] = {}
        ordered_segs: list[S] = []
        offset = 0
        prev_rank = -1
        prev_seg: S | None = None

        for idx, (seg, count) in enumerate(segments):
            if not isinstance(seg, enum_cls):
                raise TypeError(f"Expected {enum_cls.__name__} member, got {seg!r}")
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(
                    f"Segment {seg.value!r} count must be a non-negative int, got {count!r}"
                )
            if seg in slices:
                raise ValueError(
                    f"Duplicate segment {seg.value!r} in {type(self).__name__}"
                )
            rank = self._canonical_order[seg]
            if rank <= prev_rank:
                prev_name = prev_seg.value if prev_seg is not None else "<none>"
                raise ValueError(
                    f"Segments out of canonical order in {type(self).__name__}: "
                    f"{seg.value!r} cannot follow {prev_name!r}"
                )
            prev_rank = rank
            prev_seg = seg

            slices[seg] = SegmentSlice(
                segments=(seg,), start=offset, stop=offset + count
            )
            pos[seg] = idx
            ordered_segs.append(seg)
            offset += count

        self._slices: dict[S, SegmentSlice[S]] = slices
        self._pos: dict[S, int] = pos
        self._segments: tuple[S, ...] = tuple(ordered_segs)
        self._total: int = offset

    def _validate_segment_type(self, seg: S) -> None:
        if not isinstance(seg, self._enum_cls):
            raise TypeError(f"Expected {self._enum_cls.__name__} member, got {seg!r}")

    def __contains__(self, seg: object) -> bool:
        return isinstance(seg, self._enum_cls) and seg in self._slices

    def __getitem__(self, seg: S) -> SegmentSlice[S]:
        self._validate_segment_type(seg)
        res = self._slices.get(seg)
        if res is None:
            present = [s.value for s in self._segments]
            raise SegmentNotInLayoutError(
                f"Segment {seg.value!r} is not in {type(self).__name__} (present: {present})"
            )
        return res

    def get(self, seg: S) -> SegmentSlice[S] | None:
        self._validate_segment_type(seg)
        return self._slices.get(seg)

    def contiguous_span(self, *segs: S) -> SegmentSlice[S]:
        if not segs:
            raise ValueError("contiguous_span requires at least one segment")
        first = self[segs[0]]
        last = first
        prev_pos = self._pos[segs[0]]
        for seg in segs[1:]:
            cur = self[seg]
            cur_pos = self._pos[seg]
            if cur_pos != prev_pos + 1:
                raise ValueError(
                    f"Segments {[s.value for s in segs]} are not consecutive in "
                    f"{type(self).__name__} (present: {[s.value for s in self._segments]})"
                )
            prev_pos = cur_pos
            last = cur
        return SegmentSlice(segments=tuple(segs), start=first.start, stop=last.stop)

    @property
    def total(self) -> int:
        return self._total

    @property
    def segments(self) -> tuple[S, ...]:
        return self._segments

    def check_len(self, seq: Sequence[Any]) -> None:
        if len(seq) != self._total:
            raise AssertionError(
                f"{type(self).__name__} expected sequence of length {self._total}, "
                f"got {len(seq)}"
            )

    def extract(
        self, seg_or_span: S | SegmentSlice[S], seq: Sequence[T]
    ) -> Sequence[T]:
        self.check_len(seq)
        if isinstance(seg_or_span, SegmentSlice):
            expected = self.contiguous_span(*seg_or_span.segments)
            if expected != seg_or_span:
                raise ValueError(
                    f"SegmentSlice {seg_or_span!r} does not match "
                    f"{type(self).__name__} slice {expected!r}"
                )
            s = seg_or_span
        else:
            s = self[seg_or_span]
        return seq[s.start : s.stop]

    def extract_single(self, seg: S, seq: Sequence[T]) -> T:
        self.check_len(seq)
        return seq[self[seg].single_index()]

    def strip_prefix(self, seg: S) -> Self:
        self._validate_segment_type(seg)
        if not self._segments or self._segments[0] is not seg:
            raise ValueError(
                f"{seg} is not the leading segment of {type(self).__name__} "
                f"(segments={self._segments!r})"
            )
        return type(self)([(s, len(self._slices[s])) for s in self._segments[1:]])

    def without(self, seg: S) -> Self:
        self._validate_segment_type(seg)
        if seg not in self._slices:
            present = [s.value for s in self._segments]
            raise SegmentNotInLayoutError(
                f"Segment {seg.value!r} is not in {type(self).__name__} (present: {present})"
            )
        return type(self)(
            [(s, len(self._slices[s])) for s in self._segments if s is not seg]
        )

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other) or not isinstance(other, SegmentLayout):
            return NotImplemented
        return self._segments == other._segments and self._slices == other._slices

    def __hash__(self) -> int:
        return hash(
            (type(self), tuple((seg, self._slices[seg]) for seg in self._segments))
        )

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{seg.value}={self._slices[seg].slice_src}" for seg in self._segments
        )
        return f"{type(self).__name__}({parts})"


class ForwardInputLayout(SegmentLayout[FwIn]):
    _enum_cls = FwIn

    def fw_tokens(self) -> SegmentSlice[FwIn]:
        return self[FwIn.FW_TOKENS]

    def primals(self) -> SegmentSlice[FwIn]:
        return self[FwIn.PRIMALS]

    def graphsafe_rng(self) -> SegmentSlice[FwIn]:
        return self[FwIn.GRAPHSAFE_RNG]

    def rng_seed_offset(self) -> SegmentSlice[FwIn]:
        return self[FwIn.RNG_SEED_OFFSET]


class ForwardOutputLayout(SegmentLayout[FwOut]):
    _enum_cls = FwOut

    def fw_tokens(self) -> SegmentSlice[FwOut]:
        return self[FwOut.FW_TOKENS]

    def mutated_inputs(self) -> SegmentSlice[FwOut]:
        return self[FwOut.MUTATED_INPUTS]

    def user_outputs(self) -> SegmentSlice[FwOut]:
        return self[FwOut.USER_OUTPUTS]

    def intermediate_bases(self) -> SegmentSlice[FwOut]:
        return self[FwOut.INTERMEDIATE_BASES]

    def rng_offset(self) -> SegmentSlice[FwOut]:
        return self[FwOut.RNG_OFFSET]

    def saved_tensors_vc(self) -> SegmentSlice[FwOut]:
        return self[FwOut.SAVED_TENSORS_VC]

    def saved_tensors_no_vc(self) -> SegmentSlice[FwOut]:
        return self[FwOut.SAVED_TENSORS_NO_VC]

    def saved_opaque(self) -> SegmentSlice[FwOut]:
        return self[FwOut.SAVED_OPAQUE]

    def saved_symints(self) -> SegmentSlice[FwOut]:
        return self[FwOut.SAVED_SYMINTS]

    def raw_returns(self) -> SegmentSlice[FwOut]:
        return self.contiguous_span(
            FwOut.MUTATED_INPUTS, FwOut.USER_OUTPUTS, FwOut.INTERMEDIATE_BASES
        )

    def saved_tensors(self) -> SegmentSlice[FwOut]:
        return self.contiguous_span(FwOut.SAVED_TENSORS_VC, FwOut.SAVED_TENSORS_NO_VC)

    def saved_outputs(self) -> SegmentSlice[FwOut]:
        return self.contiguous_span(
            FwOut.SAVED_TENSORS_VC,
            FwOut.SAVED_TENSORS_NO_VC,
            FwOut.SAVED_OPAQUE,
            FwOut.SAVED_SYMINTS,
        )


class BackwardInputLayout(SegmentLayout[BwIn]):
    _enum_cls = BwIn

    def saved_symints(self) -> SegmentSlice[BwIn]:
        return self[BwIn.SAVED_SYMINTS]

    def saved_tensors_vc(self) -> SegmentSlice[BwIn]:
        return self[BwIn.SAVED_TENSORS_VC]

    def saved_tensors_no_vc(self) -> SegmentSlice[BwIn]:
        return self[BwIn.SAVED_TENSORS_NO_VC]

    def saved_opaque(self) -> SegmentSlice[BwIn]:
        return self[BwIn.SAVED_OPAQUE]

    def tangents(self) -> SegmentSlice[BwIn]:
        return self[BwIn.TANGENTS]

    def bw_tokens(self) -> SegmentSlice[BwIn]:
        return self[BwIn.BW_TOKENS]

    def rng_seed_offset(self) -> SegmentSlice[BwIn]:
        return self[BwIn.RNG_SEED_OFFSET]

    def backward_state(self) -> SegmentSlice[BwIn]:
        return self[BwIn.BACKWARD_STATE]

    def graphsafe_rng(self) -> SegmentSlice[BwIn]:
        return self[BwIn.GRAPHSAFE_RNG]

    def saved_tensors(self) -> SegmentSlice[BwIn]:
        return self.contiguous_span(BwIn.SAVED_TENSORS_VC, BwIn.SAVED_TENSORS_NO_VC)


class BackwardOutputLayout(SegmentLayout[BwOut]):
    _enum_cls = BwOut

    def grad_inputs(self) -> SegmentSlice[BwOut]:
        return self[BwOut.GRAD_INPUTS]

    def rng_offset(self) -> SegmentSlice[BwOut]:
        return self[BwOut.RNG_OFFSET]

    def bw_tokens(self) -> SegmentSlice[BwOut]:
        return self[BwOut.BW_TOKENS]


def _resolve_saved_counts(
    fw_metadata: ViewAndMutationMeta,
    saved_counts: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int]:
    """Return (vc, no_vc, opaque, symints).

    When saved_counts is None, fw_metadata must be post-categorization (with
    saved_tensor_is_graph_input, num_tensors_saved_with_no_vc_check, and
    num_symints_saved_for_bw populated).
    """
    if saved_counts is not None:
        if len(saved_counts) != 4:
            raise ValueError(
                f"saved_counts must be a 4-tuple (vc, no_vc, opaque, symints), "
                f"got {saved_counts!r}"
            )
        return saved_counts

    num_no_vc = fw_metadata.num_tensors_saved_with_no_vc_check
    num_symints = fw_metadata.num_symints_saved_for_bw
    if num_no_vc is None or num_symints is None:
        raise AssertionError(
            "Saved-for-backward counts are not populated on fw_metadata; "
            "pass saved_counts=(vc, no_vc, opaque, symints) or include_saved=False"
        )
    num_total_saved_tensors = len(fw_metadata.saved_tensor_is_graph_input)
    num_vc = num_total_saved_tensors - num_no_vc
    if num_vc < 0:
        raise AssertionError(
            f"num_tensors_saved_with_no_vc_check ({num_no_vc}) exceeds total "
            f"saved tensors ({num_total_saved_tensors})"
        )
    num_opaque = fw_metadata.num_opaque_objects_saved_for_bw or 0
    return (num_vc, num_no_vc, num_opaque, num_symints)


def _inner_raw_return_counts(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None,
) -> tuple[int, int, int]:
    """Return inner (mutated_inputs, user_outputs, intermediate_bases) counts."""
    if maybe_subclass_meta is None:
        return (
            fw_metadata.num_mutated_inp_runtime_indices,
            fw_metadata.num_outputs,
            fw_metadata.num_intermediate_bases,
        )
    # Prefer exact post-trace counts recorded by aot_dispatch_subclass:
    # Stage-1 Pass-1 subclass_fw_graph_out_meta is only an upper bound under
    # dynamic shapes (SymInts may specialize or change across from_fun /
    # maybe_to_fresh_input / keep_input_mutations).
    traced_counts = getattr(maybe_subclass_meta, "inner_fw_raw_return_counts", None)
    if traced_counts is not None:
        return traced_counts
    inner_meta = maybe_subclass_meta.fw_metadata
    if not fw_metadata.subclass_inp_meta:
        # Dedupe and synthetic-base paths reset subclass_inp_meta = [].
        inner_mut = inner_meta.num_mutated_inp_runtime_indices
    else:
        if len(fw_metadata.subclass_inp_meta) != len(fw_metadata.input_info):
            raise AssertionError(
                f"subclass_inp_meta length ({len(fw_metadata.subclass_inp_meta)}) != "
                f"input_info length ({len(fw_metadata.input_info)})"
            )
        # Expand directly from arg_count so this works after make_runtime_safe()
        # clears SubclassCreationMeta.original_subclass to None.
        inner_mut = sum(
            inp_meta.arg_count
            for inp_info, inp_meta in zip(
                fw_metadata.input_info, fw_metadata.subclass_inp_meta
            )
            if inp_info.mutation_type == MutationType.MUTATED_OUT_GRAPH
        )
    return (
        inner_mut,
        inner_meta.num_outputs,
        inner_meta.num_intermediate_bases,
    )


def _rng_offset_count(meta: ViewAndMutationMeta) -> int:
    return meta.num_outputs_rng_offset if meta.is_rng_op_functionalized else 0


def compiled_fw_in_layout(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None = None,
    *,
    include_graphsafe_rng: bool,
) -> ForwardInputLayout:
    """Layout of the compiled (inner) forward graph's inputs."""
    inner_meta = (
        fw_metadata if maybe_subclass_meta is None else maybe_subclass_meta.fw_metadata
    )
    segs: list[tuple[FwIn, int]] = [
        (FwIn.FW_TOKENS, len(fw_metadata.tokens)),
        (FwIn.PRIMALS, len(inner_meta.input_info)),
    ]
    if include_graphsafe_rng:
        segs.append((FwIn.GRAPHSAFE_RNG, fw_metadata.num_graphsafe_rng_states))
    segs.append(
        (FwIn.RNG_SEED_OFFSET, 2 if fw_metadata.is_rng_op_functionalized else 0)
    )
    return ForwardInputLayout(segs)


def compiled_fw_out_layout(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None = None,
    *,
    include_saved: bool,
    saved_counts: tuple[int, int, int, int] | None = None,
) -> ForwardOutputLayout:
    """Layout of the compiled (inner) forward graph's outputs."""
    if not include_saved and saved_counts is not None:
        raise ValueError("saved_counts cannot be provided when include_saved=False")
    num_mut, num_out, num_ib = _inner_raw_return_counts(
        fw_metadata, maybe_subclass_meta
    )
    segs: list[tuple[FwOut, int]] = [
        (FwOut.FW_TOKENS, len(fw_metadata.tokens)),
        (FwOut.MUTATED_INPUTS, num_mut),
        (FwOut.USER_OUTPUTS, num_out),
        (FwOut.INTERMEDIATE_BASES, num_ib),
        (FwOut.RNG_OFFSET, _rng_offset_count(fw_metadata)),
    ]
    if include_saved:
        num_vc, num_no_vc, num_opaque, num_symints = _resolve_saved_counts(
            fw_metadata, saved_counts
        )
        segs.extend(
            [
                (FwOut.SAVED_TENSORS_VC, num_vc),
                (FwOut.SAVED_TENSORS_NO_VC, num_no_vc),
                (FwOut.SAVED_OPAQUE, num_opaque),
                (FwOut.SAVED_SYMINTS, num_symints),
            ]
        )
    return ForwardOutputLayout(segs)


def runtime_fw_out_layout(
    fw_metadata: ViewAndMutationMeta,
    *,
    include_saved: bool,
    include_rng_offset: bool = True,
    saved_counts: tuple[int, int, int, int] | None = None,
) -> ForwardOutputLayout:
    """Layout of outer forward outputs received by CompiledFunction / RuntimeWrapper."""
    if not include_saved and saved_counts is not None:
        raise ValueError("saved_counts cannot be provided when include_saved=False")
    segs: list[tuple[FwOut, int]] = [
        (FwOut.MUTATED_INPUTS, fw_metadata.num_mutated_inp_runtime_indices),
        (FwOut.USER_OUTPUTS, fw_metadata.num_outputs),
        (FwOut.INTERMEDIATE_BASES, fw_metadata.num_intermediate_bases),
    ]
    if include_rng_offset:
        segs.append((FwOut.RNG_OFFSET, _rng_offset_count(fw_metadata)))
    if include_saved:
        num_vc, num_no_vc, num_opaque, num_symints = _resolve_saved_counts(
            fw_metadata, saved_counts
        )
        segs.extend(
            [
                (FwOut.SAVED_TENSORS_VC, num_vc),
                (FwOut.SAVED_TENSORS_NO_VC, num_no_vc),
                (FwOut.SAVED_OPAQUE, num_opaque),
                (FwOut.SAVED_SYMINTS, num_symints),
            ]
        )
    return ForwardOutputLayout(segs)


def raw_returns_layout(fw_metadata: ViewAndMutationMeta) -> ForwardOutputLayout:
    """Layout of raw forward returns (mutated_inputs, user_outputs, intermediate_bases)."""
    return ForwardOutputLayout(
        [
            (FwOut.MUTATED_INPUTS, fw_metadata.num_mutated_inp_runtime_indices),
            (FwOut.USER_OUTPUTS, fw_metadata.num_outputs),
            (FwOut.INTERMEDIATE_BASES, fw_metadata.num_intermediate_bases),
        ]
    )


def compiled_bw_in_layout(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None = None,
    *,
    has_backward_state: bool = False,
    include_graphsafe_rng: bool = True,
    saved_counts: tuple[int, int, int, int] | None = None,
) -> BackwardInputLayout:
    """Layout of the compiled (inner) backward graph's inputs."""
    num_vc, num_no_vc, num_opaque, num_symints = _resolve_saved_counts(
        fw_metadata, saved_counts
    )
    if fw_metadata.subclass_tangent_meta:
        num_tangents = sum(m.arg_count for m in fw_metadata.subclass_tangent_meta)
    elif not fw_metadata.output_types:
        num_tangents = 0
    elif maybe_subclass_meta is not None:
        # Real AOTAutograd populates subclass_tangent_meta whenever output_types
        # is non-empty; this fallback only handles synthetic/legacy SubclassMeta.
        num_tangents = len(maybe_subclass_meta.fw_metadata.output_types)
    else:
        num_tangents = len(fw_metadata.output_types)

    segs: list[tuple[BwIn, int]] = [
        (BwIn.SAVED_SYMINTS, num_symints),
        (BwIn.SAVED_TENSORS_VC, num_vc),
        (BwIn.SAVED_TENSORS_NO_VC, num_no_vc),
        (BwIn.SAVED_OPAQUE, num_opaque),
        (BwIn.TANGENTS, num_tangents),
        (BwIn.BW_TOKENS, fw_metadata.num_backward_tokens),
        (BwIn.RNG_SEED_OFFSET, 2 if fw_metadata.is_rng_op_functionalized else 0),
        (BwIn.BACKWARD_STATE, 1 if has_backward_state else 0),
    ]
    if include_graphsafe_rng:
        segs.append((BwIn.GRAPHSAFE_RNG, fw_metadata.num_graphsafe_rng_states))
    return BackwardInputLayout(segs)


def bw_out_trailing_counts(fw_metadata: ViewAndMutationMeta) -> tuple[int, int]:
    """Return (num_rng_offset, num_bw_tokens) in canonical BwOut tail order."""
    return (_rng_offset_count(fw_metadata), fw_metadata.num_backward_tokens)


def compiled_bw_out_layout(
    fw_metadata: ViewAndMutationMeta,
    maybe_subclass_meta: SubclassMeta | None = None,
) -> BackwardOutputLayout | None:
    """Layout of the compiled backward graph's outputs, or None under tensor subclasses."""
    if maybe_subclass_meta is not None:
        return None
    num_rng_offset, num_bw_tokens = bw_out_trailing_counts(fw_metadata)
    return BackwardOutputLayout(
        [
            (BwOut.GRAD_INPUTS, len(fw_metadata.input_info)),
            (BwOut.RNG_OFFSET, num_rng_offset),
            (BwOut.BW_TOKENS, num_bw_tokens),
        ]
    )
