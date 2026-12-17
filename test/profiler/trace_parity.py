"""Checks that the profiler's new output is its old output.

A profile is written as a Chrome trace twice: by Kineto's C++ writer, the old
path, and by the Python writer, the new path. The two traces must be equal
apart from the ``EXPECTED_DIFFERENCES``. The same holds for ``events()`` and
``key_averages()``, built from Kineto's events and built from the records.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
from decimal import Decimal
from typing import cast, Literal, TYPE_CHECKING, TypeAlias, Union
from typing_extensions import TypedDict


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch.autograd.profiler_util import FunctionEvent, FunctionEventAvg


# What ``load_chrome_trace`` makes of JSON text. A number with a fraction or
# an exponent is a ``Decimal``, so that it stays the number the file has.
JsonValue: TypeAlias = Union[  # noqa: UP007
    int, Decimal, bool, str, list["JsonValue"], dict[str, "JsonValue"], None
]

# Which of the two outputs of a profile something is.
Side: TypeAlias = Literal["old", "new"]


class TraceEvent(TypedDict, total=False):
    """One event of a Chrome trace as its JSON object, by the keys that the
    profiler writes. "ts" and "dur" are in microseconds.

    Example::

        >>> from decimal import Decimal

        >>> # An op on the main thread of process 4242: 40 ns, from 100 ns on.
        >>> op: TraceEvent = {
        ...     "ph": "X",
        ...     "cat": "cpu_op",
        ...     "name": "aten::add",
        ...     "pid": 4242,
        ...     "tid": 4242,
        ...     "ts": Decimal("0.100"),
        ...     "dur": Decimal("0.040"),
        ...     "args": {"Sequence number": 7},
        ... }

        >>> # The end of flow 2, at a kernel on stream 7 of GPU 0.
        >>> flow_end: TraceEvent = {
        ...     "ph": "f",
        ...     "id": 2,
        ...     "pid": 0,
        ...     "tid": 7,
        ...     "ts": Decimal("0.300"),
        ...     "cat": "ac2g",
        ...     "name": "ac2g",
        ...     "bp": "e",
        ... }

        >>> # The instant that ends the trace, on no track.
        >>> window_end: TraceEvent = {
        ...     "ph": "i",
        ...     "s": "g",
        ...     "name": "Record Window End",
        ...     "pid": "",
        ...     "tid": "",
        ...     "ts": Decimal("0.900"),
        ... }
    """

    ph: str
    name: str
    pid: int | str
    tid: int | str
    ts: int | Decimal
    cat: str
    dur: int | Decimal
    id: int
    bp: str
    s: str
    args: dict[str, JsonValue]


@dataclasses.dataclass
class ChromeTrace:
    """A Chrome trace: its events, and every other member of the file by key.

    Example::

        >>> from decimal import Decimal

        >>> # A trace of one op that ended at 900 ns.
        >>> trace = ChromeTrace(
        ...     events=[
        ...         {
        ...             "ph": "X",
        ...             "cat": "cpu_op",
        ...             "name": "aten::add",
        ...             "pid": 4242,
        ...             "tid": 4242,
        ...             "ts": Decimal("0.100"),
        ...             "dur": Decimal("0.040"),
        ...             "args": {"Sequence number": 7},
        ...         },
        ...         {
        ...             "ph": "i",
        ...             "s": "g",
        ...             "name": "Record Window End",
        ...             "pid": "",
        ...             "tid": "",
        ...             "ts": Decimal("0.900"),
        ...         },
        ...     ],
        ...     members={
        ...         "schemaVersion": 1,
        ...         "deviceProperties": [],
        ...         "record_shapes": 1,
        ...         "displayTimeUnit": "ms",
        ...         "baseTimeNanoseconds": 0,
        ...         "traceName": "trace.json",
        ...     },
        ... )
    """

    events: list[TraceEvent]
    members: dict[str, JsonValue]


def load_chrome_trace(path: str) -> ChromeTrace:
    """Reads the Chrome trace at ``path``.

    A time is written in microseconds with three decimals. As a float, two
    times a nanosecond apart could become the same number, so a number with a
    fraction is read as a ``Decimal``.
    """
    with open(path) as file:
        members: dict[str, JsonValue] = json.load(file, parse_float=Decimal)

    return ChromeTrace(cast("list[TraceEvent]", members.pop("traceEvents")), members)


@dataclasses.dataclass(frozen=True)
class ExpectedDifference:
    """A way in which the new trace differs from the old one that is not a bug.

    ``remove`` edits a trace so that the difference is gone, and returns how
    many events it changed. It is run on the traces that ``sides`` names.

    Example::

        >>> # Only the old trace says of an allocation that it never finished.
        >>> finished = ExpectedDifference(
        ...     name="instant-event-finished",
        ...     reason="Kineto never sets the end of an instant event.",
        ...     remove=_drop_finished_arg_of_instant_events,
        ...     sides=("old",),
        ... )

        >>> # It is taken out of a trace before the traces are compared.
        >>> old = ChromeTrace(
        ...     events=[
        ...         {
        ...             "ph": "i",
        ...             "name": "[memory]",
        ...             "args": {"Bytes": 16, "finished": False},
        ...         },
        ...     ],
        ...     members={},
        ... )
        >>> finished.remove(old)
        1
        >>> old.events[0]["args"]
        {'Bytes': 16}
    """

    name: str
    reason: str
    remove: Callable[[ChromeTrace], int]
    sides: tuple[Side, ...] = ("old", "new")


def _drop_duration_of_never_ended_ops(trace: ChromeTrace) -> int:
    """Removes "dur" from every complete ("X") event whose args say
    ``"finished": false``. Returns how many events had one."""
    changed = 0

    for event in trace.events:
        if (
            event["ph"] == "X"
            and event.get("args", {}).get("finished") is False
            and "dur" in event
        ):
            del event["dur"]
            changed += 1

    return changed


def _drop_finished_arg_of_instant_events(trace: ChromeTrace) -> int:
    """Removes the arg ``"finished": false`` from every instant ("i") event.
    Returns how many events had it."""
    changed = 0

    for event in trace.events:
        if event["ph"] == "i" and event.get("args", {}).get("finished") is False:
            del event["args"]["finished"]
            changed += 1

    return changed


def _drop_ev_idx_arg_of_events(trace: ChromeTrace) -> int:
    """Removes the arg "Ev Idx" from every event. Returns how many events had
    it."""
    changed = 0

    for event in trace.events:
        if "Ev Idx" in event.get("args", {}):
            del event["args"]["Ev Idx"]
            changed += 1

    return changed


def _drop_metadata_events_of_overhead_process(trace: ChromeTrace) -> int:
    """Removes the metadata ("M") events of the overhead process, pid -1.
    Returns how many events that were."""
    kept = [
        event
        for event in trace.events
        if not (event["ph"] == "M" and event["pid"] == -1)
    ]
    changed = len(trace.events) - len(kept)
    trace.events = kept

    return changed


EXPECTED_DIFFERENCES: tuple[ExpectedDifference, ...] = (
    ExpectedDifference(
        "never-ended-op-duration",
        "Kineto extends an op that never ended to the window end; PyTorch does not.",
        _drop_duration_of_never_ended_ops,
    ),
    ExpectedDifference(
        "instant-event-finished",
        "Kineto never sets an instant event's end time, so it marks each unfinished.",
        _drop_finished_arg_of_instant_events,
        sides=("old",),
    ),
    ExpectedDifference(
        "ev-idx",
        "The tag only exists to find CPU events again after their trip through Kineto.",
        _drop_ev_idx_arg_of_events,
        sides=("old",),
    ),
    ExpectedDifference(
        "overhead-process-row",
        "Kineto's buffered logger drops the name of the overhead process (pid -1); "
        "its streaming logger, used for on-demand traces, writes it.",
        _drop_metadata_events_of_overhead_process,
        sides=("new",),
    ),
)


def remove_expected_differences(
    trace: ChromeTrace,
    side: Side,
    expected: Sequence[ExpectedDifference],
) -> dict[str, int]:
    """Edits the old or the new trace of a profile, as ``side`` says, so that
    the expected differences are gone.

    Returns how many events each expected difference of that side changed, by
    its name.
    """
    return {
        difference.name: difference.remove(trace)
        for difference in expected
        if side in difference.sides
    }


def _to_json_with_sorted_keys(value: JsonValue | TraceEvent) -> str:
    """Returns ``value`` as JSON text in which the keys of every object are in
    order and a number with a fraction has the digits its file has. Two values
    are the same JSON exactly if this text is the same."""
    if isinstance(value, dict):
        members = sorted(cast("dict[str, JsonValue]", value).items())

        return (
            "{"
            + ", ".join(
                f"{json.dumps(key)}: {_to_json_with_sorted_keys(member)}"
                for key, member in members
            )
            + "}"
        )

    if isinstance(value, list):
        return "[" + ", ".join(map(_to_json_with_sorted_keys, value)) + "]"

    return str(value) if isinstance(value, Decimal) else json.dumps(value)


def _list_events_as_json_in_start_order(trace: ChromeTrace) -> list[str]:
    """Returns every event of ``trace`` as JSON text with sorted keys, ordered
    by start and then by that text. Two traces with the same events give the
    same list, whatever order their files have the events in."""
    return [
        text
        for _, text in sorted(
            (event["ts"], _to_json_with_sorted_keys(event)) for event in trace.events
        )
    ]


def _flatten_json_object_to_text_by_key(
    members: dict[str, JsonValue], prefix: str = ""
) -> dict[str, str]:
    """Returns the JSON text of every value of an object by its key. The
    members of an object under a key are listed on their own, as "key.member",
    so that two events can be compared arg by arg."""
    flat = {}

    for key, value in members.items():
        if isinstance(value, dict):
            flat.update(_flatten_json_object_to_text_by_key(value, f"{prefix}{key}."))
        else:
            flat[prefix + key] = _to_json_with_sorted_keys(value)

    return flat


def _describe_how_events_differ(old_event: str, new_event: str) -> str:
    """Says in which keys two events, given as JSON text, differ: one line per
    key with both values. A key that only one event has is absent in the
    other."""
    old = _flatten_json_object_to_text_by_key(json.loads(old_event))
    new = _flatten_json_object_to_text_by_key(json.loads(new_event))

    return "\n".join(
        f"{key}: {old.get(key, 'absent')} in the old one, {new.get(key, 'absent')} in the new one"
        for key in sorted(old.keys() | new.keys())
        if old.get(key) != new.get(key)
    )


def assert_chrome_traces_equal(
    old: ChromeTrace,
    new: ChromeTrace,
    expected: Sequence[ExpectedDifference] = (),
) -> None:
    """Raises ``AssertionError`` unless ``new`` is the trace ``old`` apart from
    the ``expected`` differences.

    ``old`` and ``new`` are the old and the new trace of one profile; neither
    is changed. Two events are the same if they are the same JSON, whatever
    the order of their keys; the order of the events in a file does not count.
    The error shows the first pair of events that differ, in start order, says
    in which keys they differ, and how many pairs do.
    """
    old, new = copy.deepcopy(old), copy.deepcopy(new)

    remove_expected_differences(old, "old", expected)
    remove_expected_differences(new, "new", expected)

    old_members = _to_json_with_sorted_keys(old.members)
    new_members = _to_json_with_sorted_keys(new.members)

    if old_members != new_members:
        raise AssertionError(
            f"the traces differ outside their events:\nold: {old_members}\nnew: {new_members}"
        )

    differing = [
        (old_event, new_event)
        for old_event, new_event in itertools.zip_longest(
            _list_events_as_json_in_start_order(old),
            _list_events_as_json_in_start_order(new),
        )
        if old_event != new_event
    ]

    if differing:
        old_event, new_event = differing[0]

        raise AssertionError(
            f"{len(differing)} events differ; the old trace has {len(old.events)} "
            f"events, the new one {len(new.events)}. The first:\n"
            f"old: {old_event}\nnew: {new_event}\n"
            + _describe_how_events_differ(old_event or "{}", new_event or "{}")
        )


# A ``FunctionEvent`` or ``FunctionEventAvg`` as what is compared of it, by
# name.
FunctionEventRecord: TypeAlias = dict[str, object]

# The attributes of a ``FunctionEvent`` that are compared as they are.
_COMPARED_FUNCTION_EVENT_ATTRIBUTES = (
    "name",
    "overload_name",
    "trace_name",
    "device_type",
    "device_index",
    "device_resource_id",
    "use_device",
    "thread",
    "fwd_thread",
    "id",
    "node_id",
    "external_id",
    "linked_correlation_id",
    "sequence_nr",
    "scope",
    "is_async",
    "is_remote",
    "is_legacy",
    "is_user_annotation",
    "is_python_function",
    "activity_type",
    "flow_id",
    "flow_type",
    "flow_start",
    "input_shapes",
    "structured_input_shapes",
    "structured_input_strides",
    "input_dtypes",
    "concrete_inputs",
    "kwinputs",
    "stack",
    "flops",
    "count",
    "cpu_memory_usage",
    "device_memory_usage",
    "self_cpu_memory_usage",
    "self_device_memory_usage",
    "metadata",
    "python_id",
    "python_parent_id",
    "python_module_id",
)

# The attributes of a ``FunctionEventAvg`` that are compared as they are.
_COMPARED_AVERAGE_ATTRIBUTES = (
    "key",
    "count",
    "node_id",
    "device_type",
    "use_device",
    "overload_name",
    "input_shapes",
    "stack",
    "scope",
    "is_async",
    "is_remote",
    "is_legacy",
    "is_user_annotation",
    "flops",
    "cpu_memory_usage",
    "device_memory_usage",
    "self_cpu_memory_usage",
    "self_device_memory_usage",
)

# The attributes of both that are times in microseconds: sums of floats,
# compared rounded to whole nanoseconds.
_COMPARED_TIME_ATTRIBUTES = (
    "cpu_time_total",
    "self_cpu_time_total",
    "device_time_total",
    "self_device_time_total",
)


def _build_record_from_function_event(event: FunctionEvent) -> FunctionEventRecord:
    """Builds the record of one event of ``events()``.

    Its attributes by name, its times, start and end in whole nanoseconds,
    its kernels, and its parent and its children as (name, start) pairs. An
    attribute that the event lacks is None.
    """
    record: FunctionEventRecord = {
        name: getattr(event, name, None) for name in _COMPARED_FUNCTION_EVENT_ATTRIBUTES
    }

    for name in _COMPARED_TIME_ATTRIBUTES:
        record[f"{name}_ns"] = round(getattr(event, name) * 1000)

    record["start_ns"] = round(event.time_range.start * 1000)
    record["end_ns"] = round(event.time_range.end * 1000)

    record["kernels"] = [
        (kernel.name, kernel.device, round(kernel.duration * 1000))
        for kernel in event.kernels
    ]

    parent = event.cpu_parent
    record["cpu_parent"] = (
        (parent.name, round(parent.time_range.start * 1000)) if parent else None
    )

    record["cpu_children"] = [
        (child.name, round(child.time_range.start * 1000))
        for child in event.cpu_children
    ]

    return record


def _build_record_from_average(average: FunctionEventAvg) -> FunctionEventRecord:
    """Builds the record of one entry of ``key_averages()``: its attributes by
    name and its times in whole nanoseconds. An attribute that the entry lacks
    is None."""
    record: FunctionEventRecord = {
        name: getattr(average, name, None) for name in _COMPARED_AVERAGE_ATTRIBUTES
    }

    for name in _COMPARED_TIME_ATTRIBUTES:
        record[f"{name}_ns"] = round(getattr(average, name) * 1000)

    return record


def _assert_records_equal(
    old: Sequence[FunctionEventRecord], new: Sequence[FunctionEventRecord], what: str
) -> None:
    """Raises ``AssertionError`` unless the two lists hold equal records in the
    same order.

    ``what`` names the records in the error. The error shows the first pair
    that differs, by the keys whose values differ, and says how many pairs do.
    """
    differing = [
        (old_record, new_record)
        for old_record, new_record in itertools.zip_longest(old, new, fillvalue={})
        if old_record != new_record
    ]

    if differing:
        old_record, new_record = differing[0]
        keys = sorted(
            key
            for key in old_record.keys() | new_record.keys()
            if key not in old_record
            or key not in new_record
            or old_record[key] != new_record[key]
        )
        old_shown = {key: old_record.get(key) for key in keys}
        new_shown = {key: new_record.get(key) for key in keys}

        raise AssertionError(
            f"{len(differing)} {what} differ; there are {len(old)} old ones and "
            f"{len(new)} new ones. The first:\nold: {old_shown}\nnew: {new_shown}"
        )


def assert_function_events_equal(
    old: Sequence[FunctionEvent], new: Sequence[FunctionEvent]
) -> None:
    """Raises ``AssertionError`` unless ``new`` holds the events of ``old``, in
    the same order.

    ``old`` and ``new`` are two ``events()`` results of one profile. An event
    is compared by its attributes, its times in whole nanoseconds, its
    kernels, its parent and its children.
    """
    _assert_records_equal(
        [_build_record_from_function_event(event) for event in old],
        [_build_record_from_function_event(event) for event in new],
        "events",
    )


def assert_key_averages_equal(
    old: Sequence[FunctionEventAvg], new: Sequence[FunctionEventAvg]
) -> None:
    """Raises ``AssertionError`` unless ``new`` holds the averages of ``old``,
    in any order.

    ``old`` and ``new`` are two ``key_averages()`` results of one profile.
    """

    def get_sort_key_of_record(record: FunctionEventRecord) -> tuple[str, str, str]:
        """A key that puts the averages in the same order whatever order they
        come in: by what they average, then by the whole record as text."""
        return (
            str(record["key"]),
            str(record["device_type"]),
            json.dumps(record, sort_keys=True, default=str),
        )

    _assert_records_equal(
        sorted(map(_build_record_from_average, old), key=get_sort_key_of_record),
        sorted(map(_build_record_from_average, new), key=get_sort_key_of_record),
        "averages",
    )
