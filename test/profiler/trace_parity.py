"""Checks that the profiler's new output is its old output.

A profile is written as a Chrome trace twice: by Kineto's C++ writer, the old
path, and by the Python writer, the new path. The two traces must be equal
apart from the ``EXPECTED_DIFFERENCES``. The same holds for ``events()`` and
``key_averages()``, built from Kineto's events and built from the records.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
from decimal import Decimal
from typing import cast, TYPE_CHECKING, TypeAlias, Union
from typing_extensions import TypedDict


if TYPE_CHECKING:
    from collections.abc import Sequence


# What ``load_chrome_trace`` makes of JSON text. A number with a fraction or
# an exponent is a ``Decimal``, so that it stays the number the file has.
JsonValue: TypeAlias = Union[  # noqa: UP007
    int, Decimal, bool, str, list["JsonValue"], dict[str, "JsonValue"], None
]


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
    """A way in which the new trace differs from the old one that is not a bug."""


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
