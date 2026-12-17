# Owner(s): ["oncall: profiler"]

from __future__ import annotations

import copy
import json
import os
import tempfile
from typing import TypeAlias

from trace_parity import (
    assert_chrome_traces_equal,
    assert_function_events_equal,
    assert_key_averages_equal,
    ChromeTrace,
    EXPECTED_DIFFERENCES,
    load_chrome_trace,
)

import torch
from torch.profiler import profile, ProfilerActivity, record_function
from torch.testing._internal.common_utils import (
    HardwareClassification,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
    TestCase,
)


# An event of a Chrome trace before it is written: its JSON object as a dict.
_Event: TypeAlias = dict[str, object]


# The events of ``_SMALL_TRACE``. Times are in microseconds.
# fmt: off
_THREAD_NAME: _Event = {"ph": "M", "name": "thread_name", "pid": 1, "tid": 2, "ts": 90, "args": {"name": "thread 2"}}
_OP: _Event = {"ph": "X", "cat": "cpu_op", "name": "aten::add", "pid": 1, "tid": 2, "ts": 100.0, "dur": 5.0, "args": {"External id": 7, "Sequence number": 1}}
_KERNEL: _Event = {"ph": "X", "cat": "kernel", "name": "add_kernel", "pid": 0, "tid": 7, "ts": 102.5, "dur": 1.25, "args": {"External id": 7, "correlation": 11}}
_FLOW_START: _Event = {"ph": "s", "id": 11, "pid": 1, "tid": 2, "ts": 101.0, "cat": "ac2g", "name": "ac2g"}
_FLOW_END: _Event = {"ph": "f", "id": 11, "pid": 0, "tid": 7, "ts": 102.5, "cat": "ac2g", "name": "ac2g", "bp": "e"}
_WINDOW_END: _Event = {"ph": "i", "s": "g", "name": "Record Window End", "pid": "", "tid": "", "ts": 200.0}
# fmt: on

_SMALL_TRACE_EVENTS = [_THREAD_NAME, _OP, _KERNEL, _FLOW_START, _FLOW_END, _WINDOW_END]

# A small Chrome trace as the profiler writes one: the name of a thread, an op
# on it, the kernel that the op launched, the flow from the op to the kernel,
# and the instant that ends the window.
_SMALL_TRACE: dict[str, object] = {
    "schemaVersion": 1,
    "displayTimeUnit": "ms",
    "baseTimeNanoseconds": 1700000000000000000,
    "traceEvents": _SMALL_TRACE_EVENTS,
    "traceName": "trace.json",
}

# Each pair is an event of ``_SMALL_TRACE`` and the events that take its place
# to make a trace that differs from it.
_DIFFERENCES: dict[str, tuple[_Event, list[_Event]]] = {
    "name": (_OP, [{**_OP, "name": "aten::sub"}]),
    "start_one_nanosecond_later": (_OP, [{**_OP, "ts": 100.001}]),
    "no_duration": (_KERNEL, [{k: v for k, v in _KERNEL.items() if k != "dur"}]),
    "arg_value": (
        _KERNEL,
        [{**_KERNEL, "args": {"External id": 7, "correlation": 12}}],
    ),
    "arg_true_for_one": (
        _OP,
        [{**_OP, "args": {"External id": 7, "Sequence number": True}}],
    ),
    "number_with_other_digits": (
        _KERNEL,
        [{**_KERNEL, "args": {"External id": 7, "correlation": 11.0}}],
    ),
    "event_missing": (_THREAD_NAME, []),
    "event_twice": (_THREAD_NAME, [_THREAD_NAME, _THREAD_NAME]),
}

# An allocation, which the profiler writes as an instant event.
_ALLOCATION: _Event = {"ph": "i", "s": "t", "name": "[memory]", "pid": 1, "tid": 2, "ts": 103.0, "args": {"Bytes": 16}}  # fmt: skip

# For each expected difference, by name: an event of ``_SMALL_TRACE``, and the
# events that take its place in the old trace and in the new trace to make a
# pair of traces that differ in that way.
_PAIRS_WITH_AN_EXPECTED_DIFFERENCE: dict[
    str, tuple[_Event, list[_Event], list[_Event]]
] = {
    "never-ended-op-duration": (
        _OP,
        [{**_OP, "dur": 100.0, "args": {"External id": 7, "finished": False}}],
        [{**_OP, "dur": 5.0, "args": {"External id": 7, "finished": False}}],
    ),
    "instant-event-finished": (
        _WINDOW_END,
        [_WINDOW_END, {**_ALLOCATION, "args": {"Bytes": 16, "finished": False}}],
        [_WINDOW_END, _ALLOCATION],
    ),
    "ev-idx": (
        _OP,
        [{**_OP, "args": {"External id": 7, "Sequence number": 1, "Ev Idx": 0}}],
        [_OP],
    ),
    "overhead-process-row": (
        _THREAD_NAME,
        [_THREAD_NAME],
        [_THREAD_NAME, {**_THREAD_NAME, "pid": -1}],
    ),
}


def _load_chrome_trace_from_dict(trace: dict[str, object]) -> ChromeTrace:
    """Writes ``trace`` to a file as JSON and reads that file as
    ``load_chrome_trace`` reads a trace."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "trace.json")

        with open(path, "w") as file:
            json.dump(trace, file)

        return load_chrome_trace(path)


def _load_small_trace_with_event_replaced(
    replaced: _Event, by: list[_Event]
) -> ChromeTrace:
    """Loads ``_SMALL_TRACE`` with the events ``by`` in the place of its event
    ``replaced``."""
    events = [
        event
        for original in _SMALL_TRACE_EVENTS
        for event in (by if original is replaced else [original])
    ]

    return _load_chrome_trace_from_dict({**_SMALL_TRACE, "traceEvents": events})


class TestChromeTraceComparison(TestCase):
    """Tests ``load_chrome_trace`` and ``assert_chrome_traces_equal`` on a
    hand-written trace."""

    hw_classification = HardwareClassification.GENERIC

    def test_trace_equals_itself_with_its_events_in_reverse_order(self) -> None:
        reversed_events = _SMALL_TRACE_EVENTS[::-1]

        assert_chrome_traces_equal(
            _load_chrome_trace_from_dict(_SMALL_TRACE),
            _load_chrome_trace_from_dict(
                {**_SMALL_TRACE, "traceEvents": reversed_events}
            ),
        )

    def test_order_of_the_keys_of_an_event_and_of_its_args_does_not_count(self) -> None:
        kernel = dict(reversed(_KERNEL.items()))
        kernel["args"] = {"correlation": 11, "External id": 7}

        assert_chrome_traces_equal(
            _load_chrome_trace_from_dict(_SMALL_TRACE),
            _load_small_trace_with_event_replaced(_KERNEL, [kernel]),
        )

    @parametrize("change", sorted(_DIFFERENCES))
    def test_difference_raises(self, change: str) -> None:
        with self.assertRaises(AssertionError):
            assert_chrome_traces_equal(
                _load_chrome_trace_from_dict(_SMALL_TRACE),
                _load_small_trace_with_event_replaced(*_DIFFERENCES[change]),
            )

    def test_difference_outside_the_events_raises(self) -> None:
        with self.assertRaisesRegex(AssertionError, "differ outside their events"):
            assert_chrome_traces_equal(
                _load_chrome_trace_from_dict(_SMALL_TRACE),
                _load_chrome_trace_from_dict({**_SMALL_TRACE, "displayTimeUnit": "ns"}),
            )

    def test_error_shows_the_first_differing_pair_how_it_differs_and_the_count(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            AssertionError,
            r"(?s)1 events differ; the old trace has 6 events, the new one 6\. "
            r'The first:\nold: .*"aten::add".*\nnew: .*"aten::sub".*\n'
            r'name: "aten::add" in the old one, "aten::sub" in the new one$',
        ):
            assert_chrome_traces_equal(
                _load_chrome_trace_from_dict(_SMALL_TRACE),
                _load_small_trace_with_event_replaced(*_DIFFERENCES["name"]),
            )

    @parametrize("name", [difference.name for difference in EXPECTED_DIFFERENCES])
    def test_expected_difference_is_no_difference_only_while_it_is_listed(
        self, name: str
    ) -> None:
        replaced, in_old, in_new = _PAIRS_WITH_AN_EXPECTED_DIFFERENCE[name]
        old = _load_small_trace_with_event_replaced(replaced, in_old)
        new = _load_small_trace_with_event_replaced(replaced, in_new)

        assert_chrome_traces_equal(old, new, EXPECTED_DIFFERENCES)

        with self.assertRaises(AssertionError):
            assert_chrome_traces_equal(
                old, new, [d for d in EXPECTED_DIFFERENCES if d.name != name]
            )


instantiate_parametrized_tests(TestChromeTraceComparison)


class TestEventComparison(TestCase):
    """Tests ``assert_function_events_equal`` and ``assert_key_averages_equal``
    on a CPU profile."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()

        with profile(activities=[ProfilerActivity.CPU]) as prof:
            with record_function("region"):
                torch.ones(4).add(1).mul(2)

        self.cpu_profile = prof

    def test_events_equal_themselves_and_not_a_changed_reordered_or_shorter_list(
        self,
    ) -> None:
        events = self.cpu_profile.events()

        assert_function_events_equal(events, events)

        changed = copy.deepcopy(events)
        next(event for event in changed if event.name == "aten::add").thread += 1

        with self.assertRaisesRegex(AssertionError, r"(?s)1 events differ.*'thread'"):
            assert_function_events_equal(events, changed)

        with self.assertRaises(AssertionError):
            assert_function_events_equal(events, events[::-1])

        with self.assertRaises(AssertionError):
            assert_function_events_equal(
                events, [event for event in events if event.name != "aten::mul"]
            )

    def test_averages_equal_themselves_in_any_order_and_not_a_changed_or_shorter_list(
        self,
    ) -> None:
        averages = self.cpu_profile.key_averages()

        assert_key_averages_equal(averages, averages)
        assert_key_averages_equal(averages, averages[::-1])

        changed = copy.deepcopy(averages)
        next(average for average in changed if average.key == "aten::add").count += 1

        with self.assertRaisesRegex(AssertionError, r"(?s)averages differ.*'count'"):
            assert_key_averages_equal(averages, changed)

        with self.assertRaises(AssertionError):
            assert_key_averages_equal(
                averages, [average for average in averages if average.key != "region"]
            )


if __name__ == "__main__":
    run_tests()
