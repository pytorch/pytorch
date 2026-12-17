# Owner(s): ["oncall: profiler"]

from __future__ import annotations

import json
import os
import tempfile
from typing import TypeAlias

from trace_parity import assert_chrome_traces_equal, ChromeTrace, load_chrome_trace

from torch.testing._internal.common_utils import (
    HardwareClassification,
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


def _load_chrome_trace_from_dict(trace: dict[str, object]) -> ChromeTrace:
    """Writes ``trace`` to a file as JSON and reads that file as
    ``load_chrome_trace`` reads a trace."""
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "trace.json")

        with open(path, "w") as file:
            json.dump(trace, file)

        return load_chrome_trace(path)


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


if __name__ == "__main__":
    run_tests()
