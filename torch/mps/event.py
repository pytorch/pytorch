from __future__ import annotations

from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from .streams import Stream


__all__ = [
    "Event",
]


class Event:
    r"""Wrapper around an MPS event.

    MPS events can monitor device progress, measure elapsed time, and synchronize
    MPS streams. With ``enable_timing=True``, each :meth:`record` inserts a small
    GPU memory fill and synchronization barriers into the stream.

    Args:
        enable_timing (bool, optional): indicates if the event should measure time
            (default: ``False``)
    """

    def __init__(self, enable_timing: bool = False) -> None:
        self.__eventId = torch._C._mps_acquireEvent(enable_timing)

    def __del__(self) -> None:
        # checks if torch._C is already destroyed
        if hasattr(torch._C, "_mps_releaseEvent") and self.__eventId > 0:
            torch._C._mps_releaseEvent(self.__eventId)

    def record(self, stream: Stream | None = None) -> None:
        r"""Records the event in a given stream.

        Args:
            stream (torch.mps.Stream, torch.Stream, optional): Uses ``torch.mps.current_stream()`` if no stream is specified.
        """
        if stream is None:
            stream = torch.mps.current_stream()
        elif stream.device.type != "mps":
            raise RuntimeError(f"expected an MPS stream, but got {stream.device.type}")
        torch._C._mps_recordEvent(self.__eventId, stream.stream_id)

    def wait(self, stream: Stream | None = None) -> None:
        r"""Makes all future work submitted to the given stream wait for this event.

        Args:
            stream (torch.mps.Stream, torch.Stream, optional): Uses ``torch.mps.current_stream()`` if no stream is specified.
        """
        if stream is None:
            stream = torch.mps.current_stream()
        elif stream.device.type != "mps":
            raise RuntimeError(f"expected an MPS stream, but got {stream.device.type}")
        torch._C._mps_waitForEvent(self.__eventId, stream.stream_id)

    def query(self) -> bool:
        r"""Returns True if all work currently captured by event has completed."""
        return torch._C._mps_queryEvent(self.__eventId)

    def synchronize(self) -> None:
        r"""Waits until the completion of all work currently captured in this event.
        This prevents the CPU thread from proceeding until the event completes.
        """
        torch._C._mps_synchronizeEvent(self.__eventId)

    def elapsed_time(self, end_event: Event) -> float:
        r"""Returns the elapsed time in milliseconds between this event and ``end_event``.

        If MPS cannot encode a timing marker, the event still supports
        synchronization, but this method raises :class:`RuntimeError`.

        .. note::
            Recording timing events adds GPU work that can dominate short intervals.
            After warming up, run the workload several times between two events and
            divide the elapsed time by the iteration count. This estimates average
            time per iteration, not isolated kernel latency.
        """
        return torch._C._mps_elapsedTimeOfEvents(self.__eventId, end_event.__eventId)
