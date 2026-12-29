from __future__ import annotations

from typing import Self

import torch


__all__ = [
    "Event",
]


class Event(torch._C.Event):
    r"""Wrapper around an MPS event.

    MPS events can monitor device progress, measure elapsed time, and synchronize
    MPS streams. With ``enable_timing=True``, each :meth:`record` inserts a small
    GPU memory fill and synchronization barriers into the stream.

    Args:
        enable_timing (bool, optional): indicates if the event should measure time
            (default: ``False``)
    """

    def __new__(cls, enable_timing: bool = False) -> Self:
        return super().__new__(cls, device="mps", enable_timing=enable_timing)

    def record(self, stream: torch.Stream | None = None) -> None:
        r"""Records the event in a given stream.

        Args:
            stream (torch.mps.Stream, torch.Stream, optional): Uses ``torch.mps.current_stream()`` if no stream is specified.
        """
        super().record(stream)

    def wait(self, stream: torch.Stream | None = None) -> None:
        r"""Makes all future work submitted to the given stream wait for this event.

        Args:
            stream (torch.mps.Stream, torch.Stream, optional): Uses ``torch.mps.current_stream()`` if no stream is specified.
        """
        super().wait(stream)

    def query(self) -> bool:
        r"""Returns True if all work currently captured by event has completed."""
        return super().query()

    def synchronize(self) -> None:
        r"""Waits until the completion of all work currently captured in this event.
        This prevents the CPU thread from proceeding until the event completes.
        """
        super().synchronize()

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
        return super().elapsed_time(end_event)

    def __repr__(self) -> str:
        if self.event_id:
            return f"<torch.mps.Event {self.event_id}>"
        else:
            return "<torch.mps.Event uninitialized>"
