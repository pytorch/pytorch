from __future__ import annotations

from typing import Self

import torch


__all__ = [
    "Event",
]


class Event(torch._C.Event):
    r"""Wrapper around an MPS event.

    MPS events are synchronization markers that can be used to monitor the
    device's progress, to accurately measure timing, and to synchronize MPS streams.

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
        r"""Returns the time elapsed in milliseconds after the event was
        recorded and before the end_event was recorded.
        """
        return super().elapsed_time(end_event)

    def __repr__(self) -> str:
        if self.event_id:
            return f"<torch.mps.Event {self.event_id}>"
        else:
            return "<torch.mps.Event uninitialized>"
