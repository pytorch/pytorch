# mypy: allow-untyped-defs
"""The door of the compiled functions while a trial settles
(torch/vm/_trial.py).

Why. A trial that settles lowers a region again and runs it on kept
entries. Two things of it reach other threads. What lowers a graph traces
it (``make_fx``), and torch.fx's trace puts wrappers of its own in the
place of ``torch.nn.Module.__call__`` and ``__getattr__`` for the whole
process while it runs: a compiled function that another thread calls
meanwhile runs those wrappers, code that no call of it ran before, and the
executor gives its region up. And a form that is bound to memory the
region writes is replayed in that memory (torch/vm/_inplace.py): for the
length of a replay the program's own tensors hold an entry's state.

Given: ``running``, torch.vm's list of the calls of compiled functions in
flight in the process (``_Program.run`` puts its entry in before anything
of the call runs and takes it out when the call leaves).

Guarantees:
- Between ``shut`` and ``open`` no call of a compiled function BEGINS on
  another thread: it waits in ``wait`` and begins when the door opens. A
  call made inside a compiled function's call (a compiled function that
  calls a compiled function) is part of a call in flight and is never
  held: ``_Program.run`` asks ``wait`` only for a thread's outermost call.
  When each call began to wait is on the ``Door``; ``open`` leaves there
  how long each waited.
- ``shut`` returns None only once no call of a compiled function is in
  flight; one that does not leave within ``limit`` seconds makes it
  return the sentence.
- THE DOOR CANNOT STAY SHUT. The caller makes the ``Door`` first and
  hands it to ``shut`` inside a ``try`` whose ``finally`` is ``open``:
  whatever is raised while ``shut`` waits or the settle runs (an
  interrupt from a signal handler, a ``SystemExit``, any exception), the
  door is open behind it and ``settling`` is None. An exception raised
  inside ``open`` itself is answered by ``open`` once more
  (torch/vm/_trial.py ``_settle``); what is not covered is a second
  exception raised inside that second one. ``open`` of a door that was
  never shut does nothing to another's. A call that waits looks
  again every ``POLL`` seconds and goes on by itself once its door is no
  longer the one that is shut or the thread that shut it is gone.
- A call made by the thread that shut the door (a pass that calls a
  compiled function, a signal handler) begins at once, unless an entry's
  state is in the program's memory (``Door.in_place``): then it raises.

May not assume: anything about code that is no call of a compiled function
(eager code of another thread reads and writes what it likes); that a
waiting call is the next to run when the door opens.

Costs: a call that finds no door pays one read of ``settling``. What runs
while the door is shut (a judge, a pass, a kernel) must not wait for a
lock that a thread waiting at the door holds.
"""

import threading
import time
from typing import Any


class Door:
    __slots__ = ("in_place", "opened", "owner", "since", "thread", "waits")

    def __init__(self) -> None:
        self.owner = threading.get_ident()
        self.thread = threading.current_thread()
        self.opened = threading.Event()
        # An entry's state is in memory of the program's.
        self.in_place = False
        # When each call of another thread began to wait, and, once the
        # door is open, the nanoseconds each waited.
        self.since: list[int] = []
        self.waits: list[int] = []


# The door that is shut, or None: read by every call of a compiled function.
settling: Door | None = None
# Who shuts: ``setdefault`` is one step under the interpreter's lock, so of
# two threads that find no door shut one takes it. (No lock is made.)
_taken: dict[str, Door] = {}
# How often a waiting call looks whether its door still stands.
POLL = 0.05


def shut(door: Door, running: list[Any], limit: float) -> str | None:
    """Shuts ``door`` for the calling thread, which made it and is in no
    call of a compiled function itself, and waits until none is in flight.
    None, or why the door is not shut. FOR A ``try`` WHOSE ``finally`` IS
    ``open(door)``: an exception raised in here leaves ``door`` shut."""
    global settling
    if _taken.setdefault("door", door) is not door:
        return "another trial is settling on another thread: ask again when it has"
    settling = door
    until = time.monotonic() + limit
    while running:
        if time.monotonic() > until:
            open(door)
            return f"a call of a compiled function on another thread did not return within {limit:g} s, and a trial settles between calls: ask again"
        time.sleep(0.0002)
    return None


def open(door: Door) -> None:
    """Opens ``door`` if it is the one that is shut; the calls that wait
    at it go on either way. May be made twice: a caller whose first
    ``open`` was ended by an exception (an interrupt is taken where a call
    begins or returns, in here too) makes it again."""
    global settling
    try:
        if settling is door:
            settling = None
        if _taken.get("door") is door:
            del _taken["door"]
        now = time.perf_counter_ns()
        door.waits = [now - began for began in door.since]
    finally:
        door.opened.set()


def _stands(door: Door) -> bool:
    return settling is door and door.thread.is_alive()


def wait(running: list[Any], mine: Any) -> None:
    """For a thread's outermost call that found a door shut, with ``mine``
    in ``running``: returns when the call may begin, with ``mine`` in
    ``running``."""
    door = settling
    while door is not None:
        if door.owner == threading.get_ident():
            if door.in_place:
                raise RuntimeError(
                    "a compiled function was called on the thread that is settling a trial while a replay had an entry's state in the program's memory: a trial's passes and kernels call no compiled function"
                )
            return
        running.remove(mine)
        try:
            door.since.append(time.perf_counter_ns())
            while not door.opened.wait(POLL) and _stands(door):
                pass
        finally:
            running.append(mine)
        door = settling
        if door is not None and not _stands(door):
            # Its thread ended without opening it.
            open(door)
            door = settling
