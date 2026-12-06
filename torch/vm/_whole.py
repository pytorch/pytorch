# mypy: allow-untyped-defs
"""torch.vm.whole: does a call come whole, and where not, by line.

    report = torch.vm.whole(fn, *args, **kwargs)
    print(report)                 # the listing: one entry per place
    report.whole                  # True: one region holds the call's operators
    torch.vm.whole(fn, x, strict=True)   # raises vm.NotWhole with the listing

The engine answers what it cannot hold with a cut and a fallback to the
interpreter, and says why in ``torch.vm.regions``. This turns that
around into a checker: the cuts of ONE call
are a list of errors, each with its file, its line, the engine's judgment
in the engine's words and what an author writes instead (the catalogue:
torch/vm/_whole_rewrites.py), and how much of the call is in regions is
three numbers. Nothing here judges: the judgments are the rows of
``torch.vm.regions``; what this module adds is a MEASUREMENT of one call
and the bookkeeping that ties its operators to those rows.

WHAT IT RUNS, in this order:

1. A program OF ITS OWN of ``fn`` on the VM (``torch.vm(fn,
   passes=passes)``; of a function from ``torch.vm``: of the function it
   was made of, under that function's pass list unless ``passes`` gives
   another), ``calls`` times (40: the default schedule traces regions in
   call 25 and leaves code without regions to CPython from call 35). A
   function from ``torch.vm`` that it is handed is NEVER CALLED: a look
   does not change what that function has learned, and says nothing of
   it (a note in every such report says so; where ``torch.vm.regions``
   has a place of that function that is no region, or one with every
   variant it may have, and the checker's program ran a region there,
   the report is NOT SEEN WHOLE).
2. ``fn`` once AS WRITTEN, on CPython, under a window of the engine's
   operator log and a dispatch mode that notes the Python stack of every
   operator: which line made which operator (``torch.vm``'s profile counts
   a call the same way), and under a line tool of ``sys.monitoring`` that
   notes which lines ran, on this thread and on every other.
3. Its program once more: THE MEASURED CALL. It runs under a window of
   the operator log (the program's ordinary run: no mode), and every
   region that runs writes a mark into the window in front of its graph
   and behind it (through ``Trace.timed``, the door kernel times use). The
   log is then the call in order: each operator either between the marks
   of a region run or not.

So ``fn`` is called ``calls`` + 2 times with the same arguments: what it
writes, draws or counts, it does that often. (Where the checker makes
more than one program, below: steps 1 and 2 once for each, so
``report.calls`` + ``report.programs`` times in all; one less for each
program whose calls of step 1 met a function from ``torch.vm`` of the
caller's own, which is thrown away there.)

A TRACE IN THE MEASURED CALL cannot be measured. The engine traces a
place by running it under a window of the operator log, and windows do
not nest: a trace it begins in the measured call finds the checker's
window, is given up, and the place is closed for good IN THE PROGRAM THAT
WAS CALLED. That program is the checker's own. It is thrown away and
another is made with ``AHEAD`` more calls in front, three programs at
most (``report.programs``; a note names the place and the call). Where
each of the three is traced in its measured call the checker raises
RuntimeError and says so: ``calls`` puts the measured call where the
schedule still traces, or the function does something new in every call.

THE FIGURES, each of the measured call:

- ``operators``: the records of the operator log, one per operator the
  program called (``F.linear`` is one, whatever its kernel runs below it:
  the unit of ``ops`` in ``torch.vm.regions``);
- ``in_regions``: those that ran between the marks of a region run;
  ``coverage`` is ``in_regions / operators`` (None with no operator);
- ``regions``: the region runs (a place that runs three times in a loop
  is three; a run under another region's run, of a call that a pass
  merged into a region, is part of the outer one);
- ``interpreter_entries``: how often the interpreter ran between the
  call's first and its last operator: the maximal runs of operators made
  as written, plus the pairs of region runs that follow one another with
  no such operator between them (something ended the first);
- ``whole``: ``regions == 1``, every operator in it, and nothing left
  unseen (below). Then there is nothing between the call's first and
  last operator but that one run. A call that runs no operator is not
  whole: there is nothing to hold.

WHAT A FIGURE CANNOT STAND BEHIND IS SAID, NOT COUNTED:

- NOT MEASURED (``report.measured`` is False; the measured call is not
  made and the listing has no figure): a trace function (a debugger,
  coverage.py), a profile function, a tool of ``sys.monitoring`` with
  events, or a state of the thread under which the engine enters no
  region (a dispatch mode, a torch function mode, a profiler: the
  engine's own word, ``torch._rust._not_neutral``). Under each of them
  no call has a region, whatever the program is, and none is made. Also
  a call that meets another function from ``torch.vm`` every time (one
  it makes anew).
- NOT SEEN WHOLE (``report.unseen``; ``whole`` is False and the head of
  the listing says whose the figures are: the calling thread's, or a
  program's of the checker's own where the function handed in has
  learned another thing, step 1): Python
  code ran on another thread while the call ran as written, on a thread
  the call started or in the program's own code. The operator log is the
  calling thread's: operators made on another thread are in no figure. A
  thread that was there before and ran library code alone is a note.
  The checker cannot tell a thread that does the call's work from one
  that does not: ANY thread of the process that runs a line of the
  caller's own Python while the call runs as written makes that look
  NOT SEEN WHOLE, and whether it runs a line in that time is chance (a
  heartbeat thread that sleeps a millisecond a turn: 1 look in 10,
  measured). In a process with such a thread ``strict=True`` is not
  steady: look where no other thread runs the program's code.
- A LOWERING in the pass list (``vm.lower_to``, ``vm.passes.Inductor``,
  ``vm.FAST``; ``report.lowered``): what a lowered region runs is not the
  program's operators (compiled code logs none, a graph module its own,
  and the engine copies what the region returns). Such a run has its
  marks, runs with the window paused between them, and holds the
  operators of its trace (``Trace.ops`` of them, named by the graph of
  the trace's operator log); the cross-check then compares runs alone.

THE ENTRIES, when the call is not whole: one per line where an operator of
the measured call ran as written (with the row of ``torch.vm.regions``
that covers the line: the engine's judgment; where the row names the
instruction that decides, a store or a read of a value, the entry is at
THAT line with every operator of the row; a block refused for a handler
is at its ``try`` or ``with``), and one per instruction the
engine says ends a region (its "not movable" rows, and blocks it refused)
at a line the call as written ran. Each has ``kind`` (the catalogue's key)
and ``rewrite``. The kinds of ``torch.vm._whole_rewrites.OWN`` are the
checker's own, for what it measured or read off the source and no row of
the engine's says:

- a line whose place is a region that was NOT ASKED in this call (no run,
  no miss), by what the place's row has: ``variants-used-up`` (it holds
  as many regions as it may, none for this call), ``module-object`` and
  ``region-lost`` (it ran in the calls in front and is not reached any
  more: a module object handed to ``torch.vm`` ran its regions on calls
  26 to 35 only while the engine did not look at its cold marks again;
  no other cause is known),
  ``region-not-entered`` (none of its regions ever ran);
- ``region-missed`` (its checks turned the call down: the judgment has
  the counts), ``outside-its-region`` (the region ran, and this operator
  was made outside its run);
- ``python-branch`` and ``python-try``: an ``if``, a ``match`` or a
  ``try`` of the source (read with ``ast``; the engine has no row for a
  statement that ends a block) at which two region runs meet, or next to
  which the call ran operators in blocks too small for a region that
  would be enough for one together, where no row of the engine's says
  what else ends a region there;
- ``between-regions`` (two region runs follow one another, no operator as
  written between them, and neither a row nor such a statement stands
  between their lines; in a loop: in its body);
- ``before-schedule`` and ``no-regions-pass`` (the measured call is in
  front of the program's schedule; the pass list makes no region);
- ``unreported`` (a line no row covers) and ``unplaced`` (an operator
  whose line is not known).

The rows of places are those of THIS look's program (of the traces it
made): a region of another program of the same function, or of another
function of that name and those lines, is no entry here.

WHAT ELSE THE INTERPRETER DECIDES AT is not an entry: a conditional
expression, ``and`` / ``or``, an ``assert`` and a ``with`` end a block
of the engine's as an ``if`` does, the engine has no row for them, and
whether one is the cause the checker does not measure. Where one stands
on a line of a ``too-small`` block or next to it, or between two region
runs that meet, the entry's judgment names the line and says that it
may be the cause (read off the source, in parentheses).

THE CROSS-CHECK, ``report.engine``: the same call by the engine's own
counters (``Trace.runs``, the executor's clock, ``Trace.ops``): the report
``agrees`` when the marks counted as many region runs as both counters and
the operators between the marks are the regions' ``ops``.

ONE LOOK AT A TIME: a look changes, while it runs, what is the
process's (the door of every program of ``torch.vm``, the marks of the
engine's traces); a look on another thread waits until this one is
done (for ever, where this one's call waits for that thread), and a
look from inside a call that is measured is an error.

WHAT IT CANNOT SEE:

- ONE call is measured, with the arguments of the calls in front of it. A
  region that another shape, value or object turns down is whole here.
- What a function from ``torch.vm`` that it is handed has LEARNED in its
  own calls (its variants, a region it lost): the report is of another
  program of the same function under the same pass list. What is read
  of it, before the look: the rows ``torch.vm.regions`` makes of the
  traces that no look made, by the function's name (another function of
  that name and those lines is among them; of a module object: none).
  A place of them that is refused, given up or has every variant it may
  have (``Regions.variants``), where the checker's program ran a region,
  makes the report NOT SEEN WHOLE: whether the function handed in runs a
  region in THIS call is not measured. Hand in the function as written
  for what the code alone comes to.
- The engine remembers a function by its code object. A program of a
  function that this process had on the VM before (also in an earlier
  look) starts from the plan the first one ended with and has no row for
  what led to it, and the listing is that plan's. (Measured: a ``with
  torch.no_grad():`` is one refused block with five operators in a first
  look; in a second its blocks are ``too-small`` and the calls of the
  ``with`` are rows of their own with no operator. The figures were the
  same.)
- The lines are those of the call AS WRITTEN (step 2), carried over to
  the measured call by the order of the operators' names. Where the two
  calls ran other operators the entries of the lines that differ have no
  file (``report.notes`` says how many).
- An instruction that ends a region and runs no operator (a ``print``, a
  store) is known by the engine's row alone. The row is listed where the
  call as written ran its line; the engine does not take a row back, and
  its rows of calls and stores are the process's, by qualname and lines
  without a file: a row of an earlier plan, or of an earlier function of
  that name and those lines, at a line that still runs is listed too
  (operators 0: "the engine's row: not measured in this call"). Where
  the engine had the row before this look began the listing says so
  (``Entry.earlier``): whose row it is cannot be told.
- What ends a region and has NO row is seen by its effect alone: an
  operator as written (``too-small`` with nothing beside it,
  ``outside-its-region``) or two region runs (``between-regions``). An
  ``if``, a ``match`` and a ``try`` are read off the source; a
  conditional expression, ``and`` / ``or``, an ``assert`` and a ``with``
  are named as what MAY be the cause (above); what else ends a block
  (the first read of a closure cell) is not, and ``too-small`` then says
  that the line is not known. In front of the call's first operator and
  behind its last nothing of this is seen.
- A function from ``torch.vm`` of the caller's own that the call enters
  (``fn`` calls a compiled function) would run under the checker's window
  in the measured call, where a trace it begins is refused for good. So
  it is entered by NO call of the checker's (``_Stand``): where a call
  meets one, in the calls in front, as written or in the measured call,
  it runs its function as written and the checker begins again; from
  then on a program of the checker's own of the same function stands in
  for it on the VM (a note names it). The report then says nothing of
  what the caller's function has learned.
- Work handed to a thread that was there before, through a callable that
  is no Python code (``pool.submit(torch.relu, x)``), leaves no line on
  that thread: at most the note of a thread that ran library code.
- While a tool is set through ``sys.monitoring`` the engine runs every
  frame it is asked for on CPython. The call as written is no call of the
  VM; where it calls a function from ``torch.vm`` itself, those frames
  are counted by the engine's row "every function" for the rest of the
  process: the report says so in a note, and the row is no entry while
  every frame it counts is the checker's doing.
- Whether the compiled function is RIGHT is ``torch.vm.check``'s
  question, and whether a region is fast the profile's.
"""

import ast
import contextlib
import dataclasses
import difflib
import dis
import functools
import linecache
import operator
import os
import re
import sys
import sysconfig
import threading
import types
import weakref
from collections.abc import Callable
from typing import Any

import torch
from torch.vm import _whole_rewrites


# Calls of the compiled function in front of the measured one: behind the
# default schedule (Regions.at == 24, BypassCold.at == 35).
CALLS = 40
# Where the engine began a trace in the measured call (which cannot be
# measured): how many more calls the next program of the checker's is
# given in front, by program. Three programs at most.
AHEAD = (0, 1, 8)
# How often in a row a round of the checker's calls may meet a function
# from torch.vm that it had not met before (`_Stand`): each time the
# checker begins again with a program of its own for it.
_RESTARTS = 3
# How many dispatched operators beyond a record's own the search for the
# one that returned its result goes (`_as_written`).
_SLACK = 16
# How many rows of instructions that end a region the engine keeps for the
# process (exec/rows.rs MAX_ROWS): a plan made when the table is full
# adds none.
_MAX_ROWS = 4096
# The engine's word for a trace that found the checker's window open.
_WINDOW = "a window is already open on this thread"
# The frames the engine ran on CPython because the checker's own line tool
# was set (`whole`), in this process: its row "every function" counts them.
_TOOL_FRAMES = 0
# One look at a time: a look patches what is the process's (the door of
# every program of ``torch.vm``, the marks of the engine's traces, the
# engine's list of traces), and two that overlap would put back each
# other's. ``_LOOKING``: the thread of the look that runs.
_LOOK = threading.Lock()
_LOOKING: list[int] = []
# The traces that the looks of this process made (of the checker's own
# programs), by id: no row of a function that is handed in.
_OURS: weakref.WeakValueDictionary = weakref.WeakValueDictionary()
# More functions from torch.vm than this, new in one round of calls: the
# round ends there.
_STAND_MOST = 16


def _tool_frames(rust: Any) -> int:
    """The engine's count of the frames that arrived while a tool was set
    (exec/left.rs), 0 with no such row."""
    for function, _, why in rust._cfg_left():
        found = re.match(r"(\d+) frames arrived while a tool was set", why)
        if function == "*" and found:
            return int(found.group(1))
    return 0


class NotWhole(RuntimeError):
    """``torch.vm.whole(..., strict=True)`` of a call that does not come
    whole: the message is the listing, ``report`` the report."""

    def __init__(self, report: "Whole") -> None:
        super().__init__(str(report))
        self.report = report


@dataclasses.dataclass
class Entry:
    """One place where a region ends or code runs as written.

    ``file``, ``line``, ``source``: the line an author changes (the
    innermost frame of the program's own code; ``file`` None where it is
    not known); ``function``: the qualname the engine's row has;
    ``judgment``: the engine's words (``"STATE: WHY"`` of its row);
    ``kind`` and ``rewrite``: the catalogue's; ``operators``: how many
    operators of the measured call ran as written at this line (0: the
    entry is a row of the engine's alone); ``names``: those operators;
    ``where``: the row's ``where`` (None: no row); ``library``: the line
    is in library code (no frame of the program's own was found);
    ``seams``: how often two region runs met at this line with no operator
    as written between them (kinds ``between-regions``, ``python-branch``,
    ``python-try``); ``bounds``: of a statement read off the source (the
    two ``python-`` kinds), how many operators ran as
    written in the blocks next to it that are too small for a region;
    ``earlier``: the engine had this row of a call (this qualname, line
    and judgment) before this look began: it may be of an earlier program
    of the function, or of another function of that name."""

    file: str | None
    line: int
    source: str
    function: str
    kind: str
    judgment: str
    rewrite: str
    operators: int = 0
    names: list[str] = dataclasses.field(default_factory=list)
    where: str | None = None
    library: bool = False
    seams: int = 0
    bounds: int = 0
    earlier: bool = False

    def data(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class Whole:
    """What ``torch.vm.whole`` found (the module's docstring has every
    field's meaning): ``whole``, ``operators``, ``in_regions``,
    ``coverage``, ``regions``, ``interpreter_entries``, ``entries``,
    ``leftover`` (rows of the engine's that name an instruction of a
    call that is whole: it runs in front of the call's first operator or
    behind its last, or the row is a judgment of an earlier plan that the
    engine did not take back; no error), ``engine`` (the cross-check),
    ``agrees``, ``settled``, ``calls`` (the calls on the VM that the
    checker made), ``programs`` (how many programs it made them on),
    ``measured`` (False: no call was made, ``unseen`` says why),
    ``unseen`` (what the figures do not hold: a report with an entry here
    is never ``whole``), ``lowered`` (the pass list lowers regions),
    ``notes``; ``str(report)`` is the listing, ``data()`` plain data."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.whole = False
        self.operators = 0
        self.in_regions = 0
        self.regions = 0
        self.interpreter_entries = 0
        self.entries: list[Entry] = []
        self.leftover: list[Entry] = []
        self.engine: dict[str, Any] = {}
        self.agrees = True
        self.settled = True
        self.calls = 0
        self.programs = 0
        self.measured = True
        self.unseen: list[str] = []
        # Of what the figures are, where something is unseen.
        self.beside = "On the calling thread alone"
        self.lowered = False
        self.notes: list[str] = []
        # The measured call in order: (operator, the place of the region
        # run it was made in or None).
        self.timeline: list[tuple[str, str | None]] = []

    @property
    def coverage(self) -> float | None:
        return self.in_regions / self.operators if self.operators else None

    def kinds(self) -> dict[str, int]:
        """The entries' kinds by count."""
        out: dict[str, int] = {}
        for e in self.entries:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "whole": self.whole,
            "operators": self.operators,
            "in_regions": self.in_regions,
            "coverage": self.coverage,
            "regions": self.regions,
            "interpreter_entries": self.interpreter_entries,
            "entries": [e.data() for e in self.entries],
            "leftover": [e.data() for e in self.leftover],
            "engine": self.engine,
            "agrees": self.agrees,
            "settled": self.settled,
            "calls": self.calls,
            "programs": self.programs,
            "measured": self.measured,
            "unseen": list(self.unseen),
            "lowered": self.lowered,
            "notes": list(self.notes),
        }

    def __repr__(self) -> str:
        return str(self)

    def __str__(self) -> str:
        if not self.measured:
            # (The measured call was not made: no figure is printed.)
            lines = [
                f"torch.vm.whole: {self.name}: NOT MEASURED: {'; '.join(self.unseen)}"
            ]
            lines += [f"  note: {note}" for note in self.notes]
            return "\n".join(lines) + "\n"
        share = (
            "no operator"
            if self.coverage is None
            else f"{self.in_regions} of {self.operators} operators in regions ({100 * self.coverage:.1f}%)"
        )
        figures = (
            f"{share}, {_count(self.regions, 'region')}, "
            f"{_count(self.interpreter_entries, 'entry', 'entries')} to the interpreter"
        )
        errors = f"{_count(len(self.entries), 'error')}: "
        if self.whole:
            lines = [f"torch.vm.whole: {self.name} comes whole: {figures}"]
        elif self.unseen:
            # The figures are not the whole call's: the head says of what
            # they are, in front of them.
            lines = [
                f"torch.vm.whole: {self.name}: NOT SEEN WHOLE: {'; '.join(self.unseen)}. "
                f"{self.beside}: {errors if self.entries else ''}{figures}"
            ]
        else:
            lines = [f"torch.vm.whole: {self.name}: {errors}{figures}"]
        for e in self.entries:
            lines += _listed(e)
        if self.leftover:
            lines.append(
                f"  no error: {_count(len(self.leftover), 'row')} of the engine's in this call's code (in front of "
                "the first operator, behind the last, or a judgment it did not take back):"
            )
            for e in self.leftover:
                lines += _listed(e)
        for note in self.notes:
            lines.append(f"  note: {note}")
        if not self.agrees:
            lines.append(
                f"  THE ENGINE'S COUNTERS SAY ANOTHER THING: {self.engine.get('differs')}"
            )
        return "\n".join(lines) + "\n"


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _listed(e: Entry) -> list[str]:
    """An entry in the form of the design's listing: the place, the line's
    text, the judgment, and the rewrite behind an arrow."""
    place = f"{os.path.basename(e.file) if e.file else '?'}:{e.line}"
    if e.operators:
        ran = f"  [{_count(e.operators, 'operator')} as written]"
    elif e.seams or e.bounds:
        said = []
        if e.seams:
            said.append(f"{_count(e.seams, 'time')} between two region runs")
        if e.bounds:
            said.append(
                f"next to {_count(e.bounds, 'operator')} as written in blocks that are too small"
            )
        ran = f"  [{'; '.join(said)}]"
    elif e.earlier:
        # (Its rows of calls are by qualname and line, with no file and no
        # code: whose row this is cannot be told.)
        ran = (
            "  [the engine's row, which it had before this look for a function of this name: it may be of "
            "an earlier program or of another function; not measured in this call]"
        )
    else:
        ran = "  [the engine's row: not measured in this call]"
    return [
        f"  {place}  {e.source}{ran}",
        f"      {e.judgment}",
        f"      -> {e.rewrite}",
    ]


# ---------------------------------------------------------------- whose code a file is
_LIBRARY: tuple[str, ...] | None = None
_EXAMPLES = ""
# Frames between an operator and the code that called it under a dispatch
# mode: the mode's own plumbing (torch/vm/_prof.py has the same list).
_PLUMBING = tuple(
    os.sep + os.path.join("torch", *p)
    for p in (
        ("utils", "_python_dispatch.py"),
        ("_ops.py",),
        ("_dynamo", "eval_frame.py"),
        ("_compile.py",),
    )
)


def _library(filename: str) -> bool:
    """Whether a file is library code (torch, the standard library, an
    installed package) and not the program's own."""
    global _LIBRARY, _EXAMPLES
    if _LIBRARY is None:
        torch_dir = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep
        paths = sysconfig.get_paths()
        std = {os.path.abspath(paths[k]) + os.sep for k in ("stdlib", "platstdlib")}
        _LIBRARY = (torch_dir, *sorted(std))
        _EXAMPLES = os.path.join(torch_dir, "vm", "examples") + os.sep
    if filename.startswith("<frozen"):
        return True
    full = os.path.abspath(filename)
    if full.startswith(_EXAMPLES):
        return False
    return (
        full.startswith(_LIBRARY) or "site-packages" in full or "dist-packages" in full
    )


# ---------------------------------------------------------------- what cannot be measured
def _unmeasurable(rust: Any) -> str | None:
    """Why no call made on this thread now has a region, whatever the
    program is (None: nothing says so): a tool the interpreter tells of
    every frame, or a state of the thread under which the engine traces
    and enters no region (its own word: ``torch._rust._not_neutral``).
    The checker then makes no call: what it would count is the tool's
    doing or the mode's, not the program's."""
    under = (
        "the engine leaves every frame to CPython while one is set, so no call has a region under it. "
        "Make the check where none is set"
    )
    if sys.gettrace() is not None:
        return f"a trace function is set on this thread (sys.settrace: a debugger, coverage.py): {under}"
    if sys.getprofile() is not None:
        return f"a profile function is set on this thread (sys.setprofile: cProfile): {under}"
    monitoring = sys.monitoring
    for tool in range(6):
        name = monitoring.get_tool(tool)
        if name is not None and monitoring.get_events(tool):
            return f"the tool {name!r} of sys.monitoring has events set: {under}"
    state = rust._not_neutral()
    if state is not None:
        return (
            f"{state} on this thread: the engine traces and enters no region under it, so no call has one. "
            "Make the check outside it"
        )
    return None


def _module_object(fn: Any) -> bool:
    """Whether what torch.vm is handed is a module object, or its
    ``__call__``, or a ``functools.partial`` of one: its entry is
    ``Module.__call__``'s code."""
    for _ in range(8):
        if isinstance(fn, torch.nn.Module):
            return True
        inner = getattr(fn, "func", None) if isinstance(fn, functools.partial) else None
        if isinstance(fn, types.MethodType):
            # (`module.__call__`: the bound method of whatever function
            # the class has for `__call__`.)
            module, func = fn.__self__, fn.__func__
            if isinstance(module, torch.nn.Module) and func is type(module).__call__:
                inner = module
        if inner is None:
            return False
        fn = inner
    return False


# ---------------------------------------------------------------- the caller's functions from torch.vm
class _Stand:
    """The functions from ``torch.vm`` of the caller's own that the call
    enters (``fn`` calls a compiled function), and the programs of the
    checker's own that stand in for them.

    The measured call runs under the checker's window of the operator
    log, and a trace that ANY program begins under it is refused for
    good in that program. So NO program of the caller's is entered by a
    call of the checker's, on the VM or as written: while a scope of
    ``bound`` lives, the door of every program (``vm._Program.run``) is
    a guard on the checker's thread. A program it does not know runs its
    function as written and is noted; the checker then begins again, and
    from then on a program of its own of the same function, under the
    same pass list, runs in that one's place (in the call as written:
    the function as written), so that the stand-in learns in the calls
    in front as the caller's would.

    How a known one is replaced: ``torch.vm``'s function calls
    ``program.run``, and the caller's program object has an attribute
    ``run`` of its own while the scope lives (no frame is added, and
    nothing of its schedule or its regions is touched). The attribute is
    the process's: a call of that function from another thread meanwhile
    runs the stand-in too. The guard lets every other thread through."""

    def __init__(self) -> None:
        # id(the caller's program) -> the program, the checker's of it.
        self.programs: dict[int, Any] = {}
        self.twins: dict[int, Any] = {}

    def names(self, programs: Any = None) -> str:
        programs = self.programs.values() if programs is None else programs
        names = (
            getattr(p.fn, "__qualname__", None) or type(p.fn).__name__ for p in programs
        )
        return ", ".join(sorted(names))

    def add(self, found: dict[int, Any]) -> None:
        self.programs.update(found)
        self.remake()

    def remake(self) -> None:
        """New programs of the checker's own for every function known
        (one that met a trace under the window lost that place)."""
        import torch.vm as vm

        for key, program in self.programs.items():
            twin = vm.vm(
                program.fn, passes=program.passes, verify=program.pipeline.verify
            )
            self.twins[key] = twin.__vm_program__

    @contextlib.contextmanager
    def bound(self, own: Any, found: dict[int, Any], written: bool = False):
        """While it lives, on this thread: ``own`` (the checker's program
        of ``fn``) and the stand-ins run as they are; a call of one of
        the caller's functions known runs the checker's program of it
        (``written``, the call as written: the function as written); and
        every other program that is entered is put into ``found`` and
        runs its function as written."""
        import torch.vm as vm

        me, real = threading.get_ident(), vm._Program.run
        # (Put back by what it is: never another look's guard.)
        real = getattr(real, "real", real)

        def door(program: Any) -> Any:
            # The program's own door, with no frame of the guard's.
            if isinstance(program, vm._Program):
                return types.MethodType(real, program)
            return program.fn

        mine = {id(own), *(id(twin) for twin in self.twins.values())}
        for key, program in self.programs.items():
            program.run = program.fn if written else door(self.twins[key])
        if isinstance(own, vm._Program):
            own.run = door(own)

        def run(self, *args, **kwargs):
            if threading.get_ident() != me or id(self) in mine:
                return real(self, *args, **kwargs)
            found[id(self)] = self
            return self.fn(*args, **kwargs)

        run.real = real  # type: ignore[attr-defined]
        vm._Program.run = run
        try:
            yield
        finally:
            vm._Program.run = real
            for program in (*self.programs.values(), own):
                program.__dict__.pop("run", None)


# ---------------------------------------------------------------- step 2: the call as written
def _as_written(
    fn: Callable, args: tuple, kwargs: dict
) -> tuple[list, list, Any, dict]:
    """``fn(*args, **kwargs)`` on CPython under a window of the operator
    log and a dispatch mode. Returns (the log's operators; for each the
    Python stack that made it: ``[(code, line), ...]`` from the innermost
    frame out, or None where no dispatched operator returned its result;
    the ``(code, line)`` pairs CPython ran in the call, from
    ``sys.monitoring``, or None where no tool id is free; the OTHER
    threads that ran a line of Python while the call ran, by ident:
    ``[code, line, whether the thread was started in the call, (code,
    line) or None]``: the first line seen there, and the first of the
    program's own code). What ``fn`` raises is the caller's."""
    from torch.utils import _python_dispatch

    rust = torch.vm._runtime()
    ident = rust._oplog_id
    own = os.path.abspath(__file__)
    leaves: list[tuple[list, set]] = []
    # The window and the mode are this thread's; the line tool is the
    # process's, so it is told of the lines of every thread.
    me, others = threading.get_ident(), {}
    before = {t.ident for t in threading.enumerate()}

    def stack() -> list:
        frame, out = sys._getframe(2), []
        while frame is not None and frame.f_code is not _as_written.__code__:
            name = frame.f_code.co_filename
            if not (name.endswith(_PLUMBING) or os.path.abspath(name) == own):
                out.append((frame.f_code, frame.f_lineno))
            frame = frame.f_back
        return out

    class Noting(_python_dispatch.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            where = stack()
            out = func(*args, **(kwargs or {}))
            outs = out if isinstance(out, (tuple, list)) else (out,)
            made = {ident(t) for t in outs if isinstance(t, torch.Tensor)}
            leaves.append((where, made))
            return out

    ran: set | None = set()
    monitoring = sys.monitoring
    tool = next((k for k in (4, 3, 5, 2) if monitoring.get_tool(k) is None), None)

    def line(code: Any, number: int) -> None:
        thread = threading.get_ident()
        if thread == me:
            ran.add((code, number))
            return
        seen = others.get(thread)
        if seen is None:
            seen = others[thread] = [code, number, thread not in before, None]
        if seen[3] is None and not _library(code.co_filename):
            seen[3] = (code, number)

    if tool is None:
        ran = None
    else:
        monitoring.use_tool_id(tool, "torch.vm.whole")
        monitoring.register_callback(tool, monitoring.events.LINE, line)
        monitoring.set_events(tool, monitoring.events.LINE)
    try:
        with Noting():
            _, log = rust._oplog(fn, *args, **kwargs)
    finally:
        if tool is not None:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.LINE, None)
            monitoring.free_tool_id(tool)
    if log["abandoned"] is not None:
        raise RuntimeError(
            f"torch.vm.whole: the operator log of the call as written was given up ({log['abandoned']}): "
            "its operators cannot be counted"
        )

    def tensors(values):
        for v in values:
            if v[0] == "tensor":
                yield v[1]["id"]
            elif v[0] == "list":
                yield from tensors(v[1])

    # A record is made where the dispatched operator that returned its
    # result was made: the last of the operators the record ran below it
    # (torch/vm/_prof.py `records` has the argument). The mode is also
    # handed operators the log counts under no record (the `detach` of a
    # Python number made a tensor), so the search goes _SLACK leaves on.
    ops, sites, at = [], [], 0
    for op in log["ops"]:
        result, reach = set(tensors(op["outs"])), op["below"] + 1
        near = range(min(at + reach, len(leaves)) - 1, at - 1, -1)
        far = range(min(at + reach, len(leaves)), min(at + reach + _SLACK, len(leaves)))
        hit = next((k for k in (*near, *far) if result & leaves[k][1]), None)
        ops.append(op["name"])
        if hit is None:
            # (It handed its input back, or returned no tensor: it was made
            # where the dispatched operator at this position was.)
            sites.append(leaves[at][0] if at < len(leaves) and not result else None)
        else:
            sites.append(leaves[hit][0])
            at = hit + 1
    return ops, sites, ran, others


# ---------------------------------------------------------------- step 3: the measured call
class _Mark:
    """What a region's ``Trace.timed`` is during the measured call: a run
    of the region writes one record into the thread's window in front of
    its graph and one behind it. ``paused``, for a region a pass list
    lowered: the door that runs a call with the window paused (what a
    lowering runs is not the program's operators: compiled code writes
    none, a graph module other ones)."""

    __slots__ = ("begin", "end", "left", "mark", "paused")

    def __init__(self, mark: Callable, k: int, paused: Callable | None = None) -> None:
        self.mark, self.begin, self.end = mark, -(2 * k + 1), -(2 * k + 2)
        self.paused = paused
        # (What _run_graph and the region's function ask of a `timed`.)
        self.left = 0

    def around(self, call: Callable) -> Callable:
        def run(*args):
            self.mark(self.begin, [], [])
            try:
                if self.paused is None:
                    return call(*args)
                return self.paused(call, *args)
            finally:
                self.mark(self.end, [], [])

        return run


def _clock(t: Any, what: int = 0) -> int:
    """Of a region's clock (exec/clock.rs): its runs (0), the entries it
    turned away (3)."""
    return t.clock.read()[what] if t.clock is not None else 0


def _misses(t: Any) -> dict[str, int]:
    """The calls a region's checks turned down so far, by what did not
    match, as the rows of ``torch.vm.regions`` add them up: its own, and
    those of the check of what its trace read."""
    out = dict(t.misses)
    if t.reads is not None:
        n, what = t.reads.misses
        if n:
            out[f"read: {what}"] = out.get(f"read: {what}", 0) + n
    return out


def _held(t: Any) -> list[str] | None:
    """The operators a region that a pass list LOWERED holds, by its
    trace: the calls of the graph of its operator log (what ``Trace.ops``
    counts: logtrace.py), in order; ``"?"`` for each where the trace kept
    no such graph. None: the region runs its graph as traced, and the
    window says what it ran."""
    bench = t.bench() if t.bench is not None else None
    if bench is None or not bench.lowered:
        return None
    names: list[str] = []
    if bench.log is not None:
        for node in bench.log.graph.nodes:
            if node.op == "call_function" and node.target is not operator.getitem:
                schema = getattr(node.target, "_schema", None)
                names.append(schema.name if schema is not None else "?")
    return names if len(names) == t.ops else ["?"] * t.ops


def _measure(
    compiled: Callable, args: tuple, kwargs: dict, own: int = 0
) -> dict[str, Any]:
    """One call of the compiled function under a window with every region
    marked. Returns the call in order (``events``; ``runs``: the region
    runs in order, by place), the engine's own counters of the same call,
    the traces the engine began in it, and ``foreign``: the places of
    regions that ran and are older than the checker's programs (the
    traces in front of index ``own``). ``taken``: the places the
    engine began to trace in this call and gave up because the window was
    the checker's (then nothing else is returned: the log is gone, and
    those places are closed in the program that was called)."""
    import torch._rust_inductor as ri

    rust = torch.vm._runtime()
    marked = [t for t in ri.traces if t.state == "region"]
    before = [(t.runs, _clock(t), _misses(t), _clock(t, 3)) for t in marked]
    was, traced = [t.timed for t in marked], len(ri.traces)
    held = [_held(t) for t in marked]
    for k, t in enumerate(marked):
        paused = None if held[k] is None else rust._oplog_paused
        t.timed = _Mark(rust._oplog_call, k, paused)
    # A region of a lowering hands out copies of its results, made by the
    # engine behind the region's function: no operator of the program's.
    results = ri.results
    hand_out = results.hand_out
    results.hand_out = lambda *given: rust._oplog_paused(hand_out, *given)
    try:
        _, log = rust._oplog(compiled, *args, **kwargs)
    finally:
        results.hand_out = hand_out
        for t, timed in zip(marked, was):
            t.timed = timed
    began = ri.traces[traced:]
    taken = [t.name for t in began if _WINDOW in (t.why or "")]
    if taken or _WINDOW in (log["abandoned"] or ""):
        return {"taken": taken or ["a place the engine did not name"], "traced": began}
    if log["abandoned"] is not None:
        raise RuntimeError(
            f"torch.vm.whole: the operator log of the measured call was given up ({log['abandoned']}): "
            "its operators cannot be counted"
        )
    # The call in order: ("run", place) where a region run begins, and
    # ("op", name, the index of the run it was made in or None).
    events: list[tuple] = []
    runs: list[str] = []
    inside = nested = 0
    for op in log["ops"]:
        index = op["args"][0][1] if op["name"] == "vm::call" and op["args"] else 0
        if op["name"] == "vm::call" and index < 0:
            k, end = divmod(-index - 1, 2)
            if end:
                inside = max(0, inside - 1)
            else:
                # A region run under a region run (a call that a pass
                # merged into a region, whose callee has regions of its
                # own) is part of the outer: no run of its own, and its
                # operators are the outer's.
                if not inside:
                    runs.append(marked[k].name)
                    events.append(("run", marked[k].name))
                    events += [("op", name, len(runs) - 1) for name in held[k] or ()]
                else:
                    nested += 1
                inside += 1
            continue
        events.append(("op", op["name"], len(runs) - 1 if inside else None))
    engine_runs = engine_clock = engine_ops = 0
    misses: dict[str, dict[str, int]] = {}
    ran: dict[str, int] = {}
    away: dict[str, int] = {}
    lowered = 0
    older = {id(t) for t in ri.traces[:own]}
    foreign: set[str] = set()
    for t, (runs0, clock0, misses0, away0), names in zip(marked, before, held):
        n = t.runs - runs0
        engine_runs += n
        engine_ops += n * t.ops
        engine_clock += _clock(t) - clock0
        if n:
            ran[t.name] = ran.get(t.name, 0) + n
            lowered += names is not None
            if id(t) in older:
                foreign.add(t.name)
        if _clock(t, 3) != away0:
            away[t.name] = away.get(t.name, 0) + _clock(t, 3) - away0
        for what, count in _misses(t).items():
            if count != misses0.get(what, 0):
                place = misses.setdefault(t.name, {})
                place[what] = place.get(what, 0) + count - misses0.get(what, 0)
    return {
        "taken": [],
        "events": events,
        "runs": runs,
        "engine_runs": engine_runs,
        "engine_clock_runs": engine_clock,
        "engine_ops": engine_ops,
        "turned_away": away,
        "misses": misses,
        "ran": ran,
        "lowered": lowered,
        "nested": nested,
        "foreign": sorted(foreign),
        "traced": began,
    }


def _entries_to_interpreter(events: list) -> int:
    """How often the interpreter ran between the first and the last
    operator of a call (``interpreter_entries`` of the module's docstring),
    from the call in order (``_measure``): one for every maximal run of
    operators made as written, and one for every region run that begins
    behind another with no such operator between them."""
    entries, last = 0, None
    for event in events:
        if event[0] == "run":
            if last == "run":
                entries += 1
            last = "run"
        elif event[2] is None:
            if last != "written":
                entries += 1
            last = "written"
    return entries


# ---------------------------------------------------------------- the rows, by line
def _span(code: Any) -> tuple[int, int]:
    lines = [line for _, _, line in code.co_lines() if line is not None]
    return code.co_firstlineno, max([code.co_firstlineno, *lines])


class _Codes:
    """The code objects the call as written ran operators under (and the
    function's own), by qualname: the file of a row of the engine's, which
    has a qualname and lines. A row of a code that is not among them is
    none of this call's: the rows are the process's, and a function that
    made no operator and called none that did (a helper that only prints)
    is known by its caller's row, which names it."""

    def __init__(self, fn: Callable, sites: list) -> None:
        self.by_name: dict[str, list[Any]] = {}
        code = getattr(fn, "__code__", None)
        if code is None:
            code = getattr(getattr(fn, "forward", None), "__code__", None)
        if code is not None:
            self.add(code)
        for site in sites:
            for c, _ in site or ():
                self.add(c)

    def add(self, code: Any) -> None:
        known = self.by_name.setdefault(code.co_qualname, [])
        if code not in known:
            known.append(code)

    def find(self, function: str, line: int) -> Any:
        """The code object named ``function`` that has ``line`` (None: the
        call as written ran no operator under such a code)."""
        for code in self.by_name.get(function, ()):
            first, last = _span(code)
            if first <= line <= last:
                return code
        return None


def _text(row: dict) -> str:
    """The engine's words of a row."""
    if row.get("state") == "region":
        return (
            f"region: {row.get('variants', 0)} variant(s), {row.get('runs', 0)} runs, "
            f"misses {row.get('misses') or {}}"
        )
    return f"{row.get('state')}: {row.get('why')}"


def _tail(why: str) -> tuple[str | None, str]:
    """A row's reason is a chain of callers in front of the instruction
    that decides (``INSTR -> f: ...``, ``INSTR -> m.f (own): ...``, ``INSTR
    entered m.f indirectly: ...``: exec/mod.rs). Returns (the callee the
    first link names, what follows it: the callee's own reason)."""
    head, found, rest = why.partition(" -> ")
    if found:
        callee, found, tail = rest.partition(": ")
        callee = callee.removesuffix(" (own)")
        if found and " " not in callee:
            return callee, tail
    head, found, rest = why.partition(" entered ")
    if found:
        callee, found, tail = rest.partition(" indirectly: ")
        if found and " " not in callee:
            return callee, tail
    return None, why


def _instr(why: str) -> str | None:
    """The instruction a reason begins with (``%10 StoreAttr(2)``, ``%5
    Call { argc: 1, kw_names: None }``), None where it begins with none."""
    found = re.match(r"%\d+ \w+(\(\d+\)| \{[^}]*\})?", why)
    return found.group(0) if found else None


class _Rows:
    """The rows of ``torch.vm.regions`` for one call: which of them a line
    of the call is covered by, and which end a region."""

    def __init__(
        self, rows: list[dict], codes: _Codes, measured: dict, lines: Any = None
    ) -> None:
        self.rows, self.codes, self.measured = rows, codes, measured
        # The (code, line) pairs the call as written ran (None: not known).
        self.lines = lines
        self.used: set[int] = set()
        # The code objects (by id) in the stacks of the operators that ran
        # as written: `_report` fills it.
        self.under: set[int] = set()

    def ran(self, code: Any, first: int, last: int) -> bool:
        """Whether the call as written ran a line of ``first``..``last`` of
        ``code`` (True where the lines that ran are not known)."""
        if self.lines is None or code is None:
            return True
        return any((code, n) in self.lines for n in range(first, last + 1))

    def beside(self, row: dict | None, code: Any) -> tuple[Any, int] | None:
        """For a block the engine refused with a reason that names no line
        of the block: the line of the first call in the block that the
        engine left where it is for a reason of the same kind (a ``with
        torch.no_grad():`` under a block refused for the grad mode). Those
        calls' rows are then said by this entry."""
        if row is None or code is None or row.get("kind") not in ("block", "span"):
            return None
        if row.get("state") in ("region", "too small"):
            return None
        kind = _whole_rewrites.kind(row)
        a, b = row["lines"]
        same = [
            r
            for r in self.rows
            if r.get("kind") == "call"
            and r.get("function") == row["function"]
            and r.get("lines")
            and a <= r["lines"][0] <= b
            and "never ran" not in (r.get("why") or "")
            and _whole_rewrites.kind(r) == kind
            and self.ran(code, *r["lines"])
        ]
        if kind == "uncatalogued" or not same:
            return None
        self.used.update(id(r) for r in same)
        return code, min(r["lines"][0] for r in same)

    def covering(self, site: list) -> tuple[dict | None, Any]:
        """The engine's row for an operator that ran as written under the
        frames of ``site``: by what the row says first (a block the engine
        refused or gave up; a region that did not run in the measured
        call; the call at that line that the engine left where it is; a
        block that is too small; the function's own row; a region that
        ran), then by the innermost frame. Rows are by function and lines:
        a library function that several call sites enter has ONE row for
        all of them, so the weakest words (too small) come behind every
        row that says why."""
        best, rank, at = None, None, None
        for depth, (code, line) in enumerate(site):
            name = code.co_qualname
            first, last = _span(code)
            for row in self.rows:
                if row.get("function") != name or row.get("lines") is None:
                    continue
                a, b = row["lines"]
                if not (first <= a <= last):
                    continue
                kind, state = row.get("kind"), row.get("state")
                if kind in ("block", "span") and a <= line <= b:
                    if state == "region":
                        order = 5 if self.measured["ran"].get(row["where"]) else 1
                    else:
                        order = 3 if state == "too small" else 0
                elif kind == "call" and a == line and "never ran" not in row["why"]:
                    order = 2
                elif kind == "function":
                    order = 4
                else:
                    continue
                key = (order, depth, b - a)
                if rank is None or key < rank:
                    best, rank, at = row, key, code
        return best, at

    def cuts(self) -> list[tuple[Any, int, int]]:
        """The places ``(code, first line, last line)`` of every row that
        says a call or a block runs as written, in code of this call and
        at a line the call as written ran: what can stand between two
        region runs."""
        out = []
        for row in self.rows:
            if row.get("state") in ("region", "too small") or not row.get("lines"):
                continue
            if row.get("kind") == "call" and "never ran" in (row.get("why") or ""):
                continue
            code = self.codes.find(row["function"], row["lines"][0])
            if code is not None and self.ran(code, *row["lines"]):
                out.append((code, *row["lines"]))
        return out

    def enders(self) -> list[tuple[dict, Any]]:
        """The rows that end a region or leave code as written, in code of
        this call and at a line the call as written ran, with their code
        objects, each once. Of a chain of callers it is the innermost row
        in the program's own code (the line an author changes), and none
        of a chain one of whose rows is already the judgment of a line
        where an operator ran as written. A row in LIBRARY code is none
        where a chain from the program's own code goes through its
        function, or where an operator that ran as written was made under
        its function: the entry at the author's line says that the call
        into that code runs as written, and what else the engine found
        inside is not the author's to change."""
        found = []
        for row in self.rows:
            state, kind = row.get("state"), row.get("kind")
            if state in ("region", "too small"):
                continue
            if kind == "call" and "never ran" in (row.get("why") or ""):
                continue
            if row.get("where") == "every function":
                found.append((row, None))
                continue
            if not row.get("lines"):
                continue
            code = self.codes.find(row["function"], row["lines"][0])
            if code is not None:
                found.append((row, code))
        # A caller's row repeats its callee's (`_tail`; "(own)" is said or
        # not by which way the verdict went): the links of the chains.
        calls = [(r, c) for r, c in found if c is not None and r.get("kind") == "call"]
        said = {id(r): r["why"].replace(" (own): ", ": ") for r, _ in calls}
        inner: dict[int, tuple[dict, Any]] = {}
        for row, _ in calls:
            callee, tail = _tail(said[id(row)])
            if callee is None:
                continue
            # (The callee's row of the same instruction: the same words,
            # else the same instruction with other words: a store is
            # "writes" in its own function and a chain into
            # Module.__setattr__ in its caller's row.)
            for same in (
                lambda why: why == tail,
                lambda why: _instr(why) == _instr(tail),
            ):
                for other, code in calls:
                    q = code.co_qualname
                    if other is not row and same(said[id(other)]):
                        if q == callee or callee.endswith("." + q):
                            inner[id(row)] = (other, code)
                            break
                if id(row) in inner:
                    break
        inners = {id(pair[0]) for pair in inner.values()}
        kept: set[int] = set()
        # The library functions that a chain from the program's own code
        # goes through: the row at the author's line speaks for them, and
        # their other instructions are no entries of their own.
        spoken: set[int] = set()
        for row, code in calls:
            if id(row) in inners:
                continue
            chain = [(row, code)]
            while id(chain[-1][0]) in inner and len(chain) < 64:
                chain.append(inner[id(chain[-1][0])])
            # (A chain with a link at a line this call did not run is the
            # judgment of another call of the same library code.)
            if not all(self.ran(c, *r["lines"]) for r, c in chain):
                continue
            own = [r for r, c in chain if not _library(c.co_filename)]
            if own:
                spoken.update(id(c) for _, c in chain if _library(c.co_filename))
            if any(id(r) in self.used for r, _ in chain):
                continue
            kept.add(id(own[-1] if own else chain[-1][0]))
        out = []
        for row, code in found:
            if code is not None and _library(code.co_filename):
                if id(code) in spoken or id(code) in self.under:
                    continue
            if id(row) in kept:
                out.append((row, code))
            elif id(row) in self.used or (
                code is not None and row.get("kind") == "call"
            ):
                continue
            elif code is None or self.ran(code, *row["lines"]):
                out.append((row, code))
        return out


def _source(file: str | None, line: int) -> str:
    return linecache.getline(file, line).strip() if file else ""


def _entry(row: dict | None, code: Any, line: int, measured: dict) -> Entry:
    """The entry of a row of the engine's (None: no row) at a line."""
    file = code.co_filename if code is not None else None
    if row is None and measured.get("early"):
        judgment = f"(no row of torch.vm.regions covers this line: {measured['early']})"
        kind = "before-schedule"
    elif row is None and measured.get("no_regions"):
        judgment = (
            f"(no row of torch.vm.regions covers this line: {measured['no_regions']})"
        )
        kind = "no-regions-pass"
    elif row is None:
        judgment = "(no row of torch.vm.regions covers this line)"
        kind = "unreported"
    else:
        judgment = _text(row)
        kind = _whole_rewrites.kind(row)
        if row.get("state") == "region":
            missed = measured["misses"].get(row["where"])
            if measured["ran"].get(row["where"]):
                kind = "outside-its-region"
                judgment += "; it ran in this call, this operator was made outside its run, and no row says why"
            elif missed:
                kind = "region-missed"
                judgment += f"; its checks turned this call down: {missed}"
            elif measured["turned_away"].get(row["where"]):
                kind = "region-missed"
                judgment += (
                    f"; it was asked and turned away {measured['turned_away'][row['where']]} time(s) in "
                    "this call (the executor's clock), and no miss says by what"
                )
            else:
                # Not asked. By what the row itself has, of this program
                # alone (`_own_rows`): the place is full; or it ran in
                # the calls in front and is not reached any more; or
                # none of its regions was ever for a call that came.
                judgment += "; it was not asked in this call: no run, no miss, no entry turned away"
                full, ran = measured.get("variants"), row.get("runs", 0)
                if full and row.get("variants", 0) >= full:
                    kind = "variants-used-up"
                    judgment += (
                        f"; the place holds as many regions as it may (Regions.variants == {full}) and "
                        "none of them is for this call"
                    )
                elif ran:
                    kind = "module-object" if measured.get("module") else "region-lost"
                    judgment += f"; it ran {_count(ran, 'time')} in the calls in front of this one"
                else:
                    kind = "region-not-entered"
                    judgment += "; none of its regions has run in any call"
    return Entry(
        file=file,
        line=line,
        source=_source(file, line),
        function=row["function"] if row is not None else code.co_qualname,
        kind=kind,
        judgment=judgment,
        rewrite=_whole_rewrites.rewrite(kind),
        where=row.get("where") if row is not None else None,
        library=file is not None and _library(file),
        earlier=row is not None
        and row.get("kind") == "call"
        and (row["function"], row["lines"][0], row.get("why"))
        in measured.get("earlier", ()),
    )


def _decides(row: dict | None, code: Any, made: list) -> tuple[Any, int] | None:
    """The line of the instruction that a row says decides: ``(line N:
    ...)`` of its own function (``code``), or the line that made the
    operator its reason names (``no graph at operator K: ... (aten::item)``:
    the first operator of that name among ``made``, the operators that ran
    as written under the row with the lines that made them). None: the row
    names none."""
    why = (row or {}).get("why")
    if not why or row.get("kind") == "call":
        return None
    named = re.search(r"\(line (\d+): ", why)
    if named and code is not None:
        return code, int(named.group(1))
    named = re.search(r"no graph at operator \d+: [\w-]+ \((\w+::\w+)\)", why)
    if named:
        return next((site for name, site in made if name == named.group(1)), None)
    return None


def _handler(row: dict | None, code: Any) -> tuple[Any, int] | None:
    """For a block the engine refused because it raises into a handler
    (kind ``handler``; the reason names no line): the line of the first
    ``try`` or ``with`` of ``code`` whose protected lines meet the block's.
    The line is read off the code object's exception table (the
    instruction in front of a protected range is the ``try:`` or the
    ``with``); the judgment stays the engine's."""
    if row is None or code is None or row.get("kind") not in ("block", "span"):
        return None
    if _whole_rewrites.kind(row) != "handler":
        return None
    first, last = row["lines"]
    line_of, before, at = {}, {}, None
    for instruction in dis.get_instructions(code):
        line = instruction.positions.lineno if instruction.positions else None
        line_of[instruction.offset], before[instruction.offset] = line, at
        at = line if line is not None else at
    found = None
    for entry in dis.Bytecode(code).exception_entries:
        lines = [
            line_of[k]
            for k in range(entry.start, entry.end, 2)
            if line_of.get(k) is not None
        ]
        if not any(first <= line <= last for line in lines):
            continue
        line = min([*lines, before.get(entry.start) or min(lines)])
        found = line if found is None else min(found, line)
    return None if found is None else (code, found)


def _author(site: list) -> tuple[Any, int]:
    """The line an author changes for an operator made under ``site``: the
    innermost frame of the program's own code, else the innermost frame."""
    for code, line in site:
        if not _library(code.co_filename):
            return code, line
    return site[0]


# ---------------------------------------------------------------- the source, by statement
# The compound statements at which the interpreter decides where a call
# goes on: kind of entry, and the word for the statement.
_COMPOUND: dict[type, tuple[str, str]] = {
    ast.If: ("python-branch", "`if`"),
    ast.Match: ("python-branch", "`match`"),
    # (A loop is no kind of entry: the engine holds a loop whole where
    # nothing in its body ends a block. It is read for the way between
    # two operators that goes round it.)
    ast.For: ("loop", "`for` loop"),
    ast.AsyncFor: ("loop", "`async for` loop"),
    ast.While: ("loop", "`while` loop"),
    ast.Try: ("python-try", "`try`"),
    ast.TryStar: ("python-try", "`try`"),
}
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


@dataclasses.dataclass
class _Statement:
    """A compound statement of a function: ``line`` (its head) to
    ``last``; ``arms``: the first line of each of its bodies; ``behind``:
    the line of the function's next statement behind it (None: none);
    ``ahead``: the line of the simple statement that stands in front of it
    in the same body (None: none, or a compound one)."""

    kind: str
    word: str
    line: int
    last: int
    arms: tuple[int, ...]
    behind: int | None
    ahead: int | None = None

    def zone(self, first: int, last: int, lines: list[int]) -> str | None:
        """Where a block of the engine's (its lines ``first``..``last``,
        the lines ``lines`` of the operators the call ran in it) lies
        NEXT TO this statement: ``"front"`` (the block ends at the head,
        or at the statement in front of it: the engine's lines of a block
        do not always have the line of the jump that ends it),
        ``"inside"`` (it begins one of the bodies), ``"behind"`` (it
        begins where the statement is over). None: not next to it."""
        low, high = min(lines), max(lines)
        if high <= self.line and last >= (self.ahead or self.line):
            return "front"
        if self.line < low and high <= self.last:
            return "inside" if any(first <= arm <= last for arm in self.arms) else None
        if low > self.last and self.behind is not None and first <= self.behind <= last:
            return "behind"
        return None


# What else the interpreter decides at, and the word for it: no entry of
# its own (the cause is not measured), a hint in the entry next to it.
_DECIDES: dict[type, str] = {
    ast.IfExp: "a conditional expression",
    ast.BoolOp: "`and` / `or`",
    ast.Assert: "an `assert`",
    ast.With: "a `with`",
    ast.AsyncWith: "a `with`",
}


class _Source:
    """The ``if``, ``match``, ``try`` and loop statements of the functions
    of a call, read off their source with ``ast``. The engine has no row
    for them: a block of its plan ends where the interpreter decides, and
    its rows name the calls and stores that end a region, not the
    statement that ends a block. A function whose source is not found (code
    made by ``exec``) has none: nothing is said of it."""

    def __init__(self) -> None:
        self.trees: dict[str, Any] = {}
        self.known: dict[Any, list[_Statement]] = {}
        # code -> line -> the words of `_DECIDES` for what stands there.
        self.words: dict[Any, dict[int, set[str]]] = {}

    def deciding(self, code: Any, low: int, high: int) -> str:
        """What the lines ``low``..``high`` of ``code`` have of
        ``_DECIDES``, as a hint for a judgment ("" where nothing)."""
        self.statements(code)
        words = self.words.get(code, {})
        said = [
            f"line {n} has {' and '.join(sorted(words[n]))}"
            for n in sorted(words)
            if low <= n <= high
        ]
        if not said:
            return ""
        return (
            f" (the checker, off the source: {'; '.join(said)}, where the interpreter decides and the "
            "engine has no row: it may be what ends the block)"
        )

    def statements(self, code: Any) -> list[_Statement]:
        if code not in self.known:
            self.known[code] = self.read(code)
        return self.known[code]

    def read(self, code: Any) -> list[_Statement]:
        file = code.co_filename
        if file not in self.trees:
            text = "".join(linecache.getlines(file))
            try:
                self.trees[file] = ast.parse(text) if text else None
            except (SyntaxError, ValueError):
                self.trees[file] = None
        tree = self.trees[file]
        if tree is None:
            return []
        function = None
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
                if node.name == code.co_name and first == code.co_firstlineno:
                    function = node
                    break
        if function is None:
            return []
        words = self.words.setdefault(code, {})
        nodes = list(function.body)
        while nodes:
            node = nodes.pop()
            if isinstance(node, _SCOPES):
                continue
            if type(node) in _DECIDES:
                words.setdefault(node.lineno, set()).add(_DECIDES[type(node)])
            if isinstance(node, (ast.With, ast.AsyncWith)) and node.end_lineno:
                # (Where its body ends the interpreter leaves it.)
                words.setdefault(node.end_lineno, set()).add("the end of a `with`")
            nodes.extend(ast.iter_child_nodes(node))
        # The statements of the function's own body, body by body: none
        # of a function or a class that is defined in it.
        found: list[tuple[Any, Any]] = []
        lines: set[int] = set()
        todo = [function.body]
        while todo:
            body = todo.pop()
            for k, node in enumerate(body):
                if isinstance(node, _SCOPES):
                    continue
                lines.add(node.lineno)
                if type(node) in _COMPOUND:
                    found.append((node, body[k - 1] if k else None))
                for _, part in ast.iter_fields(node):
                    if not isinstance(part, list) or not part:
                        continue
                    if isinstance(part[0], ast.stmt):
                        todo.append(part)
                    elif isinstance(part[0], (ast.ExceptHandler, ast.match_case)):
                        todo.extend(inner.body for inner in part)
        out = []
        for node, front in found:
            arms = [
                part[0].lineno
                for part in (
                    getattr(node, "body", None),
                    getattr(node, "orelse", None),
                    getattr(node, "finalbody", None),
                    *(h.body for h in getattr(node, "handlers", ())),
                    *(c.body for c in getattr(node, "cases", ())),
                )
                if part
            ]
            last = node.end_lineno or node.lineno
            behind = min((n for n in lines if n > last), default=None)
            simple = front is not None and not hasattr(front, "body")
            ahead = front.lineno if simple else None
            out.append(
                _Statement(
                    *_COMPOUND[type(node)],
                    node.lineno,
                    last,
                    tuple(arms),
                    behind,
                    ahead,
                )
            )
        return sorted(out, key=lambda s: s.line)

    def loop(self, code: Any, low: int, high: int) -> _Statement | None:
        """The innermost loop of ``code`` that holds both lines."""
        loops = [
            s
            for s in self.statements(code)
            if s.kind == "loop" and s.line <= low and high <= s.last
        ]
        return loops[-1] if loops else None

    def between(self, code: Any, low: int, high: int) -> _Statement | None:
        """The first ``if``, ``match`` or ``try`` of ``code`` whose head
        is at a line of ``low``..``high``."""
        for s in self.statements(code):
            if s.kind != "loop" and low <= s.line <= high:
                return s
        return None


def _threads(others: dict) -> tuple[str | None, str | None]:
    """What the listing says of the other threads that ran Python while
    the call ran as written: (what its head says, a note). The head has
    the threads that were started in that time and those that ran code
    of the program's own: the call's work, or tensor work of the
    program's, went there. A thread that existed before and ran library
    code alone (a daemon of a library that woke up) is a note."""

    def said(threads: list, what: str) -> str:
        # (The first line of the program's own code, where one ran there.)
        code, line = next((t[3] for t in threads if t[3] is not None), threads[0][:2])
        born = sum(1 for t in threads if t[2])
        return (
            f"{what} ran on {_count(len(threads), 'other thread')} while the call ran as written "
            f"({born} of them started in that time; seen there: {code.co_qualname} at "
            f"{os.path.basename(code.co_filename)}:{line})"
        )

    seen = list(others.values())
    work = [t for t in seen if t[2] or t[3] is not None]
    rest = [t for t in seen if not (t[2] or t[3] is not None)]
    head = note = None
    if work:
        head = (
            f"{said(work, 'Python code')}, and operators made on another thread are in no figure here "
            "(the operator log is the calling thread's)"
        )
    if rest:
        note = (
            f"{said(rest, 'library code')}: if the call handed them work, the operators made there are in "
            "no figure here"
        )
    return head, note


def _report(report: Whole, fn: Callable, written: tuple, measured: dict, rows: list):
    """Fills ``report`` from the measured call, the call as written and the
    engine's rows."""
    names, sites, *rest = written
    if len(rest) > 1 and rest[1]:
        head, note = _threads(rest[1])
        if head is not None:
            report.unseen.append(head)
        if note is not None:
            report.notes.append(note)
    runs = measured["runs"]
    timeline = [
        (e[1], None if e[2] is None else runs[e[2]])
        for e in measured["events"]
        if e[0] == "op"
    ]
    report.timeline = timeline
    report.operators = len(timeline)
    report.in_regions = sum(1 for _, region in timeline if region is not None)
    report.regions = len(runs)
    report.interpreter_entries = _entries_to_interpreter(measured["events"])
    # (Of the calling thread: whole only where nothing was left unseen.)
    here = report.regions == 1 and report.in_regions == report.operators > 0
    report.whole = here and not report.unseen
    report.lowered = bool(measured.get("lowered"))
    # The cross-check: the engine's own counters of the same call.
    differs = []
    nested = measured.get("nested", 0)
    if (
        not report.regions + nested
        == measured["engine_runs"]
        == measured["engine_clock_runs"]
    ):
        differs.append(
            f"{report.regions + nested} region runs were marked; Trace.runs moved by {measured['engine_runs']}, "
            f"the executor's clock by {measured['engine_clock_runs']}"
        )
    if nested:
        report.notes.append(
            f"{_count(nested, 'region run')} ran under another region's run (a call that a pass merged into a "
            "region): part of the outer run in every figure here. The engine counts each on its own, and "
            "the merged call as one operator of the outer region where the log has what the call ran, so "
            "the cross-check has only the runs to compare"
        )
    elif report.in_regions != measured["engine_ops"]:
        differs.append(
            f"{report.in_regions} operators were logged between the marks; the regions that ran have "
            f"{measured['engine_ops']} ops"
        )
    if report.lowered:
        report.notes.append(
            f"the pass list lowers regions ({measured['lowered']} of those that ran): what a lowering runs is "
            "not the program's operators (compiled code logs none, the engine's copies of its results are "
            "the engine's), so the operators such a run holds are those of its trace (Trace.ops, by the "
            "graph of its operator log), and the cross-check has only the runs to compare"
        )
    report.engine = {
        "runs": measured["engine_runs"],
        "clock_runs": measured["engine_clock_runs"],
        "ops": measured["engine_ops"],
        "turned_away": measured["turned_away"],
        "misses": measured["misses"],
        "ran": measured["ran"],
        "rows": {},
        "differs": "; ".join(differs) or None,
    }
    report.agrees = not differs
    for row in rows:
        key = f"{row.get('kind')}: {row.get('state')}"
        report.engine["rows"][key] = report.engine["rows"].get(key, 0) + 1
    # The lines: the call as written, carried over by the operators' names.
    placed: list[Any] = [None] * len(timeline)
    matcher = difflib.SequenceMatcher(None, names, [n for n, _ in timeline], False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            placed[b + k] = sites[a + k]
    codes = _Codes(fn, sites)
    table = _Rows(rows, codes, measured, rest[0] if rest else None)
    # The operators that ran as written, by the row that covers them.
    unplaced: list[str] = []
    groups: dict[int, tuple[dict | None, Any, list]] = {}
    for (name, region), site in zip(timeline, placed):
        if region is not None:
            continue
        if not site:
            unplaced.append(name)
            continue
        table.under.update(id(code) for code, _ in site)
        row, at = table.covering(site)
        if row is not None:
            table.used.add(id(row))
        groups.setdefault(id(row), (row, at, []))[2].append((name, _author(site)))
    source = _Source()
    by_line: dict[tuple, Entry] = {}
    for row, at, made in groups.values():
        # Where the row names the instruction that decides (a line of its
        # function, or an operator of its log), that line is the entry's:
        # the line an author changes. Else each line that made an operator.
        decides = _decides(row, at, made) or table.beside(row, at) or _handler(row, at)
        for name, (code, line) in made:
            code, line = decides or (code, line)
            entry = by_line.get((code, line, id(row)))
            if entry is None:
                entry = by_line[code, line, id(row)] = _entry(row, code, line, measured)
                if entry.kind == "too-small" and row.get("lines") and at is code:
                    # (A block too small: what stands on its lines or
                    # next to them that the interpreter decides at.)
                    low, high = row["lines"]
                    entry.judgment += source.deciding(code, low - 1, high + 1)
            entry.operators += 1
            entry.names.append(name)
    entries = sorted(
        by_line.values(), key=lambda e: (-e.operators, e.file or "", e.line)
    )
    if unplaced:
        entries.append(
            Entry(
                file=None,
                line=0,
                source="",
                function="",
                kind="unplaced",
                judgment="operators of the measured call that the call as written did not make in this order: "
                "their lines are not known",
                rewrite=_whole_rewrites.rewrite("unplaced"),
                operators=len(unplaced),
                names=unplaced,
            )
        )
        report.notes.append(
            f"{len(unplaced)} of the {report.operators - report.in_regions} operators that ran as written have "
            "no line: the measured call and the call as written differ there"
        )
    ended = []
    for row, code in table.enders():
        named = _decides(row, code, [])
        line = named[1] if named else row["lines"][0]
        ended.append(_entry(row, code, line, measured))
    ended.sort(key=lambda e: (e.library, e.file or "", e.line))
    places = table.cuts()
    # What the engine has no row for, by (code, line, kind): two region
    # runs that meet, and a statement of the source that ends a block.
    unsaid: dict[tuple, Entry] = {}

    def said(code: Any, line: int, kind: str, judgment: str) -> Entry:
        entry = unsaid.get((code, line, kind))
        if entry is None:
            file = code.co_filename if code is not None else None
            entry = unsaid[code, line, kind] = Entry(
                file=file,
                line=line,
                source=_source(file, line),
                function=code.co_qualname if code is not None else "",
                kind=kind,
                judgment=judgment,
                rewrite=_whole_rewrites.rewrite(kind),
                library=file is not None and _library(file),
            )
        return entry

    # Two region runs that follow one another with no operator as written
    # between them: something ended the first. Where no row of the engine's
    # stands between the lines of the two, that is an entry of its own: at
    # the statement of the source that stands there, if one does.
    index, run, last = 0, -1, None
    for event in measured["events"]:
        if event[0] == "op":
            last, index = ("written" if event[2] is None else last), index + 1
            continue
        run += 1
        met, last = last == "run" and 0 < index < len(placed), "run"
        if not met:
            continue
        ran = f"{runs[run - 1]} ran, then {runs[run]}, and no operator as written between them"
        site, code, line, stmt = placed[index], None, 0, None
        if site:
            code, line = _author(site)
            front = next((n for c, n in placed[index - 1] or () if c is code), line)
            low, high = sorted((front, line))
            # (Where this operator's line is not behind the one in front,
            # the way between them goes round a loop: all of its body.)
            loop = source.loop(code, low, high) if line <= front else None
            if loop is not None:
                low, high = loop.line, loop.last
                ran += f", in the body of the {loop.word} of line {loop.line}"
            if any(c is code and a <= high and b >= low for c, a, b in places):
                continue
            stmt = source.between(code, low, high)
        if stmt is None:
            hint = source.deciding(code, low, high) if site else ""
            said(
                code,
                line,
                "between-regions",
                f"(no row of torch.vm.regions says what ends the region in front of this line: {ran})"
                f"{hint}",
            ).seams += 1
        else:
            said(
                code,
                stmt.line,
                stmt.kind,
                f"(no row of torch.vm.regions; read off the source) the {stmt.word} of this line stands "
                f"between two region runs: {ran}",
            ).seams += 1
    # The blocks of the call by code: (first line, last line) -> the
    # lines of the operators the call ran in it, and how many of them
    # ran as written under a row that says "too small".
    blocks: dict[Any, dict[tuple, list]] = {}
    for row, at, made in groups.values():
        if row is None or at is None or not row.get("lines"):
            continue
        if row.get("kind") != "block" or row.get("state") != "too small":
            continue
        block = blocks.setdefault(at, {}).setdefault(tuple(row["lines"]), [[], 0])
        block[0] += [line for _, (code, line) in made if code is at]
        block[1] += len(made)
    regions = {
        r["where"]: r for r in rows if r.get("state") == "region" and r.get("lines")
    }
    for (_, region), site in zip(timeline, placed):
        row = regions.get(region)
        if row is None or not site:
            continue
        code, line = _author(site)
        if codes.find(row["function"], row["lines"][0]) is code:
            blocks.setdefault(code, {}).setdefault(tuple(row["lines"]), [[], 0])[
                0
            ].append(line)
    for code, found in blocks.items():
        for stmt in source.statements(code):
            if stmt.kind == "loop":
                continue
            # The statement ends a block where the call ran operators
            # next to it on more than one side, some of them in a block
            # too small for a region, and no row of the engine's says
            # what else ends a region there.
            zones: dict[str, int] = {}
            low, high, joined = stmt.line, stmt.last, 0
            for (a, b), (lines, small) in found.items():
                zone = stmt.zone(a, b, lines) if lines else None
                if zone is not None:
                    zones[zone] = zones.get(zone, 0) + small
                    low, high, joined = min(low, a), max(high, b), joined + len(lines)
            if len(zones) < 2 or not any(zones.values()):
                continue
            if joined < measured.get("min_ops", 4):
                # (Joined they would still be fewer than a region needs:
                # the statement is not what keeps them out of one.)
                continue
            if any(c is code and a <= high and b >= low for c, a, b in places):
                continue
            said(
                code,
                stmt.line,
                stmt.kind,
                f"(no row of torch.vm.regions; read off the source) the {stmt.word} of this line ends a "
                "block of the engine's: the operators next to it ran in blocks of their own "
                f"({', '.join(sorted(zones))}), too small for a region",
            ).bounds += sum(zones.values())
    seams = sorted(unsaid.values(), key=lambda e: (e.file or "", e.line))
    if here:
        report.leftover = ended
    else:
        report.entries = entries + seams + ended
        if not report.operators:
            # (No operator: nothing to capture and nothing to list.)
            report.notes.append("the call ran no operator: there is nothing to hold")


def _own_rows(compiled: Callable, own: list | None) -> list[dict]:
    """The rows of ``torch.vm.regions(compiled)`` with the places made of
    the traces ``own`` alone (None: of every trace of the process, as
    ``torch.vm.regions`` has them). The rows of places are by qualname
    and lines, of every program of the process: those of another program
    of the same function, or of another function of that name, say what
    THAT one did, and a region of theirs "did not run" in this call for
    no reason of this call's."""
    import torch._rust_inductor as ri

    if own is None:
        return torch.vm.regions(compiled)
    # (`regions` reads the module's list; a trace another thread makes
    # meanwhile is appended to the list that stands there, and kept.)
    every, ri.traces = ri.traces, list(own)
    try:
        return torch.vm.regions(compiled)
    finally:
        made, ri.traces = ri.traces[len(own) :], every
        every.extend(made)


def whole(
    fn: Callable,
    /,
    *args: Any,
    strict: bool = False,
    calls: int = CALLS,
    passes: Any = None,
    **kwargs: Any,
) -> Whole:
    """Runs ``fn(*args, **kwargs)`` as ``torch.vm`` would and says whether
    the call comes WHOLE: one region run holds every tensor operator of
    the call. Where it does not, the report lists every place where a
    region ends or code runs as written: file, line, the line's text, the
    engine's judgment in its own words (the row of ``torch.vm.regions``)
    and what an author writes instead (the catalogue,
    ``torch.vm._whole_rewrites``); and how much of the call is in
    regions, as numbers. ``str(report)`` is the listing.

    ``fn``: a function or a module, or a function from ``torch.vm``. The
    checker makes a program of ITS OWN of it (``torch.vm(fn,
    passes=passes)``; of a function from ``torch.vm``: of the function it
    was made of, under its pass list unless ``passes`` gives another) and
    calls that ``calls`` times (40: behind the default schedule), then
    ``fn`` once as written under the operator log (which line makes which
    operator), then its program once more: the measured call. A function
    from ``torch.vm`` is never called: a look costs it nothing, and says
    nothing of what it learned in its own calls (a note says so in every
    such report). A function that writes, draws or counts does so
    ``calls`` + 2 times (``report.calls`` + ``report.programs`` in all at
    most: one call as written for every program that came so far).

    ``strict=True`` raises ``vm.NotWhole``, whose message is the listing,
    for a call that does not come whole. ``strict``, ``calls`` and
    ``passes`` are the checker's: a function that takes a keyword of
    one of those names is handed it through ``functools.partial``.

    One look runs at a time in a process: a look on another thread waits,
    and one from inside a call that is measured raises RuntimeError.
    While another thread runs Python of the caller's own a look is NOT
    SEEN WHOLE whenever that thread ran a line while the call ran as
    written, which is chance: ``strict=True`` is not steady there.

    The report: ``whole``; ``operators`` (the measured call's, one per
    operator the program called), ``in_regions`` (those that ran inside a
    region run), ``coverage`` (their share), ``regions`` (region runs),
    ``interpreter_entries`` (how often the interpreter ran between the
    call's first and last operator); ``entries`` (``file``, ``line``,
    ``source``, ``judgment``, ``kind``, ``rewrite``, ``operators``);
    ``engine`` and ``agrees``: the same call by the engine's own counters;
    ``unseen``: what the figures do not hold (operators on another
    thread; what a function handed in has learned at a place where the
    checker's program ran a region), ``measured``: False where no call
    can have a region (a trace
    function, a profiler, a mode: nothing is run, and the listing says
    why in its first line). torch/vm/_whole.py says what each figure
    means and what the checker cannot see."""
    import torch._rust_inductor as ri

    me = threading.get_ident()
    if _LOOKING == [me]:
        raise RuntimeError(
            "torch.vm.whole: called from inside a call it measures (the function calls torch.vm.whole on "
            "the thread of a look that runs): a look inside a look cannot be measured"
        )
    # ONE LOOK AT A TIME, in the process: another thread's look waits.
    with _LOOK:
        _LOOKING.append(me)
        before = {id(t) for t in ri.traces}
        try:
            return _look(fn, args, kwargs, strict, calls, passes)
        finally:
            _LOOKING.clear()
            for t in ri.traces:
                if id(t) not in before:
                    _OURS[id(t)] = t


def _look(
    fn: Callable, args: tuple, kwargs: dict, strict: bool, calls: int, passes: Any
):
    """``whole``, under the lock of the looks."""
    import torch._rust_inductor as ri
    import torch.vm as vm

    program = getattr(fn, "__vm_program__", None)
    written = fn if program is None else program.fn
    verify = False
    handed, learned = None, []
    if program is not None and not isinstance(program, vm._Plain):
        verify = program.pipeline.verify
        handed = "its pass list" if passes is None else "the pass list given"
        if passes is None:
            passes = program.passes
        most = getattr(program.regions, "variants", None)
        if program.calls > (getattr(program.regions, "at", None) or 0) + 1:
            # What torch.vm.regions has for the function handed in, in
            # front of this look, of the traces that no look made (by its
            # name, as that report is: another function of that name and
            # those lines is among them): its places that are no region
            # and are not too small, and those whose variants are used up.
            theirs = [t for t in ri.traces if _OURS.get(id(t)) is not t]
            learned = [
                r
                for r in _own_rows(fn, theirs)
                if r.get("kind") in ("block", "span")
                and r.get("function") == getattr(written, "__qualname__", None)
                and (
                    r.get("state") not in ("region", "too small")
                    or (most is not None and (r.get("variants") or 0) >= most)
                )
            ]
    report = Whole(getattr(written, "__qualname__", None) or type(written).__name__)
    rust = vm._runtime()
    why = _unmeasurable(rust)
    if why is not None:
        report.measured = False
        report.unseen.append(why)
        if strict:
            raise NotWhole(report)
        return report
    global _TOOL_FRAMES
    # The engine's rows of calls that stand there before this look, by
    # (qualname, line, judgment), as torch.vm.regions makes its rows of
    # them: one of these at a line of this call may be another's.
    earlier = {(c.rpartition("@")[0], n, why) for c, n, why in rust._cfg_impure()}
    # A trace the engine begins in the measured call finds the window of
    # the operator log taken, gives the trace up and closes the place for
    # good, in the program that was called: one of the checker's own,
    # which is thrown away for another with more calls in front.
    taken: list[str] = []
    stand, attempt, restarts, tooled = _Stand(), 0, 0, 0
    while True:
        ahead = AHEAD[attempt]
        first = len(ri.traces)
        compiled = vm.vm(written, passes=passes, verify=verify)
        program = compiled.__vm_program__
        report.programs += 1
        # The programs of the caller's own that a call of this round
        # met: each ran its function as written there.
        found: dict[int, Any] = {}
        with stand.bound(program, found):
            for _ in range(calls + ahead):
                compiled(*args, **kwargs)
                report.calls += 1
                if found and (stand.programs or len(found) > _STAND_MOST):
                    # (Still another one, or very many: begin again now.)
                    break
        if not found:
            tooled = _tool_frames(rust)
            try:
                with stand.bound(program, found, written=True):
                    as_written = _as_written(written, args, kwargs)
            finally:
                tooled = _tool_frames(rust) - tooled
                _TOOL_FRAMES += tooled
        measured: dict = {}
        if not found:
            with stand.bound(program, found):
                measured = _measure(compiled, args, kwargs, first)
            report.calls += 1
            # (The records of the traces the window refused are the
            # checker's doing in programs that are thrown away: no row of
            # the process.)
            for t in measured["traced"]:
                if _WINDOW in (t.why or "") and t in ri.traces:
                    ri.traces.remove(t)
        if found:
            # A call of the checker's met functions from torch.vm of the
            # caller's own (in the measured call too: that call is then
            # no measurement). From here on programs of the checker's
            # stand in for them, and the calls begin again so that they
            # learn.
            stand.add(found)
            restarts += 1
            if restarts > _RESTARTS:
                report.measured = False
                report.unseen.append(
                    f"the checker's calls met a function from torch.vm that they had not met before, in "
                    f"{restarts} rounds in a row (the last: {stand.names(found.values())}; one that is made "
                    "anew inside the call?). The measured call was not made: the checker enters no program "
                    "of the caller's, under whose window a trace is refused for good: it makes a program of "
                    "its own for each such function, and cannot for one that is another in every call"
                )
                if strict:
                    raise NotWhole(report)
                return report
            continue
        if not measured["taken"]:
            break
        places = ", ".join(sorted(set(measured["taken"])))
        taken.append(
            f"{places} in call {calls + ahead + 1} of program {report.programs}"
        )
        stand.remake()
        attempt += 1
        if attempt == len(AHEAD):
            raise RuntimeError(
                f"torch.vm.whole: the engine began a trace in the measured call of each of {len(AHEAD)} programs "
                f"the checker made of {report.name} ({'; '.join(taken)}). A call the engine traces a place in "
                "cannot be measured: its trace needs the window of the operator log, which the measurement "
                f"holds. Either `calls={calls}` puts the measured call where the schedule still traces (the "
                f"default, {CALLS}, is behind it), or the function does something new in every call (an input "
                "that grows, a path drawn at random): measure it where it has settled."
            )
    if taken:
        report.notes.append(
            f"the engine began a trace in the measured call ({'; '.join(taken)}), which cannot be measured: "
            f"that program of the checker's was thrown away, and this is the measured call of program "
            f"{report.programs}, its call {program.calls}"
        )
    if handed is not None:
        report.notes.append(
            f"{report.name} was handed in as a function from torch.vm: it was not called. The figures are of "
            f"a program of the checker's own of the same function under {handed}, and say nothing of what "
            "the function handed in has learned in its own calls"
        )
    if stand.programs:
        report.notes.append(
            f"the checker's calls met {_count(len(stand.programs), 'function')} from torch.vm of the caller's "
            f"own ({stand.names()}) and entered none: where a call met one it ran as written and the calls "
            "began again, and from then on a program of the checker's own stood in for each (the same "
            "function under the same pass list). So this says nothing of what THEY have learned, and the "
            "look cost them no call and no trace"
        )
    if measured["foreign"]:
        report.notes.append(
            f"a region of a program that is not the checker's ran in the measured call "
            f"({', '.join(measured['foreign'])}): one that was entered by another door than its function's "
            "call. It ran under the checker's window as it is, and its places are not among the rows of "
            "this listing"
        )
    # A trace the engine began in the measured call and gave up for a
    # reason of its own: the call is measured, and the place's row says
    # the reason.
    report.settled = not measured["traced"]
    if not report.settled:
        report.notes.append(
            f"the engine began a trace in the measured call and gave it up: "
            f"{', '.join(sorted({t.name for t in measured['traced']}))}"
        )
    if isinstance(program, vm._Plain):
        report.notes.append(program.why)
    else:
        measured["variants"] = getattr(program.regions, "variants", None)
        # Where the measured call stands in the program's schedule.
        at = getattr(program.regions, "at", None)
        cold = getattr(program.cfg.builtin.get("bypass_cold"), "at", None)
        if program.regions is None:
            measured["no_regions"] = (
                "the pass list has no vm.Regions pass, and no code has a region under it"
            )
            report.notes.append(measured["no_regions"])
        elif at is not None and program.calls <= at + 1:
            measured["early"] = (
                f"the measured call is call {program.calls} of its program, in front of the schedule: regions "
                f"are traced in call {at + 1} (Regions.at == {at}) and run from call {at + 2}"
            )
            report.notes.append(f"{measured['early']}; nothing can be in a region yet")
        elif cold is not None and program.calls <= cold:
            report.notes.append(
                f"the measured call is call {program.calls} of its program, in front of the call from which code "
                f"without a region is left to CPython (BypassCold.at == {cold}): a region that is lost behind "
                "it is not seen"
            )
    measured["module"] = _module_object(written)
    measured["earlier"] = earlier
    measured["min_ops"] = ri.MIN_OPS
    # The places are those of the traces of this look's programs.
    rows = _own_rows(compiled, ri.traces[first:])
    if len(rust._cfg_impure()) >= _MAX_ROWS:
        report.notes.append(
            f"the engine's table of the instructions that end a region is full ({_MAX_ROWS} rows, of every "
            "function this process put on the VM): it has no row for what was planned since, so an entry "
            "of this listing may be missing or say `too-small` where a call or a store ends the region. "
            "Look in a new process"
        )
    if tooled:
        report.notes.append(
            f"while the call ran as written the engine ran {tooled} frames on CPython because the checker's "
            "line tool was set (of a compiled function on another thread): its row 'every function' counts "
            "them from now on"
        )
    if _TOOL_FRAMES and _tool_frames(rust) == _TOOL_FRAMES:
        # Every frame of the engine's row "every function" is the checker's
        # doing (this check or one before it): the row is no entry.
        rows = [
            r
            for r in rows
            if not (r.get("where") == "every function" and r.get("kind") == "function")
            or "while a tool was set" not in (r.get("why") or "")
        ]
    _report(report, written, as_written, measured, rows)
    if learned:
        # The function handed in has places of its own that are no
        # region. Where the program measured here has a region that ran
        # at such a place, the figures are not of what was handed in.
        ran = {r["where"] for r in rows if measured["ran"].get(r.get("where"))}
        full = " (every variant the place may have is taken: a call whose inputs are of another kind than theirs runs no region there)"
        said = "; ".join(
            f"{r['where']}: {_text(r)}{full if r.get('state') == 'region' else ''}"
            for r in learned[:3]
        )
        more = f" (and {len(learned) - 3} more)" if len(learned) > 3 else ""
        if any(r["where"] in ran for r in learned):
            report.unseen.append(
                f"the function handed in may have LEARNED another thing than the program measured: "
                f"torch.vm.regions says of it (by its name), in front of this look: {said}{more}; the "
                "checker's own program ran a region there. What the function handed in runs in its own "
                "calls is not measured: call it and read torch.vm.regions, or hand in the function as "
                "written for what the code alone comes to"
            )
            if report.beside.startswith("On the calling"):
                report.beside = "On a program of the checker's own" + (
                    ", the calling thread alone" if len(report.unseen) > 1 else ""
                )
            report.whole = False
    if strict and not report.whole:
        raise NotWhole(report)
    return report
