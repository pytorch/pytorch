"""The host's own time: settings of the process that a compiled function's
entry runs faster under, for the callable of ``torch.vm`` or of
``torch.compile`` alike. Nothing here is on by default, and nothing in the
library calls it.

    from torch.vm.library import host

    done = host.huge_pages()        # now: says what it did
    behind = host.after_calls(16)   # or once, behind the 16th call
    for batch in batches:
        out = fn(batch)
        behind()                    # behind.report: None until then

``huge_pages()`` asks the kernel to keep the process's heap and its other
private anonymous memory in transparent huge pages. Before a compiled
function runs, its entry reads what it was made for (the modules, their
dicts, the parameters, the inputs a recorded graph was bound to): some
thousands of small objects all over the heap, once a call. In 4 KB pages
much of that time is misses of the address translation cache; in 2 MB
pages the same reads stay inside a few entries of it. Nothing the program
computes depends on it. Ask once the compiled function, what it checks
and what it recorded exist: ``after_calls(N)`` does that behind the N-th
call.

What it assumes, and what it does where that does not hold. It never
raises; the report's ``said`` is the sentence:

  Linux                         elsewhere nothing is asked
  transparent huge pages set    the file ``enabled`` under
  to ``madvise`` or ``always``  /sys/kernel/mm/transparent_hugepage; where
                                it says ``never`` or cannot be read,
                                nothing is asked
  ``madvise`` in the C library  without it nothing is asked
  ``MADV_COLLAPSE`` (Linux      where the kernel turns it down, the ranges
  6.1)                          stay asked for (``MADV_HUGEPAGE``) and the
                                kernel fills them in its own time:
                                ``collapsed`` counts what it did at once

A huge page is whole: resident memory grows by what the ranges had not
touched. A second call asks for the same ranges again, which changes
nothing that is already so.
"""

import ctypes
import sys
from dataclasses import dataclass
from typing import Any


__all__ = ["HugePages", "after_calls", "huge_pages"]

PAGE = 2 << 20
_SETTING = "/sys/kernel/mm/transparent_hugepage/enabled"
_MADV_HUGEPAGE, _MADV_COLLAPSE = 14, 25


@dataclass(frozen=True)
class HugePages:
    """What ``huge_pages()`` did: the bytes in the ranges it asked for, the
    bytes the kernel put into huge pages at once, how many ranges, and the
    sentence."""

    asked: int
    collapsed: int
    ranges: int
    said: str


def _setting() -> str:
    """The word in brackets of the kernel's setting ("" where there is
    none to read)."""
    try:
        with open(_SETTING, encoding="ascii") as f:
            text = f.read()
    except OSError:
        return ""
    return text.partition("[")[2].partition("]")[0]


def _madvise() -> Any:
    try:
        call = ctypes.CDLL(None, use_errno=True).madvise
    except (OSError, AttributeError):
        return None
    call.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    call.restype = ctypes.c_int
    return call


def _ranges(minimum: int) -> list[tuple[int, int]]:
    """The process's heap and its private anonymous memory that it may
    write, as (start, length) of whole huge pages, each at least
    ``minimum`` bytes: no file, no device, not the process's own stack (a
    thread's stack is anonymous memory like any other)."""
    try:
        with open("/proc/self/maps", encoding="ascii", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return []
    out = []
    for line in lines:
        fields = line.split(None, 5)
        if len(fields) < 5 or fields[1][:2] != "rw" or fields[1][3:4] != "p":
            continue
        if len(fields) == 6 and fields[5].strip() != "[heap]":
            continue
        first, _, last = fields[0].partition("-")
        try:
            start, end = int(first, 16), int(last, 16)
        except ValueError:
            continue
        start = -(-start // PAGE) * PAGE
        end = end // PAGE * PAGE
        if end - start >= max(minimum, PAGE):
            out.append((start, end - start))
    return out


def huge_pages(minimum: int = PAGE) -> HugePages:
    """Asks the kernel to keep the heap and the private anonymous memory of
    this process in transparent huge pages (ranges of at least ``minimum``
    bytes), and to make them of what is there now. Returns what it did;
    never raises (see the module)."""
    if not sys.platform.startswith("linux"):
        return HugePages(0, 0, 0, f"nothing was asked: {sys.platform} is not Linux")
    setting = _setting()
    if setting not in ("madvise", "always"):
        found = f"set to {setting}" if setting else "not to be read"
        return HugePages(
            0, 0, 0, f"nothing was asked: transparent huge pages are {found}"
        )
    madvise = _madvise()
    if madvise is None:
        return HugePages(0, 0, 0, "nothing was asked: the C library has no madvise")
    asked = collapsed = ranges = 0
    for start, length in _ranges(minimum):
        if madvise(start, length, _MADV_HUGEPAGE) != 0:
            continue
        asked += length
        ranges += 1
        if madvise(start, length, _MADV_COLLAPSE) == 0:
            collapsed += length
    megabytes = f"{asked >> 20} MB in {ranges} range(s)"
    if not ranges:
        said = "nothing was asked: the kernel took no range of the process"
    elif collapsed:
        said = f"asked for {megabytes}; {collapsed >> 20} MB are in huge pages now"
    else:
        said = f"asked for {megabytes}; the kernel fills them in its own time"
    return HugePages(asked, collapsed, ranges, said)


class _Behind:
    """``huge_pages()`` once, behind the ``after``-th call of this."""

    def __init__(self, after: int, minimum: int) -> None:
        self.left = after
        self.minimum = minimum
        self.report: HugePages | None = None

    def __call__(self) -> HugePages | None:
        if self.left > 0:
            self.left -= 1
            if self.left == 0:
                self.report = huge_pages(self.minimum)
        return self.report


def after_calls(after: int = 16, minimum: int = PAGE) -> _Behind:
    """A callable to call behind every call of a compiled function: behind
    the ``after``-th it does ``huge_pages(minimum)``, once. It returns the
    report from then on (``None`` before), which is also its ``report``."""
    if isinstance(after, bool) or not isinstance(after, int) or after < 1:
        raise ValueError(f"after is a whole number from 1: got {after!r}")
    return _Behind(after, minimum)


CATALOG: list[dict[str, Any]] = [
    {
        "name": "torch.vm.library.host.huge_pages",
        "needs": "the host's own time: the process's heap in huge pages, for the reads of a compiled function's entry",
        "knobs": {
            "minimum": ("the smallest range that is asked for, in bytes", PAGE),
        },
        "regime": "a compiled function whose entry reads thousands of objects a call (a 28-layer model's modules, a recorded graph's inputs); measured in a tuning run under torch.compile on that model's decode step, called once behind the 16th call: the host's time of a call 137 -> 106 us; not measured under torch.vm; off unless called",
        "guard": "never raises and says what it did: nothing is asked off Linux, where transparent huge pages are set to never (or the setting cannot be read) and without madvise; where the kernel turns MADV_COLLAPSE down (before Linux 6.1) the ranges stay asked for; resident memory grows by what the ranges had not touched; nothing the program computes depends on it",
        "example": "library_catalog host",
    },
    {
        "name": "torch.vm.library.host.after_calls",
        "needs": "the host's own time: huge_pages() once, behind the N-th call, when what the entry reads exists",
        "knobs": {
            "after": ("the call behind which it is done, a whole number from 1", 16),
            "minimum": ("handed to huge_pages", PAGE),
        },
        "regime": "called behind every call of the compiled function; one comparison a call before and after the one that asks",
        "guard": "huge_pages()'s; its report is None until the call that asks",
        "example": "library_catalog host",
    },
]
