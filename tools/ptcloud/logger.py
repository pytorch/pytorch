"""ptcloud's log, on stderr so your command's output on stdout stays untouched. Each
line starts with "ptcloud", the time and the level, except the builder's output: logged
with extra=VERBATIM, it passes through as the builder printed it. Colors are for
terminals only, and not with NO_COLOR set or TERM=dumb."""

import contextlib
import logging
import os
import re
import sys
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any, TextIO


# SGR codes: the numbers in ANSI escapes that set color and style
_RESET = 0
_BOLD = 1
_DIM = 2
_RED = 31
_GREEN = 32
_YELLOW = 33
_MAGENTA = 35
_CYAN = 36
_ANSI = re.compile(r"\033\[[\d;]*[mK]")  # SGR color and GCC's trailing line-erase codes
# Each level's name and color, least severe first
_LEVELS = {
    logging.DEBUG: ("debug", _CYAN),
    logging.INFO: ("info", _GREEN),
    logging.WARNING: ("warn", _YELLOW),
    logging.ERROR: ("error", _RED),
}
LEVEL_WIDTH = max(len(name) for name, _ in _LEVELS.values())
# The levels by name: ptcloud's --log-level choices
LEVEL_NAMES = {name: level for level, (name, _) in _LEVELS.items()}
# The columns a line's start takes, before its message
MARGIN = len("ptcloud 00:00:00 ") + LEVEL_WIDTH + 1
VERBATIM = {"verbatim": True}
# With these as extra: a line that continues the last one, without a start of its own
# (its "margin" is a name to put there), and a line that rings the terminal's bell
CONTINUED = {"continued": True}
RING = {"ring": True}

# Not the root logger, which gets the debug messages of Modal's gRPC libraries
log = logging.getLogger("ptcloud")
log.addHandler(logging.NullHandler())  # quiet until setup_logger, as in tests
# Stress summarizes several runs, so individual run details move to debug.
detail_level = ContextVar("ptcloud_detail_level", default=logging.INFO)


def ansi(text: str, code: int | str) -> str:
    return f"\033[{code}m{text}\033[{_RESET}m"


def red(text: str) -> str:
    return ansi(text, _RED)


def magenta(text: str) -> str:
    return ansi(text, _MAGENTA)


def bold(text: str) -> str:
    return ansi(text, _BOLD)


def dim(text: str) -> str:
    return ansi(text, _DIM)


def colored(stream: Any = None) -> bool:
    """Whether this stream takes color: a terminal, without NO_COLOR or TERM=dumb."""
    target = sys.stderr if stream is None else stream
    plain = "NO_COLOR" in os.environ or os.environ.get("TERM") == "dumb"
    return hasattr(target, "isatty") and target.isatty() and not plain


def strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


class _Formatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        line = self.styled(record)
        return line if colored() else strip_ansi(line)

    def styled(self, record: logging.LogRecord) -> str:
        if getattr(record, "verbatim", False):
            return record.getMessage()
        if getattr(record, "continued", False):
            name = getattr(record, "margin", "")
            style = getattr(record, "margin_style", dim)
            pad = " " * (MARGIN - 1 - len(name))
            return f"{pad}{style(name) if name else ''} {record.getMessage()}"
        name, color = _LEVELS[record.levelno]
        when = dim(self.formatTime(record, "%H:%M:%S"))
        level = ansi(name.rjust(LEVEL_WIDTH), color)
        line = f"{dim('ptcloud')} {when} {level} {record.getMessage()}"
        ring = getattr(record, "ring", False) and sys.stderr.isatty()
        return f"\a{line}" if ring else line


# Any: for a while, test's progress stands in for stderr (through, below)
_HANDLER: "logging.StreamHandler[Any]" = logging.StreamHandler(sys.stderr)
_HANDLER.setFormatter(_Formatter())


def setup_logger() -> None:
    """Log at info until the caller sets another level."""
    log.addHandler(_HANDLER)
    log.setLevel(logging.INFO)
    log.propagate = False
    # On an early exit it prints every call to Modal that is still under way
    logging.getLogger("asyncio").setLevel(logging.CRITICAL)


def terminal() -> TextIO | None:
    """The terminal that shows the log's lines at info, if one does."""
    shown = _HANDLER in log.handlers and log.isEnabledFor(logging.INFO)
    plain = os.environ.get("TERM") == "dumb"  # it takes no control sequences
    return sys.stderr if shown and sys.stderr.isatty() and not plain else None


@contextlib.contextmanager
def through(stream: Any) -> Iterator[None]:
    """For the block, the log's lines are written to the stream, not to stderr."""
    stderr = _HANDLER.setStream(stream)
    try:
        yield
    finally:
        _HANDLER.setStream(stderr)
