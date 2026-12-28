"""What ptcloud test shows while its containers collect and run: on a terminal a block
under the log's lines, drawn anew in place, elsewhere a line of the log when there is
news. Both show what a Collecting or a Running knows, which test.py keeps current."""

import contextlib
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import TextIO, TYPE_CHECKING

from tools.ptcloud.common import count
from tools.ptcloud.logger import (
    ansi,
    bold,
    colored,
    detail_level,
    dim,
    LEVEL_WIDTH,
    log,
    magenta,
    MARGIN,
    red,
    strip_ansi,
    terminal,
    through,
)
from tools.ptcloud.worker import Ran


if TYPE_CHECKING:
    from tools.ptcloud.test import Shard


COLUMNS = 80  # what the lines keep to, as the rest of the log does
# Where a line has its level, the block has arrows. While containers work, a light with a
# tail runs over them: to the left while they collect, to the right while they test. The
# arrow, which way the light goes, and the SGR codes of its shades, the brightest first
INWARD = "‹", -1, ("38;5;215", "38;5;208", "38;5;130")  # orange
OUTWARD = "›", 1, ("1;92", "32", "2;32")  # green
FRAME_SECONDS = 0.09  # between two drawings of the block
POLL_SECONDS = 2  # between two questions to Modal
LAST_SECONDS = 10  # for the answers to a block's last questions, at most
ROWS = 8  # of test processes at most, and fewer in a short terminal
TIP_SECONDS = 180  # without a container, before the block says what you can do
# Where the log is not on a terminal: a line after QUIET_SECONDS without one, and no
# two within APART_SECONDS
QUIET_SECONDS = 300
APART_SECONDS = 15
# Modal's GPUs that PyTorch's CI tests on as well, for the tip to name
CI_GPUS = ("L4", "A10", "T4")
# What a run's seconds go to: "waiting" while there is no container
DOING = ("waiting", "collecting", "running")
# Drop the percentage last when a progress line has to fit a narrow terminal.
GIVE_WAY = ("cost", "took", "fleet", "share")
# What a terminal takes (ECMA-48, and xterm's control sequences)
UP = "\r\033[{}A"  # to the start of the row so many rows up
END = "\033[K\n"  # erase the rest of the row, and go to the next
BELOW = "\033[J"  # erase from here down
WRAP = "\033[?7{}"  # h: a row too long goes on in the next, l: it is cut
CURSOR = "\033[?25{}"  # h: shown, l: hidden
TITLE = "\033]2;{}\a"  # name the window
TITLES = "\033[{};2t"  # 22: keep the window's name, 23: bring it back

Style = Callable[[str], str]
Row = list[tuple[str, Style | None]]  # a row's text, in parts that may have a style


def span(seconds: float) -> str:
    """A length of time in its largest units: 40 s, 6 min, 1 h 12 min."""
    if round(seconds) < 60:
        return f"{max(round(seconds), 1)} s"
    hours, minutes = divmod(round(seconds / 60), 60)
    if not hours:
        return f"{minutes} min"
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def clock(seconds: float) -> str:
    """Minutes and seconds, as a timer shows them: 2:29."""
    return "{}:{:02}".format(*divmod(int(seconds), 60))


def paint(row: Row) -> str:
    return "".join(style(text) if style else text for text, style in row)


def fitted(facts: dict[str, Row], width: int) -> Row:
    """The facts, each by its name, in one row, so wide at most: those in GIVE_WAY
    go, in that order, until the rest fit. A bullet parts them, but for what the
    containers are doing: the fact after it goes on from that word."""
    for gone in (None, *GIVE_WAY):
        facts = {name: fact for name, fact in facts.items() if name != gone}
        row: Row = []
        for name, fact in facts.items():
            row += [*fact, (" ", None) if name == "doing" else (" • ", dim)]
        row = row[:-1]  # without the last fact's
        if sum(len(text) for text, _ in row) <= width:
            break
    return row


@dataclass
class Meter:
    """What a run's containers and its build cost: Modal says every so often how many
    containers there are, and bills each of them."""

    gpu: str | None  # each container's, as --gpu names them
    rate: Decimal  # dollars a container bills an hour
    built: Decimal = Decimal(0)  # dollars the run's build billed, if it built
    began: float = field(default_factory=time.monotonic)
    ask: Callable[[], int] | None = None  # how many containers there are
    # As of the last answer: the container-seconds, when that was, and how many there were
    last: tuple[float, float, int] = (0.0, 0.0, 0)
    lock: threading.Lock = field(default_factory=threading.Lock)  # for late answers
    doing: str = "waiting"  # what the run does where it has a container
    # What its seconds went to, until the last answer or its end
    spent: dict[str, float] = field(default_factory=lambda: dict.fromkeys(DOING, 0.0))
    ended: float | None = None

    @property
    def up(self) -> int:
        return self.last[2]

    def known(self) -> bool:
        """Whether Modal has said how many containers there are, once there can be any."""
        return self.ask is None or self.last[1] > 0

    def look(self) -> None:
        """Ask Modal. While it doesn't say, there are as many as before."""
        if self.ask is None or self.ended is not None:
            return
        up = self.ask()
        with self.lock:
            if self.ended is None:  # else the run is over
                now = time.monotonic()
                self.count(now)
                self.last = self.seconds(now), now, up

    def count(self, now: float) -> None:
        """Add the seconds since the last answer to what they went to."""
        since = self.last[1] or self.began
        self.spent[self.doing if self.up else "waiting"] += now - since

    def seconds(self, now: float) -> float:
        """The container-seconds until now, or until the run ended."""
        used, asked, up = self.last
        return used + up * max(min(now, self.ended or now) - asked, 0)

    def dollars(self, now: float) -> Decimal:
        """What the run has billed so far: its build and its containers."""
        return self.built + self.rate * Decimal(self.seconds(now)) / 3600

    def end(self) -> float:
        with self.lock:
            if self.ended is None:
                self.ended = time.monotonic()
                self.count(self.ended)
            return self.ended

    def named(self, containers: int) -> str:
        """So many containers, by their GPUs if they have any: 2 L4, no L4."""
        if not containers:
            return f"no {self.gpu or 'container'}"
        if self.gpu is None:
            return count(containers, "container")
        return f"{containers} {self.gpu}"

    def where(self) -> str:
        """2 s with no L4 • 16 s collecting • 1 min running"""
        names = {"waiting": f"with {self.named(0)}"}
        spent = [(s, names.get(doing, doing)) for doing, s in self.spent.items()]
        return dim(" • ").join(f"{span(s)} {doing}" for s, doing in spent if s > 0)


def price(meters: Sequence[Meter], now: float) -> str:
    """What runs have billed so far: ~$1.90, as the estimate it is."""
    if not all(meter.known() for meter in meters):
        return "cost unknown"
    return f"~${sum(meter.dollars(now) for meter in meters):.2f}"


@dataclass
class Collecting:
    """What ptcloud knows while test files are collected."""

    doing = "collecting"
    meter: Meter
    files: int
    calls: int = 1  # those that aren't back: a container collects the files of each
    back: set[int] = field(default_factory=set)  # the requests that have an answer

    def working(self) -> bool:
        return self.meter.up > 0

    def waiting(self) -> bool:
        return not (self.meter.up or self.meter.last[0] or self.back)

    def news(self) -> tuple[int, int]:
        """What a new line is for when it grows: the containers, and the tenths of
        the files that are back."""
        return self.meter.up, 10 * len(self.back) // self.files

    def title(self) -> str:
        if self.waiting():
            return f"ptcloud: {self.meter.named(0)} yet"
        return "ptcloud: collecting"


@dataclass(frozen=True)
class Flight:
    """A container on a shard, as it last said."""

    container: str  # its Modal id
    slot: int  # which of the container's slots the shard has, from 1
    done: Mapping[str, int]  # how many tests of each test file have ended
    file: str | None  # the one that runs
    test: str | None  # the test that runs there, if one does
    since: float  # when that file was first heard of


@dataclass
class Running:
    """What ptcloud knows while shards run."""

    doing = "running"
    meter: Meter
    shards: "Sequence[Shard]"  # a shard's number is its place here, from 1
    max_containers: int | None = None  # container cap (None means unbounded)
    procs: int = 1  # concurrent shards per container
    back: list[Ran | Exception] = field(default_factory=list)  # as they come
    # Active/last Flight per shard (so one container can run multiple shards at once)
    started: dict[int, Flight] = field(default_factory=dict)
    restarted: set[int] = field(default_factory=set)
    stopped: set[str] = field(default_factory=set)  # containers, on slow machines
    # Modal container id -> 1-based display number in order of first appearance
    containers: dict[str, int] = field(default_factory=dict)
    failed: int = 0  # tests of the shards that are back
    began: float = field(default_factory=time.monotonic)  # when the shards went out

    def report(
        self,
        shard: int,
        container: str,
        slot: int,
        done: Mapping[str, int],
        file: str | None,
        test: str | None,
    ) -> None:
        """A container says which of its slots a shard has, which no other container
        runs any more, and how far the shard is."""
        if container in self.stopped:  # its last words
            return
        last = self.started.get(shard)
        if last and last.container != container:
            self.restarted.add(shard)
            last = None
        since = last.since if last and last.file == file else time.monotonic()
        if container not in self.containers:
            self.containers = {**self.containers, container: len(self.containers) + 1}
        flight = Flight(container, slot, done, file, test, since)
        self.started = {**self.started, shard: flight}

    def returned(self) -> set[int]:
        """The shard numbers that have come back."""
        return {ran["shard"] for ran in self.back if not isinstance(ran, Exception)}

    def flying(self) -> dict[int, Flight]:
        """The shards in flight, by their numbers: neither back nor on a container that
        was stopped."""
        back, gone, shards = self.returned(), self.stopped, self.started.items()
        return {n: f for n, f in shards if n not in back and f.container not in gone}

    def working(self) -> bool:
        return bool(self.flying())

    def tests(self) -> tuple[int, int]:
        """How many tests have ended: those of the shards that are back, and those
        the containers say have on the shards they run. And how many there are."""
        back = sum(self.shards[n - 1].size for n in self.returned())
        flying = sum(sum(flight.done.values()) for flight in self.flying().values())
        return back + flying, sum(shard.size for shard in self.shards)

    def wanted(self) -> int:
        r"""Count containers that can work on the remaining dispatched shards."""
        returned = self.returned()
        pools = [s.pool for n, s in enumerate(self.shards, 1) if n not in returned]
        # A shard that Modal lost doesn't say which it was: a solo one, if any is out
        lost = sum(isinstance(item, Exception) for item in self.back)
        left = max(len(pools) - lost, 0)
        pool_left = min(len(pools) - pools.count("solo"), left)
        total = math.ceil(pool_left / self.procs) + left - pool_left
        return total if self.max_containers is None else min(self.max_containers, total)

    def news(self) -> tuple[int, int]:
        """What a new line is for when it grows: the containers, and the tenths of
        the tests that have ended."""
        ended, tests = self.tests()
        return self.meter.up, 10 * ended // tests

    def title(self) -> str:
        ended, tests = self.tests()
        failed = f" • {self.failed:,} failed" if self.failed else ""
        return f"ptcloud {100 * ended // tests}%{failed}"


def fleet(containers: int, wanted: int, gpu: str | None) -> Row:
    r"""Show how many of the containers that can take work are available."""
    most = wanted or containers
    if not most:
        return [(f"no {gpu or 'container'}", None)]
    have = f"{min(containers, most):,}"
    unit = gpu or count(most, "container").partition(" ")[2]
    return [(f"{have}/{wanted:,}" if wanted else have, None), (f" {unit}", dim)]


def facts(states: Sequence[Collecting | Running], now: float) -> dict[str, Row]:
    r"""Summarize active machines in one phase, timed from the earliest start."""
    first = states[0]
    if len(states) == 1 and isinstance(first, Collecting) and first.waiting():
        meter = first.meter
        wait: dict[str, Row] = {"state": [(f"{meter.named(0)} yet", None)]}
        wait["waited"] = [(clock(now - meter.began), None)]
        if meter.built:
            wait["cost"] = [(f"build ~${meter.built:.2f}", magenta)]
        elif meter.known():
            wait["cost"] = [("nothing billed", dim)]
        return wait
    doing, unit = (
        ("collecting", "file") if isinstance(first, Collecting) else ("testing", "test")
    )
    done = total = failed = have = wanted = 0
    since = now
    for state in states:
        meter = state.meter
        if isinstance(state, Collecting):
            done += len(state.back)
            total += state.files
            start, need = meter.began, state.calls
        else:
            ended, tests = state.tests()
            done += ended
            total += tests
            failed += state.failed
            start, need = state.began, state.wanted()
        since = min(since, start)
        # A spare container on one machine cannot cover a shortage on another.
        have += min(meter.up, need)
        wanted += need

    said: dict[str, Row] = {"doing": [(doing, None)]}
    said["share"] = [(f"{100 * done // total}%", bold)]
    said["count"] = [(f"{done:,}", None), (f"/{count(total, unit)}", dim)]
    if failed:
        said["failed"] = [(f"{failed:,} FAILED", red)]
    if not wanted:
        have = sum(state.meter.up for state in states)
    gpu = first.meter.gpu if len(states) == 1 else None
    said["fleet"] = fleet(have, wanted, gpu)
    said["took"] = [(clock(now - since), None)]
    said["cost"] = [(price([state.meter for state in states], now), magenta)]
    return said


def process_rows(
    states: Sequence[Running], now: float, most: int, width: int
) -> list[Row]:
    r"""Show processes across all machines, longest on their current file first."""
    running = []
    for state in states:
        for number, flight in state.flying().items():
            ids = state.shards[number - 1].tests.get(flight.file or "", [])
            done = flight.done.get(flight.file or "", 0)
            if done < len(ids):  # a file runs, and has tests left
                place = f"({state.containers[flight.container]}.{flight.slot})"
                runner = state.meter.gpu or "CPU"
                running.append((flight, runner, place, done, len(ids)))
    running.sort(key=lambda row: row[0].since)
    shown = running[:most]
    if not shown:
        return []
    flights, runners, places, _, sizes = zip(*shown)
    timers = [clock(now - flight.since) for flight in flights]
    columns = runners, places, timers, sizes
    r, p, t, s = (max(len(str(cell)) for cell in column) for column in columns)
    rows: list[Row] = []
    for (flight, runner, place, done, tests), timer in zip(shown, timers):
        # Before the process's first test, show the file alone.
        path, colons, test = (flight.test or f"{flight.file}.py").partition("::")
        name = f"{Path(path).name}{colons}{test}"
        cells: Row = [
            (f" {runner:>{r}} {place:<{p}} ", dim),
            (f"{timer:>{t}} ", None),
            ("[", dim),
            (f"{done:>{s}}", None),
            (f"/{tests:>{s}}] ", dim),
        ]
        room = width - sum(len(text) for text, _ in cells) - 1
        if len(name) > room:
            name = f"{name[: max(room - 1, 0)]}…"
        rows.append([*cells, (name, None)])
    hidden = len(running) - len(shown)
    if hidden:
        rows.append([(f" … and {hidden:,} more running", dim)])
    return rows


def arrows(arrow: str, way: int, shades: tuple[str, ...], turn: int) -> str:
    """The arrows with the light where it is at this turn: at -1, on none of them."""
    strip = [ansi(arrow, shade) for shade in shades] + [dim(arrow)] * LEVEL_WIDTH
    lit = [strip[(turn - n) % len(strip)] for n in range(LEVEL_WIDTH)]
    return "".join(lit[::way])


def drawn(
    states: Sequence[Collecting | Running], now: float, turn: int, most: int, width: int
) -> list[str]:
    r"""Draw one header per active phase and one shared list of test processes."""
    collecting = [state for state in states if isinstance(state, Collecting)]
    running = [state for state in states if isinstance(state, Running)]
    start = dim(f"ptcloud {time.strftime('%H:%M:%S')}")
    rows = []
    for phase, look in ((collecting, INWARD), (running, OUTWARD)):
        if not phase:
            continue
        working = any(state.working() for state in phase)
        row = fitted(facts(phase, now), max(width - MARGIN - 1, 1))
        rows.append(f"{start} {arrows(*look, turn if working else -1)} {paint(row)}")
    if len(states) == 1 and collecting and collecting[0].waiting():
        meter = collecting[0].meter
        if meter.known() and now - meter.began >= TIP_SECONDS:
            others = [gpu for gpu in CI_GPUS if gpu != meter.gpu]
            tip = f"try --gpu {' or '.join(others)}: " if meter.gpu in CI_GPUS else ""
            rows.append(" " * MARGIN + dim(f"{tip}Ctrl-C is free while nothing runs"))
    rows.extend(paint(row) for row in process_rows(running, now, most, width))
    return rows


def line(state: Collecting | Running, now: float) -> str:
    """The block's facts as a line of the log, which starts two columns in: those
    that keep it within COLUMNS."""
    row = fitted(facts([state], now), COLUMNS - MARGIN - 2)
    return "".join(text for text, _ in row)


class Block:
    """Rows of a terminal that stay under the log's lines: a line written through the
    block goes above them."""

    def __init__(self, terminal: TextIO) -> None:
        self.terminal = terminal
        self.rows: list[str] = []
        self.title = ""
        self.lock = threading.RLock()

    def __enter__(self) -> "Block":
        self.terminal.write(CURSOR.format("l") + TITLES.format(22))
        return self

    def __exit__(self, *error: object) -> None:
        self.draw([], self.title)
        self.terminal.write(TITLES.format(23) + CURSOR.format("h"))
        self.terminal.flush()

    def room(self, headers: int) -> tuple[int, int]:
        """How many rows of test processes fit, as the block takes half the terminal
        at most, and how wide a row can be."""
        try:
            columns, lines = os.get_terminal_size(self.terminal.fileno())
        except OSError:
            columns, lines = COLUMNS, 24
        return max(min(lines // 2 - headers - 1, ROWS), 0), columns

    def draw(self, rows: list[str], title: str, above: str = "") -> None:
        """Draw the rows where the last ones are, under the text if there is any,
        and name the window."""
        with self.lock:
            if (rows, title, above) == (self.rows, self.title, ""):
                return
            up = UP.format(len(self.rows)) if self.rows else ""
            named = TITLE.format(title) if title != self.title else ""
            self.rows, self.title = rows, title
            shown = rows if colored(self.terminal) else list(map(strip_ansi, rows))
            cut = WRAP.format("l") + "".join(row + END for row in shown)
            text = up + named + above.replace("\n", END) + cut + WRAP.format("h")
            self.terminal.write(text + BELOW)
            self.terminal.flush()

    def write(self, text: str) -> None:
        with self.lock:
            self.draw(self.rows, self.title, text)

    def flush(self) -> None:
        self.terminal.flush()


_Active = dict[str, Collecting | Running]
_active: ContextVar[_Active | None] = ContextVar("ptcloud_active", default=None)


@contextlib.contextmanager
def display(names: Sequence[str]) -> Iterator[None]:
    r"""Share one terminal block across machines running in copies of this context."""
    if (screen := terminal()) is None:
        yield
        return
    active: _Active = {}
    done = threading.Event()

    def draw() -> None:
        turn = 0
        while not done.wait(FRAME_SECONDS):
            states = [s for name in names if (s := active.get(name)) is not None]
            headers = len({type(state) for state in states})
            rows = drawn(states, time.monotonic(), turn, *block.room(headers))
            title = states[0].title() if len(states) == 1 else "ptcloud: stress"
            block.draw(rows, title)
            turn += 1

    with Block(screen) as block, through(block):
        thread = threading.Thread(target=draw, name="ptcloud-display", daemon=True)
        thread.start()
        token = _active.set(active)
        try:
            yield
        finally:
            _active.reset(token)
            done.set()
            thread.join()


@contextlib.contextmanager
def polled(*asks: Callable[[], None]) -> Iterator[None]:
    """Until the block ends, and once more then, ask Modal these every POLL_SECONDS."""
    done = threading.Event()

    def poll() -> None:
        while True:
            for ask in asks:
                try:
                    ask()
                except Exception as error:  # Modal didn't say: it may the next time
                    log.debug("no word from Modal: %r", error)
            if done.is_set():  # which an answer can outlast
                break
            done.wait(POLL_SECONDS)

    thread = threading.Thread(target=poll, name="ptcloud-progress", daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join(LAST_SECONDS)  # its question may take longer, or for good


@contextlib.contextmanager
def shown(state: Collecting | Running, hear: Callable[[], None]) -> Iterator[None]:
    """Until the block ends, take in what the containers say every POLL_SECONDS, and show
    the state, which that keeps current."""
    state.meter.doing = state.doing
    level = detail_level.get()  # capture before starting the polling thread
    said, seen, over = time.monotonic(), (0, 0), False

    def tell() -> None:
        nonlocal said, seen
        quiet, news = time.monotonic() - said, state.news()
        more = any(new > old for new, old in zip(news, seen))
        if active is not None or over or quiet < APART_SECONDS:
            return
        if more or quiet >= QUIET_SECONDS:
            show = logging.INFO if quiet >= QUIET_SECONDS else level
            log.log(show, "  %s", line(state, time.monotonic()))
            said, seen = time.monotonic(), news

    name = state.meter.gpu or "CPU"
    with contextlib.ExitStack() as stack:
        if _active.get() is None:
            stack.enter_context(display([name]))
        active = _active.get()
        if active is not None:
            active[name] = state
            stack.callback(active.pop, name)
        stack.enter_context(polled(hear, tell))
        try:
            yield
        finally:
            over = True
