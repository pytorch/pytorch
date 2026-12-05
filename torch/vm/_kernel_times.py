"""Kernel times on request: what each kernel of a region takes as it runs in the step.

    torch.vm.kernel_times(fn, calls=3)   # ask: the next 3 runs of every region that has run so far are timed
    ...                                  # the program goes on calling fn
    torch.vm.kernel_times(fn)            # read: {where: {"runs", "what", "us_per_run", "kernels": [...], ...}}
    torch.vm.kernel_times(fn, calls=0)   # take back what is still asked for (and read)

and ``TORCH_VM_PROF_KERNELS=N`` beside ``TORCH_VM_PROF=PATH`` (the profile asks, and its part 3 has the rows).

A timed run is a run of the program's own step: the region is entered as always, on the call's inputs, in the
cache state the step left, and its function is called once, under PyTorch's profiler (``torch.profiler``, kineto)
for that call alone. Where the profiler has device activity (the process has initialized CUDA, and the run
launches kernels on the device) a kernel's time is the device's, by kernel name, and the run waits for the device
before the profiler stops; otherwise it is the self CPU time of each operator, by operator name, with what the
operator spent in calls of the CUDA runtime (``pin_memory``'s allocation). Nothing is run twice and no result is
taken from anywhere but that call. A process that has not initialized CUDA gets sessions of the host's activity
alone, and this module asks the CUDA driver nothing (PyTorch's flag is all it reads). The profiler itself does,
in a build with CUDA: reading its first trace of a process, kineto asks the runtime for the devices' properties
(``cudaGetDeviceCount``), whatever the session's activity.

A region whose lowering replays a CUDA graph (the pass's own, ``torch.vm._replay``; Inductor's tree of CUDA
graphs for a region compiled with grad mode on) replays it in a timed run as in any other: the profiler tells the
kernels of a replay apart, by name and with the device's time of each, the copies of the inputs into the graph's
memory among them, and the row has how many graphs a run launched (``graph_launches_per_run``). Nothing stands in
for the replay, so there is nothing to compare it with. (Held on one GPU against the same kernels launched one
by one from the compiled function, six kernels of two programs: within 0.3 microseconds on five, and only the
replay showed the copy of the input.) Should a build's profiler show no kernels of a replay, the row says so
(``note``) and has no kernels.

What the numbers are NOT: the time of a step (a timed run carries the profiler and waits for the device); a
kernel's time alone (it is its time between the kernels in front of it and behind it, on this call's data); and
on the CPU not the operator's own time: an operator's self CPU time carries what the profiler costs per operator,
which for a small operator is most of what is read. That cost is measured once per process, when runs are first
asked for: four operators on an empty tensor under one session, made on a thread of the module's own so that
nothing of the asking thread (a window of the operator log, a mode) sees them; ``empty_operator_us`` of a row is
what the session's first read and the mean of the other three (on one machine 7 to 36 and 1.5 to 9 microseconds
from process to process; in a region's timed run operators of 1 microsecond read 3 to 10). A row's
``kernels`` say which of them only hand back a view of their input (``view``: no kernel of its own).

How far a time can be trusted. The first two timed runs of a region are made and not kept (``WARM_RUNS``),
and a kernel's time is the median of the runs that follow, because run by run it spreads and a region's first
runs under the profiler are the slow ones: on one machine an operator that read 5.8 microseconds (the median of
30 timed runs on the CPU) read 5.2 to 17.5 run by run; a region of 700 microseconds read 1.2 to 1.5 times its
untimed call in its first run, 1.1 to 1.3 in its second, and then 0.97 with one run in three at 1.15. On a GPU a
5 microsecond kernel read 5.6 in one process and 8.7 to 9.4 in another. So a few runs order kernels that differ
by a factor of two or more, and tell nothing about kernels of a few microseconds; ten runs give a median that
stands for the step where three do not.

The program never sees it: where a profiler is on already (the program's own: a second session would end it), or
the profiler raises, that run is an ordinary one, nothing more is asked of the region, and the row says so
(``note``). A timed run that raises counts against what was asked like any other and gives no times. Where
threads enter one region together, one run is timed at a time (a thread that finds a timed run in flight makes
an ordinary one) and exactly as many as were asked. One thing the profiler does reach is the process's stderr:
kineto writes two lines per session (``USDT: ... profiler_start`` and ``profiler_stop``) and, where no GPU is
visible, one ``gpuGetDeviceCount failed`` line. Its only switch is the library's log level for the whole
process, read at its first session (``KINETO_LOG_LEVEL=6`` in the environment of the start); this module does
not set it, since that would silence a profiler of the program's own too.

Interface: ``ask(n)``, ``pending()``, ``cancel()``, ``rows()``; ``Kernels`` is what ``Trace.timed`` and ``Trace.kernels``
(torch/_rust_inductor) hold, and ``Kernels.around`` is what ``_run_graph`` calls while a request is in flight.
``sessions`` counts the profiler sessions started in this process; ``floor`` is what an empty operator read.
"""

import statistics
import threading
import time
from typing import Any

import torch
import torch._rust_inductor as tracer


# Profiler sessions started (a test reads it); the profiler is the process's, so one session at a time: who
# holds `_busy` may start one, and a request's count is read and written under it. Never waited for.
sessions = 0
_busy = threading.Lock()
_warm = False
# The first timed runs of a region are made and not kept: behind a region's first sessions its operators read
# 1.1 to 1.5 times what they read in the runs that follow.
WARM_RUNS = 2
# What an operator that does nothing read under the profiler, in microseconds: (as a session's first operator,
# the mean of those behind it). None: not measured.
floor: tuple[float, float] | None = None
# What a session with the device's activity records on the host beside the operators (kineto's names for an
# event's kind): the calls of the CUDA runtime and the profiler's own bookkeeping ("Activity Buffer Request").
# None is an operator of a region that runs on the CPU in such a process. A call an operator made is that
# operator's time (the profiler takes it out of the operator's self time: `pin_memory`'s allocation); one made
# under no operator is the timed run's own (the wait of `Kernels.run` for the device), and the bookkeeping is the
# profiler's: those are in no row.
_CALLS = frozenset({"cuda_runtime", "cuda_driver"})
_NO_OPERATOR = _CALLS | {"overhead"}
# The note of a run whose session began before the process initialized CUDA and ended behind it.
_LATE = "CUDA was initialized during a timed run, whose session had no activity of the device: that run is timed on the host"


class Kernels:
    """The timed runs of one region (one trace's record)."""

    __slots__ = (
        "device",
        "graphs",
        "host_ns",
        "left",
        "note",
        "record",
        "runs",
        "times",
        "warm",
    )

    def __init__(self, record: Any) -> None:
        self.record = record
        self.left = 0  # runs still to time
        self.runs = 0  # runs timed
        self.device: bool | None = None  # whether the times are the device's
        # One per timed run: name -> [microseconds, launches].
        self.times: list[dict[str, list[float]]] = []
        self.graphs = 0  # launches of a CUDA graph the profiler saw
        self.host_ns = (
            0  # what the timed runs took the host, the profiler's sessions included
        )
        self.note: str | None = None
        self.warm = WARM_RUNS  # runs still to make whose times are not kept

    def around(self, call: Any) -> Any:
        """What ``_run_graph`` calls in the place of ``call`` for this run: ``call`` itself unless this run may
        be timed (``run`` decides, under the lock)."""
        if self.left <= 0 or _busy.locked():
            return call
        return lambda *args: self.run(call, args)

    def run(self, call: Any, args: tuple) -> Any:
        global sessions
        if not _busy.acquire(blocking=False):
            return call(*args)  # a timed run is in flight on another thread
        try:
            if self.left <= 0:
                return call(*args)
            if torch.autograd._profiler_enabled():
                # (A second session would end the program's own.)
                self.gave_up("a profiler was on already")
                return call(*args)
            try:
                session = _session()
                session.__enter__()
            except Exception as e:
                self.gave_up(f"the profiler raised {type(e).__name__}: {str(e)[:120]}")
                return call(*args)
            sessions += 1
            began = time.perf_counter_ns()
            raised = True
            late = False
            try:
                out = call(*args)
                if torch.cuda.is_initialized():
                    torch.cuda.synchronize()
                    cuda = torch.profiler.ProfilerActivity.CUDA
                    late = cuda not in session.activities
                raised = False
            finally:
                try:
                    session.__exit__(None, None, None)
                    taken = None if raised else session.events()
                except Exception as e:
                    self.gave_up(
                        f"the profiler raised {type(e).__name__}: {str(e)[:120]}"
                    )
                    taken = None
                else:
                    if raised:
                        # Asked for like any other: it counts, and its times are not kept.
                        self.note = "a timed run raised: no times of it"
                        self.count()
            if taken is not None and self.warm:
                self.warm -= 1
            elif taken is not None:
                self.host_ns += time.perf_counter_ns() - began
                try:
                    self.take(taken)
                    if late and self.note is None:
                        self.note = _LATE
                except Exception as e:
                    self.gave_up(
                        f"its events were not read ({type(e).__name__}: {str(e)[:120]})"
                    )
            return out
        finally:
            _busy.release()

    def gave_up(self, why: str) -> None:
        self.note = f"not timed: {why}"
        self.done()

    def done(self) -> None:
        self.left = 0
        if self.record.timed is self:
            self.record.timed = None

    def take(self, events: Any) -> None:
        cpu = torch.autograd.DeviceType.CPU
        device: dict[str, list[float]] = {}
        host: dict[str, list[float]] = {}
        graphs = 0
        for e in events:
            if e.device_type == cpu:
                graphs += e.name == "cudaGraphLaunch"
                under = e
                if e.activity_type in _NO_OPERATOR:
                    # (See `_NO_OPERATOR`: the operator that made the call, if one did.)
                    under = e.cpu_parent if e.activity_type in _CALLS else None
                    while under is not None and under.activity_type in _NO_OPERATOR:
                        under = under.cpu_parent
                    if under is None:
                        continue
                took = host.setdefault(under.name, [0.0, 0])
                took[0] += e.self_cpu_time_total
                took[1] += under is e
            else:
                took = device.setdefault(e.name, [0.0, 0])
                took[0] += e.device_time_total
                took[1] += 1
        on_device = bool(device)
        if graphs and not on_device:
            self.note = "its CUDA graph's replay shows this build's profiler no kernels"
            return self.count()
        if self.device is None:
            self.device = on_device
        elif self.device != on_device:
            self.note = "its runs were timed on the device and on the host in turn: the device's are kept"
            if not on_device:
                return self.count()
            self.device, self.times, self.runs, self.graphs = True, [], 0, 0
        self.times.append(device if on_device else host)
        self.graphs += graphs
        self.runs += 1
        self.count()

    def count(self) -> None:
        self.left -= 1
        if self.left <= 0:
            self.done()


def _session() -> Any:
    """A session of PyTorch's profiler: the operators of the host and, where the process has initialized CUDA,
    the device's activity. Whether it has is the one thing asked here (``torch.cuda.is_initialized``, a flag of
    PyTorch's: ``torch.cuda.is_available`` would ask the driver). A process that has not has no tensor on the
    device, and a session with the device's activity would initialize CUDA at its end, where the profiler waits
    for the device."""
    kinds = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_initialized():
        kinds.append(torch.profiler.ProfilerActivity.CUDA)
    return torch.profiler.profile(activities=kinds)


def _empty_reading() -> None:
    """What the profiler costs per operator: four operators on an empty tensor under one session of the host's
    activity. On a thread of its own (see the head)."""
    global floor, sessions
    try:
        names = ("aten::sin", "aten::cos", "aten::tanh", "aten::exp")
        empty = torch.empty(0, device="cpu")
        host = [torch.profiler.ProfilerActivity.CPU]
        with torch.no_grad(), torch.profiler.profile(activities=host) as session:
            empty.sin()
            empty.cos()
            empty.tanh()
            empty.exp()
        sessions += 1
        read = {e.name: e.self_cpu_time_total for e in session.events()}
        floor = (read[names[0]], sum(read[name] for name in names[1:]) / 3)
    except Exception:
        floor = None


def _first_session() -> None:
    """The profiler's start-up (seconds at its first use in a process) is paid here, outside any region; then
    what an operator that does nothing reads is measured."""
    global _warm, sessions
    if _warm or torch.autograd._profiler_enabled() or not _busy.acquire(blocking=False):
        return
    try:
        _warm = True
        with _session():
            pass
        sessions += 1
        reader = threading.Thread(target=_empty_reading, daemon=True)
        reader.start()
        reader.join(5.0)
    except Exception:
        pass
    finally:
        _busy.release()


def _is_view(name: str) -> bool:
    """Whether an operator of this name hands back a view of an argument, or the argument (an overload's
    result aliases one and writes nothing): it has no kernel of its own."""
    try:
        schemas = torch._C._jit_get_schemas_for_operator(name)
    except Exception:
        return False
    return any(
        r.alias_info is not None and not r.alias_info.is_write
        for schema in schemas
        for r in schema.returns
    )


def ask(n: int, again: bool = True) -> int:
    """Asks that the next ``n`` runs of every region that has run so far, and is not being timed, are timed
    (``again`` False: of those that were never asked), behind the region's WARM_RUNS where they are not made
    yet. How many regions that are."""
    asked = 0
    for t in tracer.traces:
        if t.state == "region" and t.runs and t.timed is None and n > 0:
            if t.kernels is None:
                t.kernels = Kernels(t)
            elif not again:
                continue
            t.kernels.left = n
            t.timed = t.kernels
            asked += 1
    if asked:
        _first_session()
    return asked


def pending() -> bool:
    """Whether a region still has runs to time."""
    return any(t.timed is not None for t in tracer.traces)


def cancel() -> None:
    """Takes back what is still asked for (a region that does not run any more)."""
    for t in tracer.traces:
        if t.timed is not None:
            t.timed.done()


def rows() -> dict[str, dict[str, Any]]:
    """What the timed runs gave, by place (``where`` of ``torch.vm.regions``): ``runs`` (timed), ``what`` (what a
    time is), ``us_per_run`` (the kernels' sum) and ``launches_per_run``, ``kernels`` (``name``, ``us_per_run``:
    the median of its timed runs, ``share`` of the sum, ``launches_per_run``, ``view``; the largest first),
    ``graph_launches_per_run``, ``host_us_per_timed_run``
    (what a timed run took the host, with its profiler session: not a run's time), ``empty_operator_us`` (what
    an operator that does nothing read: the first of a session, those behind it; None: not measured), ``asked``
    (runs still to time) and ``note``."""
    places: dict[str, dict[str, Any]] = {}
    for t in tracer.traces:
        k = t.kernels
        if t.state != "region" or k is None:
            continue
        row = places.setdefault(
            t.name,
            {
                "runs": 0,
                "device": None,
                "times": [],
                "graphs": 0,
                "host_ns": 0,
                "asked": 0,
                "note": None,
            },
        )
        row["asked"] += max(k.left, 0)
        row["note"] = row["note"] or k.note
        if not k.runs or (row["device"] is not None and row["device"] != k.device):
            continue
        row["device"] = k.device
        row["runs"] += k.runs
        row["graphs"] += k.graphs
        row["host_ns"] += k.host_ns
        row["times"].extend(k.times)
    out = {}
    nothing = (0.0, 0)
    for where, row in places.items():
        # A kernel's time: the median of its timed runs (the first run behind a session's start is often the
        # slow one); its launches: their mean.
        runs, timed = row["runs"], row["times"]
        took = {
            name: (
                statistics.median(run.get(name, nothing)[0] for run in timed),
                sum(run.get(name, nothing)[1] for run in timed) / runs,
            )
            for name in {name for run in timed for name in run}
        }
        total = sum(us for us, _ in took.values())
        kernels = [
            {
                "name": name,
                "us_per_run": us,
                "share": us / total if total else 0.0,
                "launches_per_run": n,
                "view": not row["device"] and _is_view(name),
            }
            for name, (us, n) in sorted(took.items(), key=lambda kv: (-kv[1][0], kv[0]))
            if us > 0
        ]
        what = (
            "device time by kernel name"
            if row["device"]
            else "self CPU time by operator"
        )
        out[where] = {
            "runs": runs,
            "what": what if runs else None,
            "us_per_run": total,
            "launches_per_run": sum(n for _, n in took.values()),
            "kernels": kernels,
            "graph_launches_per_run": row["graphs"] / runs if runs else 0.0,
            "host_us_per_timed_run": row["host_ns"] / runs / 1000 if runs else 0.0,
            "empty_operator_us": list(floor) if floor else None,
            "asked": row["asked"],
            "note": row["note"],
        }
    return out
