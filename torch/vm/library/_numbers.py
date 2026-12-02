"""This machine's constants, measured now: what an entry, a replay and a
launch cost, and what a kernel timed alone does not show.

    python -m torch.vm numbers [cpu | cuda] [--json]
    torch.vm.library.numbers()        the same as data

``main`` measures in the process it is called in, which is meant to be a
process of its own (it compiles five small functions, starts PyTorch's
profiler, and on a device every host time of a process that timed kernels
stays higher afterwards); ``measured`` starts that process and reads its
data, so a program that asks leaves itself as it was.

Each number is printed on one line, ``KEY: values (spread)``, with one
sentence under it that says what it is (``render``; ``WIDTH`` bounds a line). A time is the median of its runs
with the lowest and the highest; an entry's times are the executor's
clock (``time`` of ``torch.vm.regions``) over batches of runs. On a machine
without a CUDA device the rows of the device are left out, and the last
line says which.

Not measured here: anything of YOUR program. What these numbers are for is
the order of magnitude a plan needs before it is written (is the entry
worth a variant, is a replay worth a recording, does a kernel that reads
64 MB fit a step); the profile and ``torch.vm.kernel_times`` measure the
program itself.
"""

import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any


CATALOG: list[dict[str, Any]] = [
    {
        "name": "torch.vm.library.numbers",
        "needs": "the device's constants: what an entry, a replay and a launch cost HERE",
        "knobs": {
            "device": ("cpu or cuda; None: cuda where there is one", None),
        },
        "regime": "python -m torch.vm numbers: under a minute, with spreads",
        "guard": "measured in a process of its own, with one sentence per number; without a GPU the CPU's rows, and it says what it left out. Nothing of your program is measured: the profile does that",
        "example": "library_catalog numbers",
    },
]

# Region sizes: the smallest the stock list makes a region of, then two more.
SIZES = (4, 100, 2000)
LAUNCHES = (1, 10, 150)
MEGABYTES = (1, 8, 64)
_INNER = 1024
WIDTH = 170
# A waited launch whose slowest run is this many times its median: the device was shared.
BUSY = 5.0


def _spread(samples: list[float]) -> tuple[float, float, float]:
    return statistics.median(samples), min(samples), max(samples)


def _row(
    key: str, values: dict[str, float], unit: str, spread: Any, runs: str, says: str
) -> dict[str, Any]:
    low, high = (None, None) if spread is None else spread
    return {
        "key": key,
        "values": values,
        "unit": unit,
        "low": low,
        "high": high,
        "runs": runs,
        "says": says,
    }


def _times(call: Any, runs: int, warm: int = 3) -> list[float]:
    for _ in range(warm):
        call()
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        call()
        out.append((time.perf_counter() - start) * 1e6)
    return out


def _host(call: Any, runs: int, warm: int = 3) -> list[float]:
    """The host's time of a call that launches on a device with nothing in
    flight: the device is waited for in front of each call, outside its time."""
    import torch

    for _ in range(warm):
        call()
    out = []
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        out.append((time.perf_counter() - start) * 1e6)
    torch.cuda.synchronize()
    return out


def _early() -> tuple[Any, ...]:
    import torch.vm as vm

    return vm.configure(
        vm.DEFAULT_PASSES, regions={"at": 3, "observe": 1}, pure_calls=1
    )


def _clock(fn: Any, name: str) -> dict[str, float]:
    """The clock's sums over the regions of the function ``name`` (the rows
    of a process are of all its compiled functions)."""
    import torch.vm as vm

    total = {"runs": 0.0, "check_us": 0.0, "call_us": 0.0}
    for r in vm.regions(fn):
        if r["state"] == "region" and r["function"] == name:
            for k in total:
                total[k] += r["time"][k]
    return total


def _entry(ops: int, device: str) -> dict[str, Any]:
    """The executor's clock on a region of ``ops`` operators."""
    import torch
    import torch.vm as vm

    scope: dict[str, Any] = {}
    name = f"entry_{ops}"
    source = f"def {name}(x):\n" + "    x = x + 1.0\n" * ops + "    return x\n"
    exec(source, scope)
    fn = vm(scope[name], passes=_early())
    x = torch.randn(4, 64, device=device)
    batch = 40 if ops <= 100 else 10
    checks, calls = [], []
    with torch.no_grad():
        for _ in range(8):
            fn(x)
        for _ in range(5):
            before = _clock(fn, name)
            for _ in range(batch):
                fn(x)
            if device != "cpu":
                torch.cuda.synchronize()
            after = _clock(fn, name)
            runs = after["runs"] - before["runs"]
            if runs:
                checks.append((after["check_us"] - before["check_us"]) / runs)
                calls.append((after["call_us"] - before["call_us"]) / runs)
        written = statistics.median(_times(lambda: scope[name](x), 20))
        if device != "cpu":
            torch.cuda.synchronize()
    key = f"entry.{ops}"
    smallest = " (the stock list's smallest)" if ops == SIZES[0] else ""
    says = f"A region of {ops:,} operators{smallest} on {device}, per run: `checks` before the call, `call` up to the results; `as written`: the function uncompiled."
    if not calls:
        return _row(key, {"as written": written}, "us", None, "no region ran", says)
    values = {
        "checks": statistics.median(checks),
        "call": statistics.median(calls),
        "as written": written,
    }
    return _row(
        key,
        values,
        "us",
        (min(calls), max(calls)),
        f"call, over 5 batches of {batch} runs",
        says,
    )


def _build(device: str) -> list[dict[str, Any]]:
    """The seconds of one small region's build under the fast list, and of
    a second variant of it for another size."""
    import torch
    import torch.vm as vm

    def built(x, w):
        return ((x @ w).tanh() * 2.0 + 1.0).relu()

    passes = vm.configure(vm.FAST, regions={"at": 3, "observe": 1}, pure_calls=1)
    fn = vm(built, passes=passes)
    w = torch.randn(64, 64, device=device)
    took = []
    with torch.no_grad():
        for rows in (4, 8):
            x = torch.randn(rows, 64, device=device)
            times = []
            for _ in range(8):
                start = time.perf_counter()
                fn(x, w)
                if device != "cpu":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            took.append((max(times), statistics.median(times[-3:]) * 1e6))
    mine = [r for r in vm.regions(fn) if r["function"].endswith("built")]
    variants = sum(r["variants"] for r in mine if r["state"] == "region")
    return [
        _row(
            "build.first",
            {"build": took[0][0]},
            "s",
            None,
            f"one call; a call behind it {took[0][1]:,.0f} us",
            f"One call traced a region of 5 operators and lowered it with vm.FAST on {device}: a process's first build, with an empty compile cache.",
        ),
        _row(
            "build.variant",
            {"build": took[1][0]},
            "s",
            None,
            f"one call; {variants} variants then, a call behind it {took[1][1]:,.0f} us",
            "RULE: a compiled variant per size costs a build each: the same region traced and lowered again for 8 rows in the place of 4.",
        ),
    ]


def _weight(megabytes: int, device: str) -> Any:
    import torch

    return torch.randn(megabytes * 1024 * 1024 // (4 * _INNER), _INNER, device=device)


def _products(device: str) -> list[dict[str, Any]]:
    """One kernel by the bytes of the weight it reads: a product of one row."""
    import torch

    x = torch.randn(1, _INNER, device=device)
    rows, per_mb = [], {}
    with torch.no_grad():
        for megabytes in MEGABYTES:
            w = _weight(megabytes, device)
            if device == "cpu":
                median, low, high = _spread(_times(lambda: torch.mm(x, w.t()), 30))
                values, runs = {"kernel": median}, "30 runs"
            else:
                host = _spread(_host(lambda: torch.mm(x, w.t()), 100))[0]

                def burst():
                    for _ in range(20):
                        torch.mm(x, w.t())

                # The device's own time: 20 launches recorded and replayed,
                # which costs the host one call.
                burst()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    burst()
                torch.cuda.synchronize()

                def replayed(replay=graph.replay):
                    replay()
                    torch.cuda.synchronize()

                spread = _spread(_times(replayed, 30, warm=5))
                median, low, high = (t / 20 for t in spread)
                values = {"device": median, "host": host}
                runs = "the device's, over 30 replays of 20 recorded launches"
            per_mb[megabytes] = median / megabytes
            rows.append(
                _row(f"kernel.{megabytes}mb", values, "us", (low, high), runs, "")
            )
    grows = f"{per_mb[MEGABYTES[0]]:,.1f}, {per_mb[MEGABYTES[1]]:,.1f} and {per_mb[MEGABYTES[2]]:,.1f} us per MB"
    where = (
        "host's time of the call"
        if device == "cpu"
        else "device's time per launch (`host`: its call)"
    )
    for megabytes, row in zip(MEGABYTES, rows):
        row["says"] = (
            f"One product of 1 row with a float32 weight of {megabytes} MB on {device}: the {where}."
        )
    rows[-1]["says"] = rows[-1]["says"][:-1] + f"; at 1, 8 and 64 MB: {grows}."
    return rows


def _alone(device: str) -> dict[str, Any]:
    """The same kernel timed alone and inside a step."""
    import torch

    x = torch.randn(1, _INNER, device=device)
    with torch.no_grad():
        w = _weight(8, device)
        if device == "cpu":
            other = _weight(64, device)
            alone = _spread(_times(lambda: torch.mm(x, w.t()), 30))
            inside = []
            for _ in range(33):
                torch.mm(x, other.t())
                start = time.perf_counter()
                torch.mm(x, w.t())
                inside.append((time.perf_counter() - start) * 1e6)
            step = _spread(inside[3:])
            how = "back to back, and behind a product that reads 64 MB of other weights"
        else:
            others = [_weight(8, device) for _ in range(6)]

            def one():
                torch.mm(x, w.t())
                torch.cuda.synchronize()

            def seven():
                for o in others:
                    torch.mm(x, o.t())
                torch.mm(x, w.t())
                torch.cuda.synchronize()

            alone = _spread(_times(one, 50))
            step = tuple(t / 7 for t in _spread(_times(seven, 50)))
            how = "waited for by itself, and as one of 7 such products waited for once"
    ratio = step[0] / alone[0] if alone[0] else float("nan")
    return _row(
        "alone.8mb",
        {"alone": alone[0], "in a step": step[0]},
        "us",
        (step[1], step[2]),
        f"in a step; alone {alone[1]:,.1f} to {alone[2]:,.1f}",
        f"RULE: a kernel timed alone is not its time in a step: the 8 MB product {how} ({ratio:.2f} times).",
    )


def _replays() -> list[dict[str, Any]]:
    """A recorded CUDA graph's replay, by its number of launches."""
    import torch

    rows = []
    x = torch.randn(4, 64, device="cuda")
    with torch.no_grad():
        for launches in LAUNCHES:

            def body():
                y = x
                for _ in range(launches):
                    y = y + 1.0
                return y

            body()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                body()
            torch.cuda.synchronize()

            def waited(call=graph.replay):
                call()
                torch.cuda.synchronize()

            host = _spread(_host(graph.replay, 100, warm=10))
            total = _spread(_times(waited, 100, warm=10))
            eager = _spread(_times(lambda: waited(body), 50, warm=5))
            rows.append(
                _row(
                    f"replay.{launches}",
                    {
                        "host": host[0],
                        "waited for": total[0],
                        "launched one by one": eager[0],
                    },
                    "us",
                    (host[1], host[2]),
                    "host, 100 replays",
                    f"The replay of a recorded CUDA graph of {launches} launch{'' if launches == 1 else 'es'} of a small kernel: the host's call, the same waited for, and the {launches} launched from Python and waited for.",
                )
            )
    return rows


def _synchronize() -> list[dict[str, Any]]:
    import torch

    x = torch.randn(4, 64, device="cuda")
    torch.cuda.synchronize()
    idle = _spread(_times(torch.cuda.synchronize, 200, warm=10))

    def launch():
        x.add_(1.0)

    def round_trip():
        x.add_(1.0)
        torch.cuda.synchronize()

    host = _spread(_host(launch, 200, warm=10))
    trip = _spread(_times(round_trip, 200, warm=10))
    return [
        _row(
            "synchronize.idle",
            {"synchronize": idle[0]},
            "us",
            (idle[1], idle[2]),
            "200 runs",
            "A wait for the device (torch.cuda.synchronize()) with nothing in flight: the least that every read of a result (an exit test, .item()) costs.",
        ),
        _row(
            "launch.small",
            {"host": host[0], "waited for": trip[0]},
            "us",
            (trip[1], trip[2]),
            "waited for, 200 runs",
            "One launch of a small kernel (an add in place on 256 elements): the host's call, and the same with the wait for the device.",
        ),
    ]


def _profiler() -> list[dict[str, Any]]:
    """What PyTorch's profiler costs per operator. Last: a process that has
    run a session is not one to take other times in."""
    import torch

    empty = torch.empty(0)
    host = [torch.profiler.ProfilerActivity.CPU]
    kinds = list(host)
    if torch.cuda.is_available():
        kinds.append(torch.profiler.ProfilerActivity.CUDA)

    def four():
        empty.sin()
        empty.cos()
        empty.tanh()
        empty.exp()

    with torch.no_grad():
        plain = _spread(_times(four, 200, warm=20))
        start = time.perf_counter()
        with torch.profiler.profile(activities=kinds):
            pass
        first = time.perf_counter() - start
        reads, under = [], []
        for _ in range(5):
            with torch.profiler.profile(activities=host) as session:
                under += _times(four, 40, warm=0)
            events = [e for e in session.events() if e.name.startswith("aten::")]
            reads.append(
                sum(e.self_cpu_time_total for e in events) / max(len(events), 1)
            )
    cost = (statistics.median(under) - plain[0]) / 4
    return [
        _row(
            "profiler.operator",
            {"reads": statistics.median(reads), "costs": cost},
            "us",
            (min(reads), max(reads)),
            "reads, 5 sessions of 160 operators",
            "An operator on an empty tensor under PyTorch's profiler: what the profiler reads for it, and what it adds to the host's time per operator.",
        ),
        _row(
            "profiler.first",
            {"session": first},
            "s",
            None,
            "one session",
            "The profiler's first session in a process, with nothing in it: paid once.",
        ),
    ]


def measure(device: str | None = None) -> dict[str, Any]:
    """Measures in this process. ``device``: ``cpu`` or ``cuda``; None:
    ``cuda`` where there is one."""
    import torch

    began = time.perf_counter()
    has = torch.cuda.is_available()
    device = device or ("cuda" if has else "cpu")
    if device not in ("cpu", "cuda") or (device == "cuda" and not has):
        raise ValueError(
            f"numbers are measured on cpu or cuda, and cuda only where there is a CUDA device: {device!r}"
        )
    # A build is measured with empty compile caches, which are put back.
    cache = tempfile.mkdtemp(prefix="torch_vm_numbers_")
    names = ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR")
    kept = {name: os.environ.get(name) for name in names}
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
    os.environ["TRITON_CACHE_DIR"] = os.path.join(cache, "triton")
    try:
        import torch._inductor.config

        # Inductor keeps precompiled C++ headers in its default directory whatever the variable says.
        torch._inductor.config.cpp_cache_precompile_headers = False
        rows = [_entry(ops, device) for ops in SIZES]
        left = []
        if device == "cuda":
            rows += _replays()
            rows += _synchronize()
        else:
            left = [
                "replay.N: a recorded CUDA graph's replay by its launches",
                "synchronize.idle, launch.small: the wait for a device",
                "kernel.Nmb as a device's time per launch: the rows above are the CPU's kernel",
            ]
        rows += _products(device)
        rows.append(_alone(device))
        rows += _build(device)
        rows += _profiler()
    finally:
        for name, value in kept.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value
        shutil.rmtree(cache, ignore_errors=True)
    where = f"cpu, {torch.get_num_threads()} thread(s) on {len(os.sched_getaffinity(0))} of {os.cpu_count()} cores"
    busy = ""
    if device == "cuda":
        where = f"cuda ({torch.cuda.get_device_name(0)}); host: {where}"
        # A launch that is waited for takes about the same every time on a device nobody else uses.
        trip = next(r for r in rows if r["key"] == "launch.small")
        if trip["high"] > BUSY * trip["values"]["waited for"]:
            busy = f"a waited launch took {trip['values']['waited for']:,.1f} us and up to {trip['high']:,.0f} us: another process used the device, and the device's times are upper bounds"
    return {
        "tool": "torch.vm numbers 1",
        "device": device,
        "machine": where,
        "seconds": time.perf_counter() - began,
        "rows": rows,
        "left_out": left,
        "busy": busy,
        "why_left_out": (
            "this process has no CUDA device"
            if not has
            else "measured on the CPU, as asked"
        )
        if left
        else "",
    }


def _number(value: float, unit: str) -> str:
    if unit == "s":
        return f"{value:,.2f} s" if value >= 0.1 else f"{value * 1e3:,.1f} ms"
    return f"{value:,.1f} us" if abs(value) < 100 else f"{value:,.0f} us"


def render(data: dict[str, Any]) -> str:
    """The page: a head, then per number its line and its sentence."""
    lines = [
        f"# torch.vm numbers: this machine, measured in {data['seconds']:.0f} s: {data['machine']}",
        "# KEY: the median of its runs (lowest to highest; the runs), then one sentence. As data: torch.vm.library.numbers()",
    ]
    if data.get("busy"):
        lines.append(f"# NOT QUIET: {data['busy']}")
    for row in data["rows"]:
        values = ", ".join(
            f"{name} {_number(v, row['unit'])}" for name, v in row["values"].items()
        )
        spread = row["runs"]
        if row["low"] is not None:
            spread = f"{_number(row['low'], row['unit']).rpartition(' ')[0]} to {_number(row['high'], row['unit'])}; {row['runs']}"
        lines.append(f"{row['key']}: {values or 'not measured'} ({spread})")
        lines.append(f"    {row['says']}")
    for what in data["left_out"]:
        lines.append(f"left out: {what} ({data['why_left_out']})")
    return "\n".join(lines) + "\n"


def measured(device: str | None = None) -> dict[str, Any]:
    """The data of ``python -m torch.vm numbers --json``, measured in a
    process of its own, started as this one was."""
    command = [
        sys.executable,
        "-m",
        "torch.vm",
        "numbers",
        "--json",
        *([device] if device else []),
    ]
    top = sys.modules[__name__.split(".")[0]]
    root = os.path.dirname(os.path.abspath(next(iter(top.__path__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (root, env.get("PYTHONPATH")) if p)
    env.pop("TORCH_VM_PROF", None)
    ran = subprocess.run(command, capture_output=True, text=True, env=env, timeout=600)
    if ran.returncode != 0:
        raise RuntimeError(
            f"python -m torch.vm numbers ended with {ran.returncode}: {ran.stderr[-2000:]}"
        )
    return json.loads(ran.stdout[ran.stdout.index("{") :])


def main(argv: list[str]) -> int:
    """``python -m torch.vm numbers [cpu | cuda] [--json]``."""
    as_json = "--json" in argv
    # The profiler's library writes a line per session unless told not to, once, before its first.
    os.environ.setdefault("KINETO_LOG_LEVEL", "6")
    rest = [a for a in argv if a != "--json"]
    if len(rest) > 1:
        print(
            "usage: python -m torch.vm numbers [cpu | cuda] [--json]", file=sys.stderr
        )
        return 2
    try:
        data = measure(rest[0] if rest else None)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    sys.stdout.write(json.dumps(data) + "\n" if as_json else render(data))
    return 0
