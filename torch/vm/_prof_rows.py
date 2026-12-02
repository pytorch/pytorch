"""What the report of the profile of torch.vm (``torch.vm._prof_report``) reads its numbers from: the
program's own code by name and line (``Index``), the handles that stay the same from one report to the next
(``Handles``), the measured calls of a function (``window``), what the block passes made of each place
(``explain_lines``), the wrapper's own cost (``switch_cost``), the checked calls (``rightness``), and how a
reason, a number and a time are written (``short``, ``end_of``, ``num``, ``us``, ``pass_names``).
"""

import collections
import os
import re
import statistics
import sys


CHAIN = re.compile(r"(?: -> |entered )(\S+?)( \(own\))?(?:: | indirectly: )")


def short(text, width=110):
    s = re.sub(r"Call \{[^}]*\}", "Call", text or "")
    s = re.sub(r"Bytecode \{ opcode: (\d+), arg: \d+ \}", r"op \1", s)
    s = re.sub(r"%\d+ ", "", s)
    return s if len(s) <= width else "... " + s[-(width - 4) :]


def end_of(text, width=110):
    """A reason shortened to its END: the deciding instruction, with the function it is in."""
    inner = list(CHAIN.finditer(text or ""))
    if not inner:
        return short(text, width)
    return f"{'.'.join(inner[-1].group(1).split('.')[-2:])}: {short(text[inner[-1].end() :], width)}"


def middle(text, width):
    """A name shortened in its MIDDLE: a kernel's name says its family at the start and what tells it from its
    neighbours (the types, the variant) at the end, so two kernels that begin alike still read apart."""
    if len(text) <= width:
        return text
    head = (width - 3 + 1) // 2
    return text[:head] + "..." + text[len(text) - (width - 3 - head) :]


def num(x, digits=1):
    if isinstance(x, float) and x != int(x):
        return f"{x:,.{digits}f}"
    return f"{int(x):,}"


def us(seconds):
    return (
        f"{seconds * 1e6:,.0f} us"
        if seconds * 1e6 >= 100
        else f"{seconds * 1e6:,.1f} us"
    )


class Index:
    """The program's own code: every code object of the files that are neither torch's, nor the standard
    library's, nor an installed package's, by qualified name, with its file and lines."""

    def __init__(self, prof):
        self.prof, self.by_name, self.files, self.home = (
            prof,
            collections.defaultdict(list),
            set(),
            None,
        )
        for code in list(
            prof.code_kind
        ):  # first the files whose code ran in the counted calls
            self.add(code.co_filename)
        for m in list(sys.modules.values()):
            f = getattr(m, "__file__", None)
            if f and f.endswith(".py") and len(self.files) < self.MOST:
                self.add(f)
        for st in sorted(prof.fns, key=lambda s: -s.n):
            code = getattr(st.fn, "__code__", None) or getattr(
                getattr(type(st.fn), "forward", None), "__code__", None
            )
            if code is not None:
                self.home = self.home or os.path.abspath(code.co_filename)
                self.add(code.co_filename)
                if not os.path.exists(
                    code.co_filename
                ):  # python -c, a notebook cell: the function's own code
                    self.walk(code, code.co_filename, top=True)

    MOST = 400  # files of the program that are read for names and lines

    def kind(self, filename):
        class Named:
            co_filename = filename

        return self.prof.kind_of(Named)

    def add(self, filename):
        full = os.path.abspath(filename)
        if (
            full in self.files
            or not os.path.exists(full)
            or self.kind(full) != "program"
        ):
            return
        self.files.add(full)
        try:
            with open(full) as f:
                self.walk(compile(f.read(), full, "exec", dont_inherit=True), full)
        except (OSError, SyntaxError, ValueError):
            pass

    def walk(self, code, filename, top=False):
        if top:
            self.entry(code, filename)
        for const in code.co_consts:
            if hasattr(const, "co_code"):
                self.entry(const, filename)
                self.walk(const, filename)

    def entry(self, code, filename):
        last = max(
            (line for _, _, line in code.co_lines() if line),
            default=code.co_firstlineno,
        )
        self.by_name[code.co_qualname].append((filename, code.co_firstlineno, last))

    def find(self, function, lines=None):
        for entry in sorted(
            self.by_name.get(function, ()), key=lambda e: e[0] != self.home
        ):
            if lines is None or entry[1] <= lines[0] <= entry[2]:
                return entry
        return None

    def chain_name(self, name, own):
        """(qualified name, whether it is the program's) of a function a reason names on its way."""
        parts = name.split(".")
        for i in range(len(parts) - 1, 0, -1):
            m = sys.modules.get(".".join(parts[:i]))
            if m is not None and getattr(m, "__file__", None):
                return ".".join(parts[i:]), self.kind(m.__file__) == "program"
        return name, name in self.by_name

    def show(self, filename):
        rel = os.path.relpath(filename)
        return os.path.basename(filename) if rel.startswith("..") else rel


class Handles:
    def __init__(self, prev):
        old = (prev or {}).get("handles") or {}
        self.maps = {letter: dict(old.get(letter) or {}) for letter in "CPFL"}

    def get(self, letter, key):
        m = self.maps[letter]
        if key not in m:
            m[key] = max(m.values(), default=0) + 1
        return m[key]


def pass_names(vm, passes):
    if passes is None:
        return "vm.DEFAULT_PASSES (none named)"
    try:
        passes = tuple(passes)
    except TypeError:
        return repr(passes)[:80]
    for label in ("FAST", "DEFAULT_PASSES"):
        whole = tuple(getattr(vm, label, ()))
        for at in range(len(passes) - len(whole) + 1):
            if whole and all(
                a is b for a, b in zip(passes[at : at + len(whole)], whole)
            ):
                front = [getattr(p, "__name__", type(p).__name__) for p in passes[:at]]
                back = [
                    getattr(p, "__name__", type(p).__name__)
                    for p in passes[at + len(whole) :]
                ]
                return "(" + ", ".join([*front, f"*vm.{label}", *back]) + ")"
    names = [getattr(p, "__name__", type(p).__name__) for p in passes]
    return "(" + ", ".join(names[:12]) + (", ..." if len(names) > 12 else "") + ")"


def explain_lines(vm, prof):
    """place -> what the block passes made of its regions, from torch.vm.explain: one line."""
    out = {}
    for st in prof.fns:
        try:
            text = vm.explain(st.run)
        except Exception:
            continue
        cur = None
        for line in text.splitlines():
            if line.startswith("not in a region:"):
                break
            m = re.match(r"^(\S.*?)(?: #\d+)?: v0 = origin, plus \d+ version", line)
            if m:
                cur = out.setdefault(
                    m.group(1), {"versions": collections.OrderedDict(), "notes": []}
                )
                continue
            if cur is None:
                continue
            m = re.match(r"^  version (\S+)\s+\[(.*?)\]\s+hits (\d+)", line)
            if m:
                key = f"{m.group(1)} [{m.group(2)}]"
                cur["versions"][key] = cur["versions"].get(key, 0) + int(m.group(3))
            elif line.startswith("  note: ") and line[8:] not in cur["notes"]:
                cur["notes"].append(line[8:])
    lines = {}
    for place, e in out.items():
        text = (
            "; ".join(f"{k} hits {v}" for k, v in e["versions"].items()) or "no version"
        )
        if e["notes"]:
            text += f"; {len(e['notes'])} note(s): {short(e['notes'][0], 70)}"
        lines[place] = text
    return lines


def window(prof, st):
    """The measured calls of a function: from the last look at the counters that leaves enough calls behind it
    to the end; and the times of those calls. Returns (first call, calls so far, what part 1 says of them)."""
    T, calls = st.n, prof.calls
    gpu = any(v is True or (isinstance(v, list) and v[4]) for v in st.synced.values())
    need = calls * (3 if gpu else 1)
    # Runs that were timed under a profiler (TORCH_VM_PROF_KERNELS) are not among the measured calls where the
    # counters were read behind them.
    floor = st.kernels_until or 0
    starts = sorted(n for n in st.snaps if T - n >= need and n >= floor)
    S = (
        starts[-1]
        if starts
        else (floor if floor in st.snaps else min(st.snaps, default=T))
    )
    W = T - S
    out = {
        "calls": T,
        "window": [S, T],
        "short_run": not starts,
        "gpu": gpu,
        "fake_sync": prof.fake_sync,
        "kernels_asked": prof.kernels if st.kernels_asked else 0,
        "kernels_until": st.kernels_until,
    }
    if W:
        idx = [i for i in range(S, T) if not gpu or st.synced.get(i // calls) is True]
        took = [st.t1[i] - st.t0[i] for i in idx]
        if took:
            out.update(
                time_per_call_s=statistics.median(took),
                time_mean_s=statistics.fmean(took),
                time_min_s=min(took),
                time_max_s=max(took),
                timed_calls=len(took),
            )
        if gpu:
            # What the synchronize behind each of those calls waited: the device's part of the call.
            waits = dict(zip(map(int, st.waits[::2]), st.waits[1::2]))
            waited = [waits[i] for i in idx if i in waits]
            if waited:
                out["wait_mean_s"] = statistics.fmean(waited)
        blocks = [
            v
            for v in st.synced.values()
            if isinstance(v, list)
            and v[1] is not None
            and v[2] >= S
            and (v[4] or not gpu)
        ]
        if gpu and blocks:
            n = sum(v[3] - v[2] for v in blocks)
            out.update(
                back_to_back_s=sum(v[1] - v[0] for v in blocks) / n,
                back_to_back_calls=n,
            )
        elif not gpu and W > 1:
            out.update(call_to_call_s=(st.t0[T - 1] - st.t0[S]) / (W - 1))
    return S, T, out


def switch_cost(prof, st):
    """What the wrapper adds to a call, measured on an empty function; and what the looks at the counters took."""
    from torch.vm._prof import _Fn

    def empty():
        pass

    probe = _Fn(-1, empty, empty, None)
    probe.special = 1 << 62
    wrapped, clock, reps = prof.make(probe), prof.clock, 20000
    t = clock()
    for _ in range(reps):
        wrapped()
    with_it = clock() - t
    t = clock()
    for _ in range(reps):
        empty()
    return {"wrapper_s_per_call": (with_it - (clock() - t)) / reps, "wrapper_reps": reps, "counted_calls": len(st.counted),
            "snapshots": getattr(st, "snap_n", 0), "snapshots_s": st.snap_s, "sync_calls": prof.sync_calls}  # fmt: skip


def rightness(prof):
    return {"asked": bool(prof.period), "every": prof.period, "checked": sum(s.checked for s in prof.fns),
            "differed": sum(s.differed for s in prof.fns), "largest_difference": max(s.largest for s in prof.fns),
            "first_difference": next((s.first_difference for s in prof.fns if s.first_difference), None),
            "not_checked": next((s.unchecked for s in prof.fns if s.unchecked), None)}  # fmt: skip
