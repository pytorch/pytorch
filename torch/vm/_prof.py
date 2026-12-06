"""The profile of torch.vm: one switch on a run, one report at the end.

    TORCH_VM_PROF=prof.md  <whatever starts the program>

The program's text stays as it is. ``torch.vm`` turns the profile on when it is imported with the variable set
(and imports nothing of it otherwise): ``install`` puts a wrapper in the place of the public function
``torch.vm.vm`` (what ``torch.vm(fn, passes=...)`` calls), which counts and times every call of the functions it
returns. When the process ends the report is written to the path and the same content as data beside it
(``prof.json``).

What a program can tell. The function it gets is the profile's (``_Profile.make``), with the name, the
``__wrapped__`` and the ``__vm_program__`` of the engine's; a call of it has as many Python frames between the
caller and the function as a call of the engine's. Its first COUNTED calls run the function as written under a
dispatch mode that counts operators, so an operator runs a few frames deeper on them. A call made under such a
call on the same thread is part of it: it runs as written, with no mode of its own (a function that calls its
compiled self then takes one frame less per level than on the engine). Every later call is handed to the
engine as the engine's own function hands it; one that TORCH_VM_PROF_CHECK checks has two more frames.

    TORCH_VM_PROF_AFTER=N      write the report when call N of a profiled function has returned, instead of at
                               the end
    TORCH_VM_PROF_CHECK=SHARE  that share of the calls is also run as written, on copies of the arguments, and
                               compared (the report's part 5). The second run is the function itself: it
                               repeats every effect the function has (a counter counts twice, a list gets two
                               items, a generator of the program's own draws again). Two things are kept as
                               without the check: the default generators (the CPU's, and CUDA's once CUDA is
                               initialized) are put back in front of the second run and behind it, and a call
                               that wrote a tensor of its modules in place is not run a second time
    TORCH_VM_PROF_CALLS=N      the measured calls are at least the last N (default 20)
    TORCH_VM_PROF_TOP=K        rows per part (default 8)
    TORCH_VM_PROF_KERNELS=N    N runs of each region that ran are made under PyTorch's profiler, and part 3 has
                               each region's kernels by their time in those runs (torch.vm._kernel_times)

A report written to a path that already holds one is compared with it (part 6); the earlier data is kept as
``prof.md.prev.json``. A second process that finds the path taken by a live one writes ``prof.<pid>.md``; with
RANK (or LOCAL_RANK) set every process writes ``prof.rank<k>.md``.

Interface: ``install(mod)`` (called by ``torch.vm`` once); ``PROF``, the process's profile, which the report
(``torch.vm._prof_report``) reads. Of the engine it uses ``torch.vm.vm``, the ``run`` of the program a function
from it holds (``__vm_program__``), the rows of ``torch.vm.regions`` and ``torch.vm.explain``.
"""

import functools
import os
import sys


ENV = "TORCH_VM_PROF"
# The first calls of a profiled function, run as written under a dispatch mode that counts operators by the
# function they were made under; the last of them also under the engine's operator log, whose records are the
# unit of a region's `ops`.
COUNTED = 2
# What _Profile.slow says of a call made under a call that is being counted.
NESTED = object()


def install(mod):
    """Turns the profile on in this process: ``mod`` is ``torch.vm``, whose body has run."""
    inner = mod.vm
    if getattr(inner, "_vm_profiled", False):
        return

    def vm(fn=None, /, **kwargs):
        if fn is None:
            # The decorator form, torch.vm(passes=...): the engine's function says at once what it does not
            # take, and what it hands back names the keywords as it reads them.
            return functools.partial(vm, **inner(**kwargs).keywords)
        return PROF.wrap(mod, fn, inner(fn, **kwargs), kwargs)

    vm._vm_profiled = True
    vm.__doc__, vm.__name__, vm.__qualname__, vm.__module__ = (
        inner.__doc__,
        "vm",
        "vm",
        inner.__module__,
    )
    mod.vm = vm


# ---------------------------------------------------------------- one profiled function
class _Fn:
    def __init__(self, index, fn, g, passes):
        from array import array

        self.index, self.fn, self.g, self.passes = index, fn, g, passes
        # What the engine's function does with a call: it hands it to its program (a function torch.vm did
        # not take runs as written). The profile's function does that itself, and so adds no frame.
        program = getattr(g, "__vm_program__", None)
        self.call = program.run if hasattr(program, "run") else fn
        self.name = getattr(fn, "__qualname__", repr(fn))
        self.n = 0  # calls that returned
        self.special = 0  # the next call that leaves the short path
        self.sync = None  # torch.cuda.synchronize while a synchronized block of calls is measured
        self.t0, self.t1 = (
            array("d"),
            array("d"),
        )  # the clock in front of and behind every call
        # A synchronized call: its index, then what the synchronize behind it waited for the device.
        self.waits = array("d")
        self.counted = []  # the first calls, as written: operators as dispatched, by where they were made
        # The last of them: the records of its operator log (None: not taken), or why there are none.
        self.logged, self.not_logged = None, None
        self.snaps = {}  # call index -> the engine's counters in front of that call
        self.synced = {}  # block index -> True (each call synchronized) | [start, end] of calls back to back
        self.block = None
        self.snap_s = 0.0
        self.next_check = -1
        (
            self.checked,
            self.differed,
            self.first_difference,
            self.largest,
            self.unchecked,
        ) = 0, 0, None, 0.0, None
        self.reach = None
        self.run = None
        # TORCH_VM_PROF_KERNELS: whether runs were asked to be timed, and the first call behind the timed runs
        # (None while they are not over): the measured calls begin there.
        self.kernels_asked, self.kernels_until, self.kernels_at = False, None, 0


class _Count:
    """The operators of one call as written, by the program's function they were made under and, for those made
    in library code, by the class (or function) of the innermost library frame."""

    def __init__(self, prof, stop):
        import collections

        self.prof, self.stop = prof, stop
        self.n = 0
        self.under, self.own, self.library = (collections.Counter() for _ in range(3))
        self.parents = collections.defaultdict(set)
        # The call that is also logged: for every dispatched operator, where it was made and the identities
        # the log has for the tensors it returned (`records` finds the log's records among them).
        self.leaves = None
        self.logged = None

    def op(self):
        """Counts one dispatched operator. Where it was made: (the program's function whose own line made it or
        None, the library component whose code made it or None, the program's functions it was made under)."""
        self.n += 1
        frame, kinds = sys._getframe(2), self.prof.code_kind
        first, seen, own, library = True, [], None, None
        while frame is not None and frame.f_code is not self.stop:
            code = frame.f_code
            kind = kinds.get(code)
            if kind is None:
                kind = kinds[code] = self.prof.kind_of(code)
            if kind == "program":
                name = code.co_qualname
                if first:
                    own = name
                if name not in seen:
                    seen.append(name)
                first = False
            elif kind == "library":
                if first:
                    library = code.co_qualname.split(".")[0]
                first = False
            frame = frame.f_back
        where = (own, library, seen)
        self.place(self, where)
        for i, name in enumerate(seen):
            self.parents[name].update(seen[i + 1 :])
        return where

    @staticmethod
    def place(counts, where):
        own, library, seen = where
        if own is not None:
            counts.own[own] += 1
        if library is not None:
            counts.library[library] += 1
        for name in seen:
            counts.under[name] += 1

    def made(self, where, out):
        ident = self.prof.mod._runtime()._oplog_id
        outs = out if isinstance(out, (tuple, list)) else (out,)
        tensor = self.prof.torch.Tensor
        self.leaves.append((where, {ident(t) for t in outs if isinstance(t, tensor)}))

    def records(self, ops):
        """The counts of the logged call with the log's records for a unit (a composite operator is one). A
        record is made where the dispatched operator that returned its result was made: the operators a
        composite one runs are dispatched under its frames, behind those of the record in front of it and
        at most `below` + 1 of them. A record whose result no operator of its own returned (it handed its
        input back, or returned no tensor) is in no row: `unplaced`."""
        import collections
        import types

        def tensors(values):
            for v in values:
                if v[0] == "tensor":
                    yield v[1]["id"]
                elif v[0] == "list":
                    yield from tensors(v[1])

        counts = types.SimpleNamespace(
            own=collections.Counter(),
            library=collections.Counter(),
            under=collections.Counter(),
        )
        at, slack, unplaced = 0, 0, 0
        for op in ops:
            result, reach = set(tensors(op["outs"])), slack + op["below"] + 1
            hit = next(
                (
                    k
                    for k in range(at, min(at + reach, len(self.leaves)))
                    if result & self.leaves[k][1]
                ),
                None,
            )
            if hit is None:
                slack, unplaced = reach, unplaced + 1
            else:
                self.place(counts, self.leaves[hit][0])
                at, slack = hit + 1, 0
        self.logged = {"operators": len(ops), "under": dict(counts.under), "own": dict(counts.own),
                       "library": dict(counts.library), "unplaced": unplaced}  # fmt: skip

    def data(self):
        return {"operators": self.n, "under": dict(self.under), "own": dict(self.own), "library": dict(self.library),
                "parents": {k: sorted(v) for k, v in self.parents.items()}, "logged": self.logged}  # fmt: skip


# ---------------------------------------------------------------- the profile of a process
class _Profile:
    def __init__(self, env=ENV):
        self.env = env  # the variable's name
        self.fns = []
        self.code_kind = {}
        self.written = False
        self.started = None
        self.mod = None
        self.pid = None
        self.sync_calls = 0
        self.torch_dir = self.std_dirs = None

    # Frames between an operator and the code that called it: the dispatch mode's own plumbing.
    SKIP = tuple(
        os.sep + os.path.join("torch", *p)
        for p in (
            ("utils", "_python_dispatch.py"),
            ("_ops.py",),
            ("_dynamo", "eval_frame.py"),
            ("_compile.py",),
        )
    )

    # -- settings, read when the first function is wrapped
    def setup(self, mod):
        import atexit
        import sysconfig
        import time

        import torch
        from torch.utils import _python_dispatch

        class Counting(_python_dispatch.TorchDispatchMode):
            def __init__(self, counter):
                super().__init__()
                self.counter = counter

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                counter = self.counter
                where = counter.op()
                out = func(*args, **(kwargs or {}))
                if counter.leaves is not None:
                    counter.made(where, out)
                return out

        self.Counting = Counting
        self.modes = _python_dispatch._get_current_dispatch_mode_stack
        self.mod, self.torch, self.clock = mod, torch, time.perf_counter
        self.started, self.pid = time.time(), os.getpid()
        env = self.env
        self.path = os.path.abspath(os.environ[env])
        self.calls = max(2, int(os.environ.get(env + "_CALLS", "20")))
        self.top = max(1, int(os.environ.get(env + "_TOP", "8")))
        self.after = int(os.environ.get(env + "_AFTER", "0"))
        self.kernels = max(0, int(os.environ.get(env + "_KERNELS", "0") or 0))
        share = float(os.environ.get(env + "_CHECK", "0") or 0)
        self.period = 0 if share <= 0 else max(1, round(1 / min(share, 1.0)))
        self.fake_sync = (
            os.environ.get(env + "_FAKE_SYNC") == "1"
        )  # a test of the synchronized path without a GPU
        self.torch_dir = os.path.dirname(os.path.abspath(torch.__file__)) + os.sep
        paths = sysconfig.get_paths()
        self.std_dirs = tuple(
            {os.path.abspath(paths[k]) + os.sep for k in ("stdlib", "platstdlib")}
        )
        self.own_file = os.path.abspath(__file__)
        # torch.vm.examples are programs, wherever torch is installed.
        self.examples = os.path.join(self.torch_dir, "vm", "examples") + os.sep
        self.generated = (
            os.path.abspath(
                os.environ.get("TORCHINDUCTOR_CACHE_DIR")
                or "/nonexistent/torchinductor"
            )
            + os.sep
        )
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        except OSError:
            pass
        self.owner = self.claim()
        atexit.register(self.at_exit)

    def kind_of(self, code):
        name = code.co_filename
        if (
            name.startswith("<frozen")
            or name == self.own_file
            or name.endswith(self.SKIP)
        ):
            return "skip"
        full = os.path.abspath(name)
        if full.startswith(self.examples):
            return "program"
        if (
            full.startswith((self.torch_dir, *self.std_dirs))
            or "site-packages" in full
            or "dist-packages" in full
        ):
            return "library"
        if (
            full.startswith(self.generated) or "torchinductor" in full
        ):  # code a compiler wrote
            return "library"
        return "program"

    # -- which file this process writes
    def claim(self):
        """True if this process holds the path: the first live process to ask. The claim is PATH.owner."""
        if os.environ.get("RANK") or os.environ.get("LOCAL_RANK"):
            return False
        mark = self.path + ".owner"
        for _ in range(2):
            try:
                fd = os.open(mark, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return True
            except FileExistsError:
                try:
                    with open(mark) as f:
                        other = int(f.read().strip() or 0)
                    os.kill(other, 0)
                    return other == os.getpid()
                except (ProcessLookupError, ValueError):
                    try:
                        os.unlink(mark)  # left by a process that is gone
                    except OSError:
                        pass
                except OSError:
                    return False
            except OSError:
                return False
        return False

    def out_paths(self):
        stem, ext = os.path.splitext(self.path)
        rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK")
        if rank:
            stem = f"{stem}.rank{rank}"
        elif not self.owner or os.getpid() != self.pid:
            stem = f"{stem}.{os.getpid()}"
        return stem + (ext or ""), stem + ".json", stem + (ext or "") + ".prev.json"

    # -- wrapping
    def wrap(self, mod, fn, g, kwargs):
        if self.mod is None:
            self.setup(mod)
        st = _Fn(len(self.fns), fn, g, kwargs.get("passes"))
        if self.period:
            st.next_check = COUNTED + self.period - 1
        self.fns.append(st)
        return self.make(st)

    def make(self, st):
        """The function a program gets from torch.vm. It hands a call to the engine as the engine's own function
        does (``st.call``), with a clock around it, and adds no frame to it; what the first calls and a checked
        call do instead is ``slow``'s to say."""
        fn, call, clock, t0s, t1s, waited = (
            st.fn,
            st.call,
            self.clock,
            st.t0.append,
            st.t1.append,
            st.waits.extend,
        )

        def run(*args, **kwargs):
            n = st.n
            special = n >= st.special
            if special:
                how = self.slow(st, n)
                if how is NESTED:
                    return fn(*args, **kwargs)
                if how is not None:
                    out = how(st, n, args, kwargs)
                    self.returned(st)
                    return out
            sync = st.sync
            if sync is not None:
                sync()
            t0 = clock()
            out = call(*args, **kwargs)
            if sync is not None:
                # The host is done here; the rest of this call's time is the wait for the device.
                host = clock()
                sync()
                t1 = clock()
                waited((n, t1 - host))
            else:
                t1 = clock()
            t0s(t0)
            t1s(t1)
            st.n = n + 1
            if special:
                self.returned(st)
            return out

        functools.update_wrapper(run, st.g)
        run.__wrapped__ = (
            fn  # as on the engine's function: the function the program wrote
        )
        st.run = run
        return run

    def slow(self, st, n):
        """In front of a call that is not on the short path. Returns the method that runs the call (one of the
        first calls: ``count``; a checked call: ``check``), NESTED for a call made under a call that is being
        counted on this thread (it is part of that call as written: no second mode, which in a function that
        calls itself would be one per level), or None: the call is timed like any other."""
        if os.getpid() != self.pid and st.block is not None:
            st.block = None  # a forked child: its blocks begin again
        if n < COUNTED:
            if any(type(mode) is self.Counting for mode in self.modes()):
                return NESTED
            return self.count
        if n % self.calls == 0 or n == COUNTED or st.block is None:
            self.event(st, n)
        check = n == st.next_check
        nxt = (n // self.calls + 1) * self.calls
        if check:
            st.next_check = n + self.period
        if st.next_check > n:
            nxt = min(nxt, st.next_check)
        if (
            self.after - 1 > n
        ):  # call N itself is off the short path: the report is written when it returns
            nxt = min(nxt, self.after - 1)
        if self.kernels and self.time_kernels(st, n):
            nxt = n + 1
        st.special = nxt
        return self.check if check else None

    def returned(self, st):
        if self.after and st.n >= self.after and not self.written:
            self.write(f"after {st.n} calls of {st.name} ({self.env}_AFTER)")

    def timed(self, st, args, kwargs):
        sync, clock = st.sync, self.clock
        if sync is not None:
            sync()
        t0 = clock()
        out = st.call(*args, **kwargs)
        if sync is not None:
            host = clock()
            sync()
            t1 = clock()
            st.waits.extend((st.n, t1 - host))
        else:
            t1 = clock()
        st.t0.append(t0)
        st.t1.append(t1)
        st.n += 1
        return out

    def count(self, st, n, args, kwargs):
        """One of the first calls: the function as written (not on the executor), once, under a dispatch mode
        that counts by the function an operator was made under (the engine never sees the mode). The last of
        them also under a window of the engine's operator log (the program's ordinary run: nothing patched,
        nothing run twice), whose records are counted: what a region of the whole call would hold, a composite
        operator as one. The engine's schedule begins COUNTED calls later.

        The function is called in one place on every path, and what it raises is its caller's. Whether this
        thread can open a window (it cannot under one: a trace of the engine's) is asked in front of the call,
        with a call of the log on a function that runs nothing of the program; so no exception of the
        function's own, whatever its type and text, is taken for the log's refusal."""
        counter = _Count(self, _Profile.count.__code__)
        log = None
        if n == COUNTED - 1:
            oplog = self.mod._runtime()._oplog
            try:
                oplog(int)
                counter.leaves = []
            except Exception as e:
                oplog, st.not_logged = None, str(e) or type(e).__name__
        else:
            oplog = None
        try:
            with self.Counting(counter):
                if oplog is None:
                    return st.fn(*args, **kwargs)
                out, log = oplog(st.fn, *args, **kwargs)
            return out
        finally:
            if log is None:
                if oplog is not None:
                    st.not_logged = "the call raised"
            elif log["abandoned"] is not None:
                st.not_logged = log["abandoned"]
            else:
                try:
                    counter.records(log["ops"])
                    st.logged = len(log["ops"])
                except Exception as e:  # the profile never ends the program
                    st.not_logged = f"its records were not read ({type(e).__name__})"
            st.counted.append(counter.data())
            self.counted_call(st)

    def counted_call(self, st):
        st.t0.append(0.0)
        st.t1.append(0.0)
        st.n += 1
        st.special = st.n

    # -- between two blocks of calls
    def gpu(self):
        if self.fake_sync:
            return self.fake
        cuda = self.torch.cuda
        return (
            cuda.synchronize if cuda.is_available() and cuda.is_initialized() else None
        )

    def fake(self):
        self.sync_calls += 1

    def event(self, st, n):
        clock, sync = self.clock, self.gpu()
        last = st.synced.get(st.block)
        if (
            isinstance(last, list) and last[1] is None
        ):  # the end of a block of calls made back to back
            if sync is not None:
                sync()
            last[1], last[3] = clock(), n
        k, step = n // self.calls, 1
        while k >= 20 * step:  # every block at first, then every tenth, every hundredth
            step *= 10
        if k % step == 0 or n == COUNTED or not st.snaps:
            t = clock()
            st.snaps[n] = self.snapshot(st)
            st.snap_s += clock() - t
            st.snap_n = getattr(st, "snap_n", 0) + 1
            for old in sorted(st.snaps)[:-8]:
                del st.snaps[old]
        st.block = k
        if sync is not None and k % 2 == 0:
            st.sync, st.synced[k] = sync, True
        else:
            st.sync = None
            if sync is not None:
                sync()
            st.synced[k] = [clock(), None, n, None, sync is not None]
        for old in sorted(st.synced)[:-8]:
            del st.synced[old]

    def time_kernels(self, st, n):
        """TORCH_VM_PROF_KERNELS, in front of call ``n``: asks for the runs of the regions that have run and are
        not timed yet; behind the last timed run the counters are read again, so that the measured calls can
        begin there. Whether to look again in front of the next call."""
        from torch.vm import _kernel_times

        if _kernel_times.ask(self.kernels, again=False):
            st.kernels_asked, st.kernels_until, st.kernels_at = True, None, n
        elif st.kernels_asked and st.kernels_until is None:
            if n - st.kernels_at >= 2 * self.calls:
                _kernel_times.cancel()  # a region that was asked and does not run any more
            if not _kernel_times.pending():
                st.kernels_until = n
                st.snaps[n] = self.snapshot(st)
        # Every call while timed runs are asked for, and the first calls until a region has run; then the
        # blocks' first calls.
        return st.kernels_until is None and (st.kernels_asked or n < 4 * self.calls)

    def snapshot(self, st):
        snap = {}
        for r in self.mod._rows(st.run):
            if "traces" in r:
                snap[r["where"]] = (
                    r["runs"],
                    sum(r["misses"].values()),
                    len(r["traces"]),
                    r["variants"],
                    r.get("time"),
                )
        return snap

    # -- rightness
    def generators(self):
        """The states of the default generators: the CPU's, and CUDA's once CUDA is initialized in this process
        (a process that has not touched CUDA is not made to)."""
        cuda = self.torch.cuda
        return (
            self.torch.get_rng_state(),
            cuda.get_rng_state_all() if cuda.is_initialized() else None,
        )

    def set_generators(self, states):
        self.torch.set_rng_state(states[0])
        if states[1] is not None:
            self.torch.cuda.set_rng_state_all(states[1])

    def check(self, st, n, args, kwargs):
        torch = self.torch
        if st.reach is None:
            st.reach = _reach(torch, st.fn)
        a2, k2 = _copy(torch, args), _copy(torch, kwargs)
        rng, before = self.generators(), [t._version for t in st.reach]
        out = self.timed(st, args, kwargs)
        wrote = sum(a != b for a, b in zip(before, (t._version for t in st.reach)))
        if wrote:
            st.unchecked = f"call {n} wrote {wrote} of the {len(st.reach)} tensors of its modules in place (a weight update): a second run as written would start from another state"
            return out
        after = self.generators()
        self.set_generators(rng)
        try:
            want = st.fn(*a2, **k2)
            diff, size = _diff(torch, out, want, "result")
        except Exception as e:
            diff, size = f"as written it raised {type(e).__name__}: {str(e)[:80]}", 0.0
        finally:
            self.set_generators(after)
        st.checked += 1
        st.largest = max(st.largest, size)
        if diff is not None:
            st.differed += 1
            if st.first_difference is None:
                st.first_difference = f"call {n}: {diff}"
        return out

    # -- the end
    def at_exit(self):
        if os.getpid() != self.pid:
            self.owner = False
        if not self.written:
            why = "the process ended"
            exc = getattr(sys, "last_value", None)
            if exc is not None:
                why += f" with {type(exc).__name__}: {str(exc)[:80]}"
            if self.after:
                why += f" before {self.env}_AFTER={self.after} was reached"
            self.write(why)
        if self.owner and os.getpid() == self.pid:
            try:
                os.unlink(self.path + ".owner")
            except OSError:
                pass

    def write(self, why):
        self.written = True
        try:
            from torch.vm import _prof_report

            _prof_report.write(self, why)
        except Exception as e:  # the profile never ends the program
            import traceback

            sys.stderr.write(
                f"{self.env}: no report written ({type(e).__name__}: {e})\n"
            )
            traceback.print_exc()


def _reach(torch, fn):
    """The tensors of the modules a function can reach by name: its closure, the globals it names, its self."""
    found, seen = [], set()

    def take(obj):
        if isinstance(obj, torch.nn.Module) and id(obj) not in seen:
            seen.add(id(obj))
            found.extend(obj.parameters())
            found.extend(obj.buffers())
        elif isinstance(obj, torch.optim.Optimizer):
            for group in obj.param_groups:
                found.extend(group["params"])
        elif isinstance(obj, (list, tuple)) and len(obj) < 64:
            for item in obj:
                take(item)

    take(fn)
    take(getattr(fn, "__self__", None))
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            take(cell.cell_contents)
        except ValueError:
            pass
    code, names = getattr(fn, "__code__", None), getattr(fn, "__globals__", {})
    for name in code.co_names if code is not None else ():
        take(names.get(name))
    return found


def _copy(torch, x):
    if isinstance(x, torch.Tensor):
        return (
            x.detach().clone().requires_grad_(x.requires_grad)
            if x.is_leaf
            else x.clone()
        )
    if isinstance(x, (list, tuple)) and type(x) in (list, tuple):
        return type(x)(_copy(torch, v) for v in x)
    if type(x) is dict:
        return {k: _copy(torch, v) for k, v in x.items()}
    return x


def _diff(torch, a, b, where):
    """(None, largest difference) if two results are the same in structure and bit for bit; else the first
    difference as text."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if type(a) is not type(b):
            return (
                f"{where} is a {type(a).__name__}, as written a {type(b).__name__}",
                0.0,
            )
        if a.dtype != b.dtype or a.shape != b.shape or a.device != b.device:
            return (
                f"{where} is {a.dtype} {tuple(a.shape)} on {a.device}, as written {b.dtype} {tuple(b.shape)} on {b.device}",
                0.0,
            )
        if torch.equal(a, b):
            return None, 0.0
        size = (
            float((a.detach().double() - b.detach().double()).abs().max())
            if a.numel() and not a.is_complex()
            else 0.0
        )
        return f"{where} differs in value: largest difference {size:.3g}", size
    if type(a) is not type(b):
        return f"{where} is a {type(a).__name__}, as written a {type(b).__name__}", 0.0
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{where} has {len(a)} items, as written {len(b)}", 0.0
        first, largest = None, 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            d, size = _diff(torch, x, y, f"{where}[{i}]")
            largest = max(largest, size)
            first = first or d
        return first, largest
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return (
                f"{where} has keys {sorted(map(str, a))[:6]}, as written {sorted(map(str, b))[:6]}",
                0.0,
            )
        first, largest = None, 0.0
        for k in a:
            d, size = _diff(torch, a[k], b[k], f"{where}[{k!r}]")
            largest = max(largest, size)
            first = first or d
        return first, largest
    if (
        isinstance(a, (int, float, str, bool, type(None)))
        and a != b
        and not (a != a and b != b)
    ):
        return f"{where} is {a!r}, as written {b!r}", 0.0
    return None, 0.0


PROF = _Profile()
