# mypy: allow-untyped-defs
"""torch.vm: runs Python on the torch._rust CFG executor and optimizes it
with one ordered list of passes::

    passes = (
        *vm.DEFAULT_PASSES,  # the VM's own cfg passes
        fuse_swiglu,  # block pass: the forward graph
        vm.passes.Autograd(),  # cfg: block passes after it see the joint graph
        offload_activations,  # block pass: the joint graph
        vm.passes.Partition(),  # cfg: joint -> forward + backward graphs
        vm.passes.Inductor(),  # block pass: compiles each
    )
    step = torch.vm(step, passes=passes)

Each pass is a plain function whose signature says what kind it is:
``(cfg: vm.Cfg) -> None`` is a cfg pass, which changes what a region is;
``(gm: fx.GraphModule, input_types: list[vm.Type]) -> fx.GraphModule`` is a
block pass, which changes what a region computes. ``input_types`` has one
``vm.TensorType`` per input of the region's graph: the join of every value
the VM saw there (``f32[16..32, 64]``), and for a weight, the tensor itself
(``t.const``).

A block pass specializes with guards, which are graph nodes
(``vm.guard(gm, node, *checks)``). Versions are inferred: a pass whose guards
hold for every input the region runs on edits the current version; one whose
guards vary between calls (``vm.Aligned``, ``vm.Is``, ``vm.NotOverlapping``)
stacks a new version, and a call where they don't hold runs the version
below. ``vm.explain(fn)`` shows what each pass did to each region, and
``vm.versions(fn, block)`` how often each version ran.

A region, whatever runs for its graph, is entered only by calls whose
tensors (its inputs and the weights it reads) share memory as the traced
call's did: the same ones are one tensor, the same ones are in one storage
and as far from one another in it, the same ones overlap, and all the others
are apart. Two views that slide through one buffer at a fixed distance are
one such relation; where the graph writes to a tensor and a pass lowers it,
overlapping tensors also have to start where they did in their storage. A
call that differs is traced for itself. A graph that may reach outside its
tensors' elements (``as_strided``, ``set_``) is not lowered: with a pass that
lowers there is no region for it.

A block pass that returns anything but the graph it was given (a callable
through ``vm.lower_to``, a kernel through ``vm.swap``, ``vm.passes.Autograd``,
or the graph rewritten, whatever its nodes are) has taken the region's
execution over: what it returns is taken for the block's values, and the
region hands out each result where the traced call had it (an input itself,
a view of an input, or memory of its own, which is a copy made on every
call: see ``vm.passes.Inductor`` for what a copy costs and does not keep).
Block passes that leave the graph as it is (they read it, mark its nodes,
add guards) cost no copy: the region runs the program's operators and hands
out what they made. A pass whose graph has an operator that may write to an
input which the graph it was given does not write is dropped for that
region, with a warning: no copy takes such a write back.

Without ``passes``, ``torch.vm(fn)`` runs the VM's own passes
(``vm.DEFAULT_PASSES``): a region runs its graph as it was traced, with
torch's operators, and nothing is compiled. ``vm.FAST`` is the list that
compiles: the same passes, then ``vm.passes.static_parameters`` and
``vm.passes.Inductor`` with CUDA graphs that read the weights where they
are. Its regions hand out copies of what Inductor returns, which costs
time on every call (measured on one machine, on a GPU: 4% to 8% of a call
that is one region, and more than the call itself for one of thirty small
regions) and does not keep everything of eager's: ``vm.passes.Inductor``
has the list. Regions and bypassing cold
code are process-wide once a function's schedule turns them on: run one
function on the VM per process.

``torch.vm.SKILL`` (``python -m torch.vm``) is the guide to optimizing a
model with these passes; ``python -m torch.vm.examples.NAME`` runs the
example a sentence of it names. With ``TORCH_VM_PROF=prof.md`` in the
environment of whatever starts a program, the process writes a report of
its compiled functions to that path when it ends: its second line names the
largest cost and the move for it. ``torch.vm.check(compiled, reference,
inputs)`` runs a compiled function beside the program as written, as they
are and under changes made after warm-up (a weight updated, a hook, other
shapes), and says per change whether the two did the same
(``python -m torch.vm check``).
"""

import dataclasses
import functools
import inspect
import os
import sys
import warnings
import weakref
from collections.abc import Callable, Iterable
from typing import Any

import torch.fx
from torch.vm import _closed, _pipeline, _trial, passes
from torch.vm._cfg import (
    Block,
    Branch,
    Call,
    CannotGuard,
    Carried,
    Cfg,
    CfgValue,
    Edit,
    Loop,
    Merge,
    Region,
    Slice,
    Span,
)
from torch.vm._check import check
from torch.vm._graph import (
    async_ops,
    effect,
    first_backward_user,
    forward_values_used_in_backward,
    Kernel,
    last_forward_user,
    lower_to,
    mark_recompute,
    Match,
    match,
    Mismatch,
    note,
    placeholder,
    replace_backward_uses,
    replace_segment,
    run_until,
    Segment,
    segments,
    specialize_floats,
    swap,
    swap_checked,
    tolerance,
)
from torch.vm._guards import (
    address,
    Aligned,
    Check,
    Contiguous,
    Device,
    Dim,
    Divisible,
    Dtype,
    Exact,
    GradEnabled,
    guard,
    Ints,
    Is,
    NoForwardAD,
    NoSavedTensorHooks,
    NoTorchFunctionMode,
    NotOverlapping,
    PlainTensor,
    RequiresGrad,
    Stride,
    StrideOrder,
    TensorMeta,
    Value,
)
from torch.vm._judge import no_worse
from torch.vm._module import CallableModule
from torch.vm._native import load_passes
from torch.vm._pipeline import VersionInfo
from torch.vm._trial import Trial, TrialRefused
from torch.vm._types import (
    AnyType,
    ConstType,
    DimSet,
    FloatType,
    Interval,
    IntType,
    materialize,
    nbytes,
    ObjectType,
    SeqType,
    TensorType,
    Type,
    type_of,
    UnionType,
    Varies,
)
from torch.vm._unwritten import keep_unwritten, Unwritten
from torch.vm._whole import NotWhole, whole


__all__ = [
    "Aligned",
    "AnyType",
    "Block",
    "Branch",
    "Call",
    "CannotGuard",
    "Carried",
    "Cfg",
    "CfgValue",
    "Check",
    "ConstType",
    "Contiguous",
    "DEFAULT_PASSES",
    "Device",
    "Dim",
    "DimSet",
    "Divisible",
    "Dtype",
    "Edit",
    "Exact",
    "FAST",
    "FloatType",
    "GradEnabled",
    "IntType",
    "Interval",
    "Ints",
    "Is",
    "Kernel",
    "Loop",
    "Match",
    "Merge",
    "Mismatch",
    "NoForwardAD",
    "NoSavedTensorHooks",
    "NoTorchFunctionMode",
    "NotOverlapping",
    "NotWhole",
    "ObjectType",
    "PlainTensor",
    "Region",
    "RequiresGrad",
    "Segment",
    "SeqType",
    "Slice",
    "Span",
    "specialize_floats",
    "Stride",
    "StrideOrder",
    "TensorMeta",
    "TensorType",
    "Trial",
    "TrialRefused",
    "no_worse",
    "Type",
    "UnionType",
    "Unwritten",
    "Value",
    "Varies",
    "VersionInfo",
    "address",
    "async_ops",
    "check",
    "compile_now",
    "configure",
    "effect",
    "explain",
    "first_backward_user",
    "forward_values_used_in_backward",
    "guard",
    "keep_unwritten",
    "kernel_times",
    "kind",
    "last_forward_user",
    "load_passes",
    "lower_to",
    "mark_recompute",
    "match",
    "materialize",
    "nbytes",
    "note",
    "passes",
    "placeholder",
    "regions",
    "replace_backward_uses",
    "replace_segment",
    "run_until",
    "segments",
    "swap",
    "swap_checked",
    "tolerance",
    "trial",
    "type_of",
    "versions",
    "vm",
    "whole",
]

# The VM's own passes: its optimizer and region formation (vm.passes.Elide
# is opt-in).
DEFAULT_PASSES: tuple[Any, ...] = (
    passes.Split(),
    passes.PinCalls(),
    passes.UseAten(),
    passes.LiftGuard(),
    passes.PureCalls(),
    passes.Spans(),
    passes.Regions(),
    passes.BypassCold(),
)
# Inductor with CUDA graphs that read the weights in place. What its regions
# hand out, what that costs and what of eager's it does not keep: the
# module's docstring and vm.passes.Inductor.
FAST: tuple[Any, ...] = (
    *DEFAULT_PASSES,
    passes.static_parameters,
    passes.Inductor({"triton.cudagraphs": True}),
)


def _runtime() -> Any:
    """``torch._rust``, the executor that runs a function on the VM; a
    RuntimeError that says why when this build of PyTorch has none."""
    rust = torch._rust
    if rust is None:
        raise RuntimeError(
            "torch.vm needs the torch._rust extension, which this build of PyTorch does not have: the build makes it "
            "with cargo for CPython 3.12 on Linux and skips it elsewhere "
            f"(this is Python {sys.version_info.major}.{sys.version_info.minor} on {sys.platform})"
        )
    return rust


def kind(p: Any) -> str:
    """``"cfg"`` or ``"block"``: what pass ``p`` is, from its first
    parameter's annotation (``vm.Cfg`` or ``fx.GraphModule``), else from how
    many arguments it takes."""
    try:
        sig = inspect.signature(p)
    except (TypeError, ValueError) as e:
        raise TypeError(f"{p!r} isn't a pass: {e}") from e
    positional = [
        q
        for q in sig.parameters.values()
        if q.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    first = positional[0].annotation if positional else inspect.Parameter.empty
    if first is Cfg or first in ("Cfg", "vm.Cfg"):
        return "cfg"
    if first is torch.fx.GraphModule or first in (
        "GraphModule",
        "fx.GraphModule",
        "torch.fx.GraphModule",
    ):
        return "block"
    n = sum(1 for q in positional if q.default is q.empty)
    if n == 1:
        return "cfg"
    if n == 2:
        return "block"
    raise TypeError(
        f"{p!r} isn't a pass: a cfg pass takes (cfg), a block pass (gm, input_types); it takes {sig}"
    )


def _pass_name(p: Any) -> str:
    return getattr(p, "name", None) or getattr(p, "__name__", None) or type(p).__name__


def configure(base: Iterable[Any] = DEFAULT_PASSES, **changes: Any) -> tuple[Any, ...]:
    """``base`` with passes changed by name (``regions``, ``bypass_cold``, a
    function's name): ``False`` drops one, a dict sets its parameters, and
    another value its first (``regions=8`` is ``Regions(variants=8)``)."""
    out = list(base)
    for name, value in changes.items():
        idx = [i for i, p in enumerate(out) if _pass_name(p) == name]
        if not idx:
            raise ValueError(
                f"no pass named {name!r} in {', '.join(map(_pass_name, out))}"
            )
        if value is False:
            out = [p for i, p in enumerate(out) if i not in idx]
            continue
        for i in idx:
            p = out[i]
            if not dataclasses.is_dataclass(p):
                raise ValueError(f"pass {name!r} has no parameters")
            params = (
                value
                if isinstance(value, dict)
                else {dataclasses.fields(p)[0].name: value}
            )
            out[i] = dataclasses.replace(p, **params)
    return tuple(out)


# The callables the executor was last told to take as pure (PureCalls.pure).
_pure_set: tuple[Callable, ...] = ()


@dataclasses.dataclass(frozen=True, eq=False)
class _Switches:
    """What a pass list sets of the executor (exec/mod.rs, exec/writes.rs).
    The executor has ONE of each for the process and asks them wherever it
    plans or traces, so they are set for a call of a program and put back
    when the call leaves (``_Program.run``). The defaults are the
    executor's own, as a process begins."""

    optimize: bool = False
    elide: bool = False
    pure_calls: bool = False
    pure: tuple[Callable, ...] = ()
    spans: bool = False
    effects: bool = False
    scalar_reads: bool = False
    # The program's ``_cfg_hook``, held weakly: the executor holds the
    # method itself while these are the process's.
    hook: weakref.WeakMethod | None = None


class _Call:
    """One call of a program that is running: an entry of ``_running``."""

    __slots__ = ("switches",)

    def __init__(self, switches: _Switches) -> None:
        self.switches = switches


_NOBODY = _Switches()
# The calls of programs that are running, on every thread, in the order they
# began. THE PROCESS'S SWITCHES ARE THOSE OF THE LAST: a call sets its own
# when it begins, and when it leaves the switches are again those of the
# call that is then the last (the function that called it, behind a nested
# call), or with none left what the first found (``_NOBODY``). One function
# called from several threads therefore keeps its switches while any of its
# calls runs. (No lock: an append and a removal are each one step under the
# interpreter's lock, and a setter that lets go of a hook may run code of
# the program that comes here again.)
_running: list[_Call] = []
_switched = _NOBODY


def _switch(to: _Switches) -> None:
    """Makes ``to`` the process's switches."""
    global _switched, _pure_set
    rust = _runtime()
    _switched = to
    rust._set_cfg_optimize(to.optimize)
    rust._set_cfg_elide(to.elide)
    rust._set_cfg_pure_calls(to.pure_calls)
    rust._set_cfg_spans(to.spans)
    rust._set_cfg_effects(to.effects)
    rust._set_cfg_scalar_reads(to.scalar_reads)
    # Last, the two that let go of what they replace (a finalizer of the
    # program's may run there).
    if to.pure is not _pure_set:
        _pure_set = to.pure
        # A bound method is called through its function.
        rust._set_cfg_pure_callables([getattr(f, "__func__", f) for f in to.pure])
    rust._set_cfg_pass_hook(None if to.hook is None else to.hook())


# Whether the modules the executor names are loaded (torch/vm/_loaded.py).
_names_loaded = False


def _load_names() -> str | None:
    """Imports the modules the executor names, once: where a function is put
    on the VM, and before a call or a report of one that was made without
    its constructor. The executor imports nothing by a program's
    ``builtins.__import__``; these are import statements of the package.
    Returns why they could not be imported (the program replaced something
    their import needs), else None: the caller then leaves the function to
    CPython, and the import is tried again where the next one is made."""
    global _names_loaded
    if not _names_loaded:
        try:
            from torch.vm import _loaded
        except Exception as e:
            return f"the modules its executor names could not be imported ({type(e).__name__}: {e})"
        _names_loaded = True
    return None


class _Plain:
    """A function that could not be put on the VM (``why``): it runs as it
    is written, and the reports say why."""

    def __init__(self, fn: Callable, why: str) -> None:
        self.fn = fn
        self.why = why

    def row(self) -> dict[str, Any]:
        code = self.fn.__code__
        name = getattr(self.fn, "__qualname__", code.co_name)
        return {
            "where": f"{name} line {code.co_firstlineno}",
            "function": name,
            "kind": "function",
            "lines": (code.co_firstlineno, code.co_firstlineno),
            "state": "on CPython",
            "why": self.why,
        }


class _Program:
    """A function on the VM with its passes."""

    def __init__(self, fn: Callable, pass_list: Iterable[Any], verify: bool) -> None:
        cfg = Cfg(fn)
        blocks: list[Any] = []
        positions: dict[int, int] = {}
        markers = 0
        # Cfg passes other than the VM's own: run on each function's CFG.
        self.cfg_passes: list[Any] = []
        self.cfg_notes: list[str] = []
        for p in pass_list:
            if kind(p) == "block":
                positions[len(blocks)] = markers
                blocks.append(p)
                continue
            if isinstance(p, (passes.Autograd, passes.Partition)):
                if isinstance(p, passes.Partition) != (markers == 1):
                    raise ValueError(
                        "vm.passes.Autograd() comes once, then vm.passes.Partition()"
                    )
                markers += 1
            elif blocks:
                raise ValueError(
                    f"cfg pass {_pass_name(p)} comes after block pass {_pass_name(blocks[-1])}: cfg passes change what a region is, so they come first"
                )
            if isinstance(
                p,
                (passes._Builtin, passes.Autograd, passes.Partition, passes.ThreadRng),
            ):
                p(cfg)
            else:
                self.cfg_passes.append(p)
        if markers == 1:
            raise ValueError(
                "vm.passes.Autograd() needs vm.passes.Partition() after it"
            )
        builtin = cfg.builtin
        optimizer = [n in builtin for n in passes.OPTIMIZER]
        if any(optimizer) and not all(optimizer):
            raise NotImplementedError(
                f"the VM runs {', '.join(passes.OPTIMIZER)} as one optimizer: list all of them or none"
            )
        self.optimize = all(optimizer)
        self.regions = builtin.get("regions")
        if self.regions is not None and not self.optimize:
            raise ValueError(
                "Regions needs the optimizer's passes (Split, PinCalls, UseAten, LiftGuard)"
            )
        if blocks and self.regions is None:
            raise ValueError("block passes run on regions: add vm.passes.Regions()")
        self.cfg = cfg
        self.pipeline = _pipeline.Pipeline(
            blocks, cfg.autograd, cfg.partition, positions, verify
        )
        self.fn = fn
        # The list as given, and the trials whose candidate a region of
        # the function runs (``trial``, ``Trial.keep``).
        self.passes = tuple(pass_list)
        self.trials: list[Trial] = []
        self.calls = 0
        self.switches = _Switches(
            optimize=self.optimize,
            elide="elide" in builtin,
            pure_calls="pure_calls" in builtin,
            pure=builtin["pure_calls"].pure if "pure_calls" in builtin else (),
            spans="spans" in builtin,
            effects="effects" in builtin,
            scalar_reads=True,
            hook=weakref.WeakMethod(self._cfg_hook) if self.cfg_passes else None,
        )
        # The executor's state of this program (torch._rust.Program): its
        # schedule, and the door its calls enter by.
        self.token = _runtime().Program()

    def run(self, *args, **kwargs):
        if _load_names() is not None:
            return self.fn(*args, **kwargs)
        builtin = self.cfg.builtin
        regions = self.regions
        # FOR THIS CALL, and put back when it leaves, also by an exception:
        # the executor's switches (the process's: ``_running``) and the
        # block passes a trace of this thread takes when it begins (the
        # thread's: torch._rust_inductor ``running``). A function that calls
        # another has its own again behind that call. (The schedule below
        # is the program's own.)
        mine = _Call(self.switches)
        running = torch._rust_inductor.running
        found = running.pipeline
        _running.append(mine)
        try:
            if _closed.settling is not None and found is None:
                # A trial settles on another thread: this call waits. (A
                # call made inside a compiled function's call is part of
                # a call in flight, which the settle waits for.)
                _closed.wait(_running, mine)
            if _switched is not mine.switches:
                _switch(mine.switches)
            running.pipeline = self.pipeline
            for begin in self.pipeline.step_begins:
                begin()
            if regions is not None:
                rounds = builtin["pure_calls"].rounds if "pure_calls" in builtin else 0
                observe_at = regions.at - regions.observe
                if observe_at - rounds <= self.calls < observe_at:
                    self.token.reoptimize()
                if self.calls == observe_at:
                    self.token.observe(True)
                if self.calls == regions.at:
                    self.token.regions(True, 1, regions.variants, regions.keys)
            if "bypass_cold" in builtin and self.calls == builtin["bypass_cold"].at:
                self.token.bypass_cold()
            self.calls += 1
            return self.token.enter(self.fn, *args, **kwargs)
        finally:
            running.pipeline = found
            _running.remove(mine)
            back = _running[-1].switches if _running else _NOBODY
            if _switched is not back:
                _switch(back)

    def _cfg_hook(self, view: dict[str, Any]) -> dict[str, list[Any]]:
        """Runs the cfg passes on one function's CFG (see torch._rust's
        cfg_view) and returns their edits. A pass that raises is dropped for
        that function, its edits with it."""
        rust = _runtime()
        edits: dict[str, list[Any]] = {
            "movable": [],
            "spans": [],
            "split": [],
            "opaque": [],
            "writes": [],
        }
        for p in self.cfg_passes:
            cfg = Cfg(self.fn, view)
            try:
                p(cfg)
            except Exception as e:
                self.cfg_notes.append(
                    f"{cfg.qualname}: {_pass_name(p)} raised {type(e).__name__}: {e}; dropped"
                )
                warnings.warn(
                    f"torch.vm: cfg pass {_pass_name(p)} raised on {cfg.qualname}, so it's skipped there: {type(e).__name__}: {e}",
                    stacklevel=2,
                )
                continue
            for k in edits:
                edits[k].extend(cfg._edits[k])
            self.cfg_notes.extend(
                f"{cfg.qualname}: {_pass_name(p)}: {n}" for n in cfg.notes
            )
        for code, origin in edits["opaque"]:
            rust._cfg_opaque_site(code, origin, True)
        for code, origin, take in edits["writes"]:
            rust._cfg_write_site(code, origin, take)
        return edits


def vm(
    fn: Callable | None = None,
    /,
    *,
    passes: Iterable[Any] | None = None,
    verify: bool = False,
) -> Callable:
    """Returns ``fn`` run on the VM with ``passes`` (a decorator without
        ``fn``). The default is the VM's own passes, which keep eager's numerics
    bit for bit; a lowering such as ``vm.passes.Inductor()`` is opt-in. ``verify``
        compares each new version with the one below on the run it was traced
        from, within its replacements' tolerances, and drops it if they differ.

    Compile once and keep the compiled function: each call of ``vm(...)``
    makes a program of its own, with its own schedule, plans and regions.
    Two programs share nothing of what the VM learned, also where they run
    the same code (``vm(f)`` called again in a loop, ``vm(m.forward)`` for
    many instances of one module class): each observes and plans it again."""
    if fn is None:
        return functools.partial(vm, passes=passes, verify=verify)
    rust = _runtime()
    # Where the engine cannot take what it needs (the modules it names, a
    # class or a function of the interpreter's that the program replaced)
    # the function is not put on the VM: it runs as written, and the
    # reports say why. Nothing is raised into the program for it.
    why = _load_names()
    if why is None:
        try:
            program = _Program(fn, DEFAULT_PASSES if passes is None else passes, verify)
        except RuntimeError as e:
            if not str(e).startswith("torch.vm: "):
                raise
            why = str(e)[len("torch.vm: ") :]
    if why is not None:

        @functools.wraps(fn)
        def plain(*args, **kwargs):
            return fn(*args, **kwargs)

        plain.__vm_program__ = _Plain(fn, f"torch.vm did not take it: {why}")  # type: ignore[attr-defined]
        return plain
    rust._set_cfg_reoptimize_after(2**31)
    for f in program.cfg.skipped:
        rust._cfg_skip(f)

    # The profile's function (torch.vm._prof) calls program.run in this
    # function's place: whatever else this one did, that one would not.
    @functools.wraps(fn)
    def run(*args, **kwargs):
        return program.run(*args, **kwargs)

    run.__vm_program__ = program  # type: ignore[attr-defined]
    return run


def _program(fn: Callable) -> _Program | _Plain:
    program = getattr(fn, "__vm_program__", None)
    if program is None:
        raise TypeError(f"{fn!r} isn't a function from torch.vm")
    return program


def explain(fn: Callable, *, block: int | None = None, view: str = "cfg") -> str:
    """What the passes did to each region of ``fn`` (a function from
    ``torch.vm``) so far: its input types, versions with their guards and
    hits, and passes that were dropped and why. ``block`` selects one block's
    regions; ``view="fx"`` adds each version's graph."""
    program = _program(fn)
    if isinstance(program, _Plain):
        return f"not on the VM: {program.why}\n"
    text = _pipeline.explain(program.pipeline.reports, block, view)
    if program.cfg_notes and block is None:
        text = "cfg passes:\n" + "".join(f"  {n}\n" for n in program.cfg_notes) + text
    if program.trials and block is None:
        # The regions that run what a trial made, not what the list did.
        kept = [line for t in program.trials for line in t._explain()]
        text += "\nkept trials:\n" + "".join(f"{line}\n" for line in kept)
    if block is None:
        # What is in no region, and why (see regions), each with the move
        # torch.vm.hints has for it: in full once, then by the first row.
        rows, first = regions(fn), {}
        rest = [r for r in rows if r["state"] != "region"]
        if rest:
            text += "\nnot in a region:\n"
            for r in rest:
                text += f"  {r['where']}: {r['state']}: {r['why']}\n"
                text += _hint_line(r, first)
        hinted = [r for r in rows if r["state"] == "region" and "hint" in r]
        if hinted:
            text += "\nregions with a hint:\n"
            for r in hinted:
                text += f"  {r['where']}: {r['variants']} variant(s), {r['runs']} runs, misses {r['misses']}\n"
                text += _hint_line(r, first)
        # What the regions' entries cost the host (the executor's clock:
        # `time` of the rows).
        timed = [
            r
            for r in rows
            if "time" in r and (r["time"]["runs"] or r["time"]["turned_away"])
        ]
        if timed:
            text += "\nhost time at the regions' entries (microseconds):\n"
            for r in timed:
                t = r["time"]
                text += f"  {r['where']}: {t['runs']} runs"
                if t["runs"]:
                    check, call = t["check_us"] / t["runs"], t["call_us"] / t["runs"]
                    text += f", {check + call:.1f} us a run (checks {check:.1f}, call {call:.1f})"
                if t["turned_away"]:
                    text += f"; {t['turned_away']} entries turned away, {t['turned_away_us'] / t['turned_away']:.1f} us each"
                text += "\n"
        # What a lowering that names a run ahead came to (`ahead` of the rows).
        ahead = [r for r in rows if r.get("ahead")]
        if ahead:
            text += "\nruns launched ahead of the comparison of what the trace read (vm.lower_to):\n"
            for r in ahead:
                went = ", ".join(f"{n} {what}" for what, n in r["ahead"].items())
                text += f"  {r['where']}: {went}\n"
    return text


def _hint_line(row: dict[str, Any], first: dict[str, str]) -> str:
    if "hint" not in row:
        return ""
    if row["hint"] in first:
        return f"      hint: as for {first[row['hint']]}\n"
    first[row["hint"]] = row["where"]
    return f"      hint: {row['hint']} (python -m torch.vm: {row['see']})\n"


def regions(fn: Callable) -> list[dict[str, Any]]:
    """Where the tensor work of ``fn`` (a function from ``torch.vm``) runs as
    a region, and where and why it does not, as data: one dict per place.

    A place that was traced (a block, or a span of blocks) has

    - ``where``: ``"QUALNAME:bbN lines A-B"`` or ``"QUALNAME:span bbN"``,
      ``function`` (the qualname), ``kind`` (``"block"`` or ``"span"``) and
      ``lines`` (``(first, last)``, None for a span);
    - ``state``: ``"region"``, or why it is none in short: ``"too small"``,
      ``"refused"`` (the trace depends on something a region cannot hold or
      check), ``"not yet"`` (the traced call ran code that no call before
      it ran: the place's next call runs as written and is observed, and
      the place is traced again on the call after, three traces at most;
      ``why`` says which trace it was) or ``"gave up"`` (the traced run raised, or left
      the span by a way no earlier run took); ``why`` has the reason in
      full;
    - ``ops``, ``inputs``, ``constants`` of the graph, ``variants`` (how many
      regions the place has: one per state it was traced in), ``reads`` (how
      many reads of state outside its arguments they are checked against).
      ``ops`` counts the operators the program called in the place, one per
      call, as its trace's operator log recorded them: ``F.linear`` is one,
      whatever its kernel calls below it. (With
      ``torch._rust._set_cfg_region_log(False)``: the operators those calls
      come to when they are made again on stand-in tensors.);
    - ``effects``: the writes to objects that outlive it which the region
      does again on every run, in order (``"setattr 'grid' of a Layer"``);
    - ``values``: the float arguments its regions are checked on by value
      (``"arg 1 (float) == 0.5"``, one entry per value a region was traced
      for): those the code compared, hashed, converted or handed to C code
      that reads the number (``float(t)``, numpy), and those handed to a
      torch call whose trace does not show where the number went (a callee
      that runs several operators, as ``torch.dropout(x, t, True)``, or
      Python code of torch, as ``t - x``; ``x * t`` and ``torch.clamp(x,
      min=t)`` show it). A float argument that is not listed is an input of
      the graph, whatever its value;
    - ``runs`` (calls that ran a region) and ``misses`` (calls a region's own
      checks turned down, by what did not match: an argument's leaf, or
      ``"read: ..."`` for what a callee read);
    - ``time``, of a place that is a region and of no other row: what its
      entries cost the host so far, from the executor's clock, which is
      always on. ``runs``; ``check_us``, the microseconds of those runs from
      the entry's first instruction to the call of the region's function
      (what the executor asks of the call: the arguments' tensors, the
      thread's state, what the trace read); ``call_us``, from there to the
      results handed out (the function's own look at the arguments, the
      graph, the copies, the writes made again); ``turned_away``, every
      entry that was turned away (a region that was asked and was not for
      the call: more than the row's ``misses``, which do not count a region
      that was asked and passed over for another), and ``turned_away_us``,
      what those took. ``turned_away`` counts entries, one per region that
      was asked, not calls: a call can count several times (a place with
      several regions asks one after the other), a call that is counted may
      still have run, in another region of the place, and a call for which
      no region was asked (a size no region of the place was traced for) is
      not counted at all. All are sums: read twice and subtract. (Where a
      lowering names a run ahead, ``check_us`` ends where the region's
      function has compared what the trace read, behind its launch);
    - ``ahead``, of a region whose lowering names a run ahead
      (``vm.lower_to``, ``one_cuda_graph(ahead=True)``) and of no other
      row: how many calls had their replay launched ahead of the comparison
      of what the trace read and ``"kept"``, how many ``"taken back"`` (the
      comparison failed: what the replay wrote was put back on the device
      and the call is a miss; ``"taken back: the lowering's kept raised
      ..."``: the launch was kept, the lowering did not hand out its
      results, and the call ran as one not launched ahead), and how many
      were not launched ahead, by reason: ``"no launch ahead: ..."``.
      Not in it: the search for the region to ask, the executor's work
      between regions, what a device does after the function returned;
    - ``traces``: ``(state, why)`` of every trace made there, in order (a
      place can be given up once and be a region on a later call). Where
      a later trace finds an instruction that no region holds after all
      (a call that sets the grad mode to another than the thread has, a
      store into an object the call hands back), the function's code is
      planned again with its regions ending there: a place of the old
      plan is ``"refused"`` from then on, with no variants and no runs,
      ``why`` is what the later trace found, and the trace that was its
      region says that it went with its plan and after how many runs. The
      places of the new plan have rows of their own;
    - ``notes``: what the block passes said about it (a pass that raised).

    A block that only computes and was never traced is listed too, with no
    traces: ``"too small"`` when one torch operation ran in it, ``"refused"``
    when it stores into something that outlives it (it runs as it is),
    ``"not yet"`` when it was only ever entered while another trace was being
    closed, from code that the death of an object ran (a ``__del__`` that
    calls a compiled function): no trace begins there.

    A call that keeps the code around it out of a region has ``state``
    ``"not movable"``, ``kind`` ``"call"``, ``where`` (``"QUALNAME line N"``),
    ``function``, ``lines`` and ``why`` (``"... called <built-in function
    print>"``, ``"... ran aten::item"``, ``"... writes"``).

    A function the executor leaves to CPython because no plan could be made
    for its code has ``state`` ``"on CPython"``, ``kind`` ``"function"``,
    ``where`` (``"QUALNAME line N"``, its first line), ``function``,
    ``lines`` and ``why``. It runs as it is written, and has no region.
    While a tool is set through ``sys.settrace``, ``sys.setprofile`` or
    ``sys.monitoring`` (a profiler, a debugger, a coverage tool) every frame
    that is entered runs on CPython, so that the tool is told of it: one row
    with ``where`` ``"every function"`` says how many frames that were.

    Once ``torch.Tensor`` or ``torch.nn.Parameter`` was changed between
    calls in a way that could change what an operator or a method of a
    tensor is (a name the class had is replaced or deleted, a new
    ``__dunder__``, a new name that a base has, other bases), no tensor is
    in a region for the rest of the process: one row with ``where``
    ``"every function"``, ``kind`` ``"class"``, ``state`` ``"refused"`` and
    ``why`` naming the class and the first name that differs. A name that
    is new on the class and that nothing could have asked for (a helper
    method, what ``copy.copy`` of a tensor caches on its class) changes
    nothing.

    A program's schedule is its own (when its regions are observed and
    traced, and when its cold code is left to CPython: once more behind
    every plan made again for what a trace found, as many calls later as
    the first time), and so are the block
    passes its regions are made under: a function that calls another, or
    that runs beside another on a second thread, has its own list. The
    executor's switches of a pass list are still the process's: they are set
    for a call and put back when it leaves, and while calls of two functions
    run on two threads they are those of the call that began last. This
    report is process-wide too: it covers every function the VM ran.

    A row that an entry of ``torch.vm.hints.HINTS`` matches also has ``hint``
    (what to do about it) and ``see`` (the section of ``torch.vm.SKILL`` that
    says more); a region that runs as it should has neither.
    """
    from torch.vm import hints

    return hints.annotate(_rows(fn))


# What exec/clock.rs keeps of a region, in the order of its `read`.
_CLOCK = ("runs", "check_us", "call_us", "turned_away", "turned_away_us")


def _rows(fn: Callable) -> list[dict[str, Any]]:
    """The rows of ``regions(fn)`` as the engine has them, without hints."""
    program = _program(fn)
    if isinstance(program, _Plain):
        return [program.row()]
    if (why := _load_names()) is not None:
        return [_Plain(program.fn, f"torch.vm did not take it: {why}").row()]
    ri = torch._rust_inductor
    rust = _runtime()
    places: dict[str, dict[str, Any]] = {}
    for t in ri.traces:
        function, _, rest = t.name.partition(":")
        span = rest.startswith("span ")
        lines = None
        if not span and " lines " in rest:
            first, _, last = rest.rpartition(" lines ")[2].partition("-")
            lines = (int(first), int(last))
        row = places.setdefault(
            t.name,
            {
                "where": t.name,
                "function": function,
                "kind": "span" if span else "block",
                "lines": lines,
                "state": t.state,
                "why": t.why,
                "ops": 0,
                "inputs": 0,
                "constants": 0,
                "variants": 0,
                "reads": 0,
                "values": [],
                "runs": 0,
                "misses": {},
                "effects": [],
                "traces": [],
                "notes": [],
            },
        )
        row["traces"].append((t.state, t.why))
        if row["state"] == "not yet" and t.state != "region":
            # The place was left open: its state is what came after.
            row.update(state=t.state, why=t.why)
        if t.state == "region":
            row.update(
                state="region",
                why=None,
                ops=t.ops,
                inputs=t.inputs,
                constants=t.constants,
            )
            row["variants"] += 1
            row["values"].extend(v for v in t.values if v not in row["values"])
            row["runs"] += t.runs
            # (Nanoseconds while the place's regions are added up.)
            time = row.setdefault("time", dict.fromkeys(_CLOCK, 0))
            for key, n in zip(_CLOCK, t.clock.read()):
                time[key] += n
            row["effects"] = list(t.effects)
            for what, n in t.misses.items():
                row["misses"][what] = row["misses"].get(what, 0) + n
            if t.ahead is not None:
                went = row.setdefault("ahead", {})
                for what, n in t.ahead.items():
                    went[what] = went.get(what, 0) + n
            if t.reads is not None:
                row["reads"] += len(t.reads)
                n, what = t.reads.misses
                if n:
                    row["misses"][f"read: {what}"] = (
                        row["misses"].get(f"read: {what}", 0) + n
                    )
        elif row["state"] != "region":
            row.update(state=t.state, why=t.why, ops=t.ops)
    for row in places.values():
        if "time" in row:
            row["time"] = {
                k: v / 1000 if k.endswith("_us") else v for k, v in row["time"].items()
            }
    for name, report in program.pipeline.reports.items():
        row = places.get(name.partition(" #")[0])
        if row is not None:
            row["notes"].extend(report.notes)
    for name, state, why in rust._cfg_untraced():
        if name in places:
            continue
        function, _, rest = name.partition(":")
        first, _, last = rest.rpartition(" lines ")[2].partition("-")
        places[name] = {
            "where": name,
            "function": function,
            "kind": "block",
            "lines": (int(first), int(last)),
            "state": state,
            "why": why,
            "ops": 0,
            "inputs": 0,
            "constants": 0,
            "variants": 0,
            "reads": 0,
            "values": [],
            "runs": 0,
            "misses": {},
            "effects": [],
            "traces": [],
            "notes": [],
        }
    out = list(places.values())
    # A code has one plan per call site that entered it: a row once.
    said = set()
    for code, line, why in rust._cfg_impure():
        function = code.rpartition("@")[0]
        if (function, line, why) in said:
            continue
        said.add((function, line, why))
        out.append(
            {
                "where": f"{function} line {line}",
                "function": function,
                "kind": "call",
                "lines": (line, line),
                "state": "not movable",
                "why": why,
            }
        )
    for function, line, why in rust._cfg_left():
        out.append(
            {
                "where": "every function"
                if function == "*"
                else f"{function} line {line}",
                "function": function,
                "kind": "function",
                "lines": (line, line),
                "state": "on CPython",
                "why": why,
            }
        )
    changed = rust._tensor_classes_changed()
    if changed is not None:
        out.append(
            {
                "where": "every function",
                "function": "*",
                "kind": "class",
                "lines": (0, 0),
                "state": "refused",
                "why": changed,
            }
        )
    return out


def kernel_times(fn: Callable, calls: int | None = None) -> dict[str, dict[str, Any]]:
    """What each kernel of a region of ``fn`` (a function from ``torch.vm``)
    takes as it runs in the step, as data, by place (``where`` of
    ``regions``).

    ``calls=N`` asks: the next N runs of every region that has run so far
    are each made under PyTorch's profiler (``torch.profiler``, kineto), as
    the run of the program's own call that it is: the same inputs, the same
    cache state, nothing run twice. The first two runs of a region under
    the profiler are made in front of the N and not kept (they read 1.1 to
    1.5 times what the later ones read). A timed run that raises counts as
    one of the N. ``calls=0`` takes back what is still asked for. Without
    ``calls`` (or behind the asked runs) it reads what the timed runs
    gave::

        vm.kernel_times(fn, calls=3)
        for batch in three_batches:
            fn(*batch)
        for where, row in vm.kernel_times(fn).items():
            print(where, row["what"], row["us_per_run"], row["kernels"][:3])

    A row has ``runs`` (timed so far), ``what`` (``"device time by kernel
    name"`` where the profiler has device activity, which is a CUDA device,
    and the run then waits for the device before the profiler stops; else
    ``"self CPU time by operator"``), ``us_per_run`` (the kernels' sum),
    ``kernels`` (``name``, ``us_per_run``: the median of its timed runs,
    since the first run behind a profiler session's start is often the slow
    one, ``share`` of the sum,
    ``launches_per_run``, and ``view``: an operator that only hands back a
    view of its input and has no kernel of its own; the largest first),
    ``graph_launches_per_run``, ``host_us_per_timed_run`` (what a timed run
    took the host with its profiler session, which is many times an
    ordinary run's), ``empty_operator_us`` (what an operator that does
    nothing read under the profiler in this process, as a session's first
    operator and behind it: the profiler's own cost per operator), ``asked``
    (runs still to be timed) and ``note`` (why a run was not timed: a
    profiler was on already, or the profiler raised; the run was then an
    ordinary one; or that a timed run raised).

    A region that replays a CUDA graph (``vm.FAST``) replays it in a timed
    run as in any other: the profiler tells the kernels of a replay apart,
    the copies of the inputs into the graph's memory among them, and
    ``graph_launches_per_run`` says how many graphs a run launched.

    The numbers are not a step's time: a timed run carries the profiler,
    and on a CUDA device it waits for the device. On the CPU an operator's
    time carries the profiler's cost per operator, which for a small
    operator is most of what is read: hold a kernel's time per launch
    against ``empty_operator_us``, and the kernels' sum against the
    region's ``call_us`` per run. A few runs order kernels that differ by a
    factor of two or more, not kernels of a few microseconds. The rows of
    ``regions`` count a timed run like any other, with that cost in
    ``time``. The rows are process-wide, as those of ``regions`` are. The
    profiler writes lines of its own to the process's stderr (two per
    session)."""
    _program(fn)
    from torch.vm import _kernel_times

    if calls is not None and calls > 0:
        _kernel_times.ask(calls)
    elif calls is not None:
        _kernel_times.cancel()
    return _kernel_times.rows()


def trial(
    fn: Callable,
    where: Any,
    *,
    passes: Iterable[Any] = (),
    kernels: Callable | None = None,
    entries: int = 8,
    rounds: int = 5,
    exact: bool | None = None,
    rtol: float | None = None,
    atol: float | None = None,
    judge: Callable | None = None,
    copy: bool = False,
    fresh: bool = False,
) -> Trial:
    """Tries a candidate on ONE region of ``fn`` (a function from
    ``torch.vm``) while the program stays up: the region is lowered again
    with ``passes``, the result is compared with the operators the region
    recorded and timed in turn with what the region runs now, on calls the
    program makes from here on. No other region is built again and nothing
    is traced again. torch/vm/_trial.py has the whole of it.

    ``where``: a row of ``torch.vm.regions(fn)`` whose ``state`` is
    ``"region"``, or its ``where``. Every live region of that place (one per
    state it was traced in) belongs to the trial.

    ``passes``: the block passes the region is lowered with IN THE PLACE of
    the function's own (``()``: its operators as recorded), or a whole list
    as ``torch.vm`` takes one: its cfg passes must be those the function
    was compiled with. ``kernels``: a function of the region's graph that
    returns ``vm.Kernel``s, each put in the place of its nodes in front of
    ``passes``, unchecked: the trial is the check. A candidate the region
    was already tried with (the same passes, as objects, and the same
    ``kernels``) is not lowered again; ``fresh=True`` lowers it again, for
    code that changed behind the same objects.

    The call ARMS the region: it keeps the inputs of its next ``entries``
    runs (1 to 64). THE BOUND of what that holds: per entry the call's
    inputs, kept alive as the tensors they are, and one copy of every
    storage the region's operators may write, taken before the run; with
    ``copy=True`` one copy of every input's storage (for a program that
    writes its inputs in place between calls). ``Trial.held()`` says the
    bytes of the copies (the inputs that are kept alive are not in that
    number). The first ask of the trial (``print(trial)``, ``.right``,
    ``.rows``, ``.keep()``) settles it on the entries kept by then and
    releases them; a trial that is dropped releases them too.
    WHILE IT SETTLES, calls of compiled functions that BEGIN on other
    threads wait (seconds, where the candidate is a lowering); the report
    says how many waited, the longest wait and the sum. A call in flight
    is waited for (30 s), and what it calls itself, a compiled function
    inside a compiled function, is not held. ``judge``, the passes and the
    kernels run during that wait: THEY MUST NOT WAIT FOR A LOCK THAT A
    THREAD CALLING A COMPILED FUNCTION MAY HOLD (it stands at the door,
    and both would wait for ever), and they call no compiled function.
    Whatever ends a settle, an interrupt (``KeyboardInterrupt`` from a
    signal handler) or a ``SystemExit`` included, the waiting calls go on,
    the program's memory and version counters are put back, and the
    exception is raised to the asker; one that arrives while the trial
    still waits for calls in flight leaves the trial ARMED, and it can be
    asked again.

    WHAT A SETTLE NEEDS IN MEMORY, above what the armed trial holds, on
    the device of the region's tensors: one more copy of every storage the
    region writes; per used entry a copy of every result and of every
    written tensor as the recorded operators leave them (and, under a
    judge, as the present form leaves them); and under ``vm.no_worse``
    one entry's wide run at a time: every written storage and every
    result in float64 (four times a bfloat16 tensor), and each weight in
    float64 for the length of the operator that reads it. Measured on a
    bfloat16 decode step of 2.5 GB of weights that writes 117 MB of
    caches, 8 entries: 4.0 GB above armed under ``vm.no_worse()``, 1.8 GB
    of it the wide run; 3.2 GB and 0.9 GB under
    ``vm.no_worse(reference="float32")``; 2.4 GB where no wide run is
    made. The report states it ("while it settled: N bytes on cuda:0
    above what it held armed, of which a judge's wide run M";
    torch/vm/_peak.py says what is counted, on a device and on the CPU).
    Fewer ``entries`` make it less.

    HOW RIGHT IS JUDGED. ``exact``: None compares bit for bit unless the
    candidate says it is not exact (a replacement recorded with a
    tolerance: ``vm.Kernel(rtol=)``, ``vm.swap``, ``vm.swap_checked``; or a
    lowering to one call, as Inductor's): then within ``vm.tolerance`` of
    each value's dtype, or the recorded tolerance if it is more. True and
    False say it for the candidate. ``rtol``, ``atol``: the caller's own
    tolerance: an element may be ``atol`` plus ``rtol`` times the larger of
    itself and the value's largest magnitude from the recorded operators'.
    ``judge``: a callable ``(reference, candidate, entry)`` asked once per
    entry, which returns None or the sentence that says what is wrong: a
    task's own rule (the most likely tokens equal; an error bound). The
    lists hold the results and then the tensors the region writes;
    torch/vm/_judge.py says what ``entry`` gives. A judge returns None or
    a sentence: anything else is a ``TypeError`` raised to the asker at
    the first entry. ``vm.no_worse(2.0)`` is the judge for kernels of
    reduced precision: the candidate's error against a float64 run of the
    recorded operators may be twice what the region's present form's is.
    BY DESIGN it lets through a single element that is off by less than
    that factor times the present form's LARGEST error in the same tensor,
    which can change an argmax: for a state you keep, add the task's own
    rule (the most likely tokens equal) as a ``judge`` that also asks
    ``vm.no_worse``. Where the float64 run is no reference (an operator
    that reads bits or has no float64 kernel) it holds the candidate to
    ``vm.tolerance`` of the dtype and the report notes it.
    UNDER EVERY ONE OF THESE an element that is not finite is held to
    equality: a NaN or an infinity where the recorded operators give a
    finite number (or the other way round, or another infinity than
    theirs) is WRONG whatever the tolerance, the factor or the judge. The
    report says what judged, the tolerance that held by dtype, and for a
    candidate that is not right the largest difference of each tensor. ``rounds``: the timed rounds over the
    entries, behind one that is not timed; a candidate that is not right
    is not timed.

    ``Trial.keep()`` has the regions of the place that are alive then run
    the candidate from their next entry (only a candidate that is right),
    ``Trial.revert()`` puts back what they ran, the same object. A region
    the place traces later (a weight replaced or given another dtype or
    ``requires_grad``) runs as built, and ``torch.vm.explain`` lists it.

    Raises ``vm.TrialRefused`` with the reason where no trial can be made:
    ``fn`` is not on the VM; no such place, or a place that is no region;
    no region of it alive; a region that draws numbers, that holds a call
    a cfg pass merged into it, whose results carry gradients, that keeps
    no operator log, or whose writes no record names; a cfg pass that is
    not the function's; another trial keeping entries of the region. Said
    when it is asked, and the trial STAYS ARMED: no entry kept yet; asked
    on a thread in another state than the region is entered under (grad
    mode, autocast), or inside a call of a compiled function; a call on
    another thread that does not return. Said when it settles, per region
    (``keep`` raises it): no kept entry in the state the program had (an
    input or a constant written since; ``copy=True`` for inputs); a
    constant written without a version counter moving; an entry that
    cannot be run on copies (an input that shares memory with a constant:
    such an entry is replayed only by forms bound to the constants); a
    written tensor that carries autograd history; a candidate that takes
    the execution over where the region's entry does not check what that
    needs (overlapping written inputs, a conjugate bit, an input the
    operators resize); a graph rebuilt from the log that the passes cannot
    be handed; recorded operators that raise or write what their record
    does not name. A region that writes a constant is tried by a lowering
    bound to its constants too (``vm.lower_to(gm, bind=)``): its replays
    run in the program's own memory, which is put back behind each
    (torch/vm/_inplace.py).

    An entry one of whose tensors the program wrote since is not used: by
    its version counter, and by a digest of its bytes that depends on
    where each byte is, for a write that moves no counter
    (``x.data.copy_()``, ``x.numpy()[:] = ...``, C code). The same digest
    holds a candidate to what it is handed read only: every such tensor
    it changed is named, each by one name ("constant 3", "input 0 of
    entry 2"), and the last line of the report says what of the program
    is not as it was from a comparison behind the last replay. The digest
    finds every write of one or two words, so every two elements that
    change places; torch/_rust_inductor/bench.py ``storage_sum`` says
    which writes of four or more words it does not find."""
    program = _program(fn)
    if isinstance(program, _Plain):
        raise TrialRefused(f"it is not on the VM ({program.why}): no region to try")
    row = where
    if not isinstance(where, dict):
        row = next((r for r in regions(fn) if r["where"] == where), None)
    if row is None or "where" not in row or "state" not in row:
        raise TrialRefused(
            f"no place {where!r} in torch.vm.regions(fn): where is a row of it whose state is 'region', or that row's 'where'"
        )
    how = {
        "exact": exact,
        "rtol": rtol,
        "atol": atol,
        "judge": judge,
        "copy": copy,
        "fresh": fresh,
    }
    return _trial.trial(program, row, passes, kernels, entries, rounds, how)


def versions(fn: Callable, block: int | None = None) -> list[VersionInfo]:
    """The versions of ``fn``'s regions (of one block's, with ``block``)."""
    program = _program(fn)
    if isinstance(program, _Plain):
        return []
    return _pipeline.versions(program.pipeline.reports, block)


def compile_now(fn: Callable, *, types: dict[str, Type]) -> None:
    """Optimizes with declared input types instead of waiting for recorded
    ones. Not implemented yet."""
    raise NotImplementedError("vm.compile_now isn't implemented yet")


def _publish() -> None:
    """What the package re-exports from its private modules is public under
    the package's name (``torch.vm.Cfg``, not ``torch.vm._cfg.Cfg``)."""
    for name in __all__:
        obj = globals()[name]
        if getattr(obj, "__module__", "").startswith("torch.vm._"):
            obj.__module__ = __name__


def __getattr__(name: str) -> Any:
    # torch.vm.SKILL is read from the package's data when it is asked for.
    if name == "SKILL":
        from importlib import resources

        return resources.files(__name__).joinpath("SKILL.md").read_text("utf-8")
    # torch.vm.hints is imported when it is first asked for (a report, or
    # this name), not with the package: `python -m torch.vm.hints` runs it.
    if name == "hints":
        import torch.vm.hints as hints

        return hints
    # torch.vm.library (the catalogue, the presets, the kit, the numbers)
    # is imported when it is first asked for, as the hints are.
    if name == "library":
        import torch.vm.library as library

        return library
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_publish()
sys.modules[__name__].__class__ = CallableModule

# TORCH_VM_PROF=PATH in the environment when this module is imported turns
# the profile on (torch.vm._prof; the guide's section 10). Not set: nothing
# of it is imported.
if os.environ.get("TORCH_VM_PROF"):
    from torch.vm import _prof

    _prof.install(sys.modules[__name__])
