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
"""

import dataclasses
import functools
import inspect
import sys
import warnings
from collections.abc import Callable, Iterable
from typing import Any

import torch.fx
from torch.vm import _pipeline, passes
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
from torch.vm._module import CallableModule
from torch.vm._native import load_passes
from torch.vm._pipeline import VersionInfo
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
    "Type",
    "UnionType",
    "Unwritten",
    "Value",
    "Varies",
    "VersionInfo",
    "address",
    "async_ops",
    "compile_now",
    "configure",
    "effect",
    "explain",
    "first_backward_user",
    "forward_values_used_in_backward",
    "guard",
    "keep_unwritten",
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
    "type_of",
    "versions",
    "vm",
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
        self.calls = 0
        # The executor's state of this program (torch._rust.Program): its
        # schedule, and the door its calls enter by.
        self.token = _runtime().Program()

    def run(self, *args, **kwargs):
        if _load_names() is not None:
            return self.fn(*args, **kwargs)
        ri = torch._rust_inductor
        rust = _runtime()
        builtin = self.cfg.builtin
        regions = self.regions
        # Process-wide settings: set on each call, so each function's passes
        # apply to its calls. (The schedule below is the program's own.)
        rust._set_cfg_optimize(self.optimize)
        rust._set_cfg_elide("elide" in builtin)
        rust._set_cfg_pure_calls("pure_calls" in builtin)
        pure = builtin["pure_calls"].pure if "pure_calls" in builtin else ()
        global _pure_set
        if pure is not _pure_set:
            # A bound method is called through its function.
            rust._set_cfg_pure_callables([getattr(f, "__func__", f) for f in pure])
            _pure_set = pure
        rust._set_cfg_spans("spans" in builtin)
        rust._set_cfg_effects("effects" in builtin)
        rust._set_cfg_pass_hook(self._cfg_hook if self.cfg_passes else None)
        rust._set_cfg_scalar_reads(True)
        ri.block_pipeline = self.pipeline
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
    if block is None:
        # What is in no region, and why (see regions).
        rest = [r for r in regions(fn) if r["state"] != "region"]
        if rest:
            text += "\nnot in a region:\n" + "".join(
                f"  {r['where']}: {r['state']}: {r['why']}\n" for r in rest
            )
    return text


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
      many reads of state outside its arguments they are checked against);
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
    - ``traces``: ``(state, why)`` of every trace made there, in order (a
      place can be given up once and be a region on a later call);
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
    traced, and when its cold code is left to CPython). The switches of a
    pass list are still process-wide, and so is this report: it covers every
    function the VM ran.
    """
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
            row["effects"] = list(t.effects)
            for what, n in t.misses.items():
                row["misses"][what] = row["misses"].get(what, 0) + n
            if t.reads is not None:
                row["reads"] += len(t.reads)
                n, what = t.reads.misses
                if n:
                    row["misses"][f"read: {what}"] = (
                        row["misses"].get(f"read: {what}", 0) + n
                    )
        elif row["state"] != "region":
            row.update(state=t.state, why=t.why, ops=t.ops)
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


_publish()
sys.modules[__name__].__class__ = CallableModule
