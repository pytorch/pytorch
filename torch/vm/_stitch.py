# mypy: allow-untyped-defs
"""The pieces of a cut graph (torch/vm/_segments.py) compiled one by one by
Inductor, each distinct piece once per process, and the function that calls
them in order (``vm.passes.InductorSegments``).

Given: a ``Plan`` of a graph, the traced run's inputs, and the patches of
Inductor's config.

Guarantees:
- ``lower(gm, inputs, plan, patches, probed)`` returns a ``Stitched``: a
  function of ALL of the graph's inputs (its constants too, as
  ``compile_fx`` returns one) that calls the compiled pieces in the
  graph's order and returns the graph's results in the graph's structure:
  a result that is an input is that object, a plain value is itself.
- A piece is compiled from a graph of its own nodes whose placeholders are
  its inputs, for examples that are the traced run's own tensors where the
  input is one of the graph's, and an empty tensor of the recorded sizes,
  strides, dtype and device where it is a value an earlier piece makes: no
  operator of the graph is run to make an example, so nothing of the
  program is written or drawn a second time. An input that the graph
  marks static (``passes.static_parameters``) is marked so in the piece.
- A compiled piece is remembered per process by ``Piece.key`` with the
  thread's grad mode, autocast keys and ambient word and with Inductor's
  config as the piece is compiled under it: every entry of
  ``torch._inductor.config`` as it stands when the graph is lowered, with
  the pass's patches over them, by value; an entry that is no plain value
  (a function) by which object it is, and the remembered piece holds that
  object (``PIECES`` of them; the oldest goes first). A second piece with
  that key, in this graph or in any later one, is not compiled.
  ``counts`` says how many were compiled and how many were found.
- What a piece hands on is what the graph says it is. On the first call
  of a ``Stitched`` each tensor a piece returned is looked at once: one
  that lies in the storage of one of the piece's inputs where the graph
  has memory of its own (Inductor hands back ``x`` for ``x * 1``) is
  cloned, so that a later write to the input does not reach it; one that
  a later piece reads and that is not laid out as recorded, or not
  16-byte aligned on an accelerator, is copied into a tensor that is,
  for the later pieces: as a result of the graph it stays the tensor the
  piece returned (a view of an input stays in the input's memory).
  What the look found is done on every later call without looking.
  The clone is taken when the piece has returned, so it is right for
  what the memory holds then; the plan has no piece that hands on a copy
  of what a memory held in front of the piece's own write to it
  (torch/vm/_segments.py).
- The version counters of the inputs over one memory that several pieces
  write in place count one write per call, as the whole lowering's do.
- A ``Stitched`` keeps the pieces' functions and plain records, and no
  node of the graph it was made for.
- ``recorder(gm, plan, stitched)``: the pass's own recorder over the
  whole function, for pieces that were compiled under a ``Probe``.

May not assume: that a ``Stitched`` records or replays anything (whoever
runs it under one CUDA graph does: torch/vm/_replay.py for the pass, a
lowering bound to the constants for a library); that the pieces'
functions are Inductor's for ever (an evicted one is compiled again).
"""

import contextlib
import contextvars
import re
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch
import torch.fx
from torch._inductor.cudagraph_utils import CUDAGraphPolicy
from torch.vm._graph import below_autocast
from torch.vm._guards import address
from torch.vm._segments import _spell, Piece, Plan


# How many compiled pieces a process remembers.
PIECES = 512
counts = {"compiled": 0, "remembered": 0}
_pieces: dict[Any, "Compiled"] = {}
# A call of a kernel in the code Inductor generates for a graph: one of its
# own kernels, or an operator it leaves to PyTorch.
_CALL = re.compile(
    r"^\s+(?:[\w, ]+ = )?(?:\w+\.run\(|cpp_fused\w*\(|extern_kernels\.\w+\(|torch\.ops\.[\w.]+\(|aten\.[\w.]+\()",
    re.MULTILINE,
)


# Who is shown the code Inductor generates. ``GraphLowering.save_output_code``
# is one attribute of a class: while any thread compiles pieces it is
# ``_show``, which hands each thread its own code (and whoever was there
# before the code of the others), and it is put back when the last has
# left. No lock: a thread that enters while the last one leaves may be
# shown no code, and its row then says so.
_mine: contextvars.ContextVar[list[str] | None] = contextvars.ContextVar(
    "codes", default=None
)
_compiling: dict[int, list[str]] = {}
_before: list[Any] = [None]


def _show(code: str) -> None:
    codes = _mine.get()
    if codes is not None:
        codes.append(code)
    elif _before[0] is not None:
        _before[0](code)


@contextlib.contextmanager
def _codes() -> Iterator[list[str]]:
    """The code Inductor generates on this thread inside the block."""
    from torch._inductor.graph import GraphLowering

    codes: list[str] = []
    _compiling[id(codes)] = codes
    if GraphLowering.save_output_code is not _show:
        _before[0] = GraphLowering.save_output_code
        GraphLowering.save_output_code = _show
    token = _mine.set(codes)
    try:
        yield codes
    finally:
        _mine.reset(token)
        del _compiling[id(codes)]
        if not _compiling and GraphLowering.save_output_code is _show:
            GraphLowering.save_output_code = _before[0]


class Probe(CUDAGraphPolicy):
    """Set as Inductor's ``cudagraph_policy`` while one piece is compiled
    with CUDA graphs asked for: it wraps nothing, and keeps what Inductor
    said when it asked. Inductor asks only where it found nothing against
    CUDA graphs itself."""

    def __init__(self) -> None:
        self.asked: dict[str, Any] | None = None

    def cudagraphify(
        self,
        model: Callable[..., Any],
        example_inputs: Any,
        static_input_idxs: Any,
        *,
        device_index: int,
        is_backward: bool,
        is_inference: bool,
        **kwargs: Any,
    ) -> Callable[..., Any]:
        self.asked = {
            "inputs": len(example_inputs),
            "static": frozenset(static_input_idxs),
            "written": frozenset(kwargs.get("mutated_input_idxs") or ()),
            "constants": tuple(kwargs.get("constants") or ()),
            "device": device_index,
            "plain": is_inference
            and not is_backward
            and not kwargs.get("kernel_free_cudagraph"),
        }
        return model


class Compiled:
    """One compiled piece: ``fn(*inputs)`` returns its outputs; ``calls``:
    the kernel calls in the code Inductor generated for it (None where
    Inductor showed no code); ``asked``: what Inductor told the probe, if
    it was compiled under one and asked; ``held``: the objects the key
    names by address, which no other object can have while this lives."""

    __slots__ = ("asked", "calls", "fn", "held", "seconds")

    def __init__(self, fn, calls, asked, held, seconds) -> None:
        self.fn = fn
        self.calls = calls
        self.asked = asked
        self.held = held
        self.seconds = seconds


def _graph(
    piece: Piece, gm: torch.fx.GraphModule, same: dict[torch.fx.Node, torch.fx.Node]
) -> torch.fx.GraphModule:
    """The graph of ``piece`` alone: its inputs as placeholders, its nodes,
    its outputs as a tuple. ``same``: the nodes that are an input of
    ``gm`` (Plan.same)."""
    from torch._dynamo.source import LocalSource

    def taken(a: torch.fx.Node) -> torch.fx.Node:
        return env[same.get(a, a)]

    static = "dynamo_compile_id" in gm.meta
    g = torch.fx.Graph()
    env: dict[torch.fx.Node, torch.fx.Node] = {}
    for k, a in enumerate(piece.inputs):
        env[a] = ph = g.placeholder(f"i{k}")
        if a.op == "placeholder":
            ph.meta = dict(a.meta)
        if static:
            # As passes.static_parameters gives the whole graph.
            ph._dynamo_source = LocalSource(f"vm_input_{k}")
    for j, n in enumerate(piece.nodes):
        env[n] = g.create_node(
            "call_function",
            n.target,
            torch.fx.node.map_arg(n.args, taken),
            torch.fx.node.map_arg(n.kwargs, taken),
            name=f"n{j}",
        )
    g.output(tuple(env[o] for o in piece.outputs))
    out = torch.fx.GraphModule(torch.nn.Module(), g)
    out.meta["vm_stage"] = "forward"
    if static:
        out.meta["dynamo_compile_id"] = None
        vars(out)["_param_name_to_source"] = {}
    return out


def _example(a: torch.fx.Node, given: dict[torch.fx.Node, Any]) -> torch.Tensor:
    if a in given:
        return given[a]
    val = a.meta["val"]
    return torch.empty_strided(
        tuple(val.shape), tuple(val.stride()), dtype=val.dtype, device=val.device
    )


def _compile(piece, gm, given, patches, probed: bool, same) -> Compiled:
    from torch._inductor.compile_fx import compile_fx

    probe = Probe() if probed else None
    mine = {**patches, "triton.cudagraphs": probed}
    if probe is not None:
        # Without partitioning, as the whole lowering's own graph is asked for.
        mine.update(cudagraph_policy=probe, graph_partition=False)
    examples = [_example(a, given) for a in piece.inputs]
    began = time.perf_counter()
    with _codes() as codes:
        lone = below_autocast(_graph(piece, gm, same))
        fn = compile_fx(lone, examples, config_patches=mine)
    if not callable(fn):
        raise TypeError(f"compile_fx gave a {type(fn).__name__}, not a callable")
    calls = None
    if len(codes) == 1:
        body = codes[0].partition("def call(")[2]
        calls = len(_CALL.findall(body))
    asked = probe.asked if probe is not None else None
    return Compiled(fn, calls, asked, None, time.perf_counter() - began)


def _state() -> tuple[Any, ...]:
    """What a compiled function is made for beside its graph: the thread's
    state when it is made (see torch._rust_inductor._compile_vm)."""
    from torch._rust_inductor import _rust, autocast_on

    return (
        torch.is_grad_enabled(),
        autocast_on().raw_repr(),
        _rust()._ambient_word(),
    )


def _config(patches: dict[str, Any], held: list[Any]) -> tuple[Any, ...]:
    """Inductor's config as a piece is compiled under it now, by value:
    every entry of ``torch._inductor.config`` with ``patches`` over them.
    An entry that is no plain value is spelled by the address of the
    object the config holds, which is added to ``held``."""
    from torch._inductor import config

    ambient = config.get_config_copy()
    said = []
    for name in sorted({*ambient, *patches}):
        value = patches[name] if name in patches else ambient[name]
        found: list[Any] = []
        spelled = _spell(value, [], found)
        if found and name not in patches:
            # The export copies what is no plain value: the object itself.
            found = []
            spelled = _spell(getattr(config, name), [], found)
        held.extend(found)
        said.append((name, spelled))
    return tuple(said)


class Report:
    """What one lowering in pieces did, for ``vm.explain``."""

    def __init__(self) -> None:
        self.nodes = self.pieces = self.distinct = 0
        self.compiled = self.remembered = 0
        self.largest = (0, 0)
        self.seconds = 0.0
        self.calls: int | None = 0

    def __str__(self) -> str:
        count, size = self.largest
        calls = (
            "Inductor showed no code to count kernel calls in"
            if self.calls is None
            else f"{self.calls} kernel calls"
        )
        return (
            f"{self.nodes} nodes in {self.pieces} pieces of {self.distinct} kinds "
            f"({count} of them one block of {size} nodes): {self.compiled} compiled now "
            f"in {self.seconds:.2f} s, {self.remembered} remembered; {calls}"
        )


class Stitched:
    """The function of a cut graph's inputs: its pieces called in order
    (see the module's docstring). ``pieces``: the compiled function of each
    piece, in order; ``report``: what was compiled for it."""

    def __init__(
        self,
        plan: Plan,
        gm: torch.fx.GraphModule,
        pieces: list[Compiled],
        report: Report,
    ) -> None:
        placeholders = list(gm.graph.find_nodes(op="placeholder"))
        slot = {p: i for i, p in enumerate(placeholders)}
        self.inputs = len(placeholders)
        self.pieces = pieces
        self.report = report
        (output,) = gm.graph.find_nodes(op="output")
        results = output.args[0]
        last: dict[int, int] = {}
        steps = []
        self._outputs = []
        for k, (piece, compiled) in enumerate(zip(plan.pieces, pieces)):
            for o in piece.outputs:
                slot[o] = len(slot)
            ins = [slot[a] for a in piece.inputs]
            for i in ins:
                last[i] = k
            outs = [slot[o] for o in piece.outputs]
            steps.append([compiled.fn, ins, outs, None, (), ()])
            inside = set(piece.nodes)
            # Per output: what is recorded of it, whether the graph has it
            # in memory of its own, whether a later piece reads it.
            self._outputs.append(
                [
                    (
                        _value(o.meta.get("val")),
                        own,
                        any(u is not output and u not in inside for u in o.users),
                    )
                    for o, own in zip(piece.outputs, piece.own)
                ]
            )
        results = [plan.same.get(r, r) for r in results]
        kept = {slot[r] for r in results if isinstance(r, torch.fx.Node)}
        for k, step in enumerate(steps):
            step[4] = tuple(
                i
                for i in {*step[1], *step[2]}
                if i >= self.inputs and i not in kept and last.get(i, k) == k
            )
        self._steps = [tuple(step) for step in steps]
        self._blank = [None] * (len(slot) - self.inputs)
        self._results = tuple(
            (slot[r], None) if isinstance(r, torch.fx.Node) else (-1, r)
            for r in results
        )
        self._as_list = isinstance(output.args[0], list)
        self._kept = kept
        self._rewritten = tuple(slot[a] for a in plan.rewritten)
        self._looked = False

    def __call__(self, *inputs):
        if len(inputs) != self.inputs:
            raise TypeError(f"{self.inputs} inputs, not {len(inputs)}")
        looked = self._looked
        env = [*inputs, *self._blank]
        rewritten = self._rewritten
        before = [env[i]._version for i in rewritten]
        # The results that a piece returned and later pieces read a copy of.
        returned: dict[int, Any] = {}
        for k, (fn, ins, outs, fix, dead, back) in enumerate(self._steps):
            args = [env[i] for i in ins]
            got = fn(*args)
            if not looked:
                fix, back = self._fixes(k, args, got)
            if fix is not None:
                for j in back:
                    returned[outs[j]] = got[j]
                got = [t if f is None else f(t) for f, t in zip(fix, got)]
            for i, t in zip(outs, got):
                env[i] = t
            for i in dead:
                env[i] = None
        self._looked = True
        if rewritten:
            moved = [
                (env[i], v + 1)
                for i, v in zip(rewritten, before)
                if env[i]._version > v + 1
            ]
            if moved:
                torch._C._autograd._unsafe_set_version_counter(
                    tuple(t for t, _ in moved), tuple(v for _, v in moved)
                )
        if returned:
            env = [returned.get(i, t) for i, t in enumerate(env)]
        made = [env[i] if i >= 0 else value for i, value in self._results]
        return made if self._as_list else tuple(made)

    def _fixes(self, k: int, args: list[Any], got: Any) -> tuple[Any, tuple[int, ...]]:
        """What is done to each tensor piece ``k`` returns, on this call and
        on every later one (see the module's docstring), from what it
        returned for ``args`` now; and which of them the graph's result
        takes as the piece returned them, while later pieces read a copy."""
        fn, ins, outs, _, dead, _ = self._steps[k]
        if len(got) != len(outs):
            raise AssertionError(
                f"piece {k} returned {len(got)} values where its graph has {len(outs)}"
            )
        held = {a.untyped_storage()._cdata for a in args}
        fix: list[Any] = []
        back = []
        for j, (t, (val, own, read)) in enumerate(zip(got, self._outputs[k])):
            f = None
            if isinstance(t, torch.Tensor) and isinstance(val, tuple):
                size, stride, dtype, device = val
                if tuple(t.shape) != size or t.dtype != dtype or t.device != device:
                    raise AssertionError(
                        f"piece {k} returned a {t.dtype} tensor of {tuple(t.shape)} on {t.device} where its graph has {dtype} of {size} on {device}"
                    )
                handed_back = own and t.untyped_storage()._cdata in held
                if read and (
                    tuple(t.stride()) != stride or (t.is_cuda and address(t) % 16)
                ):
                    f = _restride(size, stride)
                    if not handed_back and outs[j] in self._kept:
                        back.append(j)
                elif handed_back:
                    f = torch.clone
            elif read:
                raise AssertionError(
                    f"piece {k} returned a {type(t).__name__} where a later piece reads a tensor"
                )
            fix.append(f)
        found = fix if any(f is not None for f in fix) else None
        self._steps[k] = (fn, ins, outs, found, dead, tuple(back))
        return found, tuple(back)


def _value(val: Any) -> Any:
    """Sizes, strides, dtype and device of a recorded tensor; else None."""
    if not isinstance(val, torch.Tensor):
        return None
    return (tuple(val.shape), tuple(val.stride()), val.dtype, val.device)


def _restride(size: tuple[int, ...], stride: tuple[int, ...]) -> Callable:
    def laid_out(t):
        return torch.empty_strided(size, stride, dtype=t.dtype, device=t.device).copy_(
            t
        )

    return laid_out


def whole_calls(
    gm: torch.fx.GraphModule, inputs: list[Any], patches: dict[str, Any]
) -> int | None:
    """The kernel calls in the code Inductor generates for the whole graph:
    it is compiled for the count alone, which costs the whole build."""
    from torch._inductor.compile_fx import compile_fx

    with _codes() as codes:
        compile_fx(
            below_autocast(gm),
            inputs,
            config_patches={**patches, "triton.cudagraphs": False},
        )
    if len(codes) != 1:
        return None
    return len(_CALL.findall(codes[0].partition("def call(")[2]))


def lower(
    gm: torch.fx.GraphModule,
    inputs: list[Any],
    plan: Plan,
    patches: dict[str, Any],
    probed: bool = False,
) -> Stitched:
    """The function of ``gm``'s inputs that runs it piece by piece (see the
    module's docstring). ``probed``: the pieces are compiled with CUDA
    graphs asked for and a ``Probe`` as the policy, for a caller that
    records one graph over all of them."""
    given = dict(zip(gm.graph.find_nodes(op="placeholder"), inputs))
    held: list[Any] = [plan.named]
    state = (
        _state(),
        probed,
        "dynamo_compile_id" in gm.meta,
        _config(patches, held),
    )
    report = Report()
    report.pieces = len(plan.pieces)
    sizes: dict[Any, list[int]] = {}
    pieces = []
    for piece in plan.pieces:
        key = (piece.key, state)
        sizes.setdefault(key, [0, piece.stop - piece.start])[0] += 1
        report.nodes += piece.stop - piece.start
        compiled = _pieces.get(key)
        if compiled is None:
            compiled = _compile(piece, gm, given, patches, probed, plan.same)
            compiled.held = held
            _pieces[key] = compiled
            while len(_pieces) > PIECES:
                del _pieces[next(iter(_pieces))]
            counts["compiled"] += 1
            report.compiled += 1
            report.seconds += compiled.seconds
        elif sizes[key][0] == 1:
            counts["remembered"] += 1
            report.remembered += 1
        pieces.append(compiled)
        if report.calls is not None:
            report.calls = (
                None if compiled.calls is None else report.calls + compiled.calls
            )
    report.distinct = len(sizes)
    report.largest = tuple(max(sizes.values(), key=lambda s: (s[0] > 1, s[0] * s[1])))
    return Stitched(plan, gm, pieces, report)


def recorder(gm: torch.fx.GraphModule, plan: Plan, stitched: Stitched) -> Any:
    """The recorder (torch/vm/_replay.py) that runs ``stitched``, the
    function of ``plan``'s pieces compiled under a probe, under one CUDA
    graph, by what Inductor said of each piece when it asked the probe,
    with the positions of the graph's inputs that the pieces write;
    or, as a string, why there is none: Inductor did not ask for a piece
    (it found a reason against CUDA graphs), or a piece is not what the
    pass's recorder runs (see ``vm.passes.Inductor``), or a result is a
    view of an input that the recorder copies in."""
    from torch.vm._replay import Replay

    position = {p: i for i, p in enumerate(gm.graph.find_nodes(op="placeholder"))}
    static: set[int] = set()
    copied: set[int] = set()
    written: set[int] = set()
    constants: list[Any] = []
    device = None
    for piece, compiled in zip(plan.pieces, stitched.pieces):
        asked = compiled.asked
        if asked is None:
            return "Inductor found a reason against CUDA graphs in a piece"
        if not asked["plain"] or asked["inputs"] != len(piece.inputs):
            return "a piece is not compiled for inference on its own inputs"
        if device not in (None, asked["device"]):
            return "the pieces are on several devices"
        device = asked["device"]
        constants.extend(asked["constants"])
        for k, a in enumerate(piece.inputs):
            if a.op != "placeholder":
                if k in asked["written"]:
                    return "a piece writes to a value another piece made"
                continue
            (static if k in asked["static"] else copied).add(position[a])
            if k in asked["written"]:
                written.add(position[a])
    static -= copied
    if not written <= static:
        return "it writes to an input that is not static"
    for result, a in plan.views:
        if position[a] in copied:
            return f"{result.name} is a result and a view of {a.name}, an input that a recording reads a copy of: it would be handed out in the copy's memory"

    def pieces(inputs):
        return stitched(*inputs)

    replay = Replay(pieces, sorted(static), device, sorted(written), constants)
    return replay, sorted(written)
