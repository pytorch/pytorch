"""A graph built AFTERWARDS from the operator log of a window.

``build(log, inputs, outputs, led)`` makes an fx graph of the top-level
operator calls a window logged (``torch._rust._oplog``; exec/oplog.rs and
exec/oplog_door.rs say what a log is), or says by a NAMED reason why this
log is no graph. ``normalize(built)`` gives the graph in the node form of a
``make_fx`` trace (what the pass pipeline takes).

What ``build`` assumes of the log, and nothing more: each record is one
operator the program called, its arguments as they were in front of the
kernel and its results; a tensor's ``id`` names one tensor for the whole
log; everything that is no tensor is a value. It runs nothing: no operator,
no code of the program, and of a tensor of the program it asks only its
identity (``torch._rust._oplog_id``).

What a built graph is
  - placeholders ``in0, in1, ...``: ``inputs`` in order (the tensors the
    place is entered with), whether or not an operator took them;
  - a ``get_attr`` ``c0, c1, ...``: a tensor of ``led`` (what the recorded
    reads lead to), in the order the log first names them;
  - one ``call_function`` per record, in the log's order, its target the
    operator's overload (``torch.ops.aten.add.Tensor``), its arguments as the
    schema has them (keyword-only ones by name); in-place operators and
    ``out=`` forms are calls like any other, so running the graph writes
    what the window wrote;
  - a tensor argument is, in this order: the result of the LAST earlier
    record that returned that tensor, an input, a tensor of ``led``;
  - everything else is a constant of the graph BY VALUE, floats and the
    numbers the argument parser wrapped among them: the graph is right for a
    later call only where its caller compares those values (as it does for
    ints). ``Built.floats`` lists them.

THE DEFAULT: a record, a value or a tensor that is none of the above is a
refusal (``Refused.reason`` is one of ``REASONS``), never a guess.
"""

from __future__ import annotations

import dataclasses
import operator
from typing import Any

import torch
import torch.fx
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx


# Why a log is no graph. Each is told from the log alone.
REASONS = (
    # The window was given up (the reason is the detail), or could not see.
    "abandoned",
    # A record without a readable schema, or a value of no known kind.
    "unreadable-operator",
    # An operator left by an exception: the program may have caught it.
    "operator-raised",
    # An operator the autograd engine ran (a backward inside the window).
    "backward",
    # A value read out of a tensor (item, a tensor as a bool).
    "reads-value",
    # A result whose size follows from data.
    "data-sized",
    # An operator of the collectives' namespaces.
    "collective",
    # A result that is not strided.
    "not-strided",
    # A tensor argument that is no earlier result, no input and not led to:
    # one made or handed over by code that is no operator.
    "unknown-tensor",
    # A tensor an operator left uninitialized (empty, new_empty, ...) that is
    # read before any operator of the window writes it: it was filled by
    # code that is no operator (torch.tensor(data), numpy).
    "filled-without-operator",
    # An operator that ran under another grad mode, autocast state or
    # default dtype than the window began with.
    "word-changed",
    # A tensor that is not as the log last saw it (its sizes, its memory,
    # requires_grad, its node), with no operator in between that took it.
    "changed-without-operator",
    # A tensor whose node is a torch.autograd.Function's.
    "custom-function",
    # A generator handed to an operator.
    "generator",
    # A Python frame was entered under an operator: what it ran is not seen.
    "python-under-operator",
    # An output of the place that the log never saw.
    "unknown-output",
)

_UNFILLED = ("aten::empty", "aten::new_empty", "aten::resize_")
_COLLECTIVE = ("c10d::", "_c10d_functional::")
_DATA_SIZED = frozenset({"torchvision::nms", "aten::_pack_padded_sequence"})
_MASKS = (torch.bool, torch.uint8)
# What a tensor's record says of it that changes only where an operator
# returns the tensor, and what an operator may also change of a tensor it is
# not handed: one that takes a tensor of the same storage (a write through a
# view, a kernel that writes an argument its schema does not mark).
_OWN = ("sizes", "strides", "offset", "storage", "dtype")
_SHARED = ("requires_grad", "grad_fn", "version")


@dataclasses.dataclass
class Refused:
    reason: str
    # The record it was found at (None: the log as a whole), and what.
    at: int | None
    detail: str

    def __post_init__(self) -> None:
        if self.reason not in REASONS:
            raise AssertionError(f"no such reason: {self.reason}")


@dataclasses.dataclass
class Built:
    gm: torch.fx.GraphModule
    # Per placeholder: the tensor's record where the log first saw it, None
    # for an input no operator took.
    inputs: list[dict[str, Any] | None]
    # The tensors of the get_attrs, in their order, and their first records.
    consts: list[torch.Tensor]
    const_facts: list[dict[str, Any]]
    # Not refusals: the records that write an input's or a constant's
    # memory, those that draw, those under which a Python frame was entered
    # (only with ``python_allowed``), and the float constants as (record,
    # argument position, value).
    writes_inputs: list[int]
    draws: list[int]
    python: list[int]
    floats: list[tuple[int, int, float]]
    # How many operators ran inside the records.
    below: int


class _Stop(Exception):
    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


def _target(name: str, overload: str):
    namespace, _, op = name.partition("::")
    try:
        packet = getattr(getattr(torch.ops, namespace), op)
        return getattr(packet, overload or "default")
    except (AttributeError, RuntimeError):
        raise _Stop("unreadable-operator", f"no overload {name}.{overload}") from None


def _tensors(values):
    """The tensor records of ``values``, lists flattened, with where each is
    (the position of its top-level value)."""
    for k, v in enumerate(values):
        if v[0] == "tensor":
            yield k, v[1]
        elif v[0] == "list":
            for _, t in _tensors(v[1]):
                yield k, t


def build(log, inputs, outputs, led=(), python_allowed=False) -> Built | Refused:
    """See the module. ``inputs``, ``outputs`` and ``led`` are tensors:
    the place's inputs in order, what the graph hands on in order, and what
    the recorded reads lead to. ``python_allowed``: a Python frame under an
    operator is no refusal (for a log taken beside a tracer whose modes run
    under every operator)."""
    if log["abandoned"] is not None:
        return Refused("abandoned", None, log["abandoned"])
    ident = torch._rust._oplog_id
    graph = torch.fx.Graph()
    root = torch.nn.Module()
    # By a tensor's id: the node that stands for it now; its last record,
    # and the first operator that ran behind that record was read (an
    # argument is read in front of its operator's kernel, a result behind
    # it). By a storage's id: the last operator that took a tensor of it.
    node: dict[int, torch.fx.Node] = {}
    last: dict[int, dict[str, Any]] = {}
    since: dict[int, int] = {}
    took: dict[int, int] = {}
    entry = [ident(t) for t in inputs]
    first: dict[int, dict[str, Any]] = {}
    for k, key in enumerate(entry):
        # One tensor given twice is its first placeholder.
        placeholder = graph.placeholder(f"in{k}")
        node.setdefault(key, placeholder)
    reads = {ident(t): t for t in led}
    consts: list[torch.Tensor] = []
    const_facts: list[dict[str, Any]] = []
    # Storages of the inputs and the constants, and of tensors an operator
    # left uninitialized.
    outside: set[int] = set()
    unfilled: set[int] = set()
    writes_inputs: list[int] = []
    draws: list[int] = []
    python: list[int] = []
    floats: list[tuple[int, int, float]] = []

    def tensor(t, at):
        key = t["id"]
        was = last.get(key)
        if was is not None:
            moved = [f for f in _OWN if was[f] != t[f]]
            if took.get(t["storage"], -1) < since[key]:
                moved += [f for f in _SHARED if was[f] != t[f]]
            if moved:
                raise _Stop(
                    "changed-without-operator", f"{', '.join(moved)} of a tensor"
                )
        if key not in node:
            if key not in reads:
                raise _Stop(
                    "unknown-tensor", f"a {t['dtype']} tensor of sizes {t['sizes']}"
                )
            name = f"c{len(consts)}"
            setattr(root, name, reads[key])
            consts.append(reads[key])
            const_facts.append(t)
            node[key] = graph.get_attr(name)
        if key in reads or key in entry:
            outside.add(t["storage"])
        first.setdefault(key, t)
        last[key], since[key] = t, at
        return node[key]

    def value(v, at, position):
        kind = v[0]
        if kind == "tensor":
            return tensor(v[1], at)
        if kind in ("none", "undefined"):
            return None
        if kind in ("int", "float", "bool", "complex", "str", "number"):
            if isinstance(v[1], float):
                floats.append((at, position, v[1]))
            return v[1]
        if kind in ("dtype", "layout", "memory_format", "device"):
            if v[1] is None:
                raise _Stop("unreadable-operator", f"a {kind} torch has no object for")
            return v[1]
        if kind == "list":
            return [value(m, at, position) for m in v[1]]
        if kind == "generator":
            raise _Stop("generator", "a generator handed to an operator")
        raise _Stop("unreadable-operator", f"a value of kind {kind}: {v[1:]}")

    def returned(v, made, at):
        if v[0] == "tensor":
            t = v[1]
            if t["layout"] is not torch.strided:
                raise _Stop("not-strided", f"a result of layout {t['layout']}")
            node[t["id"]] = made
            last[t["id"]], since[t["id"]] = t, at + 1
        elif v[0] == "list":
            for k, member in enumerate(v[1]):
                returned(member, graph.call_function(operator.getitem, (made, k)), at)
        elif v[0] not in ("none", "undefined"):
            raise _Stop("reads-value", f"a result that is a {v[0]}")

    def record(at, op):
        flags = op["flags"]
        name = op["name"]
        for flag, reason in (
            ("unreadable", "unreadable-operator"),
            ("unknown", "unreadable-operator"),
            ("raised", "operator-raised"),
            ("backward", "backward"),
            ("reads_value", "reads-value"),
            ("python", "python-under-operator"),
        ):
            if flag in flags and not (flag == "python" and python_allowed):
                raise _Stop(reason, name)
        if "python" in flags:
            python.append(at)
        if name.startswith(_COLLECTIVE):
            raise _Stop("collective", name)
        if op["word"] != log["word"]:
            raise _Stop(
                "word-changed",
                f"{name} ran under another grad mode, autocast or default dtype",
            )
        target = _target(name, op["overload"])
        mine = list(_tensors(op["args"]))
        if any(t["layout"] is not torch.strided for _, t in mine):
            raise _Stop("not-strided", f"{name} takes a tensor that is not strided")
        if (
            name in _DATA_SIZED
            or (
                "data_sized" in flags
                # With integer indices a result has the indices' size.
                and not (
                    target is torch.ops.aten.index.Tensor
                    and all(t["dtype"] not in _MASKS for _, t in mine[1:])
                )
            )
        ):
            raise _Stop("data-sized", name)
        schema = target._schema.arguments
        if len(schema) != len(op["args"]):
            raise _Stop(
                "unreadable-operator",
                f"{name}: {len(op['args'])} values for {len(schema)} arguments",
            )
        args, kwargs = [], {}
        for k, (v, declared) in enumerate(zip(op["args"], schema)):
            made = value(v, at, k)
            if declared.kwarg_only:
                kwargs[declared.name] = made
            else:
                args.append(made)
        # After the arguments are known: what it reads must have been filled,
        # and what it writes is filled from here.
        written = {t["storage"] for k, t in mine if k in op["writes"]}
        if any(t["storage"] in unfilled for k, t in mine if k not in op["writes"]):
            raise _Stop(
                "filled-without-operator", f"{name} reads a tensor no operator filled"
            )
        unfilled.difference_update(written)
        if written & outside:
            writes_inputs.append(at)
        if "draws" in flags:
            draws.append(at)
        for _, t in mine:
            took[t["storage"]] = at
        made = graph.call_function(target, tuple(args), kwargs)
        outs = op["outs"]
        if len(outs) == 1:
            returned(outs[0], made, at)
        else:
            for k, v in enumerate(outs):
                returned(v, graph.call_function(operator.getitem, (made, k)), at)
        if name.startswith(_UNFILLED):
            unfilled.update(
                t["storage"] for _, t in _tensors(outs) if t["storage"] not in written
            )

    at = None
    try:
        # Before the records are read in order: the forward of such a
        # function comes first, as records under another word.
        for at, op in enumerate(log["ops"]):
            if any(t["py_grad_fn"] for _, t in _tensors([*op["args"], *op["outs"]])):
                raise _Stop(
                    "custom-function",
                    "a tensor with the node of a torch.autograd.Function",
                )
        for at, op in enumerate(log["ops"]):
            record(at, op)
        at = None
        handed = []
        for t in outputs:
            key = ident(t)
            if key not in node:
                raise _Stop(
                    "unknown-output", "an output no operator of the window returned"
                )
            handed.append(node[key])
    except _Stop as stop:
        return Refused(stop.reason, at, stop.detail)
    graph.output(tuple(handed))
    return Built(
        gm=torch.fx.GraphModule(root, graph),
        inputs=[first.get(key) for key in entry],
        consts=consts,
        const_facts=const_facts,
        writes_inputs=writes_inputs,
        draws=draws,
        python=python,
        floats=floats,
        below=sum(op["below"] for op in log["ops"]),
    )


def _fake(facts):
    """A tensor of a fake mode with what a record says of a tensor."""
    if facts is None:
        # An input no operator took: nothing reads its stand-in.
        return torch.empty(0)
    if facts["sizes"] is None or facts["strides"] is None:
        raise AssertionError("a graph was built of a tensor whose sizes were not read")
    grad = facts["requires_grad"] and not facts["grad_fn"]
    return torch.empty_strided(
        facts["sizes"],
        facts["strides"],
        dtype=facts["dtype"],
        device=facts["device"],
        requires_grad=grad,
    )


def normalize(built: Built) -> torch.fx.GraphModule:
    """The built graph as ``make_fx`` gives one: the operators the top-level
    calls come to below autograd and autocast, with ``meta["val"]``.

    It runs the ENGINE'S OWN graph, on fake tensors made from what the log
    read of the inputs and the constants: no operator computes, no code of
    the program runs and no tensor of the program is asked anything (the
    constants are put back by identity at the end). It runs on the calling
    thread, under a FakeTensorMode and the proxy mode of ``make_fx``; while
    it runs, ``make_fx`` (through ``torch.fx.Tracer.trace``) has its two
    wrappers on ``torch.nn.Module``. The thread's grad mode, autocast and
    default dtype must be the window's: the casts autocast makes are in the
    result."""
    n = len(built.inputs)
    source = built.gm.graph
    flat = torch.fx.Graph()
    env: dict[torch.fx.Node, torch.fx.Node] = {}
    # The constants as placeholders behind the inputs, while it is traced.
    attrs = [x for x in source.nodes if x.op == "get_attr"]
    for x in source.nodes:
        if x.op == "placeholder":
            env[x] = flat.placeholder(x.name)
    for x in attrs:
        env[x] = flat.placeholder(x.name)
    for x in source.nodes:
        if x.op not in ("placeholder", "get_attr"):
            env[x] = flat.node_copy(x, env.__getitem__)
    flat_gm = torch.fx.GraphModule(torch.nn.Module(), flat)

    def run(*xs):
        return flat_gm.forward(*xs)

    with FakeTensorMode():
        fakes = [_fake(f) for f in (*built.inputs, *built.const_facts)]
    gm = make_fx(run, decomposition_table={}, tracing_mode="fake")(*fakes)
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    for k, x in enumerate(placeholders[n:]):
        name = f"_tensor_constant{k}"
        setattr(gm, name, built.consts[k])
        with gm.graph.inserting_before(x):
            # (Graph.get_attr warns of a tensor that is no buffer.)
            attr = gm.graph.create_node("get_attr", name)
        attr.meta = dict(x.meta)
        x.replace_all_uses_with(attr)
        gm.graph.erase_node(x)
    gm.recompile()
    return gm


def difference(
    mine: torch.fx.GraphModule, theirs: torch.fx.GraphModule
) -> tuple[str, str] | None:
    """None where two graphs are one graph: the same placeholders, the same
    ``call_function`` targets in the same order with the same arguments (a
    node by its position among the placeholders and calls of its graph, a
    ``get_attr`` by the identity of what it names, a constant by type and
    value) and the same outputs. Else the class of the first difference
    (``node-count``, ``target``, ``args``, ``consts``, ``inputs``,
    ``outputs``) and what differs. Names are not compared."""

    def rows(gm):
        nodes = [n for n in gm.graph.nodes if n.op in ("placeholder", "call_function")]
        index = {n: k for k, n in enumerate(nodes)}

        def arg(x):
            if isinstance(x, torch.fx.Node):
                if x.op == "get_attr":
                    return ("attr", id(getattr(gm, x.target)))
                return ("node", index[x])
            if isinstance(x, (list, tuple)):
                return ("seq", tuple(arg(m) for m in x))
            if isinstance(x, dict):
                return ("dict", tuple((k, arg(v)) for k, v in sorted(x.items())))
            if isinstance(x, slice):
                return ("slice", arg(x.start), arg(x.stop), arg(x.step))
            # nan is a value like any other here.
            return ("const", type(x), repr(x) if isinstance(x, float) else x)

        calls = [
            (n.target, arg(n.args), arg(n.kwargs))
            for n in nodes
            if n.op == "call_function"
        ]
        outs = [arg(n.args) for n in gm.graph.nodes if n.op == "output"]
        return len(nodes) - len(calls), calls, outs

    (ins_a, calls_a, outs_a), (ins_b, calls_b, outs_b) = rows(mine), rows(theirs)
    if ins_a != ins_b:
        return "inputs", f"{ins_a} placeholders against {ins_b}"
    for k, (a, b) in enumerate(zip(calls_a, calls_b)):
        if a[0] is not b[0]:
            return "target", f"call {k}: {a[0]} against {b[0]}"
        if a[1:] != b[1:]:
            kind = "consts" if _shape(a[1:]) == _shape(b[1:]) else "args"
            return kind, f"call {k} ({a[0]}): {a[1:]} against {b[1:]}"
    if len(calls_a) != len(calls_b):
        longer = calls_a if len(calls_a) > len(calls_b) else calls_b
        extra = longer[min(len(calls_a), len(calls_b))][0]
        return (
            "node-count",
            f"{len(calls_a)} calls against {len(calls_b)}: the first extra is {extra}",
        )
    if outs_a != outs_b:
        return "outputs", f"{outs_a} against {outs_b}"
    return None


def _shape(x):
    """An argument row of ``difference`` with its constants' values left out."""
    if isinstance(x, tuple) and x and x[0] == "const":
        return ("const", x[1])
    if isinstance(x, tuple):
        return tuple(_shape(m) for m in x)
    return x
