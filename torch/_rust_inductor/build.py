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
  - one ``call_function`` for the record of a call that is no operator (a
    callable a cfg pass merged into the region to be run as it is; ``calls``
    has what the record does not hold: its target, and how its arguments
    and its result were made up, ``shape``): the node makes the call again
    on every run. Such a graph is not one a place may run again in the
    region's stead (``Built.calls``);
  - one ``get_attr`` and a ``clone`` of it for the records of a call of
    ``torch.tensor`` on Python numbers (``fills``; exec/built.rs says which
    calls): the constant is a tensor of the caller's own that equals what
    the call made, and the clone is the tensor the call handed out, a new
    one on every run;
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
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import (
    disable_proxy_modes_tracing,
    get_proxy_mode,
    make_fx,
    track_tensor_tree,
)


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
# The records of one call of ``torch.tensor`` on Python numbers: C++ makes
# the tensor, stores the numbers with no operator, and hands it on.
_FILL = (
    ("aten::empty", "memory_format"),
    ("aten::to", "device"),
    ("aten::lift_fresh", ""),
    ("aten::detach_", ""),
)
_COLLECTIVE = ("c10d::", "_c10d_functional::")
_DATA_SIZED = frozenset({"torchvision::nms", "aten::_pack_padded_sequence"})
_MASKS = (torch.bool, torch.uint8)
# What a tensor's record says of it that changes only where an operator
# returns the tensor, and what an operator may also change of a tensor it is
# not handed: one that takes a tensor of the same storage (a write through a
# view, a kernel that writes an argument its schema does not mark).
_OWN = ("sizes", "strides", "offset", "storage", "dtype")
_SHARED = ("requires_grad", "grad_fn", "version")


# What a call that is no operator may be handed beside tensors, by exact
# class: values that are what they are for good, so that the node may hand
# on the one the log's run handed over.
_PLAIN = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        torch.dtype,
        torch.device,
        torch.layout,
        torch.memory_format,
    }
)


@dataclasses.dataclass(frozen=True)
class Slot:
    """Where a tensor was in what a call that is no operator was handed or
    returned: its place among the tensors of the call's record."""

    at: int


class Unshaped(Exception):
    """``shape`` was given what a node cannot be handed, or cannot return."""


def shape(x, tensors: list[torch.Tensor], result: bool = False, depth: int = 0):
    """``x`` as the node of a call can be handed it again on a later run
    (``result``: as it can return it): a tensor is a ``Slot`` and is appended
    to ``tensors``; a tuple (of a result: or a list) is a tuple (a list) of
    such, 16 deep at most; an argument that is a value of ``_PLAIN`` is
    itself; a result that is None is None. Everything else raises
    ``Unshaped`` with what it is: a list or a dict handed over would be a
    copy on a later run, and what a result is other than tensors is not
    known on a later run. Asks ``x`` and what is in it for their classes,
    nothing else."""
    kind = type(x)
    if issubclass(kind, torch.Tensor):
        tensors.append(x)
        return Slot(len(tensors) - 1)
    if kind is tuple or (result and kind is list):
        if depth == 16:
            raise Unshaped(f"a {kind.__name__} inside more than 16 others")
        return kind(shape(member, tensors, result, depth + 1) for member in x)
    if x is None or (not result and kind in _PLAIN):
        return x
    raise Unshaped(f"a {kind.__name__}")


def _filled(made, tensors):
    """What ``shape`` made, with ``tensors[k]`` where it has ``Slot(k)``."""
    if type(made) is Slot:
        return tensors[made.at]
    if type(made) in (tuple, list):
        return type(made)(_filled(member, tensors) for member in made)
    if type(made) is dict:
        return {k: _filled(v, tensors) for k, v in made.items()}
    return made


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
    # Per node of a call that is no operator: how its result was made up
    # (``shape``) and the records of the tensors in it.
    calls: dict[torch.fx.Node, tuple[Any, list[dict[str, Any]]]]
    # The scalar inputs (placeholders ``s0``.. behind the tensors'): their
    # values in the logged run, and per node that takes one, (the place
    # among its operator's arguments, the input).
    values: list[float] = dataclasses.field(default_factory=list)
    takes: dict[torch.fx.Node, list[tuple[int, int]]] = dataclasses.field(
        default_factory=dict
    )
    # Filled by ``normalize``: the scalar inputs its graph does not show in
    # the place the log has them.
    lost: list[int] = dataclasses.field(default_factory=list)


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


class _Builder:
    """The state of one ``build``. Its methods are the class's: no function
    here closes over the records it reads, so nothing of a log (and no
    tensor a log's data names) is kept by a cycle once ``build`` returns."""

    def __init__(
        self, log, inputs, led, python_allowed: bool, calls, scalars, values
    ) -> None:
        ident = torch._rust._oplog_id
        self.word = log["word"]
        self.python_allowed = python_allowed
        self.calls = calls
        self.called: dict[torch.fx.Node, tuple[Any, list[dict[str, Any]]]] = {}
        self.graph = torch.fx.Graph()
        self.root = torch.nn.Module()
        # By a tensor's id: the node that stands for it now; its last record,
        # and the first operator that ran behind that record was read (an
        # argument is read in front of its operator's kernel, a result behind
        # it). By a storage's id: the last operator that took a tensor of it.
        self.node: dict[int, torch.fx.Node] = {}
        self.last: dict[int, dict[str, Any]] = {}
        self.since: dict[int, int] = {}
        self.took: dict[int, int] = {}
        self.entry = [ident(t) for t in inputs]
        self.first: dict[int, dict[str, Any]] = {}
        for k, key in enumerate(self.entry):
            # One tensor given twice is its first placeholder.
            placeholder = self.graph.placeholder(f"in{k}")
            self.node.setdefault(key, placeholder)
        # (record, argument position) -> the scalar input that float is.
        self.scalars: dict[tuple[int, int], int] = scalars
        self.scalar = [self.graph.placeholder(f"s{j}") for j in range(len(values))]
        self.taken: list[tuple[int, int]] = []
        self.takes: dict[torch.fx.Node, list[tuple[int, int]]] = {}
        self.reads = {ident(t): t for t in led}
        self.consts: list[torch.Tensor] = []
        self.const_facts: list[dict[str, Any]] = []
        # Storages of the inputs and the constants, and of tensors an operator
        # left uninitialized.
        self.outside: set[int] = set()
        self.unfilled: set[int] = set()
        self.writes_inputs: list[int] = []
        self.draws: list[int] = []
        self.python: list[int] = []
        self.floats: list[tuple[int, int, float]] = []

    def tensor(self, t, at):
        key = t["id"]
        was = self.last.get(key)
        if was is not None:
            moved = [f for f in _OWN if was[f] != t[f]]
            if self.took.get(t["storage"], -1) < self.since[key]:
                moved += [f for f in _SHARED if was[f] != t[f]]
            if moved:
                raise _Stop(
                    "changed-without-operator", f"{', '.join(moved)} of a tensor"
                )
        if key not in self.node:
            if key not in self.reads:
                raise _Stop(
                    "unknown-tensor", f"a {t['dtype']} tensor of sizes {t['sizes']}"
                )
            name = f"c{len(self.consts)}"
            setattr(self.root, name, self.reads[key])
            self.consts.append(self.reads[key])
            self.const_facts.append(t)
            self.node[key] = self.graph.get_attr(name)
        if key in self.reads or key in self.entry:
            self.outside.add(t["storage"])
        self.first.setdefault(key, t)
        self.last[key], self.since[key] = t, at
        return self.node[key]

    def value(self, v, at, position, top=True):
        kind = v[0]
        if kind == "tensor":
            return self.tensor(v[1], at)
        if kind in ("none", "undefined"):
            return None
        if kind in ("int", "float", "bool", "complex", "str", "number"):
            if isinstance(v[1], float):
                j = self.scalars.get((at, position)) if top else None
                if j is not None:
                    self.taken.append((position, j))
                    return self.scalar[j]
                self.floats.append((at, position, v[1]))
            return v[1]
        if kind in ("dtype", "layout", "memory_format", "device"):
            if v[1] is None:
                raise _Stop("unreadable-operator", f"a {kind} torch has no object for")
            return v[1]
        if kind == "list":
            return [self.value(m, at, position, top=False) for m in v[1]]
        if kind == "generator":
            raise _Stop("generator", "a generator handed to an operator")
        raise _Stop("unreadable-operator", f"a value of kind {kind}: {v[1:]}")

    def returned(self, v, made, at):
        if v[0] == "tensor":
            t = v[1]
            if t["layout"] is not torch.strided:
                raise _Stop("not-strided", f"a result of layout {t['layout']}")
            self.node[t["id"]] = made
            self.last[t["id"]], self.since[t["id"]] = t, at + 1
        elif v[0] == "list":
            for k, member in enumerate(v[1]):
                item = self.graph.call_function(operator.getitem, (made, k))
                self.returned(member, item, at)
        elif v[0] not in ("none", "undefined"):
            raise _Stop("reads-value", f"a result that is a {v[0]}")

    def call(self, at, op):
        """The record of a call that is no operator: one node that makes
        the call again. What the call ran is not in the log; of what it may
        have done to a tensor the log does see, the next record that names
        the tensor tells (``tensor``), and the call is taken to read what
        it is handed."""
        if "unreadable" in op["flags"]:
            raise _Stop("unreadable-operator", "a call handed what is no tensor")
        if op["word"] != self.word:
            raise _Stop(
                "word-changed",
                "a call ran under another grad mode, autocast or default dtype",
            )
        which, handed, outs = op["args"][0], op["args"][1:], op["outs"]
        if (
            which[0] != "int"
            or not 0 <= which[1] < len(self.calls)
            or any(v[0] != "tensor" for v in (*handed, *outs))
        ):
            raise _Stop("unreadable-operator", "a record that names no call")
        target, args, kwargs, result = self.calls[which[1]]
        mine = [v[1] for v in handed]
        if any(t["layout"] is not torch.strided for t in mine):
            raise _Stop("not-strided", "a call takes a tensor that is not strided")
        nodes = [self.tensor(t, at) for t in mine]
        if any(t["storage"] in self.unfilled for t in mine):
            raise _Stop(
                "filled-without-operator", "a call reads a tensor no operator filled"
            )
        for t in mine:
            self.took[t["storage"]] = at
        made = self.graph.call_function(
            target, _filled(args, nodes), _filled(kwargs, nodes)
        )
        # (As an operator's results: a list is a ("list", members).)
        self.returned(self.value_of(result, outs), made, at)
        self.called[made] = (result, [v[1] for v in outs])

    def value_of(self, made, outs):
        if type(made) is Slot:
            return outs[made.at]
        if made is None:
            return ("none",)
        return ("list", [self.value_of(member, outs) for member in made])

    def fill(self, at, ops, const):
        """The records ``ops`` (from ``at`` on) of ONE call of
        ``torch.tensor`` on Python numbers: ``const`` becomes a constant of
        the graph, and a ``clone`` of it stands for the tensor the call
        handed out. Anything that is not exactly such a call's records
        (``fill_facts``), or a ``const`` that is not as the log read that
        tensor, is the refusal it was without ``fills``."""
        t = fill_facts(ops, self.word)
        if (
            t is None
            or not isinstance(const, torch.Tensor)
            or const.requires_grad
            or const.layout is not torch.strided
            or tuple(const.shape) != t["sizes"]
            or const.stride() != t["strides"]
            or const.dtype != t["dtype"]
            or const.device != t["device"]
        ):
            raise _Stop(
                "filled-without-operator",
                "the records of a call that fills a tensor from numbers are not those of one such call",
            )
        name = f"c{len(self.consts)}"
        setattr(self.root, name, const)
        self.consts.append(const)
        self.const_facts.append(t)
        made = self.graph.call_function(
            torch.ops.aten.clone.default, (self.graph.get_attr(name),)
        )
        self.returned(("tensor", t), made, at + len(ops) - 1)

    def record(self, at, op):
        flags = op["flags"]
        name = op["name"]
        if "call" in flags:
            return self.call(at, op)
        # A value an operator reads for its own kernel (the mean inside
        # `std`) stays inside the operator, which the graph calls again: a
        # read is one where a value comes OUT of the operator.
        plain = all(v[0] in ("tensor", "list", "none", "undefined") for v in op["outs"])
        for flag, reason in (
            ("unreadable", "unreadable-operator"),
            ("unknown", "unreadable-operator"),
            ("raised", "operator-raised"),
            ("backward", "backward"),
            ("reads_value", "reads-value"),
            ("python", "python-under-operator"),
        ):
            if flag == "python" and self.python_allowed:
                continue
            if flag == "reads_value" and plain:
                continue
            if flag in flags:
                raise _Stop(reason, name)
        if "python" in flags:
            self.python.append(at)
        if name.startswith(_COLLECTIVE):
            raise _Stop("collective", name)
        if op["word"] != self.word:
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
        self.taken = []
        for k, (v, declared) in enumerate(zip(op["args"], schema)):
            made = self.value(v, at, k)
            if declared.kwarg_only:
                kwargs[declared.name] = made
            else:
                args.append(made)
        # After the arguments are known: what it reads must have been filled,
        # and what it writes is filled from here.
        written = {t["storage"] for k, t in mine if k in op["writes"]}
        unread = [t["storage"] for k, t in mine if k not in op["writes"]]
        if any(storage in self.unfilled for storage in unread):
            raise _Stop(
                "filled-without-operator", f"{name} reads a tensor no operator filled"
            )
        self.unfilled.difference_update(written)
        if written & self.outside:
            self.writes_inputs.append(at)
        if "draws" in flags:
            self.draws.append(at)
        for _, t in mine:
            self.took[t["storage"]] = at
        made = self.graph.call_function(target, tuple(args), kwargs)
        if self.taken:
            self.takes[made] = self.taken
        outs = op["outs"]
        if len(outs) == 1:
            self.returned(outs[0], made, at)
        else:
            for k, v in enumerate(outs):
                item = self.graph.call_function(operator.getitem, (made, k))
                self.returned(v, item, at)
        if name.startswith(_UNFILLED):
            self.unfilled.update(
                t["storage"] for _, t in _tensors(outs) if t["storage"] not in written
            )


def fill_facts(ops, word) -> dict[str, Any] | None:
    """What the log read of the tensor that ONE call of ``torch.tensor`` on
    Python numbers handed out, if ``ops`` are exactly the records of such a
    call under ``word``: ``empty`` made a tensor, ``to`` took that one,
    ``lift_fresh`` took what ``to`` returned and ``detach_`` what
    ``lift_fresh`` returned, each record with no flag, and what came out is
    a strided tensor that does not require grad. Else None."""
    if tuple((op["name"], op["overload"]) for op in ops) != _FILL:
        return None
    if any(op["flags"] or op["word"] != word for op in ops):
        return None
    passed = None
    for k, op in enumerate(ops):
        outs = op["outs"]
        if len(outs) != 1 or outs[0][0] != "tensor":
            return None
        if k and (op["args"][0][0] != "tensor" or op["args"][0][1]["id"] != passed):
            return None
        passed = outs[0][1]["id"]
    t = ops[-1]["outs"][0][1]
    if (
        t["layout"] is not torch.strided
        or t["sizes"] is None
        or t["strides"] is None
        or t["requires_grad"]
        or t["grad_fn"]
    ):
        return None
    return t


def build(
    log,
    inputs,
    outputs,
    led=(),
    python_allowed=False,
    calls=(),
    scalars=None,
    values=(),
    fills=(),
) -> Built | Refused:
    """See the module. ``inputs``, ``outputs`` and ``led`` are tensors:
    the place's inputs in order, what the graph hands on in order, and what
    the recorded reads lead to. ``python_allowed``: a Python frame under an
    operator is no refusal (for a log taken beside a tracer whose modes run
    under every operator). ``calls``: per call that is no operator, by the
    number its record has: (the node's target, its arguments and its
    keywords as ``shape`` made them up, its result likewise). ``scalars``:
    {(record, argument position): j} for the floats of the log that are the
    graph's scalar input j (a float that is an operator's argument itself,
    not one inside a list), and ``values`` those inputs' values in the
    logged run: the graph has a placeholder ``s<j>`` for each behind the
    tensors', and the node of such a record takes the placeholder where
    the record has the float. ``fills``: per call of ``torch.tensor`` on
    Python numbers (exec/built.rs), (from, to, tensor): the records of the
    log that are the call's, and a tensor of the caller's own that equals
    what the call made (``_Builder.fill``). The records of a fill are not
    read one by one."""
    if log["abandoned"] is not None:
        return Refused("abandoned", None, log["abandoned"])
    ident = torch._rust._oplog_id
    b = _Builder(log, inputs, led, python_allowed, calls, scalars or {}, values)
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
        filled = {first: (end, const) for first, end, const in fills}
        behind, taken = 0, 0
        for at, op in enumerate(log["ops"]):
            if at < behind:
                continue
            if at in filled:
                behind, const = filled[at]
                b.fill(at, log["ops"][at:behind], const)
                taken += 1
            else:
                b.record(at, op)
        at = None
        if taken != len(fills):
            # Two for one record, or one that begins inside another's.
            raise _Stop(
                "filled-without-operator",
                "a call that fills a tensor from numbers names records that are not its own",
            )
        handed = []
        for t in outputs:
            key = ident(t)
            if key not in b.node:
                raise _Stop(
                    "unknown-output", "an output no operator of the window returned"
                )
            handed.append(b.node[key])
    except _Stop as stop:
        return Refused(stop.reason, at, stop.detail)
    b.graph.output(tuple(handed))
    return Built(
        gm=torch.fx.GraphModule(b.root, b.graph),
        inputs=[b.first.get(key) for key in b.entry],
        consts=b.consts,
        const_facts=b.const_facts,
        writes_inputs=b.writes_inputs,
        draws=b.draws,
        python=b.python,
        floats=b.floats,
        below=sum(op["below"] for op in log["ops"]),
        calls=b.called,
        values=list(values),
        takes=b.takes,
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


class _Call:
    """What stands for the target of a call that is no operator while its
    graph is normalized: under ``make_fx`` it puts a node that calls
    ``target`` into the graph being made and hands on tensors as the log
    read the call's results. The target itself is not called."""

    def __init__(self, target, result, facts) -> None:
        self.target = target
        self.result = result
        self.facts = facts
        self.__name__ = self.__qualname__ = "call"

    def __call__(self, *args, **kwargs):
        tracer = get_proxy_mode().tracer
        proxy = tracer.create_proxy(
            "call_function",
            self.target,
            tuple(pytree.tree_map(tracer.unwrap_proxy, args)),
            pytree.tree_map(tracer.unwrap_proxy, kwargs),
        )
        with disable_proxy_modes_tracing():
            out = _filled(self.result, [_fake(f) for f in self.facts])
        return track_tensor_tree(out, proxy, constant=None, tracer=tracer)


class _Walk(torch.fx.Interpreter):
    """Runs a graph under ``make_fx`` node by node and keeps, for each node
    of ``watched``, the nodes its call put into the graph being made."""

    def __init__(self, gm, watched, traced) -> None:
        super().__init__(gm)
        self.watched = watched
        self.traced = traced

    def run_node(self, n):
        if n not in self.watched:
            return super().run_node(n)
        graph = get_proxy_mode().tracer.graph
        before = len(graph.nodes)
        out = super().run_node(n)
        self.traced[n] = list(graph.nodes)[before:]
        return out


def _argument(node: torch.fx.Node, position: int):
    """Where ``node`` (a call of an operator) has the argument that stands
    at ``position`` of the operator's schema, and the float it has there:
    ("args", index, value) or ("kwargs", name, value). None: it has no
    exact float there."""
    declared = node.target._schema.arguments[position]
    if not declared.kwarg_only and position < len(node.args):
        place = ("args", position, node.args[position])
    elif declared.name in node.kwargs:
        place = ("kwargs", declared.name, node.kwargs[declared.name])
    else:
        return None
    return place if type(place[2]) is float else None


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
    result. The node of a call that is no operator is carried over as it
    is (``_Call``): nothing is called for it.

    A SCALAR INPUT is a Python float while this runs (the dispatcher hands
    ``make_fx`` a new float for every one an operator is given), so the
    result has a placeholder for it that nothing reads. It is put back
    where the log has it: the call of a node that takes one is watched,
    and where that call traced exactly ONE node of the same operator that
    holds the float bit for bit in the same argument, that argument
    becomes the placeholder. Anywhere else the input is in ``built.lost``
    and the result is not to be used: the caller builds again without it."""
    n = len(built.inputs)
    m = len(built.values)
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
            if x in built.calls:
                env[x].target = _Call(x.target, *built.calls[x])
    flat_gm = torch.fx.GraphModule(torch.nn.Module(), flat)
    watched = {env[x]: taken for x, taken in built.takes.items()}
    traced: dict[torch.fx.Node, list[torch.fx.Node]] = {}

    def run(*xs):
        if built.calls or watched:
            # (A stand-in is no name the graph's own code could call.)
            return _Walk(flat_gm, watched, traced).run(*xs)
        return flat_gm.forward(*xs)

    with FakeTensorMode():
        fakes = [_fake(f) for f in built.inputs]
        consts = [_fake(f) for f in built.const_facts]
    gm = make_fx(run, decomposition_table={}, tracing_mode="fake")(
        *fakes, *built.values, *consts
    )
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    built.lost = []
    for j, x in enumerate(placeholders[n : n + m]):
        x.meta["val"] = built.values[j]
    alive = set(gm.graph.nodes)
    for x, taken in watched.items():
        made = [
            y
            for y in traced.get(x, ())
            if y in alive and y.op == "call_function" and y.target is x.target
        ]
        for position, j in taken:
            place = _argument(made[0], position) if len(made) == 1 else None
            if place is None or float.hex(place[2]) != float.hex(built.values[j]):
                built.lost.append(j)
            elif place[0] == "args":
                node, k = made[0], place[1]
                node.args = (*node.args[:k], placeholders[n + j], *node.args[k + 1 :])
            else:
                made[0].kwargs = {**made[0].kwargs, place[1]: placeholders[n + j]}
    for k, x in enumerate(placeholders[n + m :]):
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
