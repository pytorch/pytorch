# mypy: allow-untyped-defs
"""Where a region's graph can be cut into pieces that are lowered one by
one, so that a block the graph repeats is compiled once
(``vm.passes.InductorSegments``; torch/vm/_stitch.py compiles the pieces).

Given: a graph as a block pass is handed it, and the traced run's inputs.

Guarantees, of ``cut(gm, inputs)``:
- The pieces are CONSECUTIVE runs of the graph's nodes, in the graph's
  order, and every node is in exactly one: running the pieces one after
  the other runs the graph's operators in the order of the traced run.
- ``Piece.key`` is what a piece is compiled from, up to which tensors it
  is handed: its nodes in order (the callable of each by identity, its
  arguments with a node spelled as a position inside the piece or as the
  number of an input, everything else by value), what each of its inputs
  is (an input or constant of the graph: sizes, strides, dtype, device,
  requires_grad, whether it is a constant, a parameter, marked static and
  16-byte aligned; a value an earlier piece made: sizes, strides, dtype,
  device), which of the graph's inputs it is handed are one object, which
  nodes it hands on, and which of those the graph has in memory of their
  own. Two pieces with equal keys are the same graph.
  Whether a block repeats is only ever decided by that equality: the
  search below proposes where to cut and cannot make two different graphs
  one.
- A node that is one of the graph's inputs handed back by the operator
  that wrote it in place (``buf.add_(1)``) is that input wherever it is
  taken: it does not cross, the input is handed to the piece that reads it.
- What crosses a cut to a later piece is one strided tensor with a
  recorded value, in memory that no node of the graph writes (the engine's
  ``_memory`` and ``_written_by``, which err towards "one memory" and "it
  writes") from that cut on: it is only ever read behind the cut, so what
  it shares memory with does not matter. The graph's own inputs and
  constants do not cross: each piece is handed the ones it names, and a
  piece that writes a memory is handed one tensor over it and no second,
  so that no piece depends on how two of its inputs lie on each other.
- No piece hands on (to a later piece or as a result) a value in memory of
  its own that may be a copy of what one of its inputs held IN FRONT of a
  write the piece itself makes to that input (``old = table[1] + 0`` and
  then ``table.add_(1)``). A compiler may hand back the input's memory
  for such a copy, and the piece's write is in it by the time anyone
  could copy it out. "May be a copy": the value depends, through
  arguments or through memory written from them, on an operator that
  reads the input's memory in front of that write (it takes a tensor
  over the memory and its result is no view of it), and has a dtype that
  the memory was read as (a view of bytes is of their dtype, or of one
  that a view of the graph's own gave them). The search does not ask
  which arithmetic a compiler reduces to nothing: ``table[1] * 2.5`` is
  such a value as ``table[1] + 0`` is. A piece that would hand one on is
  cut once more, in front of the write: the piece with the read then
  only reads the memory, and what it returns is looked at when it has
  returned (torch/vm/_stitch.py clones what lies in an input's memory)
  before the piece with the write runs. Where the piece cannot be cut
  there, the graph is not cut. The operator that makes the write is
  itself such a reader for a result of its own in new memory, and no
  cut can part the two, unless Inductor has neither a decomposition nor
  a lowering for it: such an operator runs as it stands and its result
  is what its own kernel made. What is read behind the piece's last
  write is what the memory holds when the piece returns, which the
  clone is right for.
- A block has ``nodes`` nodes or more (``NODES``): two neighbours that
  are alike are no repeat.
- A graph that cannot be cut that way is not cut: ``cut`` returns the
  reason as a string.

May not assume: that the pieces found are the program's layers (the search
goes by the graph alone: a period that leaves the fewest nodes to compile,
at the phase where the fewest values cross); that a repeat is found where
one is (a block whose weights differ in size or dtype from its
neighbour's, or that holds a literal its neighbour does not, is another
graph).

How a repeat is found. Every node has a signature (its callable, its
arguments with nodes left out, its recorded value's sizes, strides, dtype
and device). Node ``i + p`` is the shift of node ``i`` when the signatures
are equal and each node argument is the shift of the other's, or the very
same node, or two inputs of the graph with equal signatures. For a period
``p`` (the distances between neighbouring nodes of one signature, the
commonest first), a run of ``m >= p`` shifts is ``m // p + 1`` blocks.
"""

import collections
import dataclasses
import operator
from typing import Any

import torch
import torch.fx
from torch.vm._graph import _draws, _memory, _written_by
from torch.vm._guards import address


_NODE = ("node",)
# How many periods are tried.
PERIODS = 8
# The fewest nodes of a block. Each piece is a call from Python where no
# CUDA graph replays the pieces: about 45 microseconds a call on a GPU (8
# on a small CPU graph), what five to eight kernel launches cost. A block
# of fewer nodes than this holds fewer kernels than its own call costs.
NODES = 8


class _Whole(Exception):
    """Why the graph is not cut."""


@dataclasses.dataclass
class Piece:
    """Nodes ``start`` to ``stop`` of the graph's body. ``inputs``: what it
    is handed, in the order it first names them (placeholders of the graph
    and nodes of earlier pieces); ``outputs``: its nodes that a later piece
    or the graph's result reads; ``own``: for each output, whether the
    graph has it in memory that none of the piece's inputs is in."""

    start: int
    stop: int
    nodes: list[torch.fx.Node]
    inputs: list[torch.fx.Node]
    outputs: list[torch.fx.Node]
    own: tuple[bool, ...]
    key: Any


@dataclasses.dataclass
class Plan:
    pieces: list[Piece]
    period: int
    # The objects the keys name by address.
    named: list[Any]
    # The placeholders that a piece may write, and those of them over a
    # memory that more than one piece may write.
    written: list[torch.fx.Node]
    rewritten: list[torch.fx.Node]
    # The nodes that are an input of the graph, written in place and handed
    # back by their operator: whoever takes one takes that input.
    same: dict[torch.fx.Node, torch.fx.Node]
    # The results that are views of an input of the graph, each with the
    # input: handed out in the input's memory, wherever the pieces ran.
    views: list[tuple[torch.fx.Node, torch.fx.Node]] = dataclasses.field(
        default_factory=list
    )

    def distinct(self) -> int:
        return len({p.key for p in self.pieces})


def _spell(a: Any, refs: list[torch.fx.Node], named: list[Any]) -> Any:
    if isinstance(a, torch.fx.Node):
        refs.append(a)
        return _NODE
    if type(a) is float:
        return (float, a.hex())
    if isinstance(a, (tuple, list)):
        kind = tuple if isinstance(a, tuple) else list
        return (kind, tuple(_spell(x, refs, named) for x in a))
    if isinstance(a, dict):
        return (dict, tuple((k, _spell(v, refs, named)) for k, v in a.items()))
    if isinstance(a, (set, frozenset)):
        return (type(a), tuple(sorted((_spell(x, refs, named) for x in a), key=repr)))
    if type(a) is slice:
        return (slice, *(_spell(x, refs, named) for x in (a.start, a.stop, a.step)))
    if isinstance(a, _PLAIN):
        return (type(a), a)
    named.append(a)
    return (object, id(a))


_PLAIN = (
    *(int, bool, str, complex, bytes, type(None), type(Ellipsis)),
    *(torch.dtype, torch.device, torch.layout, torch.memory_format),
)


def _value(v: Any) -> Any:
    """What a recorded value is, as far as a compiler is told."""
    if isinstance(v, torch.Tensor):
        if v.layout is not torch.strided:
            raise _Whole("a value is no strided tensor")
        shape = tuple(v.shape)
        if not all(type(s) is int for s in shape):
            raise _Whole("a size is not fixed")
        return (shape, tuple(v.stride()), v.dtype, v.device, v.requires_grad)
    if isinstance(v, (tuple, list)):
        return tuple(_value(x) for x in v)
    return type(v)


def _input(node: torch.fx.Node, x: Any, const: bool) -> Any:
    if not isinstance(x, torch.Tensor):
        raise _Whole(f"the input {node.name} is no tensor")
    static = "_dynamo_static_input_type" in node.meta.get("tensor_dict", {})
    aligned = address(x) % 16 == 0
    parameter = isinstance(x, torch.nn.Parameter)
    return ("input", _value(x), const, static, aligned, parameter)


def _dtypes(value: Any) -> set[Any]:
    """The dtypes of a recorded value's tensors; None for what has none."""
    leaves = value if isinstance(value, (tuple, list)) else (value,)
    return {v.dtype if isinstance(v, torch.Tensor) else None for v in leaves}


def _as_it_stands(target: Any) -> bool:
    """Whether Inductor runs the operator as it stands: one outside
    PyTorch's own namespaces that it has no decomposition and no lowering
    for and that is not made of other operators. (Once Inductor has met
    such an operator it lists a lowering for it that calls it: its
    ``fallbacks`` are those.)"""
    schema = getattr(target, "_schema", None)
    composite = getattr(target, "has_kernel_for_dispatch_key", None)
    if schema is None or composite is None:
        return False
    if schema.name.partition("::")[0] in ("aten", "prims"):
        return False
    from torch._inductor.decomposition import select_decomp_table
    from torch._inductor.lowering import fallbacks, lowerings

    if target in lowerings and target not in fallbacks:
        return False
    if target in select_decomp_table():
        return False
    return not composite(torch._C.DispatchKey.CompositeImplicitAutograd)


class _Graph:
    """The graph as the search reads it: the body's nodes with their
    signatures and node arguments, and for every place between two nodes
    how many values cross it and how many of them may not."""

    def __init__(self, gm: torch.fx.GraphModule, inputs: list[Any]) -> None:
        placeholders = list(gm.graph.find_nodes(op="placeholder"))
        if len(placeholders) != len(inputs):
            raise _Whole("the traced run's inputs are not at hand")
        consts = set(gm.meta.get("vm_const_inputs", ()))
        self.named: list[Any] = []
        self.inputs = {
            p: _input(p, x, p.name in consts) for p, x in zip(placeholders, inputs)
        }
        self.tensors = dict(zip(placeholders, inputs))
        if torch.is_grad_enabled() and any(x.requires_grad for x in inputs):
            raise _Whole("it may need gradients, and a piece is compiled for inference")
        self.body = body = [
            n for n in gm.graph.nodes if n.op not in ("placeholder", "output")
        ]
        (self.output,) = gm.graph.find_nodes(op="output")
        results = self.output.args[0]
        if not isinstance(results, (tuple, list)) or not all(
            isinstance(r, (torch.fx.Node, *_PLAIN, float)) for r in results
        ):
            raise _Whole("its results are not a flat tuple of tensors and plain values")
        self.at = at = {n: i for i, n in enumerate(body)}
        ids: dict[Any, int] = {}
        self.sig: list[int] = []
        self.refs: list[list[torch.fx.Node]] = []
        self.spelled: list[Any] = []
        for n in body:
            if n.op != "call_function":
                raise _Whole(f"{n.name} is a {n.op} node")
            schema = getattr(n.target, "_schema", None)
            if schema is None and n.target is not operator.getitem:
                raise _Whole(
                    f"{n.name} calls {getattr(n.target, '__name__', n.target)}, which is no operator: what it writes is not known"
                )
            if _draws(n):
                raise _Whole(
                    f"{n.name} draws numbers: lowered piece by piece the generator would not be left where the whole lowering leaves it"
                )
            refs: list[torch.fx.Node] = []
            spelled = (
                id(n.target),
                _spell(n.args, refs, self.named),
                _spell(n.kwargs, refs, self.named),
            )
            self.named.append(n.target)
            self.refs.append(refs)
            self.spelled.append(spelled)
            self.sig.append(
                ids.setdefault((spelled, _value(n.meta.get("val"))), len(ids))
            )
        # A node of an operator that returns nothing has no value to be over
        # anything: said for the one look at the memory, where a node
        # without a recorded value is taken to be over all it is handed.
        unit = []
        for n in body:
            schema = getattr(n.target, "_schema", None)
            if "val" not in n.meta and schema is not None and not schema.returns:
                unit.append(n)
        for n in unit:
            n.meta["val"] = None
        try:
            self.memory, unknown = _memory(gm, inputs)
        finally:
            for n in unit:
                del n.meta["val"]
        # Per memory the graph writes: its last writer. Per node: the
        # memories it writes.
        self.written: dict[torch.fx.Node, int] = {}
        self.writers: dict[int, set[torch.fx.Node]] = {}
        for i, n in enumerate(body):
            for a in _written_by(n):
                if a in unknown:
                    raise _Whole(
                        f"{n.name} writes through {a.name}, of which no value is recorded: which memory that is is not known"
                    )
                self.written[self.memory[a]] = i
                self.writers.setdefault(i, set()).add(self.memory[a])
        # The result of an operator that writes one of the graph's own
        # inputs in place and hands it back IS that input (the engine's
        # rule for what a check may run again says the same): whoever
        # takes such a node takes the input, which is handed to every
        # piece that names it, and reads what is in it then.
        self.same: dict[torch.fx.Node, torch.fx.Node] = {}
        self.wrote: list[list[torch.fx.Node]] = []
        for n in body:
            wrote = _written_by(n)
            self.wrote.append(wrote)
            returns = n.target._schema.returns if len(wrote) == 1 else []
            if (
                len(returns) == 1
                and returns[0].alias_info is not None
                and returns[0].alias_info.is_write
                and self.memory[n] is self.memory[wrote[0]]
            ):
                is_input = self.same.get(wrote[0], wrote[0])
                if is_input.op == "placeholder":
                    self.same[n] = is_input
        same = self.same
        self.refs = [[same.get(a, a) for a in refs] for refs in self.refs]
        self.wrote = [[same.get(a, a) for a in wrote] for wrote in self.wrote]
        # A value crosses the places behind its node up to its last reader.
        # ``width``: how many cross each place; ``bad``: how many of them
        # may not: a later piece would be handed something that is no
        # single tensor with a recorded value, or a tensor in memory that
        # is written behind the place.
        n = len(body)
        width, bad = [0] * (n + 2), [0] * (n + 2)
        # Per value that may not cross: the last place it would, and why.
        self.barred: dict[torch.fx.Node, tuple[int, str]] = {}
        for i, node in enumerate(body):
            if node in same:
                continue
            reader = max((at[u] for u in node.users if u in at), default=i)
            last = n if self.output in node.users else reader
            width[i + 1] += 1
            width[last + 1] -= 1
            if not isinstance(node.meta.get("val"), torch.Tensor):
                until, said = last, "is no single tensor with a recorded value"
            elif node in unknown:
                until, said = reader, "is in memory of which nothing is recorded"
            else:
                until = min(reader, self.written.get(self.memory[node], -1))
                said = "is in memory that the graph writes behind that place"
            if until > i:
                bad[i + 1] += 1
                bad[until + 1] -= 1
                self.barred[node] = (until, said)
        for t in range(1, n + 1):
            width[t] += width[t - 1]
            bad[t] += bad[t - 1]
        self.width, self.bad = width, bad

    def shifts(self, i: int, p: int) -> bool:
        """Whether node ``i + p`` of the body is the shift of node ``i``."""
        j = i + p
        if self.sig[i] != self.sig[j]:
            return False
        at, inputs = self.at, self.inputs
        for a, b in zip(self.refs[i], self.refs[j]):
            if a is b:
                continue
            if a in at:
                if at.get(b) != at[a] + p:
                    return False
            elif b in at or inputs[a] != inputs[b]:
                return False
        return True

    def periods(self) -> list[int]:
        last: dict[int, int] = {}
        distances: collections.Counter[int] = collections.Counter()
        for i, s in enumerate(self.sig):
            if s in last:
                distances[i - last[s]] += 1
            last[s] = i
        return [p for p, _ in distances.most_common(PERIODS)]

    def cuts(self, p: int, at_least: int) -> tuple[list[int], str | None]:
        """Where the body is cut for the period ``p``: at the ends of its
        blocks, for every run of ``at_least`` blocks or more; and, where a
        run has that many blocks and no place to cut them at, why. Of the
        places a run can be cut at, the one that leaves it the most blocks,
        then the one the fewest values cross, then the one in front of
        the node whose signature the graph has first: two runs of one
        block are then cut at the same place of the block."""
        n = len(self.body)
        found = {0, n}
        why = None
        i = 0
        while i < n - p:
            if not self.shifts(i, p):
                i += 1
                continue
            a = i
            while i < n - p and self.shifts(i, p):
                i += 1
            end = i + p
            best = None
            for phase in range(p):
                blocks = (end - a - phase) // p
                if blocks < at_least:
                    break
                places = [a + phase + k * p for k in range(blocks + 1)]
                if any(self.bad[t] for t in places):
                    continue
                behind = self.sig[places[1]] if places[1] < n else -1
                rank = (-blocks, self.width[places[1]], behind, phase)
                if best is None or rank < best[0]:
                    best = (rank, places)
            if best is not None:
                found.update(best[1])
            elif (end - a) // p >= at_least and why is None:
                why = self.crossing(a + p)
        return sorted(found), why

    def crossing(self, t: int) -> str:
        """Why the place in front of node ``t`` is no cut: a value that
        crosses it and may not."""
        for i in range(t):
            node = self.body[i]
            until, said = self.barred.get(node, (i, ""))
            if until >= t:
                return (
                    f"between two blocks {node.name} would be handed on, which {said}"
                )
        return (
            "no place between two blocks is free of a value that may not be handed on"
        )

    def piece(self, start: int, stop: int) -> Piece:
        nodes = self.body[start:stop]
        at, memory = self.at, self.memory
        inputs: dict[torch.fx.Node, int] = {}
        structure = []
        for i in range(start, stop):
            refs = []
            for a in self.refs[i]:
                if at.get(a, -1) >= start:
                    refs.append(("n", at[a] - start))
                else:
                    refs.append(("i", inputs.setdefault(a, len(inputs))))
            structure.append((self.spelled[i], tuple(refs)))
        outputs = [
            n
            for n in nodes
            if n not in self.same
            and any(u is self.output or at[u] >= stop for u in n.users)
        ]
        handed = {memory[a] for a in inputs}
        own = tuple(memory[n] not in handed for n in outputs)
        # Which of the graph's inputs it is handed are one object: a
        # compiler takes two places that hold one tensor for one argument.
        first: dict[int, int] = {}
        one = tuple(
            first.setdefault(id(self.tensors[a]), k)
            for k, a in enumerate(inputs)
            if a in self.tensors
        )
        key = (
            tuple(structure),
            tuple(at[n] - start for n in outputs),
            tuple(
                self.inputs[a] if a in self.inputs else ("value", _value(a.meta["val"]))
                for a in inputs
            ),
            own,
            one,
        )
        return Piece(start, stop, nodes, list(inputs), outputs, own, key)

    def early(self, piece: Piece) -> tuple[str, int | None] | None:
        """Why ``piece`` is not lowered by itself: it hands on a value in
        memory of its own that may be a copy of what one of its inputs
        held in front of a write the piece makes to it (see the module's
        docstring), and the first such write behind the read, in front of
        which the piece can be cut once more (None: the writer is the
        reader); None where it hands on none."""
        held = {self.memory[a] for a in piece.inputs if a.op == "placeholder"}
        last: dict[torch.fx.Node, int] = {}
        for i in range(piece.start, piece.stop):
            for m in self.writers.get(i, ()):
                if m in held:
                    last[m] = i
        if not last:
            return None
        # Per node, and per memory written from such a node: the dtypes an
        # input's memory was read as in front of its write, each with the
        # tensor read, the writer, and where the piece can be cut.
        reads: dict[torch.fx.Node, dict[Any, tuple[str, str, int | None]]] = {}
        dirty: dict[torch.fx.Node, dict[Any, tuple[str, str, int | None]]] = {}
        for i in range(piece.start, piece.stop):
            node = self.body[i]
            writes = self.writers.get(i, ())
            got: dict[Any, tuple[str, str, int | None]] = {}
            view = False
            for a in self.refs[i]:
                m = self.memory[a]
                through = {**reads.get(a, {}), **dirty.get(m, {})}
                value = self.tensors[a] if a in self.tensors else a.meta.get("val")
                # A read: the node takes the memory and is not a view of it.
                reads_it = m in last and self.memory[node] is not m
                front = reads_it and last[m] > i and a not in self.wrote[i]
                makes = (
                    reads_it
                    and m in writes
                    and bool(node.target._schema.returns)
                    and not _as_it_stands(node.target)
                )
                if makes:
                    said = (a.name, node.name, None)
                    through.update(dict.fromkeys(_dtypes(value), said))
                elif front:
                    behind = next(
                        j
                        for j in range(i + 1, piece.stop)
                        if m in self.writers.get(j, ())
                    )
                    said = (a.name, self.body[behind].name, behind)
                    through.update(dict.fromkeys(_dtypes(value), said))
                got.update(through)
                if through and self.memory[node] is m:
                    # A dtype the argument has not (an item taken out of
                    # several results has one of theirs).
                    made = _dtypes(node.meta.get("val"))
                    view = view or not made <= _dtypes(value)
            if not got:
                continue
            if view:
                # A view the graph makes of such a value in another dtype
                # (view_as_real): what the memory is read as from here on.
                said = next(iter(got.values()))
                for dtype in _dtypes(node.meta.get("val")):
                    got.setdefault(dtype, said)
            reads[node] = got
            for m in writes:
                dirty.setdefault(m, {}).update(got)
        for o, own in zip(piece.outputs, piece.own):
            got = reads.get(o)
            if not own or not got:
                continue
            mine = _dtypes(o.meta.get("val"))
            both = mine & got.keys()
            if None in mine or None in got:
                both = set(got)
            if both:
                read, writer, place = got[next(iter(both))]
                return (
                    f"a piece would hand on {o.name}, which may be a copy of what {read} held in front of {writer}, which writes that memory in the same piece: Inductor may hand back the memory for such a copy, with the write in it",
                    place,
                )
        return None

    def plan(self, p: int, at_least: int) -> Plan | str | None:
        """The pieces for the period ``p``; why there are none, where the
        graph has blocks of that period and they cannot be cut apart; None
        where it has none."""
        places, why = self.cuts(p, at_least)
        if len(places) == 2:
            return why
        # A piece that would hand on a copy of what a memory held in front
        # of its own write to it is cut once more, in front of that write:
        # the copy is then handed on by a piece that only reads the memory.
        pieces = []
        ends = places[:0:-1]
        start = 0
        while ends:
            piece = self.piece(start, ends[-1])
            found = self.early(piece)
            if found is None:
                pieces.append(piece)
                start = ends.pop()
                continue
            said, place = found
            if place is None or place <= start:
                return said
            if self.bad[place]:
                return f"{said}; and the piece is not cut in front of that write: {self.crossing(place)}"
            ends.append(place)
        # Per memory that is written: the inputs it is written through, and
        # in how many pieces. Tensors over one memory may share one version
        # counter (views of one base), so the pieces are counted per memory.
        through: dict[torch.fx.Node, list[torch.fx.Node]] = {}
        times: collections.Counter[torch.fx.Node] = collections.Counter()
        for piece in pieces:
            writes = set().union(
                *(self.writers.get(i, ()) for i in range(piece.start, piece.stop))
            )
            seen: dict[torch.fx.Node, torch.fx.Node] = {}
            for a in piece.inputs:
                key = self.memory[a]
                if key not in writes:
                    continue
                if key in seen:
                    return f"a block that writes the memory of {seen[key].name} would be handed {a.name} too, which is over the same memory"
                seen[key] = a
                times[key] += 1
                if a not in through.setdefault(key, []):
                    through[key].append(a)
        written = [a for found in through.values() for a in found]
        rewritten = [a for key, n in times.items() if n > 1 for a in through[key]]
        views = [
            (r, a)
            for r in self.output.args[0]
            if isinstance(r, torch.fx.Node) and r in self.at and r not in self.same
            for a in self.tensors
            if self.memory[a] is self.memory[r]
        ]
        return Plan(pieces, p, self.named, written, rewritten, self.same, views)


def cut(
    gm: torch.fx.GraphModule, inputs: list[Any], at_least: int = 2, nodes: int = NODES
) -> Plan | str:
    """The pieces ``gm`` is lowered in, or why it is lowered whole (see the
    module's docstring). ``at_least``: how many blocks in a row make a
    repeat; ``nodes``: how many nodes make a block. Of the periods tried,
    the one that leaves the fewest nodes to compile."""
    if at_least < 1 or nodes < 1:
        raise ValueError(
            f"at_least and nodes are 1 or more, not {at_least} and {nodes}"
        )
    try:
        graph = _Graph(gm, inputs)
    except _Whole as why:
        return str(why)
    best: Plan | None = None
    cost = len(graph.body)
    why = None
    small = 0
    for p in graph.periods():
        if p < nodes:
            if len(graph.cuts(p, at_least)[0]) > 2:
                small = max(small, p)
            continue
        plan = graph.plan(p, at_least)
        if plan is None or isinstance(plan, str):
            why = why or plan
            continue
        sizes = {piece.key: piece.stop - piece.start for piece in plan.pieces}
        left = sum(sizes.values())
        if left < cost and len(sizes) < len(plan.pieces):
            best, cost = plan, left
    if best is not None:
        return best
    if why is None and small:
        return f"what it repeats {at_least} times in a row is {small} node{'s' * (small > 1)} long, and a block is {nodes} nodes or more: a piece is a call of its own (about 45 microseconds where no CUDA graph replays the pieces), which so few nodes do not earn back"
    return why or f"no block is repeated {at_least} times in a row"
