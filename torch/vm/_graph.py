# mypy: allow-untyped-defs
"""Helpers for block passes: plain functions over a ``torch.fx.GraphModule``."""

import copy
import dataclasses
import inspect
import itertools
import operator
import types
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any

import torch
import torch.fx
import torch.utils._pytree as pytree
from torch._subclasses.fake_tensor import is_fake_tensor
from torch.vm._bound import BoundLowering
from torch.vm._examples import Examples, raw
from torch.vm._types import Interval, TensorType, Varies


def placeholder(gm: torch.fx.GraphModule, name: str | int) -> torch.fx.Node:
    """The input named ``name`` (or at index ``name``)."""
    nodes = list(gm.graph.find_nodes(op="placeholder"))
    if isinstance(name, int):
        return nodes[name]
    for n in nodes:
        if n.name == name or n.target == name:
            return n
    raise KeyError(f"no input {name!r}; inputs: {', '.join(n.name for n in nodes)}")


def _fake(mode, x: Any) -> Any:
    """A fake tensor like ``x`` (a tensor, TensorType or graph node)."""
    if isinstance(x, torch.fx.Node):
        x = x.meta.get("val")
    if isinstance(x, TensorType):
        const = x._const
        if const is not None:
            return mode.from_tensor(const)
        dtype, device, dims = x.concrete()
        sizes = [d.seen for d in dims]
        with mode:
            return torch.empty_strided(
                sizes, x.strides or _contiguous(sizes), dtype=dtype, device=device
            )
    if is_fake_tensor(x):
        with mode:
            return torch.empty_strided(
                x.shape, x.stride(), dtype=x.dtype, device=x.device
            )
    if isinstance(x, torch.Tensor):
        return mode.from_tensor(x)
    return x


def _contiguous(sizes: Sequence[int]) -> list[int]:
    out, n = [0] * len(sizes), 1
    for d in reversed(range(len(sizes))):
        out[d] = n
        n *= max(sizes[d], 1)
    return out


@dataclasses.dataclass
class Match:
    """One match of a pattern: ``inputs`` are the graph's nodes bound to the
    pattern's tensor arguments, ``outputs`` those standing for its results.
    ``m.node("g")`` is the graph node for the pattern's local ``g``, and
    ``m["eps"]`` the value a float argument with a default (a pattern
    constant) took here."""

    gm: torch.fx.GraphModule
    inputs: list[torch.fx.Node]
    outputs: list[torch.fx.Node]
    nodes: list[torch.fx.Node]
    named: dict[str, torch.fx.Node] = dataclasses.field(default_factory=dict)
    constants: dict[str, Any] = dataclasses.field(default_factory=dict)
    # Set by replace: (op, atol, rtol, collectives), for verify mode.
    replaced: tuple[Any, ...] | None = None

    def node(self, name: str) -> torch.fx.Node:
        if name not in self.named:
            raise KeyError(
                f"the pattern has no tensor named {name!r} that's in the match; it has {', '.join(self.named)}"
            )
        return self.named[name]

    def __getitem__(self, name: str) -> Any:
        if name not in self.constants:
            raise KeyError(
                f"the pattern has no constant {name!r}; it has {', '.join(self.constants)}"
            )
        return self.constants[name]

    def replace(
        self,
        op: Callable,
        args: Sequence[Any],
        *,
        atol: float = 0.0,
        rtol: float = 0.0,
        writes: Sequence[Any] = (),
        collectives: str = "same",
    ) -> torch.fx.Node:
        """Replaces the match with ``op(*args)`` (args may be graph nodes, such
        as ``inputs``). ``atol``/``rtol``: how far its results may drift from
        the ops it replaces (verify mode). ``collectives="changes"``: it
        issues different collectives than the ops it replaces, so the
        version's guards must give the same answer on every rank. Returns the
        new node.

        The graph is then the pass's own, as with ``lower_to``, whether
        ``op`` is a function or an operator of torch's: the region hands
        out every result that the program has in memory of its own as a
        copy, made on every call (what a copy costs and does not keep:
        ``vm.passes.Inductor``). So ``op`` may return memory it keeps, its
        argument, or a view of it (``aten.alias.default`` in the place of
        ``x * 1``), where the program made a new tensor. An operator that
        writes to an input of the block which the block did not write
        (``aten.add_.Tensor``) makes the pass dropped for the region, with
        a warning; a function is taken to write to nothing that the ops
        it replaces do not write."""
        if writes:
            raise NotImplementedError(
                "replace(writes=...): effect nodes (vm.effect) aren't implemented yet"
            )
        if collectives not in ("same", "changes"):
            raise ValueError(f"collectives is 'same' or 'changes', not {collectives!r}")
        g = self.gm.graph
        with g.inserting_before(
            self.outputs[0] if len(self.outputs) == 1 else _first(g, self.outputs)
        ):
            new = g.call_function(op, tuple(args))
        if len(self.outputs) == 1:
            self.outputs[0].replace_all_uses_with(new)
        else:
            for k, out in enumerate(self.outputs):
                with g.inserting_after(new):
                    item = g.call_function(operator.getitem, (new, k))
                out.replace_all_uses_with(item)
        for n in reversed(self.nodes):
            if not n.users:
                g.erase_node(n)
        g.lint()
        self.gm.recompile()
        self.replaced = (op, atol, rtol, collectives)
        _replacements(self.gm).append(self.replaced)
        return new


def _first(g: torch.fx.Graph, nodes: Iterable[torch.fx.Node]) -> torch.fx.Node:
    want = set(nodes)
    return next(n for n in g.nodes if n in want)


def _replacements(gm: torch.fx.GraphModule) -> list[Any]:
    return gm.meta.setdefault("vm_replacements", [])


# Traced in place of a pattern's float constants, to find where they land.
_SENTINEL = 0.7316421978125


@dataclasses.dataclass
class _Pattern:
    gm: torch.fx.GraphModule
    # The pattern's locals and tensor arguments, by name: nodes of gm.
    named: dict[str, torch.fx.Node]
    # Float constants traced as _SENTINEL: name -> (pattern node, arg index or kwarg name).
    slots: dict[str, list[tuple[torch.fx.Node, int | str]]]


def _float_constants(pattern: Callable) -> dict[str, float]:
    return {
        q.name: q.default
        for q in inspect.signature(pattern).parameters.values()
        if type(q.default) is float
    }


def _trace(
    pattern: Callable, examples: Sequence[Any], constants: dict[str, Any] | None = None
) -> _Pattern:
    """Traces ``pattern`` on fakes like ``examples``, its float constants set
    to ``constants`` (to sentinels when None, to find where they're used)."""
    import functools
    import sys

    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.proxy_tensor import (
        get_proxy_mode,
        get_proxy_slot,
        make_fx,
    )

    floats = _float_constants(pattern)
    sentinels = (
        {k: _SENTINEL + i for i, k in enumerate(floats)} if constants is None else {}
    )
    fn = functools.partial(pattern, **(sentinels or constants or {}))
    params = [
        q.name
        for q in inspect.signature(pattern).parameters.values()
        if q.default is q.empty
    ]
    found: dict[str, torch.fx.Node] = {}

    def profile(frame, event, arg):
        if event == "return" and frame.f_code is pattern.__code__:
            mode = get_proxy_mode()
            for name, v in frame.f_locals.items():
                if isinstance(v, torch.Tensor) and mode is not None:
                    proxy = get_proxy_slot(v, mode.tracer, None)
                    if proxy is not None:
                        found[name] = proxy.proxy.node
        return profile

    mode = FakeTensorMode(allow_non_fake_inputs=True)
    fakes = [_fake(mode, x) for x in examples]
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        with mode:
            # An explicit table: without one make_fx turns a detach into an
            # alias, which no graph of a region has.
            pg = make_fx(fn, decomposition_table={})(*fakes)
    finally:
        sys.setprofile(previous)
    pg.graph.eliminate_dead_code()
    alive = set(pg.graph.nodes)
    phs = list(pg.graph.find_nodes(op="placeholder"))
    # Locals found while tracing are nodes of make_fx's graph, which is pg's.
    named = {k: n for k, n in found.items() if n in alive and n.op != "placeholder"}
    named.update(zip(params, phs))
    slots: dict[str, list[tuple[torch.fx.Node, int | str]]] = {}
    by_value = {v: k for k, v in sentinels.items()}
    for n in pg.graph.nodes:
        for where, a in [*enumerate(n.args), *n.kwargs.items()]:
            if type(a) is float and a in by_value:
                slots.setdefault(by_value[a], []).append((n, where))
    return _Pattern(pg, named, slots)


def _constants(pattern: Callable, p: _Pattern, m: Any) -> dict[str, Any] | None:
    """The values ``pattern``'s float constants took in structural match
    ``m`` of ``p`` (their defaults where the pattern doesn't use them), or
    None if one is bound to something other than a number."""
    out = dict(_float_constants(pattern))
    for name, uses in p.slots.items():
        n, where = uses[0]
        g = m.nodes_map[n]
        v = g.args[where] if isinstance(where, int) else g.kwargs.get(where)
        if type(v) not in (int, float):
            return None
        out[name] = v
    return out


def _matches(gm: torch.fx.GraphModule, p: _Pattern, ignore_literals: bool) -> list[Any]:
    from torch.fx.passes.utils.matcher_utils import SubgraphMatcher

    matcher = SubgraphMatcher(
        p.gm.graph,
        match_output=False,
        match_placeholder=False,
        remove_overlapping_matches=True,
        ignore_literals=ignore_literals,
    )
    return matcher.match(gm.graph)


def _candidates(
    gm: torch.fx.GraphModule, n: int, limit: int = 256
) -> Iterator[list[Any]]:
    """Example inputs to trace a pattern of ``n`` tensors on, to find its
    structure: the graph's tensor metadata, by (rank, dtype, device), most
    common first, each also as a square shape (broadcasts and multiplies with
    anything of its rank)."""
    shapes: dict[tuple[Any, ...], dict[tuple[int, ...], int]] = {}
    for node in gm.graph.nodes:
        v = node.meta.get("val")
        if isinstance(v, torch.Tensor):
            by = shapes.setdefault((v.dim(), v.dtype, v.device), {})
            by[tuple(v.shape)] = by.get(tuple(v.shape), 0) + 1
    options = []
    for (rank, dtype, device), by in sorted(
        shapes.items(), key=lambda kv: -sum(kv[1].values())
    ):
        for shape in [(8,) * rank, *sorted(by, key=by.__getitem__, reverse=True)[:3]]:
            options.append(
                TensorType(
                    torch.Tensor,
                    dtype,
                    device,
                    tuple(Interval(s, s, s) for s in shape),
                    Varies,
                )
            )
    yield from ([o] * n for o in options)
    for combo in itertools.islice(itertools.product(options, repeat=n), limit):
        if len(set(map(id, combo))) > 1:
            yield list(combo)


def match(
    gm: torch.fx.GraphModule,
    pattern: Callable,
    example_inputs: Sequence[Any] | None = None,
) -> list[Match]:
    """Where ``pattern`` (a function of tensors, written as the model writes
    it) occurs in ``gm``, matched on aten ops. It's traced on each match's own
    input metadata, so sizes it reads must agree too; its float arguments
    with defaults are constants, matched to whatever value the graph has
    there. ``example_inputs`` (tensors, TensorTypes or nodes) skips
    searching for how to trace it.

    A match whose internal values are used outside it isn't one."""
    if example_inputs is not None:
        tries: Iterable[Sequence[Any]] = [example_inputs]
    else:
        n = sum(
            1
            for q in inspect.signature(pattern).parameters.values()
            if q.default is q.empty
        )
        tries = _candidates(gm, n)
    found: list[tuple[Any, _Pattern, dict[str, Any]]] = []
    tried = set()
    for examples in tries:
        try:
            structure = _trace(pattern, examples)
            structural = _matches(gm, structure, ignore_literals=True)
        except Exception:
            if example_inputs is not None:
                raise
            continue
        for m in structural:
            constants = _constants(pattern, structure, m)
            if constants is None:
                continue
            key = (tuple(m.placeholder_nodes), tuple(sorted(constants.items())))
            if key in tried:
                continue
            tried.add(key)
            try:
                exact = _trace(pattern, m.placeholder_nodes, constants)
                found.extend(
                    (e, exact, constants)
                    for e in _matches(gm, exact, ignore_literals=False)
                )
            except Exception:
                continue
    out, taken = [], set()
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    for m, p, constants in found:
        nodes = [v for k, v in m.nodes_map.items() if k.op == "call_function"]
        if taken.intersection(nodes):
            continue
        taken.update(nodes)
        named = {k: m.nodes_map[v] for k, v in p.named.items() if v in m.nodes_map}
        out.append(
            Match(
                gm,
                list(m.placeholder_nodes),
                list(m.returning_nodes),
                sorted(nodes, key=order.__getitem__),
                named,
                constants,
            )
        )
    return out


def lower_to(
    gm: torch.fx.GraphModule,
    fn: Callable | None = None,
    *,
    bind: Callable | None = None,
) -> torch.fx.GraphModule:
    """A graph with ``gm``'s inputs whose body is one call, ``fn(*inputs)``,
    returning its outputs: how a pass that compiles the block (to a callable)
    returns a graph.

    What ``fn`` returns is taken for the block's values, not for where they
    are: a region hands out a result that the program has in memory of its
    own as a copy of what ``fn`` returned, made on every call, so ``fn`` may
    return memory it writes again (a CUDA graph's), and what it returns in
    the place of a view of an input must be in that input's storage (see
    torch/_rust_inductor/results.py).

    With ``bind`` in the place of ``fn``, the lowering takes the block's
    constants (its weights: the inputs whose type ``is_const``, in order)
    once and is called without them: ``bind(constants)`` returns the callable
    of the other inputs. The VM calls ``bind`` when a region starts to use
    the lowering, and again before a call at which a constant's memory is not
    where it was (``param.data = ...``). Between two binds the constants are
    the same tensors at the same addresses with the same shapes and dtypes,
    so the callable may read them where they are (a CUDA graph) without
    looking; a weight written in place stays where it is, and causes no new
    bind. A parameter bound to another tensor, or one whose shape or dtype
    changed, makes the VM trace the block again.

    A run ahead. The callable ``bind`` returns may also have two methods,
    for a region whose function checks nothing of a call but its tensors:
    ``ahead(*inputs)``, called behind those checks and in front of the
    comparison of what the region's trace read, returns ``(recording,
    handed)``: what ``torch._rust._region_ahead_recorded(graph, undo,
    check, device)`` returned for the ``torch.cuda.CUDAGraph`` of one replay
    that is all a call with these inputs comes to on the device, the one of
    a replay that puts back every byte the first writes outside memory of
    its own (None: there is none) and one that is launched behind a launch
    that is kept (None: none); or a str, "no launch ahead: why", for a call
    that is to run as ever. The VM launches the recording, on the stream
    the thread is on, where the data of every constant is where ``bind``
    found it, compares meanwhile (no Python code runs between the launch
    and the verdict, and no other Python thread; a thread of the program
    that is inside a tensor operator at that moment can read the launch's
    bytes before they are put back), and either calls ``kept(handed)`` for
    the results, in the place of the callable, or launches the undo and
    treats the call as one its checks turned away: the replay runs before
    anything else of the call is known to be as traced (another shape or
    class of a constant in the same memory, another state of the program),
    and is not to stop the device on what it reads then. The recording is
    the lowering's word: the engine launches what it is handed and cannot
    tell a recording of another region or of other constants from this
    call's, so ``ahead`` hands over one that was recorded for this region
    on the constants ``bind`` was given, with its graphs as they were
    recorded. What ``ahead`` raises, and an answer that is neither of the
    two, that names no recording the engine was given or that comes
    without a callable ``kept``, is a call not launched ahead and is raised
    nowhere, and so is a launch the device refuses (a recording whose
    graphs were reset): its error is taken off the thread; where ``kept``
    raises or returns None, the launch is taken back and the callable is
    called as for a call not launched ahead
    (``torch._rust._region_ahead_back(recording)`` puts back the launch of
    ``recording`` that was kept on this thread, once, while the region's
    function runs; anywhere else it puts nothing back and returns False);
    what ``ahead`` enqueued before it returned must be harmless without the
    replay.
    ``torch.vm.regions`` counts, per region, the launches kept, those taken
    back and the calls not launched ahead by their reason (``ahead``).
    ``torch.vm.library.one_cuda_graph`` with ``ahead=True`` is such a
    lowering, and says what it cannot prove."""
    if (fn is None) == (bind is None):
        raise TypeError("lower_to takes a callable, or bind=")
    names = [p.name for p in gm.graph.find_nodes(op="placeholder")]
    if fn is None:
        consts = set(gm.meta.get("vm_const_inputs", ()))
        at = [i for i, name in enumerate(names) if name in consts]
        # Exactly one of fn and bind is given.
        make: Any = bind
        fn = BoundLowering(make, at, len(names))
    g = torch.fx.Graph()
    phs = [g.placeholder(p.name) for p in gm.graph.find_nodes(op="placeholder")]
    for new, old in zip(phs, gm.graph.find_nodes(op="placeholder")):
        new.meta = dict(old.meta)
    if not hasattr(fn, "__name__"):
        # FX names a call by its target's __name__.
        target = fn

        def fn(*args):
            return target(*args)

    call = g.call_function(fn, tuple(phs))
    g.output(call)
    out = torch.fx.GraphModule(torch.nn.Module(), g)
    out.meta.update(gm.meta)
    return out


def copy_graph_module(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """A copy of gm with its own graph that keeps the Dynamo metadata AOT
    Autograd reads static inputs from (see passes.static_parameters): graph
    deepcopy keeps node meta, not node attributes."""
    out = torch.fx.GraphModule(gm, copy.deepcopy(gm.graph))
    if hasattr(gm, "_param_name_to_source"):
        out._param_name_to_source = gm._param_name_to_source
    for a, b in zip(gm.graph.nodes, out.graph.nodes):
        if hasattr(a, "_dynamo_source"):
            b._dynamo_source = a._dynamo_source
    return out


def below_autocast(gm: torch.fx.GraphModule) -> torch.fx.GraphModule:
    """``gm`` for a compiler that traces it again in the caller's state (AOT
    Autograd, and Inductor through it). A region's graph holds what ran below
    autocast, so traced with autocast on its operators would be treated a
    second time. With autocast on, this gives a graph of one call that runs
    ``gm`` with it off: the compiler traces the operators as they are, still
    sees that autocast is on, and so keeps turning it off around what it
    compiled, the backward included."""
    from torch._rust_inductor import autocast_on

    autocast = autocast_on()
    if not autocast.raw_repr():
        return gm
    run = gm.forward

    def below(*inputs):
        with torch._C._ExcludeDispatchKeyGuard(autocast):
            return run(*inputs)

    out = lower_to(gm, below)
    # The outputs one by one, as gm gives them: AOT Autograd reads how many
    # there are off the graph.
    (output,) = out.graph.find_nodes(op="output")
    results = next(iter(gm.graph.find_nodes(op="output"))).args[0]
    if isinstance(results, (list, tuple)):
        with out.graph.inserting_before(output):
            items = [
                out.graph.call_function(operator.getitem, (output.args[0], k))
                for k in range(len(results))
            ]
        output.args = (tuple(items) if isinstance(results, tuple) else items,)
        out.recompile()
    # As copy_graph_module: what AOT Autograd reads static inputs from.
    if hasattr(gm, "_param_name_to_source"):
        out._param_name_to_source = gm._param_name_to_source
    for a, b in zip(
        gm.graph.find_nodes(op="placeholder"), out.graph.find_nodes(op="placeholder")
    ):
        if hasattr(a, "_dynamo_source"):
            b._dynamo_source = a._dynamo_source
    return out


def specialize_floats(
    gm: torch.fx.GraphModule, inputs: list[Any]
) -> torch.fx.GraphModule:
    """``gm`` with each float input (a Python float among ``inputs``)
    replaced by its value, the Python arithmetic on it folded, and a
    ``vm.Value`` guard on it: so the result runs only on calls with these
    values. For compilers that bake floats in (Inductor, AOT Autograd); a
    float that changes between calls then runs the version below."""
    from torch.vm._guards import guard, Value

    phs = list(gm.graph.find_nodes(op="placeholder"))
    values = {ph: x for ph, x in zip(phs, inputs) if isinstance(x, float)}
    if not values:
        return gm
    gm = copy_graph_module(gm)
    phs = list(gm.graph.find_nodes(op="placeholder"))
    known: dict[torch.fx.Node, Any] = {
        ph: x for ph, x in zip(phs, inputs) if isinstance(x, float)
    }
    folding = {
        v for k, v in vars(operator).items() if not k.startswith("_") and callable(v)
    }
    for node in list(gm.graph.nodes):
        if node.op == "placeholder":
            continue
        node.args = torch.fx.node.map_arg(node.args, lambda n: known.get(n, n))
        node.kwargs = torch.fx.node.map_arg(node.kwargs, lambda n: known.get(n, n))
        if (
            node.op == "call_function"
            and node.target in folding
            and not node.all_input_nodes
        ):
            known[node] = node.target(*node.args, **node.kwargs)
    for node in reversed(list(gm.graph.nodes)):
        if node in known and node.op != "placeholder" and not node.users:
            gm.graph.erase_node(node)
    for ph in phs:
        if ph in known:
            guard(gm, ph, Value(known[ph]))
    gm.recompile()
    return gm


def direct(gm: torch.fx.GraphModule) -> Callable | None:
    """``fn`` if ``gm`` is just a call ``fn(*inputs)`` (from lower_to)."""
    nodes = list(gm.graph.nodes)
    phs = [n for n in nodes if n.op == "placeholder"]
    rest = nodes[len(phs) :]
    if (
        len(rest) == 2
        and rest[0].op == "call_function"
        and list(rest[0].args) == phs
        and not rest[0].kwargs
        and rest[1].op == "output"
        and rest[1].args[0] is rest[0]
    ):
        return rest[0].target
    return None


def _held(gm: torch.fx.GraphModule, target: str) -> Any:
    """What ``gm`` holds under a node's target (a dotted path)."""
    held: Any = gm
    for name in target.split("."):
        held = getattr(held, name)
    return held


# What a node's argument spells out: two of one class that read the same
# are one argument (the text tells `0.0` from `-0.0`, and a NaN is a NaN).
_SPELLED = frozenset(
    (int, float, bool, str, complex, bytes, type(None), type(Ellipsis))
)


def unchanged(gm: torch.fx.GraphModule, traced: torch.fx.GraphModule) -> bool:
    """Whether ``gm``'s graph is the graph ``traced``, node for node: as
    many nodes, in the same order, each of the kind of the node in its
    place, with the same target and the same arguments. Only then is
    running ``gm``'s graph running the program's operators as the traced
    call ran them, so that each result is made where the program's own run
    makes it. ``traced``: the graph a region's first block pass is given
    (the trace's, with its tensor constants as inputs, and without the
    reads of values that run in a prologue). The same target, by kind:

    - ``placeholder``, ``output``, ``call_method``: the same name;
    - ``call_function``: the very function or operator;
    - ``get_attr``, ``call_module``: the very object the graph holds (a
      ``torch.Generator`` it draws from), under whatever name;
    - any other kind: no.

    The same arguments, positional and by keyword: a node where ``traced``
    has the node in its place; a list or a dict (with the same keys in the
    same order), item for item, and so a tuple or a slice of the same
    class; a number, a string, None or ``...`` of the same class that reads
    the same; a ``torch.device`` that is equal; anything else, the very
    object. What a node records beside these (``meta``) is no part of what
    runs.

    Any other graph is a pass's own, whatever its nodes are: an operator
    in another's place (``aten.alias`` for ``aten.clone``), a node dropped
    (``x * 1``), a node more, another order, hands a result out where the
    program's is not (see _pipeline.Pipeline)."""
    nodes, theirs = list(gm.graph.nodes), list(traced.graph.nodes)
    if len(nodes) != len(theirs):
        return False
    twin: dict[torch.fx.Node, torch.fx.Node] = {}

    def same(x: Any, y: Any) -> bool:
        if isinstance(x, torch.fx.Node):
            return twin.get(x) is y
        # torch.fx keeps the lists and dicts of a node in classes of its own.
        if isinstance(x, list):
            return isinstance(y, list) and len(x) == len(y) and all(map(same, x, y))
        if isinstance(x, dict):
            keys = isinstance(y, dict) and list(x) == list(y)
            return keys and all(same(x[k], y[k]) for k in x)
        if type(x) is not type(y):
            return False
        if isinstance(x, tuple):
            return len(x) == len(y) and all(map(same, x, y))
        if type(x) is slice:
            return all(
                same(getattr(x, at), getattr(y, at)) for at in ("start", "stop", "step")
            )
        if type(x) in _SPELLED:
            return repr(x) == repr(y)
        if type(x) is torch.device:
            return x == y
        return x is y

    for node, other in zip(nodes, theirs):
        if node.op != other.op:
            return False
        if node.op in ("placeholder", "output", "call_method"):
            known = node.target == other.target
        elif node.op == "call_function":
            known = node.target is other.target
        elif node.op in ("get_attr", "call_module"):
            try:
                known = _held(gm, node.target) is _held(traced, other.target)
            except AttributeError:
                known = False
        else:
            known = False
        if not (
            known and same(node.args, other.args) and same(node.kwargs, other.kwargs)
        ):
            return False
        twin[node] = other
    return True


def runs_its_graph(gm: torch.fx.GraphModule, run: Callable) -> bool:
    """Whether calling ``run`` is running the code torch.fx generates for
    ``gm``'s graph as it is now, and nothing else: ``run`` is ``gm``'s bound
    ``forward`` (not one set on the instance), its function is one torch.fx
    compiled (torch.fx keeps every source it compiles under the code's file
    name) from the source the graph generates now (a graph edited without
    ``recompile`` runs older code), and each name of that source is bound,
    in the function's globals, to the object the graph has for it. Anything
    else is a callable of the pass's own: a lowering. (So is every module
    while torch.fx's ``enrich_profiler_metadata`` is on, which changes the
    source it compiles.)"""
    from torch.fx.graph_module import _loader

    forward = getattr(run, "__func__", None)
    if (
        getattr(run, "__self__", None) is not gm
        or not isinstance(forward, types.FunctionType)
        or forward is not vars(type(gm)).get("forward")
    ):
        return False
    code = gm.graph.python_code(root_module="self")
    if getattr(gm, "_code", None) != code.src:
        return False
    if _loader.get_source(forward.__code__.co_filename) != code.src:
        return False
    bound = forward.__globals__
    return all(
        bound.get(name) is obj or type(obj) is str and bound.get(name) == obj
        for name, obj in code.globals.items()
    )


def run_of(
    gm: torch.fx.GraphModule, traced: torch.fx.GraphModule
) -> tuple[Callable, bool]:
    """What a region calls for ``gm``, a version of the graph ``traced``,
    and whether that is the program's operators running as the traced call
    ran them (so its results are where they made them): ``gm``'s graph is
    ``traced``, node for node (unchanged), and the callable is the one
    function a graph of ``lower_to``'s form calls (direct), else
    ``gm.forward``, which is the code of that graph and nothing else
    (runs_its_graph)."""
    as_traced = unchanged(gm, traced)
    run = direct(gm)
    if run is None:
        run = gm.forward
        as_traced = as_traced and runs_its_graph(gm, run)
    return run, as_traced


def data_reads(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """The nodes of ``gm`` that read a tensor's ``.data``, as a region's
    trace records the read: ``getattr(t, "data")``. What the read gives is
    over the memory of ``t`` and counts its own versions: an in-place
    operator on it writes to ``t`` and leaves ``t._version`` as it is, and
    a tensor autograd saved of it stays valid when ``t`` is written. The
    operator a lowering has for the read, ``aten.detach``, counts the
    versions of ``t`` (a backward over what was saved then raises where
    eager computes the gradient). So a graph with such a node runs as
    traced, and is not given to block passes (see _pipeline.Pipeline)."""
    return [
        n
        for n in gm.graph.find_nodes(op="call_function", target=getattr)
        if len(n.args) == 2 and n.args[1] == "data"
    ]


@dataclasses.dataclass
class Segment:
    """A run of a graph's nodes between split points."""

    gm: torch.fx.GraphModule
    nodes: list[torch.fx.Node]
    inputs: list[torch.fx.Node]
    outputs: list[torch.fx.Node]

    def as_callable(self) -> torch.fx.GraphModule:
        """The segment as a graph from its inputs to its outputs (as a tuple)."""
        g = torch.fx.Graph()
        env: dict[torch.fx.Node, torch.fx.Node] = {}
        for x in self.inputs:
            env[x] = g.placeholder(x.name)
            env[x].meta = dict(x.meta)
        for n in self.nodes:
            env[n] = g.node_copy(n, env.__getitem__)
        g.output(tuple(env[o] for o in self.outputs))
        return torch.fx.GraphModule(self.gm, g)

    def static_inputs(self) -> set[int]:
        """Indices among ``inputs`` of the block's weights (same tensor on
        every call)."""
        consts = set(self.gm.meta.get("vm_const_inputs", ()))
        return {
            i
            for i, x in enumerate(self.inputs)
            if x.op == "placeholder" and x.name in consts
        }


def segments(gm: torch.fx.GraphModule, split_at: Iterable[Any] = ()) -> list[Segment]:
    """The graph's compute, split at nodes whose target is in ``split_at``
    (those nodes are in no segment)."""
    split = set(split_at)
    runs: list[list[torch.fx.Node]] = [[]]
    for n in gm.graph.nodes:
        if n.op != "call_function":
            continue
        if n.target in split:
            runs.append([])
        else:
            runs[-1].append(n)
    out = []
    for run in runs:
        if not run:
            continue
        inside = set(run)
        inputs: dict[torch.fx.Node, None] = {}
        for n in run:
            for a in n.all_input_nodes:
                if a not in inside:
                    inputs.setdefault(a)
        outputs = [n for n in run if any(u not in inside for u in n.users)]
        out.append(Segment(gm, run, list(inputs), outputs))
    return out


def replace_segment(
    gm: torch.fx.GraphModule, seg: Segment, fn: Callable
) -> torch.fx.Node:
    """Replaces the segment's nodes with ``fn(*seg.inputs)``, which returns its
    outputs as a sequence."""
    g = gm.graph
    with g.inserting_after(seg.nodes[-1]):
        call = g.call_function(fn, tuple(seg.inputs))
    last = call
    for k, out in enumerate(seg.outputs):
        with g.inserting_after(last):
            last = g.call_function(operator.getitem, (call, k))
        out.replace_all_uses_with(last)
    for n in reversed(seg.nodes):
        g.erase_node(n)
    g.lint()
    gm.recompile()
    return call


def run_until(gm: torch.fx.GraphModule, node: torch.fx.Node) -> Any:
    """``node``'s value in the traced run, computed by running the graph's
    operators again up to it, on the traced run's inputs.

    Those inputs are the program's tensors, after the traced run: nothing
    that writes to one of them, reads one in front of the graph's last
    write to it or draws numbers is run again (_Again), and a ``node``
    whose value needs such an operator, or whose tensor the graph writes
    to behind it, has no value here: ValueError, which says what stands in
    the way.

    The value is computed from the traced run's inputs, the region's weights
    among them. In a region that has weights, asking for it therefore makes
    what the pass list returns the output for these weights only: regions
    with the same graph and other weights (the layers of one class) no
    longer share it, and the pass list runs once for each of them."""
    inputs = raw(gm)
    if not inputs:
        raise ValueError(
            "run_until needs the graph the VM gave the pass, while the pass runs (it carries the traced run's inputs until the passes are done)"
        )
    examples = gm.meta.get("vm_example_inputs")
    if isinstance(examples, Examples):
        examples.weights_read()
    again = _Again(gm, inputs)
    if node in again.at and again.stale(node) is not None:
        raise ValueError(f"run_until cannot give {node}'s value: {again.stale(node)}")
    result: dict[str, Any] = {}

    class Until(torch.fx.Interpreter):
        def run_node(self, n):
            if n in again.left:
                v = None
            elif n in again.same:
                v = self.env[again.same[n]]
            else:
                v = super().run_node(n)
            if n is node:
                result["v"] = v
                raise StopIteration
            return v

    try:
        with torch.no_grad():
            Until(gm).run(*inputs)
    except StopIteration:
        return result["v"]
    raise ValueError(f"{node} isn't in this graph")


def effect(fn: Callable) -> Callable:
    """An opaque call as a graph node, ordered by the tensors it writes. Not
    implemented yet. (A call that ``cfg.merge_across`` keeps is a node of
    its region's graph without it.)"""
    raise NotImplementedError("vm.effect isn't implemented yet")


# Joint graphs (what passes between vm.passes.Autograd and Partition see):
# forward inputs are primals_*, the backward's incoming gradients tangents_*.


def _backward(gm: torch.fx.GraphModule) -> set[torch.fx.Node]:
    bw: set[torch.fx.Node] = set()
    for n in gm.graph.nodes:
        if (n.op == "placeholder" and n.name.startswith("tangents")) or any(
            a in bw for a in n.all_input_nodes
        ):
            bw.add(n)
    return bw


def forward_values_used_in_backward(gm: torch.fx.GraphModule) -> list[torch.fx.Node]:
    """The forward's values the backward reads: what Partition would save
    (or recompute)."""
    bw = _backward(gm)
    return [
        n
        for n in gm.graph.nodes
        if n not in bw
        and n.op == "call_function"
        and any(u in bw and u.op != "output" for u in n.users)
    ]


def last_forward_user(gm: torch.fx.GraphModule, node: torch.fx.Node) -> torch.fx.Node:
    bw = _backward(gm)
    return max(
        (u for u in node.users if u not in bw and u.op != "output"),
        key=list(gm.graph.nodes).index,
        default=node,
    )


def first_backward_user(gm: torch.fx.GraphModule, node: torch.fx.Node) -> torch.fx.Node:
    bw = _backward(gm)
    return min(
        (u for u in node.users if u in bw and u.op != "output"),
        key=list(gm.graph.nodes).index,
    )


def replace_backward_uses(
    gm: torch.fx.GraphModule, old: torch.fx.Node, new: torch.fx.Node
) -> None:
    bw = _backward(gm)
    for u in list(old.users):
        if u in bw and u is not new and u.op != "output":
            u.replace_input_with(old, new)


def mark_recompute(gm: torch.fx.GraphModule, node: torch.fx.Node) -> None:
    """Has Partition recompute ``node`` in the backward rather than save it."""
    from torch.utils.checkpoint import CheckpointPolicy

    node.meta["recompute"] = CheckpointPolicy.MUST_RECOMPUTE
    node.meta.setdefault("ac_graph_id", 0)


class async_ops:
    """Ops whose results are in flight until another op completes them
    (metadata for cfg passes; the VM doesn't check it yet)."""

    registered: dict[Any, Any] = {}

    @staticmethod
    def register(start: Any, *, completes_with: Any) -> None:
        async_ops.registered[start] = completes_with


# Kernel swaps that are checked against the ops they replace.


# The stand-ins swap put into graphs (each is a global of this module).
_stand_ins: list[Callable] = []


class Mismatch(RuntimeError):
    """A kernel gave something else than the ops it replaced."""


def _overload(node: torch.fx.Node) -> torch._ops.OpOverload:
    """The operator ``node`` calls."""
    if not isinstance(node.target, torch._ops.OpOverload):
        raise TypeError(f"{node} doesn't call an operator")
    return node.target


def _operator(node: torch.fx.Node) -> str:
    """``aten::mul.Tensor`` for a node calling ``torch.ops.aten.mul.Tensor``."""
    schema = _overload(node)._schema
    return (
        f"{schema.name}.{schema.overload_name}" if schema.overload_name else schema.name
    )


def _same_operator(wanted: str, found: str) -> bool:
    """Whether ``wanted`` (``aten::mul.Tensor``, ``mul.Tensor`` or ``mul``)
    names the operator ``found``."""
    full = found.split("::", 1)[-1]
    return wanted.split("::", 1)[-1] in (full, full.split(".", 1)[0])


# The arguments by which a call says that it does not train: with the
# constant False for one of them a normalization leaves its running
# statistics as they are, and a dropout draws nothing.
_TRAINS = ("train", "training", "use_input_stats")
# The operators whose result is a view of their first argument whatever
# they are handed: they read no element of it. (Not ``reshape``,
# ``contiguous`` or ``flatten``, which copy where they must, and not the
# overload ``narrow.Tensor``, which reads its start out of a tensor.)
_VIEWS = frozenset(
    {
        "alias",
        "chunk",
        "detach",
        "diagonal",
        "expand",
        "expand_as",
        "movedim",
        "narrow",
        "permute",
        "select",
        "slice",
        "split",
        "split_with_sizes",
        "squeeze",
        "t",
        "transpose",
        "unbind",
        "unflatten",
        "unsqueeze",
        "view",
        "view_as",
    }
)
# The operators whose result is in their argument's storage though their
# schema marks no alias (the views that autograd is not told of).
_UNMARKED_VIEWS = frozenset(
    {"_unsafe_view", "unsafe_chunk", "unsafe_split", "unsafe_split_with_sizes"}
)


def _passed(n: torch.fx.Node) -> dict[str, Any]:
    """What ``n`` passes to the operator it calls, by the names of the
    operator's arguments: the operator's default where it passes nothing."""
    arguments = n.target._schema.arguments
    passed = {a.name: a.default_value for a in arguments if a.has_default_value()}
    passed.update(zip((a.name for a in arguments), n.args))
    passed.update(n.kwargs)
    return passed


def _written_by(n: torch.fx.Node) -> list[torch.fx.Node]:
    """The arguments (those that are nodes) that the operator ``n`` calls
    may write: the ones its schema marks as written, and the running
    statistics of a normalization, which no schema marks (stays.UNDECLARED),
    unless the call passes the constant False for one of _TRAINS. None for
    a node that calls no operator."""
    from torch._rust_inductor import stays

    schema = getattr(n.target, "_schema", None) if n.op == "call_function" else None
    if schema is None:
        return []
    passed = _passed(n)
    statistics = schema.name.partition("::")[2] in stays.UNDECLARED and not any(
        passed.get(name) is False for name in _TRAINS
    )
    return [
        y
        for a in schema.arguments
        if (a.alias_info is not None and a.alias_info.is_write)
        or (statistics and a.name in stays.STATISTICS)
        for y in pytree.tree_leaves(passed.get(a.name))
        if isinstance(y, torch.fx.Node)
    ]


def _draws(n: torch.fx.Node) -> bool:
    """Whether the operator ``n`` calls may draw numbers: it is tagged so,
    unless the call says that it does not: the constant False for one of
    _TRAINS (a dropout of a module in eval mode), or the number 0 for
    ``dropout_p`` (an attention without dropout)."""
    op = n.target if n.op == "call_function" else None
    if (
        not isinstance(op, torch._ops.OpOverload)
        or torch.Tag.nondeterministic_seeded not in op.tags
    ):
        return False
    passed = _passed(n)
    if any(passed.get(name) is False for name in _TRAINS):
        return False
    p = passed.get("dropout_p")
    return not (type(p) in (int, float) and p == 0)


def _only_views(n: torch.fx.Node) -> bool:
    """Whether ``n`` reads no element of the tensors it is handed: one of
    _VIEWS, or the taking of one result of a node that has several."""
    if n.op != "call_function":
        return False
    schema = getattr(n.target, "_schema", None)
    if schema is None:
        return n.target is operator.getitem
    space, _, name = schema.name.partition("::")
    if (name, schema.overload_name) == ("narrow", "Tensor"):
        return False
    return space == "aten" and name in _VIEWS


def _recorded(n: torch.fx.Node) -> list[int] | None:
    """The storages of the tensors in the value recorded for ``n``
    (``meta["val"]``), by address; None where none is recorded, or one that
    has no storage."""
    if "val" not in n.meta:
        return None
    try:
        return [
            v.untyped_storage()._cdata
            for v in pytree.tree_leaves(n.meta["val"])
            if isinstance(v, torch.Tensor)
        ]
    except RuntimeError:
        return None


def _memory(
    gm: torch.fx.GraphModule, inputs: list[Any]
) -> tuple[dict[torch.fx.Node, torch.fx.Node], set[torch.fx.Node]]:
    """For each node of ``gm`` a key that two nodes have in common if their
    tensors may be over one memory, and the nodes of which the memory is
    not known. Two nodes share a key where

    - the tracer's _same_memory says so: the operators' schemas (a result
      marked as an alias of an argument), a call of anything that is no
      operator, and the placeholders whose tensors in ``inputs`` are in one
      storage;
    - their recorded values are in one storage. A traced graph has a value
      for every node: the graph is run once on tensors without data, made
      like its inputs and constants, and each operator's own code decides
      there, as in the traced run, whether its result is in new memory or
      in an argument's;
    - one is an item taken out of the other, or one of _UNMARKED_VIEWS
      made of the other;
    - one has no recorded value and takes the other: what such a node
      returns is taken to be over everything it is handed. Those nodes are
      the second result, with the items taken out of them; and every call
      is one of them where a placeholder or constant that holds a tensor
      has no recorded value to hold the others' against.

    So a node is over memory the graph made only where the graph records
    it: its value is in a storage that no placeholder's and no constant's
    value is in, and no schema, name or item joins it to one."""
    from torch._rust_inductor import _same_memory

    by_schema, _ = _same_memory(gm, inputs)
    key: dict[torch.fx.Node, torch.fx.Node] = {}

    def find(n: torch.fx.Node) -> torch.fx.Node:
        while key.setdefault(n, n) is not n:
            key[n] = n = key[key[n]]
        return n

    held = [n for n in gm.graph.nodes if n.op in ("placeholder", "get_attr")]
    tensors = dict(zip(gm.graph.find_nodes(op="placeholder"), inputs))
    recorded = all(
        _recorded(n)
        for n in held
        if isinstance(
            tensors.get(n) if n.op == "placeholder" else _held(gm, n.target),
            torch.Tensor,
        )
    )
    first_in: dict[int, torch.fx.Node] = {}
    unknown: set[torch.fx.Node] = set()
    for n in gm.graph.nodes:
        key[find(n)] = find(by_schema[n])
        storages = _recorded(n) if recorded else None
        for storage in storages or ():
            key[find(n)] = find(first_in.setdefault(storage, n))
        if n.op in ("placeholder", "get_attr", "output"):
            continue
        item = n.op == "call_function" and n.target is operator.getitem
        if storages is None or (item and not unknown.isdisjoint(n.all_input_nodes)):
            unknown.add(n)
        elif not item:
            schema = getattr(n.target, "_schema", None)
            if schema is None or schema.name.partition("::")[2] not in _UNMARKED_VIEWS:
                continue
        for a in n.all_input_nodes:
            key[find(n)] = find(a)
    return {n: find(n) for n in gm.graph.nodes}, unknown


class _Again:
    """What a check may compute a second time of ``gm``'s graph.

    A check (swap_checked, run_until, the pipeline's verify) runs operators
    of the graph again on the traced run's inputs. Those are the program's
    own tensors, as the traced run left them: what the run wrote is in
    them, and what it drew is drawn. So a check

    - runs no node that writes to memory the graph did not make (an
      argument written in place, a module's buffer, an ``out=``, a view of
      an input, the running statistics of a normalization that trains:
      _written_by): the program would see the write a second time. Where
      such a node hands back the tensor it wrote (``x.add_(1)``, an
      ``out=``), its value is that tensor (``same``); where it does not (a
      normalization), it has no value here;
    - runs no node that draws numbers (_draws): the generator would be
      drawn from twice;
    - runs no node that reads such memory in front of the graph's last
      write to it: the write is in the tensor by now, so the node would
      not read what the traced run read. A node behind the last write
      reads what the run read, and is run; so is one of _only_views
      wherever it stands (it reads no element);
    - runs no node that takes the value of a node without one.

    ``left``: the nodes without a value, each with why (said of the value:
    "it ..."). ``stale(n, reader)``: why the tensor of ``n`` does not hold
    now what ``reader`` read of it in the traced run (``n`` held when it
    was made, without a reader), or None.

    Which nodes are over one memory, and which memory the graph made, goes
    by what the graph records of its run and not by the operators' schemas
    alone (_memory): a node is over memory of the graph's own only where
    its recorded value is in a storage that no input's and no constant's
    value is in; ``torch.unsafe_chunk`` hands back its argument's memory
    and no schema says so. A node without a recorded value is taken to be
    over what it is handed, and whether that is so is not known: a write
    through it to what may be an input is not made again, and no read of
    that memory is run, in front of the write or behind it. The last write
    to a memory is the last node that may write to any of it: what errs,
    errs towards not running. The order of the graph's nodes is taken for
    the order the traced run made its reads and writes in.

    A write that hands back the tensor it wrote has that tensor for its
    value whatever else it takes (``buf.copy_(f(buf))``: ``f(buf)`` read
    the buffer in front of the write and has no value; the buffer has what
    the run wrote), so what reads it behind the write is run.

    A node that calls no operator (a kernel, a callable a pass put in) is
    taken to draw nothing and to write to nothing but what it made: the
    passes here put none in the place of an operator that does either
    (swap, swap_checked). Not so a call that a cfg pass merged into the
    region to be made as it is (``Cfg.merge_across``): what it does, it
    would do again, and it has no value here. A graph that is one call of a
    pass's callable (lower_to) has no node with a value: what that call
    writes is its own."""

    def __init__(self, gm: torch.fx.GraphModule, inputs: list[Any]) -> None:
        from torch._rust_inductor import _Effect

        nodes = [n for n in gm.graph.nodes if n.op != "output"]
        self.left: dict[torch.fx.Node, str] = {}
        self.same: dict[torch.fx.Node, torch.fx.Node] = {}
        # Per memory the graph did not make and writes: where its last
        # write stands among the nodes (behind every node where the write
        # is through a tensor whose memory is not known), and why a read
        # in front of it is not run.
        self.last: dict[torch.fx.Node, tuple[int, str]] = {}
        self.at = {n: i for i, n in enumerate(nodes)}
        if direct(gm) is not None:
            self.memory = {n: n for n in nodes}
            self.left = dict.fromkeys(
                nodes,
                "a pass in front lowered the graph to one call, and what that call writes when it is made again is not known",
            )
            return
        self.memory, unknown = _memory(gm, inputs)
        theirs: dict[torch.fx.Node, str] = {}
        for n in nodes:
            if n.op in ("placeholder", "get_attr"):
                theirs.setdefault(self.memory[n], n.name)
        writes: dict[torch.fx.Node, list[torch.fx.Node]] = {}
        unsure: dict[torch.fx.Node, str] = {}
        for n in nodes:
            for a in _written_by(n):
                key = self.memory[a]
                if key not in theirs:
                    continue
                writes.setdefault(n, []).append(a)
                name = theirs[key]
                if a in unknown:
                    unsure[n] = (
                        f"it depends on memory the graph writes in place through {a.name}, of which no value is recorded: whether that is the input {name}, with the traced run's write in it by now, is not known"
                    )
                    self.last[key] = (len(nodes), unsure[n])
                elif self.last.get(key, (0, ""))[0] < len(nodes):
                    self.last[key] = (
                        self.at[n],
                        f"it depends on what the input {name} held before the graph wrote to it in place: the traced run's write is in {name} by now",
                    )
        for n in nodes:
            if n.op in ("placeholder", "get_attr"):
                continue
            behind = next((a for a in n.all_input_nodes if a in self.left), None)
            wrote = writes.get(n, [])
            returns = n.target._schema.returns if wrote else []
            if _draws(n):
                self.left[n] = (
                    "it depends on numbers the graph draws: computing it again would draw them again"
                )
            elif isinstance(n.target, _Effect):
                self.left[n] = (
                    "it comes from a call that a pass merged into the region to be made as it is: computing it again would make the call again"
                )
            elif n in unsure:
                self.left[n] = unsure[n]
            elif (
                len(wrote) == 1
                and wrote[0] not in self.left
                and len(returns) == 1
                and returns[0].alias_info is not None
                and returns[0].alias_info.is_write
                and self.memory[n] is self.memory[wrote[0]]
            ):
                self.same[n] = wrote[0]
            elif behind is not None:
                self.left[n] = self.left[behind]
            elif wrote:
                name = theirs[self.memory[wrote[0]]]
                self.left[n] = (
                    f"it comes from an operator that writes to the input {name} in place: computing it again would write to {name} again"
                )
            elif not _only_views(n):
                early = next(
                    filter(None, (self.stale(a, n) for a in n.all_input_nodes)), None
                )
                if early is not None:
                    self.left[n] = early

    def stale(
        self, n: torch.fx.Node, reader: torch.fx.Node | None = None
    ) -> str | None:
        if n in self.left:
            return self.left[n]
        written = self.last.get(self.memory[n])
        if written is None:
            return None
        if reader is None and self.at[n] >= written[0]:
            return None
        if reader is not None and self.at[reader] > written[0]:
            return None
        return written[1]


def _writes_or_draws(node: torch.fx.Node) -> bool:
    op = _overload(node)
    return (
        op._schema.is_mutable
        or bool(_written_by(node))
        or torch.Tag.nondeterministic_seeded in op.tags
    )


def _differs(want: Any, have: Any, rtol: float, atol: float) -> str | None:
    """How ``have`` differs from ``want``, or None."""
    if isinstance(want, torch.Tensor):
        if not isinstance(have, torch.Tensor):
            return f"is a {type(have).__name__}, not a tensor"
        if have.shape != want.shape:
            return f"has shape {tuple(have.shape)}, not {tuple(want.shape)}"
        if have.dtype != want.dtype or have.device != want.device:
            return (
                f"is {have.dtype} on {have.device}, not {want.dtype} on {want.device}"
            )
        if not torch.allclose(
            have.detach(), want.detach(), rtol=rtol, atol=atol, equal_nan=True
        ):
            return f"differs by up to {(have.detach() - want.detach()).abs().max().item():.3g}"
        return None
    if type(want) is type(have) and want == have:
        return None
    return f"is {have!r}, not {want!r}"


# The tolerances of a checked kernel unless others are given.
SWAP_RTOL, SWAP_ATOL = 1e-4, 1e-6


class Notes(list):
    """What a pass says about a region while it runs on it (``note``): one
    list for every graph the pass makes of the one it was given."""

    def __deepcopy__(self, memo: dict[int, Any]) -> "Notes":
        return self


def note(gm: torch.fx.GraphModule, text: str) -> None:
    """A row about this region in ``torch.vm.explain``, said by the block
    pass that was given ``gm``: what it left as it was and why."""
    gm.meta.setdefault("vm_notes", Notes()).append(text)


def tolerance(dtype: torch.dtype) -> float:
    """How far a kernel's result may be from the operators it replaces,
    relative to the larger of the element and the largest magnitude of the
    result: 1e-4, or four units in the last place of ``dtype`` where that
    is more. The operators round after each of them and a fused kernel
    rounds once: in bfloat16 (8 bits) a convolution, a batch norm and an
    add are three roundings of half a unit each against one, and a
    cancellation between two of them leaves a result that is small beside
    what was rounded, hence the largest magnitude."""
    if not dtype.is_floating_point:
        return 0.0
    return max(SWAP_RTOL, 4 * torch.finfo(dtype).eps)


@dataclasses.dataclass
class Kernel:
    """A call a pass wants in the place of a run of a graph's nodes:
    ``target(*args)`` for the value of ``nodes[-1]``. ``args`` are nodes of
    the graph outside ``nodes``, lists of them and constants; nothing else
    may use the value of another of ``nodes``."""

    nodes: list[torch.fx.Node]
    target: Callable
    args: tuple[Any, ...]
    # How far its result may be from the nodes' (see swap_checked), where
    # the pass knows better than ``tolerance`` of the dtype.
    rtol: float | None = None


def _args_nodes(a: Any) -> list[torch.fx.Node]:
    if isinstance(a, torch.fx.Node):
        return [a]
    if isinstance(a, (list, tuple)):
        return [n for x in a for n in _args_nodes(x)]
    return []


def swap_checked(
    gm: torch.fx.GraphModule,
    kernels: Sequence[Kernel],
    *,
    rtol: float | None = None,
) -> list[torch.fx.Node | None]:
    """Puts each kernel in the place of its nodes where it gives what they
    gave, and leaves the nodes where it does not: for a block pass that
    swaps subgraphs for kernels of its own.

    The graph's operators run once more on the traced run's inputs. Where
    the last node of a kernel has its value, ``target(*args)`` is called on
    the values its ``args`` have in that run. A kernel that raises, gives
    another type, shape, dtype or device, or values further from the
    node's than the kernel's ``rtol`` (else ``rtol``, else ``tolerance`` of
    the value's dtype) times the larger of the element and the result's
    largest magnitude, is not put in: its nodes stay, and
    ``torch.vm.explain`` has a row naming the node and the reason. So is a
    kernel one of whose nodes is used outside them. Returns the new node of
    each kernel, None where the nodes stayed.

    The traced run's inputs are the program's own tensors, after that run.
    An operator that writes to one of them (an argument written in place,
    a module's buffer, an ``out=``, a view of an input, the running
    statistics of a normalization that trains), that reads one of them in
    front of the graph's last write to it, or that draws numbers is
    therefore not run again (_Again), and a kernel cannot be checked, and
    is not put in, with a row that says so, if it stands for such an
    operator, takes a value computed from one, or would read such a tensor
    in front of that write. A kernel behind the write (an attention that
    reads a cache the block has just written) is checked on what the
    traced run read there, and what the graph writes into a tensor it made
    itself is no obstacle. With no kernel to check nothing runs.

    The values are computed from the region's weights: as with
    ``run_until``, what the pass list returns is then the output for these
    weights only."""
    inputs = raw(gm)
    if not inputs:
        raise ValueError(
            "swap_checked needs the graph the VM gave the pass, while the pass runs (it carries the traced run's inputs until the passes are done)"
        )
    examples = gm.meta.get("vm_example_inputs")
    if isinstance(examples, Examples):
        examples.weights_read()
    again = _Again(gm, inputs)
    why: list[str | None] = [None] * len(kernels)
    needs: dict[torch.fx.Node, set[int]] = {}
    last: dict[torch.fx.Node, list[int]] = {}
    for i, k in enumerate(kernels):
        inside = set(k.nodes)
        if any(u not in inside for n in k.nodes[:-1] for u in n.users):
            why[i] = "a value inside the run it replaces is used elsewhere"
            continue
        reasons = [
            f"it would stand for {n.name}, which writes to an input in place: a check would write there again"
            for n in k.nodes
            if n in again.same
        ]
        reasons += [again.left.get(n) for n in k.nodes]
        # The kernel stands where its last node is, and reads there.
        reasons += [again.stale(a, k.nodes[-1]) for a in _args_nodes(k.args)]
        why[i] = next(filter(None, [*reasons, again.stale(k.nodes[-1])]), None)
        if why[i] is not None:
            continue
        for n in [*_args_nodes(k.args), k.nodes[-1]]:
            needs.setdefault(n, set()).add(i)
        last.setdefault(k.nodes[-1], []).append(i)
    held: dict[torch.fx.Node, Any] = {}

    def value(a: Any) -> Any:
        if isinstance(a, torch.fx.Node):
            return held[a]
        return type(a)(value(x) for x in a) if isinstance(a, (list, tuple)) else a

    def checked(i: int) -> str | None:
        k = kernels[i]
        want = held[k.nodes[-1]]
        try:
            have = k.target(*value(k.args))
        except Exception as e:
            return f"it raised {type(e).__name__}: {e}"
        r = rtol if k.rtol is None else k.rtol
        if r is None:
            r = tolerance(want.dtype) if isinstance(want, torch.Tensor) else 0.0
        top = want.detach().abs().max().item() if _numbers(want) else 0.0
        how = _differs(want, have, r, r * top)
        return None if how is None else f"its result {how}"

    class Run(torch.fx.Interpreter):
        def run_node(self, n: torch.fx.Node) -> Any:
            if n in again.left:
                return None
            # What a write in place hands back is the tensor it wrote.
            v = self.env[again.same[n]] if n in again.same else super().run_node(n)
            if n in needs:
                held[n] = v
            for i in last.get(n, ()):
                why[i] = checked(i)
                for a in [*_args_nodes(kernels[i].args), n]:
                    needs[a].discard(i)
                    if not needs[a]:
                        held.pop(a, None)
            return v

    from torch._rust_inductor import autocast_on

    if last:
        with torch.no_grad(), torch._C._ExcludeDispatchKeyGuard(autocast_on()):
            Run(gm).run(*inputs)
    return put(gm, kernels, why, rtol or SWAP_RTOL)


def put(
    gm: torch.fx.GraphModule,
    kernels: Sequence[Kernel],
    why: Sequence[str | None] | None = None,
    rtol: float = 0.0,
) -> list[torch.fx.Node | None]:
    """Puts each kernel in the place of its nodes and compares nothing:
    for whoever checks what the graph then computes (``swap_checked`` has,
    on the traced call; ``torch.vm.trial`` does, on later calls of the
    program). ``why``: per kernel, the reason it is left out, None for one
    that goes in; without it a kernel is left out only where a value
    inside the run it replaces is used elsewhere. A kernel that is left out
    has a row in ``torch.vm.explain``. ``rtol``: how far a kernel without an
    ``rtol`` of its own is recorded to be from its nodes (0: not at all).
    Returns the new node of each kernel, None where the nodes stayed."""
    out: list[torch.fx.Node | None] = []
    # An argument that an earlier kernel of the list stood in for is that
    # kernel's node by now.
    stands: dict[torch.fx.Node, torch.fx.Node] = {}
    for i, k in enumerate(kernels):
        name = getattr(k.target, "__name__", type(k.target).__name__)
        inside = set(k.nodes)
        reason = why[i] if why is not None else None
        if why is None and any(u not in inside for n in k.nodes[:-1] for u in n.users):
            reason = "a value inside the run it replaces is used elsewhere"
        if reason is not None:
            note(
                gm,
                f"{name} is not put in the place of {k.nodes[-1].name} ({len(k.nodes)} nodes from {k.nodes[0].name}), which run as traced: {reason}",
            )
            out.append(None)
            continue
        args = torch.fx.node.map_arg(k.args, lambda n: stands.get(n, n))
        with gm.graph.inserting_after(k.nodes[-1]):
            new = gm.graph.call_function(k.target, args)
        new.meta = dict(k.nodes[-1].meta)
        k.nodes[-1].replace_all_uses_with(new)
        stands[k.nodes[-1]] = new
        for n in reversed(k.nodes):
            gm.graph.erase_node(n)
        _replacements(gm).append((k.target, 0.0, k.rtol or rtol, "same"))
        out.append(new)
    if any(n is not None for n in out):
        gm.graph.lint()
        gm.recompile()
    return out


def _numbers(want: Any) -> bool:
    return isinstance(want, torch.Tensor) and want.numel() > 0 and not want.is_complex()


def _as_target(fn: Callable, name: str) -> Callable:
    """``fn`` as a graph node's target: a graph's code calls a function of a
    torch module by its qualified name, so it gets a name of its own here."""
    name = "".join(c for c in name if c.isalnum() or c == "_")
    fn.__name__ = fn.__qualname__ = f"{name}_{len(_stand_ins)}"
    _stand_ins.append(fn)
    globals()[fn.__name__] = fn
    return fn


def _segment_of(gm: torch.fx.GraphModule, nodes: list[torch.fx.Node]) -> Segment | None:
    """The calls ``nodes`` (consecutive) as a segment: what they take from
    outside, in the order they first use it, and what they give to what
    follows. None if nothing follows."""
    inside = set(nodes)
    inputs: dict[torch.fx.Node, None] = {}
    for n in nodes:
        for a in n.all_input_nodes:
            if a not in inside:
                inputs.setdefault(a)
    outputs = [n for n in nodes if any(u not in inside for u in n.users)]
    return Segment(gm, nodes, list(inputs), outputs) if outputs else None


def _checked(
    kernel: Callable,
    checks: int,
    rtol: float,
    atol: float,
    reference: torch.fx.GraphModule,
    n_outputs: int,
) -> Callable:
    """``kernel`` in place of the ops of ``reference`` (which give
    ``n_outputs`` values): for its first ``checks`` calls the ops run on the
    same inputs, and a kernel that gives something else raises Mismatch."""
    name = getattr(kernel, "__name__", type(kernel).__name__)
    state = {"left": checks, "calls": 0}

    def swapped(*values):
        state["calls"] += 1
        expected = None
        if state["left"] > 0:
            state["left"] -= 1
            # The replaced ops first: they get the inputs as the function had them.
            with torch.no_grad():
                expected = reference(*values)
        out = kernel(*values)
        found = (out,) if n_outputs == 1 else tuple(out)
        if len(found) != n_outputs:
            raise Mismatch(
                f"{name} gave {len(found)} values where the ops it replaced give {n_outputs}"
            )
        if expected is not None:
            for i, (want, have) in enumerate(zip(expected, found)):
                how = _differs(want, have, rtol, atol)
                if how is not None:
                    raise Mismatch(
                        f"{name}: result {i} {how} on call {state['calls']} (the ops it replaced were run on the same inputs)"
                    )
        return found

    return _as_target(swapped, f"swap_{name}")


def swap(
    ops: Iterable[str],
    kernel: Callable,
    *,
    check: bool | int = True,
    rtol: float = SWAP_RTOL,
    atol: float = SWAP_ATOL,
) -> Callable:
    """A block pass that replaces a run of ops by one call of ``kernel`` and
    checks the kernel against the ops it replaced.

    The pass looks in a region's graph for aten ops that are exactly ``ops``,
    in this order and with no other aten op between them, wherever the run
    comes from (one line or several functions). An op is named as the
    dispatcher names it (``"aten::mul.Tensor"``), or without its overload or
    namespace (``"mul"``), which matches every overload. A run with an op that
    writes to its inputs (a normalization that trains writes to its running
    statistics) or draws random numbers is left as it is, whatever ``check``
    is, with a row in ``torch.vm.explain`` that names the op: it cannot be
    run a second time for the check.

    ``kernel`` is called with the values the run takes from outside it, in the
    order the run first uses them, and returns what the run gives to what
    follows: one value, or a tuple in the order the ops compute them.

    ``check``: for the first calls of the region (8 with ``True``, or as many
    as given) the replaced ops run on the same inputs, and a kernel that gives
    another shape, dtype or device, or values that are not close (``rtol``,
    ``atol``), raises :class:`Mismatch` out of the call. ``False`` trusts the
    kernel.

    A graph with a kernel in it is the pass's own to run, as with
    ``lower_to``: the kernel may return memory it keeps, or its input, and
    the region hands out every result that the program has in memory of its
    own as a copy, made on every call (what a copy costs and does not keep:
    ``vm.passes.Inductor``). The kernel is taken to write to nothing that
    the ops it replaces do not write. ::

        fuse = vm.swap(["pow", "mean", "add", "rsqrt", "mul"], rms_norm)
        step = torch.vm(step, passes=(*vm.DEFAULT_PASSES, fuse))
    """
    wanted = list(ops)
    if not wanted:
        raise ValueError("swap needs at least one op")
    checks = 8 if check is True else int(check)
    name = getattr(kernel, "__name__", type(kernel).__name__)

    def swap_pass(
        gm: torch.fx.GraphModule, input_types: list[Any]
    ) -> torch.fx.GraphModule:
        said: set[torch.fx.Node] = set()
        while True:
            order = list(gm.graph.nodes)
            calls = [
                n
                for n in order
                if n.op == "call_function"
                and isinstance(n.target, torch._ops.OpOverload)
            ]
            for at in range(len(calls) - len(wanted) + 1):
                run = calls[at : at + len(wanted)]
                if not all(
                    _same_operator(w, _operator(n)) for w, n in zip(wanted, run)
                ):
                    continue
                kept = next(filter(_writes_or_draws, run), None)
                if kept is not None:
                    if run[0] not in said:
                        said.add(run[0])
                        note(
                            gm,
                            f"{name} is not put in the place of {run[-1].name} ({len(run)} operators from {run[0].name}), which run as traced: {kept.name} writes to what it is handed or draws numbers, and swap leaves such a run as it is",
                        )
                    continue
                # What stands between the ops (an item taken out of a result) comes along.
                seg = _segment_of(
                    gm,
                    [
                        n
                        for n in order[order.index(run[0]) : order.index(run[-1]) + 1]
                        if n.op == "call_function"
                    ],
                )
                if seg is None:
                    continue
                replace_segment(
                    gm,
                    seg,
                    _checked(
                        kernel, checks, rtol, atol, seg.as_callable(), len(seg.outputs)
                    ),
                )
                _replacements(gm).append((kernel, atol, rtol, "same"))
                break
            else:
                return gm

    swap_pass.__name__ = f"swap_{name}"
    return swap_pass
