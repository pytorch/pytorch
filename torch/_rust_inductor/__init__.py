# mypy: allow-untyped-defs
"""Compiles pure blocks of the torch._rust CFG executor with Inductor.

The executor traces a run of a pure block's version (see
torch/_rust/src/exec/region.rs) with the block's params and inputs: the run
is an ordinary one under a window of the operator log, and the graph is built
afterwards from the log (logtrace.py, build.py) and compiled with
``compile_fx``. Tensors the body read that aren't inputs (module parameters
and buffers) become extra graph inputs, held by the region, so autograd
reaches them.

The executor adds a version calling the region's ``func`` on the block's
params and inputs, guarded on what the trace specialized on: the guard checks
top-level tensors, scalars and objects; ``func`` checks the containers (lists,
tuples, dicts) and returns None when one doesn't match, which runs the
version the trace came from instead.

What the body read from anything else (a global, an attribute of a module, a
closure variable, at any call depth) and the thread state the graph is
specialized on are recorded while it is traced and checked by the executor
before ``func`` is called (torch/_rust/src/exec/reads.rs): a region traced in
training mode isn't entered in evaluation mode, which gets one of its own.
"""

import collections
import dataclasses
import functools
import gc
import itertools
import logging
import os
import threading
import types
import weakref
from typing import Any, TYPE_CHECKING, TypeGuard

import torch
import torch.fx
import torch.utils._pytree as pytree
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from . import (
    bench as _bench,
    forgotten as _forgotten,
    results as _results,
    stays as _stays,
    whole as _whole,
)


if TYPE_CHECKING:
    from collections.abc import Callable


log = logging.getLogger(__name__)


def _rust() -> Any:
    """The torch._rust extension (it has no stubs, and a build may not have
    it: see torch/__init__.py). Read where torch has it: the import
    machinery is Python code that calls what ``builtins`` has, on every
    call of a function on the VM."""
    return torch._rust


class _Null:
    def __repr__(self) -> str:
        return "NULL"


# Stands for CPython's NULL (an empty LoadMethod self slot) in args and
# outputs crossing into Python.
NULL = _Null()

MIN_OPS = int(os.environ.get("TORCH_RUST_REGION_MIN_OPS", "4"))
DEBUG = bool(os.environ.get("TORCH_RUST_REGION_DEBUG"))
COUNT = bool(os.environ.get("TORCH_RUST_REGION_COUNT"))
counts: dict[str, int] = {}


class _Running(threading.local):
    """Of the call of a function of torch.vm that this thread is in: the
    function's block passes (a torch.vm._pipeline.Pipeline). torch.vm sets
    it for the call and puts back what it found when the call leaves, so a
    function that calls another has its own again behind that call. A trace
    takes it when it begins (logtrace.py ``begin``) and is closed under it:
    what a trace's close asks of a pass list it asks of the trace's, never
    of a setting another call or another thread may have changed since.
    None: the thread is in no such call (the executor was entered without a
    program), and a trace compiles with Inductor."""

    pipeline: Any = None


running = _Running()

_PLAIN = (torch.Tensor, torch.nn.Parameter)

# The hooks a program registered for every module, by what is registered.
_MODULE_HOOKS = (
    torch.nn.modules.module._global_buffer_registration_hooks,
    torch.nn.modules.module._global_module_registration_hooks,
    torch.nn.modules.module._global_parameter_registration_hooks,
)


class _OwnModules:
    """While entered, the hooks a program registered for every module
    (``register_module_buffer_registration_hook`` and its two siblings) are
    set aside: torch.fx puts a graph's constants on modules of its own with
    ``register_buffer`` and ``setattr``, and those are no modules of the
    program's. A hook called for one would run once more than in eager, and a
    hook that computes (``buffer + 1``) while a graph is made would be
    recorded into that graph, whose new constant is registered in turn,
    without end. The dicts are the program's: emptied and filled in place, in
    their order, and a hook registered meanwhile stays."""

    def __init__(self) -> None:
        self.held: list[list[tuple[int, Callable]]] | None = None

    def __enter__(self) -> "_OwnModules":
        if any(_MODULE_HOOKS):
            self.held = [list(hooks.items()) for hooks in _MODULE_HOOKS]
            for hooks in _MODULE_HOOKS:
                hooks.clear()
        return self

    def __exit__(self, *exc: object) -> None:
        held, self.held = self.held, None
        if held is not None:
            for hooks, items in zip(_MODULE_HOOKS, held):
                late = list(hooks.items())
                hooks.clear()
                hooks.update(items)
                hooks.update(late)


_SCALARS = (bool, int, float, type(None))
_IMMUTABLE = (
    bool,
    int,
    float,
    type(None),
    str,
    torch.dtype,
    torch.device,
    torch.layout,
    torch.memory_format,
)
_SKIP_OPS = {torch.ops.aten._local_scalar_dense.default, torch.ops.aten.item.default}
_CONTAINERS = (list, tuple, dict)


class _Scalar(float):
    """Nothing makes one. The class is what the rule table's group of it and
    exec/scalars.rs name (they go with the executor's side of the trace that
    made stand-ins of it)."""

    __slots__ = ()


def _is_float(x) -> bool:
    """Whether x can be a float input of a region: a float and nothing more.
    A float of a subclass (a ``numpy.float64``) is an object of its class:
    its arithmetic is its class's, and the region is found by which object it
    is, as for any other object."""
    return type(x) is float


def _same_value(x, kind: type, want) -> bool:
    """Whether x is the value ``want`` of exactly the type ``kind``, as a
    region's check asks: not equal (0.0 and -0.0, True and 1, 1 and 1.0 are)
    but the same to whatever reads it, by the one rule of exec/exact.rs."""
    return type(x) is kind and _rust()._same(x, want)


def _scalars_decide_no_size(node: torch.fx.Node, args, kwargs) -> bool:
    """Whether it is established of the operator of ``node`` (the one node a
    torch call traced with the floats it was handed; the call's ``args`` and
    ``kwargs``) that no scalar it is given decides a size of its result. A
    region takes every size inside it for what its trace saw, so only a
    float handed to such an operator may be an input of the graph. What
    establishes it is the operator's own declaration, never the sizes of
    the traced call, which can agree by chance (an interpolation by the
    scale 1.0, a range written to ``out=``): the tag ``pointwise`` of
    native_functions.yaml (the result has the broadcast size of the tensor
    inputs: `x * t`, `torch.clamp(x, min=t)`); the tag ``inplace`` without
    ``inplace_view`` (the operator writes its first argument and leaves
    that tensor's sizes: `x.mul_(t)`, `torch._foreach_div_(xs, ts)`); a
    result whose size is an argument (``size``, as the call was given it in
    ints: `torch.full((3,), t)`; or the tensor a ``_like`` operator is
    given); and ``scalar_tensor``, whose result has no dimensions (what
    `torch.where(c, x, t)` makes of t). Under any other operator the region
    is checked on the float's value: `torch.arange(0, t)`, an
    interpolation by the scale t, an operator without those tags."""
    op = node.target
    if not isinstance(op, torch._ops.OpOverload):
        return False
    if torch.Tag.pointwise in op.tags:
        return True
    if torch.Tag.inplace in op.tags:
        return torch.Tag.inplace_view not in op.tags
    schema = op._schema
    if not schema.name.startswith("aten::"):
        return False
    if schema.name == "aten::scalar_tensor" or schema.name.endswith("_like"):
        return True
    params = [(a.name, str(a.type)) for a in schema.arguments]
    if ("size", "List[int]") not in params:
        return False
    k = params.index(("size", "List[int]"))
    size = node.args[k] if k < len(node.args) else node.kwargs.get("size")
    ints = [tuple(a) for a in (*args, *kwargs.values()) if _int_sequence(a)]
    return _int_sequence(size) and tuple(size) in ints


def _int_sequence(x) -> TypeGuard[list[int] | tuple[int, ...]]:
    return isinstance(x, (list, tuple)) and all(type(i) is int for i in x)


# By the name of an operator: whether one of its overloads only calls other
# operators (_decomposes).
_decomposing: dict[str, bool] = {}
# The names of the operators the dispatcher has, overload by overload (made
# by _decomposes): an overload that is not among them is TorchScript's
# alone, and no binding calls it.
_dispatched: set[str] = set()


def _decomposes(op: torch._ops.OpOverload) -> bool:
    """Whether an overload of the operator ``op`` is an overload of has no
    kernel of its own and only calls other operators. A trace records what
    such an overload calls and not the overload: a node of this operator may
    then stand for a call of another overload of it, made with arguments the
    first one computed (`upsample_nearest2d.vec` calls `upsample_nearest2d`
    with scales it takes out of a list)."""
    name = op._schema.name
    if name not in _decomposing:
        if not _dispatched:
            _dispatched.update(torch._C._dispatch_get_all_op_names())
        composite = torch._C.DispatchKey.CompositeImplicitAutograd
        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
        overloads = [
            name if overload == "default" else f"{name}.{overload}"
            for overload in op.overloadpacket.overloads()
        ]
        _decomposing[name] = any(
            has_kernel(full, composite) for full in overloads if full in _dispatched
        )
    return _decomposing[name]


def _paths(args, plan) -> dict[int, tuple[int, tuple[Any, ...]]]:
    """The lists and dicts inside args the plan reads as trees (whose
    structure func checks), by id: (arg, path to it)."""
    out: dict[int, tuple[int, tuple[Any, ...]]] = {}
    for i, (a, p) in enumerate(zip(args, plan)):
        if p is None or p[0] != "tree":
            continue
        todo: list[tuple[Any, tuple[Any, ...]]] = [(a, ())]
        while todo:
            x, path = todo.pop()
            t = type(x)
            if t is list or t is tuple:
                if t is list and path:
                    out.setdefault(id(x), (i, path))
                todo.extend((y, (*path, k)) for k, y in enumerate(x))
            elif t is dict:
                if path:
                    out.setdefault(id(x), (i, path))
                todo.extend((y, (*path, k)) for k, y in x.items())
    return out


def _at_path(path, items):
    x = items[0]
    for k in path:
        x = x[k]
    return x


# Pytree node types (by qualified name: torch doesn't depend on torchrec)
# whose flattening keeps all of their state, so a region can take and make
# them by their leaves. Others (KeyedJaggedTensor caches Python lists) are
# leaves, checked by identity.
_TREES = {
    "torchrec.sparse.jagged_tensor.KeyedTensor",
    "torchrec.sparse.jagged_tensor.JaggedTensor",
}


_tree_types: dict[type, bool] = {}


def _is_tree(x) -> bool:
    t = type(x)
    tree = _tree_types.get(t)
    if tree is None:
        tree = _tree_types[t] = (
            issubclass(t, _CONTAINERS) or f"{t.__module__}.{t.__qualname__}" in _TREES
        )
    return tree


def _flatten(x):
    return pytree.tree_flatten(x, is_leaf=lambda y: not _is_tree(y))


# The functions being walked (a closure can hold itself).
_walking: set[int] = set()


def _made_of(x):
    """``(shape, parts)`` of a function that is made of more than its code,
    None for anything else: a function with a closure or defaults (its
    defaults, then what its cells hold), a bound method (its function and its
    self), a ``functools.partial`` (its function, its args, its keyword
    values). One made anew on every call can't be told by identity, so a
    region guards it as it guards a container: by the shape, and each part by
    the rule of its type. A tensor in a cell is then an input of the graph:
    the region computes with the one this call's closure holds. A function
    with neither closure nor defaults is what it is, by identity."""
    t = type(x)
    if t is types.FunctionType:
        cells = x.__closure__ or ()
        defaults = x.__defaults__ or ()
        named = x.__kwdefaults__ or {}
        if not (cells or defaults or named) or id(x) in _walking:
            return None
        held = []
        for c in cells:
            try:
                held.append(c.cell_contents)
            except ValueError:
                # A cell nothing is bound to yet.
                held.append(NULL)
        shape = (
            t,
            x.__code__,
            id(x.__globals__),
            len(defaults),
            tuple(named),
            len(cells),
        )
        return shape, [*defaults, *named.values(), *held]
    if t is types.MethodType:
        return (t,), [x.__func__, x.__self__]
    if t is functools.partial:
        return (t, tuple(x.keywords)), [x.func, *x.args, *x.keywords.values()]
    return None


def _key_kind(k):
    """What tells a dict key, or a pytree node's context, from one that is
    equal to it and of another class: its class, with the classes inside a
    tuple or a list. 1, True and 1.0 are one key to a dict and three to the
    code that reads it."""
    t = type(k)
    return (t, *map(_key_kind, k)) if t is tuple or t is list else t


def _walk(x, leaves, shape):
    """Appends x's leaves to `leaves` and its structure to `shape`: as
    _flatten, without pytree for exact lists, tuples and dicts (run on every
    region call). A dict's and a pytree node's entries are the only ones of
    three items: the class, the keys (the context), and their _key_kind."""
    t = type(x)
    if t is list or t is tuple:
        shape.append((t, len(x)))
        for y in x:
            _walk(y, leaves, shape)
    elif t is dict:
        kinds = tuple(map(type, x))
        if tuple in kinds:
            kinds = tuple(map(_key_kind, x))
        shape.append((dict, tuple(x), kinds))
        for y in x.values():
            _walk(y, leaves, shape)
    elif (made := _made_of(x)) is not None:
        shape.append(made[0])
        _walking.add(id(x))
        try:
            for y in made[1]:
                _walk(y, leaves, shape)
        finally:
            _walking.discard(id(x))
    elif _is_tree(x):
        node = pytree.SUPPORTED_NODES.get(t)
        if node is None:
            more, spec = _flatten(x)
            shape.append(spec)
            leaves.extend(more)
            return
        # A registered pytree node, one level at a time: no TreeSpec to build
        # and compare on every call.
        children, context = node.flatten_fn(x)
        shape.append((t, context, _key_kind(context)))
        for y in children:
            _walk(y, leaves, shape)
    else:
        leaves.append(x)


_ITERATORS = tuple(
    type(iter(x)) for x in ([], (), {}, {}.values(), {}.items(), range(0))
)
# The iterators a region can make again (see _template).
_LOOPS = (*_ITERATORS, enumerate, zip)
# Methods bound to an object, which a region pins as the objects they are.
_BOUND = (types.MethodType, types.BuiltinFunctionType, types.MethodWrapperType)
# Objects an output may be read from a region's pinned objects as: those that
# a run doesn't make anew with its tensors in them.
_PINNABLE = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    types.MethodWrapperType,
    types.MethodDescriptorType,
    types.WrapperDescriptorType,
    types.ClassMethodDescriptorType,
    types.ModuleType,
    type,
    torch.nn.Module,
    torch.Size,
)

# "reads": the entries of the regions' checks of what their traces read.
stats = {
    "traced": 0,
    "compiled": 0,
    "reused": 0,
    "small": 0,
    "refused": 0,
    "misses": 0,
    "reads": 0,
}


@dataclasses.dataclass
class Trace:
    """What a trace of a block or a span came to (see torch.vm.regions)."""

    # "QUALNAME:bbN lines A-B", or "QUALNAME:span bbN".
    name: str
    # "region", "too small", "refused" (the trace depends on something a
    # region cannot hold or check) or "gave up" (the traced run raised, or
    # left the span by a way no earlier run took).
    state: str
    # Why it is no region.
    why: str | None = None
    ops: int = 0
    inputs: int = 0
    constants: int = 0
    # The check of what the region's trace read (exec/reads.rs), if any.
    reads: Any = None
    # The float arguments the region is checked on by value, as text ("arg 1
    # (float) == 0.5"): those its code compared, hashed, converted or handed
    # to C code that reads the number. The others are inputs of the graph.
    values: list[str] = dataclasses.field(default_factory=list)
    # How often the region ran, and the calls its own checks turned down, by
    # what did not match.
    runs: int = 0
    misses: dict[str, int] = dataclasses.field(default_factory=dict)
    # The writes the region does again on every run, in order, as text
    # ("setattr 'grid' of a Head").
    effects: list[str] = dataclasses.field(default_factory=list)
    # A region's: what its entries cost the host, kept by the executor
    # (exec/clock.rs); `clock.read()` gives the sums.
    clock: Any = None
    # Kernel times on request (torch/vm/_kernel_times.py): `timed` while
    # runs of the region are still to be made under the profiler (asked by
    # _run_graph for every run, None otherwise), `kernels` what the timed
    # runs gave.
    timed: Any = None
    kernels: Any = None
    # A weak reference to the region's bench (bench.py: what it runs, and
    # what a trial of it needs), which lives as long as its function.
    bench: Any = None
    # Of a region whose lowering names a run ahead (vm.lower_to): how many
    # of its calls were launched ahead of the comparison of what its trace
    # read and "kept" or "taken back", and how many were not, by reason
    # ("no launch ahead: ...").
    ahead: dict[str, int] | None = None


# The traces of this process, in the order they were made.
traces: list[Trace] = []


def _traced(name: str, state: str, why: str | None = None, **fields: Any) -> Trace:
    record = Trace(name, state, why, **fields)
    traces.append(record)
    return record


# Compiled graphs by (code, input metadata, grad mode): clones of a code (one
# per call site) trace the same graphs.
_compiled: dict[Any, Any] = {}


class _Refused(Exception):
    """Why a trace is no region, raised by the tracer's own code behind (or
    before) the body and caught by it."""


def autocast_on():
    """The autocast dispatch keys that are on, on this thread: those the guard
    that turns autocast off adds to the excluded keys."""
    excluded = torch._C._dispatch_tls_local_exclude_set()
    with torch._C._DisableAutocast():
        return torch._C._dispatch_tls_local_exclude_set() - excluded


def _under(autocast, fn):
    """``fn``, run with the autocast keys ``autocast`` on again. A region's
    graph runs with the autocast keys of its trace off (see _region_of_graph); a
    node that calls back into the program runs what the program ran, the way
    the program ran it."""
    if not autocast.raw_repr():
        return fn

    def call(*args, **kwargs):
        included = torch._C._dispatch_tls_local_include_set()
        excluded = torch._C._dispatch_tls_local_exclude_set() - autocast
        with torch._C._ForceDispatchKeyGuard(included, excluded):
            return fn(*args, **kwargs)

    return call


class _Effect:
    """The target of a graph node calling `fn`, a call torch.vm.Cfg.merge_across
    put in a region: the node runs it as it is (an effect the graph keeps)."""

    def __init__(self, fn: Any, name: str, autocast: Any) -> None:
        self.fn = fn
        self.call = _under(autocast, fn)
        self.__name__ = self.__qualname__ = name

    def __call__(self, *args, **kwargs):
        # Traced into another graph (a lowering re-tracing the region, as AOT
        # Autograd does), it would run once, at trace time, and the tensors it
        # reads itself (a module's weights) would be baked in, with no grads.
        if (
            get_proxy_mode() is not None
            or torch._C._get_dispatch_mode(torch._C._TorchDispatchModeKey.FAKE)
            is not None
        ):
            raise RuntimeError(
                f"{self!r} can't be traced into another graph: it must run as eager on every call"
            )
        return self.call(*args, **kwargs)

    def __repr__(self) -> str:
        return f"opaque({getattr(self.fn, '__qualname__', self.fn)!r})"


_effects: dict[tuple[int, int], _Effect] = {}


def _effect(fn, autocast) -> _Effect:
    """The target of the nodes that call `fn` under the autocast keys
    `autocast` (one per callable and set of keys, so that graphs of the
    same code are the same)."""
    target = _effects.get((id(fn), autocast.raw_repr()))
    if target is None:
        name = f"opaque_{getattr(fn, '__name__', 'call')}_{len(_effects)}"
        target = _effects[id(fn), autocast.raw_repr()] = _Effect(fn, name, autocast)
        # A graph's code calls it as torch._rust_inductor.<name>.
        globals()[name] = target
        torch.fx.node._side_effectful_functions.add(target)
    return target


def _opaque_call(fn, *args, **kwargs):
    """A call of `fn` (see torch.vm.Cfg.merge_across) while a region is
    traced: run as it is, and one record of the operator log, of which the
    graph gets one node calling it (logtrace.py ``merged``)."""
    from . import logtrace

    return logtrace.merged(fn, args, kwargs)


def _run_graph(record: Trace, repeatable: bool, call, *args):
    """A region's run on a call that passed its checks: what its graph
    returns. A graph that raises (an operator's error on this call's data)
    stands for code that may catch that error; if the graph is the trace's
    own operations and leaves nothing behind (`repeatable`: no pass made
    something else of it, its trace wrote to no tensor in place and drew no
    random number), the call is a miss instead, so the block runs as it is
    written and raises there what eager raises, into the handlers eager
    runs. Any other graph raises to the block's caller, as before: running
    its block again would write or draw twice, and the error of what a pass
    made (a kernel it swapped in, a lowering) is the pass's to show.

    While kernel times are asked for (``record.timed``), the same one call
    is made under the profiler (torch/vm/_kernel_times.py)."""
    if record.timed is not None:
        call = record.timed.around(call)
    if not repeatable:
        record.runs += 1
        return call(*args)
    try:
        out = call(*args)
    except Exception:
        stats["misses"] += 1
        record.misses["its graph raised"] = record.misses.get("its graph raised", 0) + 1
        return None
    record.runs += 1
    return out


def _meta(t: torch.Tensor, where: str):
    """What a region compares of a tensor it is entered with (the one
    definition: exec/tensor_key.rs). A tensor that has no key (of a class
    that is not exactly Tensor or Parameter, or not plain, dense and strided)
    enters no region: the trace is refused."""
    key = _rust().TensorKey.of(t)
    if key is None:
        what = (
            "tensor that is not plain and strided"
            if type(t) in _PLAIN
            else type(t).__name__
        )
        raise _Refused(f"{where} is a {what}")
    return key


def _unsure_key(k) -> bool:
    """Whether a dict key (or a part of a pytree node's context) can be equal
    to one of its own class that is not the same to the code that reads it:
    0.0 and -0.0, and a value of a class with an ``==`` of its own that isn't
    known (a frozenset, whose items ``==`` compares; a class that compares
    one field of two). The structure a region checks would take one for the
    other."""
    t = type(k)
    if t is tuple or t is list:
        return any(map(_unsure_key, k))
    if t is float:
        return k == 0.0
    return t not in _IMMUTABLE and t is not bytes and t.__eq__ is not object.__eq__


def _has_number(kind) -> bool:
    """Whether a _key_kind has a number in it: numbers of two classes can be
    equal, and rust.TreeChecks compares keys and contexts with ``==`` alone."""
    if type(kind) is tuple:
        return any(map(_has_number, kind))
    return kind in (bool, int, float)


# How func reads a leaf of a container arg: as a graph input (a tensor,
# checked by metadata), or checked by value or identity.
_TENSOR, _VALUE, _IS = 0, 1, 2


class _Pinned:
    """An object a region's own check compares by identity, held as
    exec/pin.rs holds one: by a weak reference where its class takes one, so
    that the region does not keep it alive (a region whose object died is
    dropped by its place). An object of a class that takes none (an instance
    of a class with ``__slots__``) is kept."""

    __slots__ = ("ref", "kept")
    ref: weakref.ref[Any] | None
    kept: Any

    def __init__(self, o):
        try:
            self.ref, self.kept = weakref.ref(o), None
        except TypeError:
            self.ref, self.kept = None, o

    def holds(self, now) -> bool:
        if self.ref is None:
            return now is self.kept
        # (A dead reference gives None, which no pinned object is: None is
        # compared by value.)
        was = self.ref()
        return was is not None and now is was


def _leaf_check(leaf, where):
    if isinstance(leaf, torch.Tensor):
        return (_TENSOR, _meta(leaf, where))
    if type(leaf) in _IMMUTABLE or isinstance(leaf, torch.Size):
        return (_VALUE, (type(leaf), leaf))
    if isinstance(leaf, (list, dict, set)):
        raise _Refused(f"{where} holds a {type(leaf).__name__}")
    return (_IS, _Pinned(leaf))


def _plan(args, unused, span=False):
    """What the guard checks (Rust) and what func reads and checks (Python),
    by arg, read off the args as they are when it is called (the tracer
    calls it before the body runs: a tensor's key, here and in the leaves
    of a tree, is the one the call brought): ("tensor",), ("equal", type, value) for
    an immutable value that isn't a number, ("tree", spec, leaf
    checks, a TreeChecks or None: see rust.TreeChecks) or None (nothing). Args at `unused` the block doesn't read, or
    only passes on. (("float", None), a float argument the entry reads
    whatever its value, is put in by the trace that found the body only
    computing with it: logtrace.py.)"""
    checks: list[tuple[Any, ...]] = [("grad_enabled", torch.is_grad_enabled())]
    is_checks: list[tuple[Any, ...]] = []
    plan: list[Any] = []
    for i, a in enumerate(args):
        if i in unused:
            plan.append(None)
        elif a is NULL:
            checks.append(("null", i))
            plan.append(None)
        elif isinstance(a, torch.Tensor):
            # The guard compares the key of this tensor (the class in it:
            # what Python code reads of the tensor is no part of the graph):
            # the key it has NOW, before the body runs, which the check
            # carries. The body may change it in place.
            checks.append(("tensor", i, a, _meta(a, f"arg {i}")))
            plan.append(("tensor",))
        elif type(a) in _SCALARS:
            checks.append(("value", i, a))
            plan.append(None)
        elif type(a) is tuple and all(type(x) is int for x in a):
            checks.append(("ints", i, True, list(a)))
            plan.append(None)
        elif type(a) in _IMMUTABLE:
            # A str, a device, a dtype: what it is, not which object it is
            # (`tensor.device` is a new object on every read). func checks it.
            plan.append(("equal", type(a), a))
        elif _is_tree(a) or _made_of(a) is not None:
            leaves, shape = [], []
            _walk(a, leaves, shape)
            keyed = [s for s in shape if type(s) is tuple and len(s) == 3]
            for kind, keys, _ in keyed:
                for k in keys if type(keys) in (tuple, list) else (keys,):
                    if _unsure_key(k):
                        raise _Refused(
                            f"arg {i} holds a {kind.__name__} with the key {k!r}, which can be equal to a key that is not the same"
                        )
            leaf_checks = [_leaf_check(x, f"arg {i}") for x in leaves]
            fast = None
            if not any(_has_number(s[2]) for s in keyed):
                try:
                    fast = _rust().TreeChecks(a)
                except TypeError:
                    pass
            plan.append(("tree", shape, leaf_checks, fast))
        elif type(a) is set and span and all(type(x) in _IMMUTABLE for x in a):
            # Only a span's region checks it (in Python).
            checks.append(("set", i, frozenset(a)))
            plan.append(None)
        elif isinstance(a, set):
            raise _Refused(f"arg {i} is a set")
        else:
            # Cheap and the most selective: checked first.
            is_checks.append(("is", i, a))
            plan.append(None)
    return is_checks + checks, plan


def _inputs(args, plan, why=None):
    """The graph's inputs among args (tensors, and tensor leaves of
    containers), then the float inputs, or None when a container or a
    specialized float doesn't match the trace (with the mismatch appended to
    `why`)."""
    inputs = []
    floats = []
    for i, (a, p) in enumerate(zip(args, plan)):
        if p is None:
            continue
        if p[0] == "tensor":
            inputs.append(a)
            continue
        if p[0] == "float":
            if not _is_float(a) or (
                p[1] is not None and not _same_value(a, float, p[1])
            ):
                if why is not None:
                    why.append(f"arg {i} (float)")
                return None
            floats.append(a)
            continue
        if p[0] == "equal":
            if not _rust()._same(a, p[2]):
                if why is not None:
                    why.append(f"arg {i} ({p[1].__name__}, checked by value)")
                return None
            continue
        if p[3] is not None:
            got = p[3].leaves(a)
            if got is not None:
                inputs.extend(got)
                continue
        leaves, shape = [], []
        _walk(a, leaves, shape)
        if shape != p[1]:
            if why is not None:
                why.append(f"arg {i}'s structure")
            return None
        for k, (leaf, (kind, want)) in enumerate(zip(leaves, p[2])):
            if kind == _TENSOR:
                ok = want.holds(leaf)
                if ok:
                    inputs.append(leaf)
            elif kind == _VALUE:
                ok = _same_value(leaf, *want)
            else:
                ok = want.holds(leaf)
            if not ok:
                if why is not None:
                    why.append(
                        f"arg {i} leaf {k} ({type(leaf).__name__}, checked by {('meta', 'value', 'identity')[kind]})"
                    )
                return None
    return inputs + floats


def _template(o, args, tensor_outs, objects, old):
    """How a region makes ``o``, something its traced run handed on (an
    output without the executor's word on it, an item of one, a value it
    stored, the target of a store), on a later call. ``args``: the arguments
    the body READS (NULL at the others: logtrace.py ``_Open.read``).

    ``("arg", i)`` where ``o`` is the object of argument i. Nothing says
    that the body took the object from that argument and not from a
    constant of its code, a global or an attribute that holds the same
    object; the entry's checks make the two the same thing on every call
    the region takes. An argument checked by value (None, a bool, an int, a
    float, a str, a tuple of ints, a device, a dtype) is equal to what the
    trace had; one checked by identity is that object. A tensor argument,
    known by its key, that the run also read from somewhere is that object
    (exec/overlap.rs ``also_read``), and so is a list, a dict or a function
    made of parts inside the arguments that the reads lead to another way
    (``_one_or_two``). A float argument the entry reads by type is never
    handed on: every float a body hands on is known by value
    (exec/floats.rs). An argument the body does not read is not named here:
    the executor says where it is handed on, and that nothing else of the
    body took it."""
    if o is NULL:
        return ("null",)
    for i, a in enumerate(args):
        if o is a:
            return ("arg", i)
    if isinstance(o, (list, dict, set)) and id(o) in old:
        # A container that was there before the run, which the version reads
        # (from an object the guard pins) rather than makes: the same one.
        # One an arg holds that no check pins (an unread arg's) may be another
        # next run; one inside an arg func reads as a tree is read from it.
        where = old[id(o)]
        if type(where) is tuple:
            objects.append(functools.partial(_at_path, where[1]))
            return ("call", len(objects) - 1, [("arg", where[0])])
        if not where:
            raise _Refused(f"an output is a {type(o).__name__} an unpinned arg holds")
        objects.append(o)
        return ("obj", len(objects) - 1)
    if isinstance(o, torch.Tensor):
        tensor_outs.append(o)
        return ("out", len(tensor_outs) - 1)
    if type(o) in _IMMUTABLE or type(o) is torch.Size:
        # A torch.Size too: ints that nothing can change, handed back as the
        # object it is (pytree would make a plain tuple of it).
        objects.append(o)
        return ("obj", len(objects) - 1)
    if type(o) in (tuple, list):
        kind = "tuple" if type(o) is tuple else "list"
        return (kind, [_template(x, args, tensor_outs, objects, old) for x in o])
    if type(o) is dict:
        keys = []
        for k in o:
            if type(k) not in _IMMUTABLE:
                raise _Refused(f"an output dict has a {type(k).__name__} key")
            objects.append(k)
            keys.append(len(objects) - 1)
        return (
            "dict",
            keys,
            [_template(v, args, tensor_outs, objects, old) for v in o.values()],
        )
    if type(o) in _LOOPS:
        if id(o) in old:
            # An iterator that was there before the run (see _held): the
            # program's own, which goes on from where it is.
            objects.append(o)
            return ("obj", len(objects) - 1)
        if not _rust()._region_made(o):
            raise _Refused(
                f"it hands on a {type(o).__name__} that its run is not seen to make "
                "and that none of its reads leads to"
            )
        if type(o) in (enumerate, zip):
            reduced = o.__reduce__()
            rebuild = _enumerate if type(o) is enumerate else _zip
            if len(reduced) > 2 and reduced[2]:
                rebuild = _zip_strict
            objects.append(rebuild)
            return (
                "call",
                len(objects) - 1,
                [_template(x, args, tensor_outs, objects, old) for x in reduced[1]],
            )
        # An iterator the run made is made again over what it is over, by
        # the rule of that: a list or a dict that was there before is the
        # object itself (what the program does to it while it loops is
        # seen), one the run made is built anew (what is left of it).
        c, taken = _iterated(o)
        nth = _ITERATORS.index(type(o))
        source = None
        if type(c) is range:
            objects.append(c)
            source = ("obj", len(objects) - 1)
        elif isinstance(c, (list, dict)):
            if id(c) in old or any(c is a for a in args):
                source = _template(c, args, tensor_outs, objects, old)
            elif not _rust()._region_made(c):
                raise _Refused(
                    f"it hands on an iterator over a {type(c).__name__} that its run "
                    "is not seen to make and that none of its reads leads to"
                )
        if source is None:
            if nth >= 2:
                left = o.__reduce__()[1][0]
            else:
                plain = tuple.__iter__(c) if isinstance(c, tuple) else list.__iter__(c)
                left = list(itertools.islice(plain, taken, None))
            items = [_template(x, args, tensor_outs, objects, old) for x in left]
            return ("iter", ("tuple" if isinstance(c, tuple) else "list", items))
        if taken == 0 and type(c) in (list, dict, range) and nth not in (3, 4):
            return ("iter", source)
        objects.append(functools.partial(_iterator, nth, taken))
        return ("call", len(objects) - 1, [source])
    if (names := _init_fields(o)) is not None:
        if id(o) in old:
            # One that was there before the run (see _held): the object.
            objects.append(o)
            return ("obj", len(objects) - 1)
        if not _rust()._region_made(o):
            raise _Refused(
                f"it hands on a {type(o).__name__} that its run is not seen to make "
                "and that none of its reads leads to"
            )
        # What makes calling the class the way to make the object again is
        # read of the class: one that changes is no longer the class of this
        # region.
        _rust()._region_class_has(type(o), [*_CLASS_FACTS, *names])
        # And of the class of whatever sits under a field's name: one that
        # is given a ``__set__`` or a ``__delete__`` later takes the store.
        for name in names:
            under = _class_has(type(o), name)
            if under is not None:
                _rust()._region_class_has(type(under), ["__set__", "__delete__"])
        # And of the class of whatever sits under a field's name: one that
        # is given a ``__set__`` or a ``__delete__`` later takes the store.
        for name in names:
            under = _class_has(type(o), name)
            if under is not None:
                _rust()._region_class_has(type(under), ["__set__", "__delete__"])
        objects.append(functools.partial(_dataclass, type(o), names))
        return (
            "call",
            len(objects) - 1,
            [_template(vars(o)[n], args, tensor_outs, objects, old) for n in names],
        )
    if _is_tree(o):
        if old.get(id(o)) is o:
            # The program's own tuple of a class whose objects can hold more
            # than their items (see _held, whole.py): the object, with what
            # it holds, and nothing a region makes of its items.
            objects.append(o)
            return ("obj", len(objects) - 1)
        if _whole.roomy(o):
            # Not entered by _held as the program's own, and the record of
            # what a run makes (exec/made.rs) names no tuple: never made
            # again on the guess that the run made it.
            raise _Refused(
                f"it hands on a {type(o).__name__} that its run is not seen to make "
                "and that none of its reads leads to"
            )
        # What a region hands back is made by pytree from what the node
        # holds, one level at a time: a list in a namedtuple goes by the
        # rules above (one that was there before is the object itself). Only
        # where that makes an object of the output's own class (pytree does
        # not know a subclass of a container) that holds beside its items
        # what the output holds (whole.py: no region makes an object again
        # that holds more than the leaves it is made from).
        node = pytree.SUPPORTED_NODES.get(pytree._get_node_type(o))
        held, context = node.flatten_fn(o) if node is not None else ((), None)
        again = node.unflatten_fn(held, context) if node is not None else None
        if type(again) is not type(o):
            raise _Refused(
                f"an output is a {type(o).__name__}, which a region cannot make again"
            )
        if not _whole.alike(again, o):
            raise _Refused(
                f"it hands on a {type(o).__name__} that holds more than its items "
                "(an attribute of its own) and that none of its reads leads to: a "
                "region makes an object again from its items alone"
            )
        del again
        objects.append(functools.partial(_unflatten, node.unflatten_fn, context))
        return (
            "call",
            len(objects) - 1,
            [_template(x, args, tensor_outs, objects, old) for x in held],
        )
    if isinstance(o, types.FunctionType) and "<locals>" in o.__code__.co_qualname:
        # Maybe made by the run (a new closure each time), not pinnable.
        raise _Refused(f"an output is a local function {o.__qualname__}")
    if not isinstance(o, _PINNABLE):
        raise _Refused(f"an output is a {type(o).__name__}")
    # Read from the objects the guard pins (a submodule, a bound method), which
    # are assumed not to be reassigned, like the parameters a region holds.
    objects.append(o)
    return ("obj", len(objects) - 1)


def _one_object(args, templates) -> list[tuple[int, int]]:
    """``(i, j)`` for each argument ``i`` that a template of an output or of
    a write names (``("arg", i)``) and each other argument ``j`` that was
    that very object on the traced call: a region is for the calls on which
    the two places hold one object still (func asks). ``args``: all the
    arguments of the traced call. Where _template found the name (among the
    arguments the body reads, by which object the value is, at the first
    place that has it), the run may have taken the object from either place
    and a region hands on the one at ``i``. Where the executor says the
    output is argument ``i``, the place is known and the question is more
    than the name needs: it is asked all the same, of arguments the body
    reads and of those it does not, as it was before the executor's word
    was heard. That word changes how an output is named and nothing that a
    region assumes of a call."""
    named: set[int] = set()
    todo = [templates]
    while todo:
        t = todo.pop()
        if type(t) is tuple and len(t) == 2 and type(t[0]) is str and t[0] == "arg":
            named.add(t[1])
        elif type(t) in (tuple, list):
            todo.extend(t)
    return [
        (i, j)
        for i in sorted(named)
        for j, a in enumerate(args)
        if j != i and a is args[i]
    ]


def _old_containers(args, depth: int = 3, limit: int = 20000) -> dict[int, Any]:
    """The lists, dicts and sets reachable from args (through containers and
    objects' attributes) a few levels deep, by id."""
    seen: dict[int, Any] = {}
    todo = [(a, 0) for a in args]
    while todo and len(seen) < limit:
        x, d = todo.pop()
        if isinstance(x, torch.Tensor) or type(x) in _IMMUTABLE:
            continue
        if isinstance(x, (list, dict, set)):
            if id(x) in seen:
                continue
            seen[id(x)] = x
        if d >= depth:
            continue
        if isinstance(x, dict):
            todo.extend((v, d + 1) for v in x.values())
        elif isinstance(x, (list, tuple, set)):
            todo.extend((v, d + 1) for v in x)
        else:
            attrs = getattr(x, "__dict__", None)
            if isinstance(attrs, dict):
                todo.extend((v, d + 1) for v in attrs.values())
    return seen


def _contents(args) -> dict[int, Any]:
    """The lists, dicts and sets among args (and in them), with what each holds
    (by identity)."""
    out: dict[int, Any] = {}
    todo = list(args)
    while todo:
        x = todo.pop()
        if isinstance(x, (list, dict, set)) and id(x) not in out:
            items = list(x.items()) if isinstance(x, dict) else list(x)
            out[id(x)] = (
                x,
                [(k, id(v)) for k, v in items]
                if isinstance(x, dict)
                else [id(v) for v in items],
            )
            todo.extend(x.values() if isinstance(x, dict) else x)
        elif type(x) is tuple:
            todo.extend(x)
    return out


def _unflatten(unflatten, context, held):
    return unflatten(held, context)


def _enumerate(items):
    return enumerate(items[0], items[1])


def _zip(items):
    return zip(*items)


def _zip_strict(items):
    return zip(*items, strict=True)


def _iterated(it):
    """What iterator ``it`` (of a class in _ITERATORS) is over, and how many
    items were taken from it: the list or the tuple, the dict of a dict
    iterator, and of a range what is left of it. One that is used up is over
    ``()``."""
    kind = _ITERATORS.index(type(it))
    if 2 <= kind <= 4:
        # A dict iterator shows its dict to the collector only.
        held = gc.get_referents(it)
        if not held or not isinstance(held[0], dict):
            return (), 0
        try:
            left = len(it.__reduce__()[1][0])
        except RuntimeError:
            raise _Refused("it hands on an iterator of a resized dict") from None
        return held[0], len(held[0]) - left
    reduced = it.__reduce__()
    if kind == 5:
        return reduced[1][0], 0
    return (reduced[1][0], reduced[2]) if len(reduced) > 2 else ((), 0)


def _made_from(it):
    """What a region makes iterator ``it`` (of _LOOPS) from: the iterators
    inside a zip or an enumerate object, or what the iterator is over."""
    if type(it) is zip:
        return list(it.__reduce__()[1])
    if type(it) is enumerate:
        return [it.__reduce__()[1][0]]
    return [_iterated(it)[0]]


def _iterator(kind, taken, items):
    """A new iterator of class ``_ITERATORS[kind]`` over ``items[0]`` itself,
    past the ``taken`` items the traced run took from its own."""
    c = items[0]
    if kind == 0:
        it = list.__iter__(c)
    else:
        it = iter((dict.keys, dict.values, dict.items)[kind - 2](c))
    collections.deque(itertools.islice(it, taken), maxlen=0)
    return it


def _dataclass(cls, names, items):
    return cls(**dict(zip(names, items)))


# What a class is to have under these names for ``_init_fields``: asked as
# ``type`` looks a name up, and read by the trace where a region builds an
# object of the class anew (``_template``).
_CLASS_FACTS = (
    "__init__",
    "__new__",
    "__post_init__",
    "__setattr__",
    "__delattr__",
    "__getattribute__",
    "__del__",
    "__dataclass_fields__",
)


def _class_has(cls, name):
    """What ``type`` finds under ``name`` for the class ``cls``, or None:
    the namespaces of its bases in order, nothing of the program asked."""
    for base in type.__dict__["__mro__"].__get__(cls):
        held = type.__dict__["__dict__"].__get__(base)
        if name in held:
            return held[name]
    return None


def _generated(f) -> bool:
    """Whether ``dataclasses`` made the function ``f``."""
    code = getattr(f, "__code__", None) if isinstance(f, types.FunctionType) else None
    return code is not None and "__create_fn__" in code.co_qualname


def _init_fields(o) -> list[str] | None:
    """The fields of dataclass instance o, if calling its class with them
    makes an object that is o again: a call of the class is then
    ``object.__new__`` and one plain store per field, and nothing else.
    That is so only for a class that ``type`` calls (no metaclass), with
    object's ``__new__``, the ``__init__`` that ``dataclasses`` generated
    and no ``__post_init__``, whose fields are all parameters of that
    ``__init__`` and no ``InitVar``, whose ``__setattr__`` and
    ``__delattr__`` are object's or the ones ``dataclasses`` generates for
    ``frozen=True``, with object's ``__getattribute__``, no ``__del__``, and
    nothing under a field's name that takes a store (a property, a
    descriptor with ``__set__`` or ``__delete__``, a slot); and for an
    object that holds exactly the fields, in their order, in its
    ``__dict__``. Anything else is None: a region does not make such an
    object."""
    cls = type(o)
    if type(cls) is not type:
        return None
    described = _class_has(cls, "__dataclass_fields__")
    if type(described) is not dict:
        return None
    plain = {
        "__new__": object.__dict__["__new__"],
        "__getattribute__": object.__dict__["__getattribute__"],
        "__post_init__": None,
        "__del__": None,
    }
    if not _generated(_class_has(cls, "__init__")) or any(
        _class_has(cls, name) is not what for name, what in plain.items()
    ):
        return None
    for name in ("__setattr__", "__delattr__"):
        how = _class_has(cls, name)
        if how is not object.__dict__[name] and not _generated(how):
            return None
    names = []
    for name, f in described.items():
        kind = getattr(f, "_field_type", None)
        if kind is dataclasses._FIELD_CLASSVAR:  # type: ignore[attr-defined]
            continue
        if kind is not dataclasses._FIELD or not f.init or type(name) is not str:  # type: ignore[attr-defined]
            return None
        under = _class_has(cls, name)
        if under is not None and any(
            _class_has(type(under), how) is not None
            for how in ("__set__", "__delete__")
        ):
            return None
        names.append(name)
    try:
        held = object.__getattribute__(o, "__dict__")
    except AttributeError:
        return None
    if type(held) is not dict or list(held) != names:
        return None
    return names


def _lift_constants(gm: torch.fx.GraphModule) -> list[torch.Tensor]:
    """Turns the graph's tensor constants into trailing placeholders."""
    consts = []
    lifted: dict[str, torch.fx.Node] = {}
    placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
    last = placeholders[-1] if placeholders else None
    for node in list(gm.graph.nodes):
        if node.op != "get_attr":
            continue
        value = getattr(gm, node.target)
        if not isinstance(value, torch.Tensor):
            continue
        if value.grad_fn is not None:
            # Made by the autograd graph of one run, not held across runs.
            raise _Refused(
                f"it reads {node.target} ({tuple(value.shape)}), which has a grad_fn ({value.grad_fn.name()})"
            )
        if node.target not in lifted:
            if last is None:
                with gm.graph.inserting_before(next(iter(gm.graph.nodes))):
                    ph = gm.graph.placeholder(f"const_{len(consts)}")
            else:
                with gm.graph.inserting_after(last):
                    ph = gm.graph.placeholder(f"const_{len(consts)}")
            ph.meta = dict(node.meta)
            last = ph
            lifted[node.target] = ph
            consts.append(value)
        node.replace_all_uses_with(lifted[node.target])
        gm.graph.erase_node(node)
    for target in lifted:
        delattr(gm, target)
    gm.graph.lint()
    gm.recompile()
    return consts


def _same_memory(gm: torch.fx.GraphModule, tensors: list[Any]):
    """For each node of ``gm`` a key that two nodes have in common if their
    tensors may be over the same memory, and the nodes that stand for
    tensors. ``tensors`` are the traced call's values of the placeholders.
    It errs towards one key. Two nodes share memory if one is made of the
    other by an operator whose schema says its result is an alias of that
    argument (the views, ``detach``, ``expand``, ``as_strided``, ``real``,
    ``reshape`` and ``contiguous``, which may copy; an in-place operator's
    result and ``out=``), by ``.data``, by taking an item of a list of such
    tensors, or by a call of anything that is no operator; and two
    placeholders do if the traced call's tensors were in one storage (a
    region whose graph is split is entered only by a call whose tensors
    share memory as the traced call's did: see _overlap)."""
    key: dict[torch.fx.Node, torch.fx.Node] = {}

    def find(n):
        while key.setdefault(n, n) is not n:
            key[n] = n = key[key[n]]
        return n

    tensor_nodes = set()
    # The first placeholder of each storage, by the storage's address.
    first_in: dict[int, torch.fx.Node] = {}
    for n, t in zip(gm.graph.find_nodes(op="placeholder"), tensors):
        if isinstance(t, torch.Tensor):
            tensor_nodes.add(n)
            first = first_in.setdefault(t.untyped_storage()._cdata, n)
            key[find(n)] = find(first)
    for n in gm.graph.nodes:
        if n.op in ("placeholder", "output"):
            continue
        made = pytree.tree_leaves(n.meta.get("val"))
        if any(isinstance(v, torch.Tensor) for v in made):
            tensor_nodes.add(n)
        schema = getattr(n.target, "_schema", None)
        if schema is None:
            over = [a for a in n.all_input_nodes if a in tensor_nodes]
        elif all(r.alias_info is None for r in schema.returns):
            over = []
        else:
            over = [
                y
                for i, a in enumerate(schema.arguments)
                if a.alias_info is not None
                for y in pytree.tree_leaves(
                    n.args[i] if i < len(n.args) else n.kwargs.get(a.name)
                )
                if isinstance(y, torch.fx.Node)
            ] or list(n.all_input_nodes)
        for a in over:
            key[find(n)] = find(a)
    return {n: find(n) for n in gm.graph.nodes}, tensor_nodes


def inputs_written(gm: torch.fx.GraphModule, tensors: list[Any]) -> set[int]:
    """The inputs of ``gm``, by position, that an operator of its graph may
    write: an argument its schema marks as written, or a statistic of one
    of stays.UNDECLARED, may be over the input's memory (_same_memory, which
    errs towards "it may"). ``tensors``: the traced call's values of the
    placeholders. What a node that calls no operator writes is the
    callable's own, and not said here."""
    memory, _ = _same_memory(gm, tensors)
    written = set()
    for n in gm.graph.nodes:
        schema = getattr(n.target, "_schema", None) if n.op == "call_function" else None
        if schema is None:
            continue
        listed = schema.name.partition("::")[2] in _stays.UNDECLARED
        for i, a in enumerate(schema.arguments):
            declared = a.alias_info is not None and a.alias_info.is_write
            if declared or (listed and a.name in _stays.STATISTICS):
                x = n.args[i] if i < len(n.args) else n.kwargs.get(a.name)
                written.update(
                    memory[y]
                    for y in pytree.tree_leaves(x)
                    if isinstance(y, torch.fx.Node)
                )
    placeholders = gm.graph.find_nodes(op="placeholder")
    return {i for i, n in enumerate(placeholders) if memory[n] in written}


def _unwritten(consts, pipeline):
    """For each constant under a torch.vm.Unwritten that holds, the version
    counter it is to keep; None for the others. ``pipeline``: the trace's."""
    if pipeline is None:
        return [None] * len(consts)
    from torch.vm._unwritten import watched

    return [watched(c) for c in consts]


def _const_homes(args, consts):
    """Where a region's constants (the tensors its body read that aren't
    inputs) are kept by what it was given: (dict, key, tensor) for each one
    that is a parameter, a buffer or an attribute of a module among ``args``
    (or of a submodule), or an attribute of another object among them. The
    region only runs while each of those still holds its tensor: they are
    added to its reads (see _region_of_graph)."""
    want = {id(c): c for c in consts}
    homes = []
    if not want:
        return homes

    def look(d):
        if type(d) is dict or isinstance(d, dict):
            for key, value in d.items():
                if id(value) in want:
                    homes.append((d, key, value))

    seen = set()
    for a in args:
        if isinstance(a, torch.nn.Module):
            for m in a.modules():
                if id(m) not in seen:
                    seen.add(id(m))
                    look(m._parameters)
                    look(m._buffers)
                    look(m.__dict__)
        elif not isinstance(a, torch.Tensor):
            look(getattr(a, "__dict__", None))
    return homes


def _tree_holders(args, plan, inner=False):
    """The containers, pytree nodes and functions made of parts (see
    _made_of; with their cells) inside the args a region reads as trees (with
    the nodes' own ``__dict__``): what `func` checks by structure and leaf on
    every call. ``inner``: with the lists, dicts and other holders that a
    namedtuple holds (pytree flattens it through them; without, a namedtuple
    is a holder and what it holds are its leaves)."""
    out = []
    seen: set[int] = set()
    todo = [a for a, p in zip(args, plan) if p is not None and p[0] == "tree"]
    while todo:
        x = todo.pop()
        t = type(x)
        if id(x) in seen:
            continue
        seen.add(id(x))
        if t is list or t is tuple:
            todo.extend(x)
        elif t is dict:
            todo.extend(x.values())
        elif (made := _made_of(x)) is not None:
            # The body reads the cells: the region is handed what they hold.
            if t is types.FunctionType:
                out.extend(x.__closure__ or ())
            todo.extend(made[1])
        elif _is_tree(x):
            node = pytree.SUPPORTED_NODES.get(pytree._get_node_type(x) if inner else t)
            attrs = getattr(x, "__dict__", None)
            if attrs is not None:
                out.append(attrs)
            todo.extend(node.flatten_fn(x)[0] if node is not None else _flatten(x)[0])
        else:
            continue
        if t is not tuple:
            out.append(x)
    return out


def _places(args, plan):
    """Where the holders of _tree_holders are inside the args as the call
    hands them over, for those a region can come by again without running
    code of the program: ``(holder, arg, steps)`` for each way to one through
    exact lists, tuples and dicts alone, a step being ``(0, n)`` for item n of
    a list or a tuple and ``(1, n)`` for the n-th value of a dict (see
    exec/identity.rs). And the ids of the holders that are (also) somewhere
    with no such way to it: inside a pytree node, a namedtuple (at any
    depth) or a function made of parts, a cell, a node's own ``__dict__``."""
    placed: list[tuple[Any, int, list[tuple[int, int]]]] = []
    inside: list[Any] = []
    unplaced: set[int] = set()
    todo: list[tuple[Any, int, tuple[tuple[int, int], ...]]] = [
        (a, i, ())
        for i, (a, p) in enumerate(zip(args, plan))
        if p is not None and p[0] == "tree"
    ]
    while todo:
        x, i, steps = todo.pop()
        t = type(x)
        if t is list or t is tuple:
            todo.extend((y, i, (*steps, (0, n))) for n, y in enumerate(x))
        elif t is dict:
            todo.extend((y, i, (*steps, (1, n))) for n, y in enumerate(x.values()))
        elif (made := _made_of(x)) is not None:
            if t is types.FunctionType:
                unplaced.update(map(id, x.__closure__ or ()))
            inside.extend(made[1])
        elif _is_tree(x):
            node = pytree.SUPPORTED_NODES.get(pytree._get_node_type(x))
            attrs = getattr(x, "__dict__", None)
            if attrs is not None:
                unplaced.add(id(attrs))
            inside.extend(node.flatten_fn(x)[0] if node is not None else _flatten(x)[0])
        else:
            continue
        if t is not tuple:
            placed.append((x, i, list(steps)))
    unplaced.update(map(id, _tree_holders(inside, [("tree",)] * len(inside), True)))
    return placed, unplaced


def _one_or_two(reads, holders, placed, unplaced):
    """``(why the trace is no region or None, what func asks or None)`` for
    the ``holders`` inside the arguments that a region finds again by where
    they are (_tree_holders), once the reads made from them are dropped
    (``reads``, after ``forget``). The trace knows an object by its identity:
    of a holder that what is left of the reads still leads to (a global, an
    attribute, an item of something else, a cell), what the run read the
    other way (an item, its length, that it is the same object) is the
    argument's to the graph and to the outputs. That holds on a call whose
    argument holds that very object there, and of a holder the reads did not
    lead to on a call where it is none of the objects they led to: an
    Identity (exec/identity.rs) of the holders at their places (``placed``,
    see _places), which func asks of every call. It asks the same of the
    places among themselves: a region finds what it writes to, and what it
    hands on, at ONE place, and that is the object the code would come by
    only where the places that held one object hold one, and those that
    held two hold two. A holder the reads lead to
    that is somewhere func cannot come by without running code of the
    program (``unplaced``), or that came into the arguments during the run,
    is no region."""
    at_places = {id(h) for h, _, _ in placed}
    for k in reads.values(holders):
        if id(holders[k]) in unplaced or id(holders[k]) not in at_places:
            return (
                f"its run came by a {type(holders[k]).__name__} inside its arguments "
                "another way too, and a region finds an argument's by where it is: "
                "on a later call the two ways may lead to two objects"
            ), None
    identity = _rust().Identity(placed, reads) if placed else None
    return None, identity if identity is not None and identity.needed else None


# The tensors the traced regions gave the program, by id: (a weak reference,
# its region's name, which output). An input of a later trace that is one of
# them says so in its type (TensorType.made_by). The references have no
# callback: one would run, as Python code, at whichever instruction of the
# program drops the tensor.
_made: dict[int, tuple[Any, str, int]] = {}


def _made_by(x: torch.Tensor) -> tuple[str, int] | None:
    entry = _made.get(id(x))
    return entry[1:] if entry is not None and entry[0]() is x else None


def _input_types(args, plan, types, consts):
    """torch.vm Types of the graph's inputs: tensor args' from what the VM
    recorded (``types``, by arg), container leaves', floats' and constants'
    exact."""
    from torch.vm import _types

    out = []
    floats = []
    for a, p, t in zip(args, plan, types or [None] * len(args)):
        if p is None:
            continue
        if p[0] == "tensor":
            out.append(_types.from_rust(t, a))
            out[-1].made_by = _made_by(a)
            continue
        if p[0] == "float":
            floats.append(_types.FloatType(p[1]))
            continue
        if p[0] == "equal":
            continue
        leaves: list[Any] = []
        _walk(a, leaves, [])
        for x in leaves:
            if isinstance(x, torch.Tensor):
                out.append(_types.exact(x))
                out[-1].made_by = _made_by(x)
    return out + floats + [_types.exact(c, const=True) for c in consts]


def _overlap(tensors, consts, gm, lowered, unlowered, pipeline):
    """How the tensors of a traced call stand to one another in memory (see
    exec/overlap.rs): every region is entered only by a call whose tensors
    stand so again, whatever runs for its graph, and what is made of a graph
    is made for that too: with ``lowered`` and a graph that may write to a
    tensor, also for where in its storage each tensor that overlaps another
    starts. Refuses a trace with a tensor whose place cannot be said: it is
    not taken to be apart from the others. And one whose graph block passes
    are given and that may name a place in a storage outside the elements of
    a node's arguments (stays.py): what is made of a graph is handed its
    tensors' own elements. The graph as traced hands every operator the
    call's own tensors, whose storages are all there (so does one whose
    results only the graph as traced makes, ``unlowered``: see results.py).
    ``pipeline``: the trace's."""
    passed = lowered and _passed(gm, unlowered, pipeline)
    named = _stays.names(gm) if passed else None
    if named is not None:
        raise _Refused(
            f"{named}, and what a lowering makes has its tensors' own elements"
        )
    overlap = _rust().Overlap(tensors, consts, lowered and _stays.writes(gm))
    if overlap.unplaced is not None:
        raise _Refused(overlap.unplaced)
    return overlap


def _passed(gm, unlowered, pipeline) -> bool:
    """Whether block passes are given the graph of a trace that is not on a
    list that runs every graph as traced. ``unlowered``: why not, if the
    results of the traced call are what no lowering hands back (results.py).
    ``pipeline``: the trace's."""
    if pipeline is None:
        return True
    return unlowered is None and pipeline.lowers(gm)


# What a graph's code spells out: a node's argument of one of these classes
# is the same for two graphs with the same code.
_SPELLED = (
    *(int, float, bool, str, complex, bytes, type(None), type(Ellipsis)),
    *(torch.dtype, torch.device, torch.layout, torch.memory_format),
)


def _named(gm):
    """The objects a graph's code only names: the functions its nodes call,
    what they are handed that is no node and no plain value, and the
    attributes of the module it reads (the tensors among those are the
    region's constants by now; what is left is an object the trace was
    handed, such as the torch.Generator of `torch.rand(8, generator=g)`).
    Two graphs with the same code may name different ones, and what is made
    of a graph holds its own."""
    named = []

    def leaf(a):
        if not isinstance(a, (torch.fx.Node, *_SPELLED)):
            named.append(a)
        return a

    for n in gm.graph.nodes:
        if n.op == "call_function":
            named.append(n.target)
        elif n.op == "get_attr":
            named.append(getattr(gm, n.target))
        torch.fx.node.map_aggregate((n.args, n.kwargs), leaf)
    return named


def _compile(
    name,
    gm,
    example,
    consts,
    input_types,
    shares,
    pipeline,
    unlowered=None,
    logged=None,
):
    """What a region runs for its graph, and whether
    a lowering has taken the execution over (Pipeline.__call__: the one
    place that says so; without a pipeline Inductor has). ``pipeline``: the
    block passes of the trace's own function (``running``), which are
    handed ``input_types`` (_input_types). ``shares``:
    how the traced call's tensors stand in memory, as a key (_overlap).
    ``unlowered``: why
    block passes are not given the graph, if the results of the traced call
    are what no lowering hands back (results.py). ``logged``: the graph of
    the trace's operator log, with ``gm``'s inputs, where ``gm`` is rebuilt
    from that log for the block passes: what runs where no pass takes the
    execution over (Pipeline.__call__)."""
    from torch._inductor.compile_fx import compile_fx

    if pipeline is None:
        named = _named(gm)
        key = (
            gm.code,
            tuple(_meta(t, "an input") for t in example + consts),
            torch.is_grad_enabled(),
            # What is made of a graph is made for the state of the thread
            # it is made in (see _compile_vm).
            _rust()._ambient_word(),
            shares,
            tuple(map(id, named)),
        )
        if key not in _compiled:
            # Keeps what the key names by address.
            _compiled[key] = (compile_fx(gm, example + consts), named)
            stats["compiled"] += 1
        else:
            stats["reused"] += 1
        return _compiled[key][0], True
    return _compile_vm(
        name, gm, example, consts, input_types, shares, pipeline, unlowered, logged
    )


def _compile_vm(
    name,
    gm,
    example,
    consts,
    input_types,
    shares,
    pipeline,
    unlowered=None,
    logged=None,
):
    # Regions with the same graph and input metadata share the passes' output,
    # unless a pass read a weight's value. Those traced in the same autocast
    # state: a lowering compiles for the state it is called in (AOT Autograd
    # turns autocast off around its backward only if it compiled under it).
    # And those traced under the same word (exec/ambient.rs), for the same
    # reason: what is made of a graph is made for the state of the thread it
    # is made in (the dtype of `torch.ones(8)` is the default dtype of that
    # moment), which is the word of the trace that makes it, and a region is
    # entered only under the word of its trace.
    # The same graph: the same code, naming the same objects (see _named),
    # and given to block passes or not for the same reason. And the same
    # graph of the log that runs where no pass takes the execution over:
    # two logs may be rebuilt to one graph.
    named = _named(gm)
    if logged is not None:
        named += _named(logged)
    key = (
        pipeline,
        gm.code,
        tuple(
            _meta(t, "an input") if isinstance(t, torch.Tensor) else float
            for t in example + consts
        ),
        torch.is_grad_enabled(),
        autocast_on().raw_repr(),
        _rust()._ambient_word(),
        shares,
        tuple(map(id, named)),
        unlowered,
        None if logged is None else logged.code,
    )
    own = (*key, tuple(map(id, consts)))
    for k in (key, own):
        # What a pass kept under torch.vm.Unwritten stands while those guards do.
        if k in _compiled and _compiled[k][2] == _unwritten(consts, pipeline):
            stats["reused"] += 1
            return _compiled[k][0], _compiled[k][4]
    compiled, const_read, taken_over = pipeline(
        name, gm, example + consts, input_types, unlowered, logged
    )
    # Keeps the constants, and what the code names, alive while their ids key
    # the entry.
    entry = (compiled, consts, _unwritten(consts, pipeline), named, taken_over)
    _compiled[own if const_read else key] = entry
    stats["compiled"] += 1
    return compiled, taken_over


def check(name: str, mine, theirs) -> None:
    """Debugging: compares a region's outputs with its version's (see
    TORCH_RUST_REGION_CHECK)."""

    def same(a, b, where):
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype:
                return (
                    f"{where}: {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
                )
            if not torch.allclose(
                a.detach().float(), b.detach().float(), rtol=1e-3, atol=1e-3
            ):
                return f"{where}: values differ by {(a.detach().float() - b.detach().float()).abs().max().item()}"
            return None
        if type(a) is not type(b):
            return f"{where}: {type(a).__name__} vs {type(b).__name__}"
        if isinstance(a, (list, tuple)):
            if len(a) != len(b):
                return f"{where}: length {len(a)} vs {len(b)}"
            return next(
                (
                    m
                    for m in (
                        same(x, y, f"{where}[{i}]")
                        for i, (x, y) in enumerate(zip(a, b))
                    )
                    if m
                ),
                None,
            )
        if isinstance(a, dict):
            if list(a) != list(b):
                return f"{where}: keys {list(a)} vs {list(b)}"
            return next(
                (m for m in (same(a[k], b[k], f"{where}[{k!r}]") for k in a) if m), None
            )
        if type(a) in _IMMUTABLE and a != b:
            return f"{where}: {a!r} vs {b!r}"
        if type(a) in _ITERATORS or type(a) in (enumerate, zip):
            return None
        if type(a) not in _IMMUTABLE and a is not b and not _is_tree(a):
            return f"{where}: different {type(a).__name__} objects: {getattr(a, '__qualname__', a)!r} closure={getattr(a, '__closure__', None) is not None}"
        return None

    for i, (a, b) in enumerate(zip(mine, theirs)):
        m = same(a, b, f"output {i}")
        if m:
            print(f"region {name}: MISMATCH {m}", flush=True)


def _span_checks(checks):
    """A span's checks (no guard makes them) as (kind, arg, expected); its
    tensor args checked in one TreeChecks call."""
    out: list[tuple[str, Any, Any]] = []
    tensors: list[tuple[int, torch.Tensor]] = []
    for c in checks:
        kind = c[0]
        if kind == "grad_enabled":
            out.append((kind, None, c[1]))
        elif kind == "null":
            out.append((kind, c[1], None))
        elif kind == "tensor":
            tensors.append((c[1], c[2]))
        elif kind == "value":
            out.append((kind, c[1], (type(c[2]), c[2])))
        elif kind == "ints":
            out.append((kind, c[1], tuple(c[3])))
        elif kind == "is":
            out.append((kind, c[1], _Pinned(c[2])))
        elif kind == "set":
            out.append((kind, c[1], c[2]))
        else:
            raise _Refused(f"a span can't check {kind}")
    if tensors:
        out.append(
            (
                "tensors",
                tuple(i for i, _ in tensors),
                _rust().TreeChecks(tuple(t for _, t in tensors)),
            )
        )
    return out


def _quick(args, plan, own_checks):
    """What the checks of a region's args imply that the executor can ask
    before anything else of the region runs (region::call), so that a place
    with many regions (one per layer of a loop, one per input size) passes
    over the others for nanoseconds each: ("arg", i, by identity, what) and
    ("tensors", args, TreeChecks) from a span's own checks, and ("item", i,
    j, by identity, what) for the items of an exact tuple or list arg that
    are leaves checked by value or by identity, or ("tree", i, TreeChecks)
    for a container arg of tensors and plain values, whole (its tensors'
    metadata too: a region for another input size held in a tuple is passed
    over, not entered and turned down). Each is one of the checks func makes
    anyway, so a region passed over here is one func would turn down."""
    simple = (int, bool, str, type(None))
    out: list[tuple[Any, ...]] = []
    for kind, i, want in own_checks:
        if kind == "is":
            out.append(("arg", i, True, args[i]))
        elif kind == "value" and want[0] in simple:
            out.append(("arg", i, False, want[1]))
        elif kind == "tensors":
            out.append(("tensors", list(i), want))
    for i, (a, p) in enumerate(zip(args, plan)):
        if p is None or p[0] != "tree":
            continue
        if p[3] is not None and p[3].quick:
            out.append(("tree", i, p[3]))
            continue
        if type(a) not in (tuple, list):
            continue
        for j, x in enumerate(a):
            if type(x) in simple:
                out.append(("item", i, j, False, x))
            elif (
                type(x) not in (list, tuple, dict)
                and _made_of(x) is None
                and not _is_tree(x)
                and _leaf_check(x, "")[0] is _IS
            ):
                out.append(("item", i, j, True, x))
    return out


def _keys(args, plan, checks):
    """What the checks of a region's args pin to one object or to one small
    value, as (arg, item or None, what): an arg checked by identity, an int,
    bool, None or str arg checked by value, a bound method whose ``__self__``
    is checked by identity, and the items of an exact tuple or list arg that
    are any of these. A place with many regions
    (one per layer of a loop) finds the one for a call by these (see
    exec/region.rs's Variants) instead of asking each. Every entry is implied
    by a check the region makes anyway (the guard's, a quick one, func's), so
    a call that differs in one is a call the region would turn down."""
    simple = (int, bool, str, type(None))

    def by_identity(x) -> bool:
        return (
            type(x) not in (list, tuple, dict)
            and _made_of(x) is None
            and not _is_tree(x)
            and _leaf_check(x, "")[0] is _IS
        )

    def pinned(x) -> bool:
        # A bound method made anew on every read counts by what it is bound
        # to (the key takes a method object that way).
        return (
            type(x) in simple
            or by_identity(x)
            or (type(x) is types.MethodType and by_identity(x.__self__))
        )

    out: list[tuple[int, int | None, Any]] = []
    for c in checks:
        if c[0] == "is" or (c[0] == "value" and type(c[2]) in simple):
            out.append((c[1], None, c[2]))
    for i, (a, p) in enumerate(zip(args, plan)):
        if p is None:
            continue
        if p[0] == "equal" and p[1] is str:
            out.append((i, None, a))
        elif p[0] == "tree" and type(a) is types.MethodType:
            if by_identity(a.__self__):
                out.append((i, None, a))
        elif p[0] == "tree" and type(a) in (tuple, list):
            out.extend((i, j, x) for j, x in enumerate(a) if pinned(x))
    return out


_DROPPED = {
    "settled": "most regions traced at its place never ran again (each call differs in what a region is traced for: a size, an object, a value), so those that never ran were dropped and the place takes no new one",
    "barren": "it is found by which object (or value) an argument is, and that was another on every call: its regions never ran, so they were dropped and the place takes no new one",
    "gone": "an object it was traced for (an argument it is found by, or something its trace read by identity) no longer exists, so it can never run again and was dropped",
    "planned": "its code was planned again for an instruction that a later trace of it found no region can hold, and the place is no part of the new plan: the region went with the plan it was part of",
}


def _dropped(func, why: str) -> None:
    """The region whose function is ``func`` was dropped by its place (see
    exec/region.rs's Variants::room and Table::reap). "barren": it never
    ran, and neither did the regions traced after it, each for another
    object or value where the place tells its regions apart; "settled": it
    never ran again, like most regions of its place that had the time to;
    "gone": an object it is found or checked by died; "planned": the plan
    of its code went for one made again that its place is no part of
    (exec/mod.rs, where value_reads::again is asked). Its trace is no region
    any more, and what the trace read is let go. "registered": abc's counter
    of registrations is past what its trace read (exec/reads.rs `outgrown`),
    so every check of it fails from now on; the place no longer looks it up
    and what the trace read is let go, and its record stays as it was."""
    record = func.record
    if why == "registered":
        # No call can enter it again, as before the place let go of it (every
        # check of it failed on the counter): the record says what it said
        # then, a region with its runs and the miss that found the counter
        # moved, which the reads counted and no longer hold.
        if record.reads is not None:
            n, what = record.reads.misses
            if n:
                key = f"read: {what}"
                record.misses[key] = record.misses.get(key, 0) + n
        record.reads = None
        return
    record.state = "refused"
    record.why = _DROPPED[why]
    if why == "planned":
        record.why += f", after {record.runs} run(s)"
    record.reads = None
    stats["refused"] += 1


def _unmade(func, why: str) -> None:
    """The region whose function is ``func`` is not handed over, for ``why``:
    code that no instruction of the traced body called ran under its trace
    (exec/foreign.rs), or what the region would ask at its next entry is
    not what is there once the trace has let go of everything it held
    (exec/region.rs, Variant::parted). Decided at the trace's gate, in
    exec/region.rs's trace, and nowhere else."""
    record = func.record
    record.state = "refused"
    record.why = why
    record.reads = None
    stats["refused"] += 1


def _not_added(func, why: str) -> None:
    """The region whose function is ``func`` was traced and the plan of its
    code could not take it (exec/mod.rs's add_region): its trace is no
    region, and what the trace read is let go."""
    record = func.record
    record.state = "refused"
    record.why = f"the plan of its code could not take the region: {why}"
    record.reads = None
    stats["refused"] += 1


def _span_holds(checks, args) -> bool:
    same = _rust()._same
    for kind, i, want in checks:
        if kind == "grad_enabled":
            ok = torch.is_grad_enabled() == want
        elif kind == "null":
            ok = args[i] is NULL
        elif kind == "tensors":
            ok = want.leaves(tuple(args[j] for j in i)) is not None
        elif kind == "value":
            ok = _same_value(args[i], *want)
        elif kind == "ints":
            ok = same(args[i], want)
        elif kind == "set":
            # Not `==`: a set of 1 and one of True or of 1.0 are equal.
            ok = (
                type(args[i]) is set
                and len(args[i]) == len(want)
                and all(any(same(x, y) for y in want) for x in args[i])
            )
        else:
            ok = want.holds(args[i])
        if not ok:
            return False
    return True


def _held(outs, old, given, args=(), pinned=(), rebuilt=None, hidden=()) -> list[Any]:
    """The lists, dicts, sets, iterators and dataclass instances among
    ``outs`` (and in what a region builds for them) that were there before
    the traced run, which the run came by through something it read (a
    global, an attribute, an item, a cell) rather than through its arguments
    (``given``). A region hands back the very object, as it does one an
    argument holds: only what the run itself made is built anew (the
    dataclass instances among those are appended to ``rebuilt``). Each is added
    to ``old`` (which tells _template) and returned: a later call must come
    by the same object (see _lost).

    One that is neither raises _Refused: the run is not seen to make it
    (exec/made.rs: a display, a comprehension, a class or a copy-maker
    called, GET_ITER of a list), and no read leads to it from what was there
    before (that the run read FROM it says nothing: it reads what it made
    too). The trace's object handed back would have the traced call's
    content, and a copy would not be the object the program holds.

    An iterator the run made is made again from what it is over, which is
    judged the same way: the list or the dict it loops over is the
    program's own or one the run made, never a copy of one that was there
    before. A tuple is built anew, of its items by their rules: one inside
    an argument is another tuple on every call. Not a tuple of a class whose
    objects have a ``__dict__`` (whole.py ``roomy``: a subclass of tuple or
    of a namedtuple): the program can give it an attribute at any time, so
    one the reads lead to from what was there before is the program's own
    like a list, handed back as the object it is and returned here. One
    that no read leads to raises _Refused like a list that is not seen
    made: the record of what a run makes names no tuple, so nothing shows
    whose it is, and a region does not make it again on a guess.

    A bound method is the trace's own object wherever a region hands it on.
    One that was there before (a read leads to the method itself) is the
    program's. One that an attribute load of the run bound is the right one
    on a later call only if what it is bound to is found again as the same
    object, by a read or as one of the arguments that are checked by
    identity (``args`` at ``pinned``). Bound to anything else (a list the
    run made, a tensor it computed, an argument found by its structure), it
    raises _Refused.

    One that a region finds at a place of its arguments and that they also
    hold where the entry has no place for it (``hidden``, by id: _places)
    raises _Refused too: a region hands on the one at the place, and the
    entry cannot ask whether the other is that object still
    (exec/identity.rs)."""
    known, made = _rust()._region_known, _rust()._region_made
    held: list[Any] = []
    seen: set[int] = set()
    fixed = [args[i] for i in pinned]
    loose = [a for a in args if not any(a is f for f in fixed)]
    todo = list(outs)
    while todo:
        x = todo.pop()
        if isinstance(x, _BOUND):
            me = getattr(x, "__self__", None)
            if (
                me is None
                or isinstance(me, (types.ModuleType, type))
                or type(me) in _IMMUTABLE
                or any(x is a for a in args)
            ):
                continue
            if known(x, fixed):
                held.append(x)
            elif any(me is a for a in loose) or not known(me, fixed):
                raise _Refused(
                    f"it hands on a method of a {type(me).__name__} that its run made, "
                    "or that none of its reads leads to"
                )
            else:
                held.append(me)
            continue
        plain = isinstance(x, (list, dict, set)) or type(x) in _LOOPS
        names = None if plain else _init_fields(x)
        roomy = not plain and not names and _whole.roomy(x)
        if plain or names or roomy:
            if id(x) in seen or id(x) in old:
                # One a region finds at a place (an argument, a path).
                placed = type(old.get(id(x))) is tuple or any(x is a for a in args)
                if placed and id(x) in hidden:
                    raise _Refused(
                        f"it hands on a {type(x).__name__} that its arguments also "
                        "hold where a region cannot ask which object it is"
                    )
                continue
            seen.add(id(x))
            if not made(x):
                if known(x, given):
                    # (A tuple is entered as the object: _template asks
                    # for it by more than its address.)
                    old[id(x)] = x if roomy else True
                    held.append(x)
                    continue
                # (Also a tuple of whole.py: no instruction is seen to
                # make one, so one that no read leads to is neither shown
                # to be the run's nor the program's, and nothing is guessed.)
                raise _Refused(
                    f"it hands on a {type(x).__name__} that its run is not seen to make "
                    "and that none of its reads leads to"
                )
            if names and rebuilt is not None:
                rebuilt.append(x)
        if isinstance(x, (list, tuple, set)):
            todo.extend(x)
        elif isinstance(x, dict):
            todo.extend(x.values())
        elif type(x) in _LOOPS:
            todo.extend(_made_from(x))
        elif names:
            todo.extend(getattr(x, n) for n in names)
    return held


def _compared(plan, checks) -> list[Any]:
    """The objects among a traced call's arguments that the entry of its
    region compares by identity: an argument with an ``is`` check, and each
    leaf of an argument read as a tree that func compares so (_leaf_check).
    Nothing else among the arguments is the same object on a later call: an
    argument found by its structure (a list, a tuple, a dict, a namedtuple
    or another pytree node, a function made of parts) and the containers,
    tuples and cells inside it are other objects then."""
    out = [c[2] for c in checks if c[0] == "is"]
    for p in plan:
        if p is not None and p[0] == "tree":
            pinned = (want for kind, want in p[2] if kind == _IS)
            out.extend(w.kept if w.ref is None else w.ref() for w in pinned)
    return [x for x in out if x is not None]


def _lost(reads, held, given) -> str | None:
    """Why a region cannot hand back one of ``held`` (see _held), or None:
    nothing that is compared before the region is entered leads to the
    object, so a later call might use another one in its place. ``reads``:
    what the trace read, once what a region does not compare of it is
    dropped (``forget``); ``given``: the arguments the entry compares by
    identity (_compared)."""
    for x in held if reads is not None else ():
        if not reads.knows(x, given):
            return f"it hands on a {type(x).__name__} that was there before it ran and that nothing its entry compares leads to"
    return None


def _shared_container(outs, old=()) -> bool:
    """Whether a list, dict, set, iterator or dataclass instance is reachable
    twice from outs (a region makes each anew, so they'd no longer be the
    same; an iterator reaches what it is made from: see _made_from); one of
    ``old`` was there before the run and stays the one it is."""
    seen: set[int] = set()
    todo = list(outs)
    while todo:
        x = todo.pop()
        plain = isinstance(x, (list, dict, set)) or type(x) in _LOOPS
        names = None if plain else _init_fields(x)
        if plain or names:
            if id(x) in old:
                continue
            if id(x) in seen:
                return True
            seen.add(id(x))
        elif old and old.get(id(x)) is x:
            # The program's own tuple (_held): the object it is, with what
            # it holds; a region makes nothing of that.
            continue
        if isinstance(x, (list, tuple, set)):
            todo.extend(x)
        elif isinstance(x, dict):
            todo.extend(x.values())
        elif type(x) in _LOOPS:
            todo.extend(_made_from(x))
        elif names:
            todo.extend(getattr(x, n) for n in names)
    return False


def _region_of_graph(
    *,
    name,
    gm,
    logged,
    pipeline,
    example,
    n_tensors,
    args,
    plan,
    types,
    reads,
    result,
    written,
    handed_on,
    n_ops,
    own_checks,
    unread,
    rebuilt,
    placed,
    unplaced,
    word,
    autocast,
    below_autocast,
    given,
    checks,
):
    """The region of a traced call's graph, or None with the place's row
    written: the end of every trace (logtrace.py, whose graph is built from
    the operator log).
    ``example``: the graph's inputs, the first ``n_tensors`` of them
    tensors. ``result``: of the traced call, "tensors" (its results),
    "outputs" and "objects" (their description), "one" (_one_object), and where given
    "values", "repeatable", "floats" (the
    graph's scalar inputs computed from a call's float arguments, or None:
    a miss; logtrace.py). ``handed_on``: the objects that were there before
    the run and that the region hands back as the objects they are (_held).
    ``logged``: the graph of the trace's operator log (one call per record)
    and its inputs that no record takes, or None. THE REGION RUNS IT
    wherever no pass takes the execution over, on the call's own tensors
    and under the thread's own state, autocast included: it is ``gm``
    itself where no block pass is handed a graph, and where one is, ``gm``
    is what build.py's ``normalize`` rebuilds of the log for the passes,
    with the same inputs and constants. None: ``gm`` is the rebuilt graph
    and runs as before the log did (below autocast, whose casts are nodes
    of it).
    ``pipeline``: the block passes of the trace's own function, as the
    trace took them when it began (``running``); nothing here asks which
    function the thread is calling now.
    The other
    arguments are what the trace read before its body ran, by the names
    logtrace.py has for them."""
    lowered = pipeline is None or not pipeline.as_traced
    try:
        consts = _lift_constants(gm)
        second = None
        if logged is not None and logged[0] is not gm:
            second = logged[0]
            if list(map(id, _lift_constants(second))) != list(map(id, consts)):
                # The two are called with one list of inputs.
                raise _Refused(
                    "the graph rebuilt from its operator log has other constants than the log's"
                )
        where = "a tensor it reads from outside its arguments"
        keys = [_meta(const, where) for const in consts]
        if lowered:
            keys += [_meta(t, "an input") for t in example[:n_tensors]]
        if lowered and any(key.marked for key in keys):
            # What is made of a graph reads its tensors' memory as it is.
            raise _Refused(
                "a tensor with the conjugate or the negative bit under a lowering"
            )
        # Where the results were: a lowering is run for the graph's values,
        # and the region hands them out there.
        handed, unlowered = None, None
        if lowered:
            try:
                handed = _results.places(result["tensors"], example + consts)
            except _results.Unlowered as e:
                if pipeline is None:
                    raise _Refused(f"{e}, and its graph is lowered") from None
                unlowered = f"{e}, which only the graph as traced makes"
        overlap = _overlap(
            example[:n_tensors], consts, gm, lowered, unlowered, pipeline
        )
    except _Refused as e:
        stats["refused"] += 1
        _traced(name, "refused", str(e))
        if DEBUG:
            print(f"region {name}: refused: {e}")
        return None
    shares = overlap.key()
    input_types = None
    if pipeline is not None:
        input_types = _input_types(args, plan, types, consts)
    compiled, taken_over = _compile(
        name,
        gm,
        example,
        consts,
        input_types,
        shares,
        pipeline,
        unlowered,
        second,
    )
    # Where the results were, for whatever takes the execution over: the
    # function's own passes now, a trial's candidate later (bench.py).
    places = handed
    if not taken_over:
        # Operators run the graph, as traced or as passes rewrote it: its
        # results are where they made them.
        handed = None
        if logged is not None:
            # They are the operators of the log, each called as the run
            # called it: under the thread's autocast state, which is part
            # of the entry's word.
            unread, below_autocast = logged[1], False
    if overlap.two_storages and lowered:
        # What is made of a graph knows shared memory by its storage.
        stats["refused"] += 1
        why = "two of its tensors overlap in two storages"
        _traced(name, "refused", f"{why}: only the graph as traced runs on that")
        return None
    checked = False
    bound: Any = None
    identity: Any = None
    pins: list[Any] = []
    if reads is not None:
        # A constant the program binds anew (`m.seen = m.seen + y`) is no
        # longer what the body would read: its home is one of the reads,
        # whichever way the body came by it.
        for home, key, const in _const_homes(args, consts):
            reads.pin(home, key, const)
        # The containers among the args are the region's own to check, by
        # structure, on every call. What the run read of an object it made
        # is no check: every run of the region makes its own.
        its_dicts = [vars(o) for o in rebuilt if hasattr(o, "__dict__")]
        # What the region hands back as the object it is. (An object that is
        # itself an argument is handed back as the argument of the call.)
        kept = [x for x in handed_on if not any(x is a for a in args)]
        # Of the holders only what func's walk compares (forgotten.py).
        holders, partly, pins = _forgotten.split(reads, args, plan, placed, unplaced)
        # A tuple among ``kept`` that the walk finds by its structure is
        # that object on a call that has it at its place (whole.py).
        whole = [x for x in kept if _whole.roomy(x)]
        pins = _forgotten.hold(pins, whole, placed, unplaced)
        unled = reads.forget([*holders, *rebuilt, *its_dicts], partly)
        # What is forgotten is forgotten of an object: of one the run came
        # by a second way, the reads of that way are gone with it, and are
        # the argument's only on a call that brings that object.
        # (Not asked of the holders of an argument that is pinned whole:
        # nothing of them is forgotten, func compares the argument itself by
        # identity, and every read the run made on its way into it is an
        # entry check. Those reads lead to its holders, so the question
        # would refuse every such argument.)
        if unled is None:
            walked = [*holders, *partly]
            unled, identity = _one_or_two(reads, walked, placed, unplaced)
        if unled is None:
            # An object the region holds itself (one it hands back, the
            # target of a write) is the one the code would come by only on
            # a call whose checks lead to it. Asked HERE, of the reads as
            # the entry compares them: what was read from an argument that
            # is found by its structure is forgotten just above, and such
            # an argument is no start of the walk, unless func compares it,
            # or the object at a place of it, by identity (a pin). (The
            # target of a write is not looked for from a pin: as before.)
            compared = _compared(plan, checks)
            unled = _lost(reads, kept, [*compared, *_forgotten.pinned(pins)])
            unled = unled or written.unreachable(reads, compared)
            hidden = _tree_holders(args, plan, True)
            unled = unled or written.unseen(h for h in hidden if id(h) in unplaced)
        rebuilt.clear()
        if unled is not None:
            stats["refused"] += 1
            _traced(name, "refused", unled)
            return None
        stats["reads"] += len(reads)
        # The graph is for the constants' shapes and dtypes as well: checked
        # with the reads. Where every constant is checked, a lowering that
        # asked for it is bound to them, and hears when one's memory moved.
        bind = getattr(compiled, "bind", None)
        checked = reads.constants(consts, _unwritten(consts, pipeline)) == len(consts)
        if checked and bind is not None:
            from torch.vm._bound import Binding

            bound = Binding(bind, consts)
    if reads is not None:
        # After `forget`: an input the body also read from somewhere is the
        # one tensor the graph has for both.
        overlap.also_read(example[:n_tensors], reads.values(example[:n_tensors]))
    relation = overlap
    if not overlap.needed:
        overlap = None
    elif checked:
        # The reads say when a constant's data is somewhere else.
        reads.shares(overlap)
    # A region is for the word its trace started under, on a neutral thread:
    # what a body does after it changed either is not what a run under the
    # first word does. Asked here, as the last thing before the place gets
    # its row: exec/region.rs asks the same when it takes the region, with
    # nothing in between.
    changed = _rust()._not_neutral()
    if changed is None and _rust()._ambient_word() != word:
        changed = "it leaves the state of the thread another than it found"
    if changed is not None:
        stats["refused"] += 1
        _traced(name, "refused", changed)
        return None
    record = _traced(
        name,
        "region",
        ops=n_ops,
        inputs=len(example),
        constants=len(consts),
        reads=reads,
        effects=written.text,
        values=result.get("values", []),
        clock=_rust().Clock(),
    )
    for key in [key for key, entry in _made.items() if entry[0]() is None]:
        del _made[key]
    for k, t in enumerate(result["tensors"]):
        if isinstance(t, torch.Tensor):
            _made[id(t)] = (weakref.ref(t), name, k)
    if DEBUG:
        print(
            f"region {name}: {n_ops} ops, {len(example)} inputs + {len(consts)} constants"
        )
        if reads is not None and os.environ.get("TORCH_RUST_REGION_DEBUG") == "2":
            print(f"region {name}: checks {len(reads)} reads")
            print("\n".join(f"  read: {line}" for line in reads.describe()))

    if COUNT:
        name = f"{name} {n_ops}ops"

    # The places of the arguments that held one object, one of which the
    # outputs or the writes name (_one_object).
    one = result["one"]
    # The objects the writes go to that are an argument or held by the
    # region, each with the class its trace found it of (_writes.Written).
    held = result["objects"]
    targets = [(w, cls) for w, cls in written.classes if w[0] in ("arg", "obj")]
    scalars = result.get("floats")
    # The graph as traced: what a pass made of it raises errors of its own.
    as_traced = pipeline is not None and pipeline.as_traced
    repeatable = as_traced and result.get("repeatable", False)
    lent = _results.lent
    # WHAT THE REGION RUNS is one object, read at every entry: a trial of
    # the region (torch.vm.trial) puts a candidate in its place and takes
    # it out again, and has the region keep the inputs of its next runs
    # (bench.py). ``bench`` lives with ``func``; the place's row refers to
    # it weakly, so a region that is dropped lets go of its graph.
    of_log = pipeline is not None and logged is not None
    bench = _bench.Bench(
        name=name,
        pipeline=pipeline,
        form=_bench.Form(
            compiled, bound, handed, below_autocast, unread, repeatable, "as built"
        ),
        consts=consts,
        n_inputs=len(example),
        n_tensors=n_tensors,
        input_types=input_types,
        log=logged[0] if of_log else None,
        log_unread=logged[1] if of_log else [],
        built=result.get("built") if of_log else None,
        # (The graph the function's own block passes were handed, where
        # that is another than the log's.)
        gm=gm if logged is None or logged[0] is not gm else None,
        lowered=lowered,
        places=places,
        unlowered=unlowered,
        overlap=relation,
        word=word,
        autocast=autocast,
        repeatable=result.get("repeatable", False),
        wrote=result.get("wrote", True),
        grads=any(
            isinstance(t, torch.Tensor) and t.requires_grad for t in result["tensors"]
        ),
        reads=reads,
        checked=checked,
    )
    if bound is not None:
        reads.bound(bench.rebind)
        bench.told = True
    record.bench = weakref.ref(bench)
    # THE RUN AHEAD (exec/region.rs), for a lowering that names one
    # (vm.lower_to): `ahead` counts how the region's calls went. The entry
    # leaves the comparison of what the trace read to `func` only where
    # `func` checks nothing of a call but its tensors: what it does in front
    # of the comparison then runs no code of the program and reads nothing
    # the comparison is still to pass. `turns`: the calls of the region, on
    # any thread, that are between their run and their copies. `passed`:
    # whether the region's last comparison did. A place asks its newest
    # region first on every call, so one that is no longer for the
    # program's state would launch and take back at each of them: after a
    # comparison that failed, the next one is made in front of the launch.
    ahead = unfit = None
    turns: list[None] = []
    passed = [True]
    verdict, back = _rust()._region_ahead, _rust()._region_ahead_back
    if bound is not None and getattr(bound.call, "ahead", None) is not None:
        record.ahead = ahead = {}
        if (
            own_checks
            or one
            or pins
            or targets
            or identity is not None
            or scalars is not None
            or any(p is not None and p[0] != "tensor" for p in plan)
        ):
            unfit = "no launch ahead: the region's function checks more of a call than its tensors"
        else:
            reads.ahead()

    def func(region_args):
        if own_checks and not _span_holds(own_checks, region_args):
            record.misses["an argument"] = record.misses.get("an argument", 0) + 1
            if COUNT:
                counts[f"{name} CHECK"] = counts.get(f"{name} CHECK", 0) + 1
            return None
        why = [] if DEBUG else None
        inputs = _inputs(region_args, plan, why)
        if inputs is not None and any(
            region_args[j] is not region_args[i] for i, j in one
        ):
            inputs, why = None, ["which of its arguments' objects are one object"]
        if inputs is not None and pins and not _forgotten.same(pins, region_args):
            inputs, why = None, ["an object it knows by which object it is"]
        if inputs is not None and any(
            type(region_args[k] if kind == "arg" else held[k]) is not cls()
            for (kind, k), cls in targets
        ):
            inputs, why = None, ["the class of an object it stores into"]
        if inputs is not None and identity is not None:
            if not identity.holds(region_args):
                inputs, why = None, ["which of its arguments' objects are one object"]
        if inputs is not None and overlap is not None and not overlap.holds(inputs):
            inputs, why = None, ["how its tensors share memory"]
        if inputs is not None and scalars is not None:
            made = scalars(inputs[n_tensors:])
            if made is None:
                inputs, why = None, ["a number its arithmetic does not take"]
            else:
                inputs = inputs[:n_tensors] + made
        form = bench.form
        entry = None
        if inputs is not None:
            if bench.keeping is not None:
                # (A trial keeps calls that passed the comparison: asked
                # first where the entry left it to this function.)
                if ahead is not None and verdict(reads) & 2:
                    return None
                # Before anything of the region runs, and before an input
                # is handed over detached: the call as the program made it.
                entry = bench.keep(inputs)
            for i in form.unread:
                inputs[i] = inputs[i].detach()
        if COUNT:
            key = name if inputs is not None else f"{name} MISS"
            counts[key] = counts.get(key, 0) + 1
        if inputs is None:
            stats["misses"] += 1
            if why is None:
                why = []
                _inputs(region_args, plan, why)
            what = why[0] if why else "an argument"
            record.misses[what] = record.misses.get(what, 0) + 1
            if DEBUG:
                print(f"region {name}: miss on {what}")
            return None
        binding, handed, again = form.bound, form.handed, form.repeatable
        call, rest = (form.call, consts) if binding is None else (binding.call, ())
        # A region that copies its results out is one more of the thread
        # that holds a lowering's memory, until it has copied or leaves
        # another way (results.py, "Whose turn it is").
        turn = lent.depth if handed is not None else None
        fed, went = inputs, 0
        if ahead is not None:
            turns.append(None)
        try:
            if turn is not None:
                lent.depth = turn + 1
            if ahead is not None:
                # The comparison the entry left to this place, behind the
                # replay the lowering names for this call, if it names one:
                # not for a call a trial keeps or times, and not while
                # another call of the region still reads the results the
                # lowering keeps in one place. Nothing here raises what the
                # call would not raise without it.
                start, kept = getattr(call, "ahead", None), getattr(call, "kept", None)
                launch = unfit
                if launch is None and start is None:
                    launch = "no launch ahead: what the region runs now names none"
                elif launch is None and (entry is not None or record.timed is not None):
                    launch = "no launch ahead: a trial keeps the call, or kernel times are asked for"
                elif launch is None and len(turns) > 1:
                    launch = "no launch ahead: another call of the region has not handed out its results"
                elif launch is None and not passed[0]:
                    launch = "no launch ahead: the region's last comparison failed"
                elif launch is None:
                    try:
                        launch = start(*inputs)
                    except Exception as e:
                        launch = (
                            f"no launch ahead: the lowering raised {type(e).__name__}"
                        )
                # (What the kept launch will need is looked at in front
                # of the launch: an answer that is not as asked launches
                # nothing.)
                fit = type(launch) is tuple and len(launch) == 2 and callable(kept)
                went = verdict(reads, launch[0] if fit else None)
                passed[0] = not went & 2
                if went == 1:
                    try:
                        out = kept(launch[1])
                        if out is None:
                            raise TypeError("kept handed out no results")
                    except Exception as e:
                        # Not this call's run after all: it is taken back,
                        # and the call goes on as one not launched ahead.
                        back(launch[0])
                        went, launch = (
                            0,
                            f"taken back: the lowering's kept raised {type(e).__name__}",
                        )
                if went & 1:
                    what = "taken back" if went & 2 else "kept"
                elif type(launch) is str:
                    what = launch
                elif not fit:
                    what = "no launch ahead: the lowering's answer is no recording of the engine's with what kept is handed, or it has no kept"
                else:
                    what = "no launch ahead: not started (the data of a constant is not where the lowering is bound to it, the lowering named no recording of the engine's, or the CUDA runtime refused)"
                ahead[what] = ahead.get(what, 0) + 1
                if went & 2:
                    return None
                if went != 1 and binding is not None:
                    # (The comparison binds a lowering anew whose constant moved.)
                    call = binding.call
            if went == 1:
                record.runs += 1
            elif not form.below_autocast:
                out = _run_graph(record, again, call, *fed, *rest)
            else:
                with torch._C._ExcludeDispatchKeyGuard(autocast):
                    out = _run_graph(record, again, call, *fed, *rest)
            if handed is not None and out is not None:
                out = _results.hand_out(out, (*inputs, *consts), handed)
            if entry is not None and out is not None:
                entry.ran = True
            return out
        finally:
            if turn is not None:
                lent.depth = turn
            if ahead is not None:
                turns.pop()

    # For _dropped.
    func.record = record  # type: ignore[attr-defined]
    quick = _quick(given, plan, own_checks)
    keys = _keys(given, plan, checks)
    # The arguments of which the region checks a tensor or a container: a
    # call whose shape there is another than the trace began with is one
    # these checks turn down (exec/region.rs shape_atom).
    shaped = [
        i for i, p in enumerate(plan) if p is not None and p[0] in ("tensor", "tree")
    ]
    return (
        func,
        result["outputs"],
        result["objects"],
        checks,
        reads,
        quick,
        keys,
        written.templates,
        shaped,
        record.clock,
    )
