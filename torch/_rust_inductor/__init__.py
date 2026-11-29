# mypy: allow-untyped-defs
"""Compiles pure blocks of the torch._rust CFG executor with Inductor.

The executor calls ``trace_region`` on a run of a pure block's version (see
torch/_rust/src/exec/region.rs) with the block's params and inputs. It runs
the body once under ``make_fx`` on the real inputs, so the run is also the
trace, and compiles the aten graph with ``compile_fx``. Tensors the body read
that aren't inputs (module parameters and buffers) become extra graph inputs,
held by the region, so autograd reaches them.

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
import contextlib
import dataclasses
import functools
import gc
import inspect
import itertools
import logging
import math
import operator
import os
import re
import types
import weakref
from collections.abc import Callable
from typing import Any, TypeGuard

import torch
import torch.fx
import torch.utils._pytree as pytree
from torch.fx.experimental.proxy_tensor import (
    disable_proxy_modes_tracing,
    get_proxy_mode,
    make_fx,
    ProxyTorchDispatchMode,
    PythonKeyTracer,
    track_tensor_tree,
)
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.vm import _writes

from . import results as _results, shadow as _shadow, stays as _stays, undo as _undo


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
# Set by torch.vm: the block passes of the function it's running (a
# torch.vm._pipeline.Pipeline); None compiles with Inductor.
block_pipeline: Any = None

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
    hook that computes (``buffer + 1``) while make_fx finishes a graph is
    recorded into that graph, whose new constant is registered in turn,
    without end. ``program()`` puts the hooks back while the program's own
    code runs. The dicts are the program's: emptied and filled in place, in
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

    @contextlib.contextmanager
    def program(self, root: torch.nn.Module):
        """The program's code runs: its hooks are back, but for what fx
        registers on ``root``, its own module, while that code runs (a
        parameter the graph takes as a constant)."""
        register = root.register_parameter

        def quiet(name: str, param: torch.nn.Parameter | None) -> None:
            with _OwnModules():
                register(name, param)

        object.__setattr__(root, "register_parameter", quiet)
        self.__exit__()
        try:
            yield
        finally:
            self.__enter__()
            object.__delattr__(root, "register_parameter")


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


def _cpu_read(n: torch.fx.Node) -> bool:
    """A read of a CPU tensor's value (no sync), which torch.vm traces."""
    v = getattr(n.args[0], "meta", {}).get("val")
    return isinstance(v, torch.Tensor) and v.device.type == "cpu"


_CONTAINERS = (list, tuple, dict)


class _Scalar(float):
    """A float a region takes as a graph input (in torch.vm): while the region
    is traced, the Python arithmetic on it is recorded as graph nodes (the
    value is computed as on plain floats, so a graph run reproduces it
    exactly), so it may differ on the next call. Branching on it, comparing
    or hashing it specializes the region on the value of every input it came
    from: the region is checked on that value, and a call with another gets
    a region of its own. So does handing it to C code that reads the number
    inside it without calling any of its methods (``float(t)``, ``"%f" % t``,
    ``1j * t``, numpy): the executor reports those (exec/scalars.rs, to
    ``_scalars_read`` and ``_c_call``). The functions of ``math`` that
    compute a float from floats are recorded as graph nodes instead."""

    # expr: ("input", k) for the region's k-th float input, else (op, args)
    # with args _Scalars of the same trace or numbers. trace: the
    # _scalar_state of the trace that made it.
    __slots__ = ("expr", "deps", "trace")
    expr: tuple[Any, ...]
    deps: frozenset[int]
    trace: dict[str, Any] | None


# While a region is traced in torch.vm: the float inputs (by position among
# the graph's float inputs) it specialized on, and _DATA if it branched on a
# value it read from a tensor.
_scalar_state: dict[str, Any] | None = None
_DATA = -1


def _new_scalar(value: float, expr: tuple[Any, ...], deps: frozenset) -> _Scalar:
    s = _Scalar(value)
    s.expr = expr
    s.deps = deps
    s.trace = _scalar_state
    return s


def _plain(x):
    return float.__float__(x) if type(x) is _Scalar else x


def _is_float(x) -> bool:
    """Whether x can be a float input of a region: a float and nothing more
    (or the stand-in an earlier trace left in a frame, which is one). A float
    of a subclass (a ``numpy.float64``) is an object of its class: its
    arithmetic is its class's, a stand-in would not be one of it, and the
    region is found by which object it is, as for any other object."""
    t = type(x)
    return t is float or t is _Scalar


def _same_value(x, kind: type, want) -> bool:
    """Whether x is the value ``want`` of exactly the type ``kind``, as a
    region's check asks: not equal (0.0 and -0.0, True and 1, 1 and 1.0 are)
    but the same to whatever reads it, by the one rule of exec/exact.rs."""
    return type(x) is kind and _rust()._same(x, want)


def _tracer() -> PythonKeyTracer:
    """The tracer of the make_fx trace running (the region's)."""
    mode = get_proxy_mode()
    if mode is None or not isinstance(mode.tracer, PythonKeyTracer):
        raise AssertionError("no make_fx trace is running")
    return mode.tracer


_TUPLE_ITERATOR, _LIST_ITERATOR = type(iter(())), type(iter([]))


def _plain_result(x, depth=0):
    """x as the program is to see it once a trace is over: each _Scalar in it
    replaced by the float it is. Exact tuples and frozensets are rebuilt, and
    so is the iterator of a tuple (at the item it is at); exact lists, dicts
    (their keys too) and sets are changed in place (the run that was traced
    made them). The executor calls this on what a traced run leaves behind
    (see exec/region.rs); what it does not reach is _kept_by's to find."""
    t = type(x)
    if t is _Scalar:
        return float.__float__(x)
    if depth >= 16:
        return x
    if t is tuple or t is frozenset:
        new = [_plain_result(y, depth + 1) for y in x]
        return t(new) if any(a is not b for a, b in zip(new, x)) else x
    if t is list:
        for k, y in enumerate(x):
            z = _plain_result(y, depth + 1)
            if z is not y:
                x[k] = z
    elif t is dict:
        items = [
            (_plain_result(k, depth + 1), _plain_result(y, depth + 1))
            for k, y in x.items()
        ]
        if any(k is not old for (k, _), old in zip(items, x)):
            # In the order they were put in.
            x.clear()
            x.update(items)
        else:
            for k, y in items:
                if y is not x[k]:
                    x[k] = y
    elif t is set:
        new = [_plain_result(y, depth + 1) for y in x]
        if any(a is not b for a, b in zip(new, x)):
            x.clear()
            x.update(new)
    elif t is _TUPLE_ITERATOR or t is _LIST_ITERATOR:
        state = x.__reduce__()
        if len(state) == 3:
            seq = _plain_result(state[1][0], depth + 1)
            if seq is not state[1][0]:
                x = iter(seq)
                x.__setstate__(state[2])
    return x


def _holds(x, depth=0) -> bool:
    """Whether x is a _Scalar of the trace running, or an exact container (or
    the iterator of a tuple or a list, or the cell of a closure) that holds
    one."""
    t = type(x)
    if t is _Scalar:
        return _live(x)
    if t is types.CellType and depth < 4:
        try:
            return _holds(x.cell_contents, depth + 1)
        except ValueError:
            # An empty cell.
            return False
    if t is _TUPLE_ITERATOR or t is _LIST_ITERATOR:
        state = x.__reduce__()
        return len(state) == 3 and _holds(state[1][0], depth + 1)
    if depth < 4 and t in (tuple, list, set, frozenset):
        return any(_holds(y, depth + 1) for y in x)
    if depth < 4 and t is dict:
        return any(_holds(k, depth + 1) or _holds(y, depth + 1) for k, y in x.items())
    return False


def _kept_by(outs) -> str | None:
    """The class of an object among what a traced run hands on that keeps a
    stand-in for a float where _plain_result does not reach (a generator, a
    partial, an object the run made, an iterator over something else than a
    tuple or a list), or None. The program would get the stand-in out of it
    later: an object that is no float for code that asks its class. Looked
    for in what each output refers to itself, exact containers followed."""
    import gc

    def look(x, depth):
        t = type(x)
        if t is _Scalar or isinstance(x, (torch.Tensor, str, bytes, int, float, type)):
            return None
        if t in (tuple, list, set, frozenset, dict) and depth < 4:
            inner = [*x.keys(), *x.values()] if t is dict else x
            return next(
                (k for y in inner if (k := look(y, depth + 1)) is not None), None
            )
        if t is _TUPLE_ITERATOR or t is _LIST_ITERATOR:
            return None
        return t.__name__ if any(_holds(y) for y in gc.get_referents(x)) else None

    return next((k for o in outs if (k := look(o, 0)) is not None), None)


def _live(x) -> bool:
    """Whether x is a _Scalar of the trace running (one an earlier trace left
    in a frame is a plain float)."""
    return type(x) is _Scalar and _scalar_state is not None and x.trace is _scalar_state


def _arith(op, reflected=False):
    def method(self, other):
        if type(other) is not _Scalar and type(other) not in (int, float):
            return NotImplemented
        a, b = (other, self) if reflected else (self, other)
        value = op(_plain(a), _plain(b))
        if type(value) is not float or not (_live(a) or _live(b)):
            return value
        deps = frozenset().union(*(x.deps for x in (a, b) if _live(x)))
        return _new_scalar(
            value, (op, tuple(x if _live(x) else _plain(x) for x in (a, b))), deps
        )

    return method


def _unary(op):
    def method(self):
        value = op(float.__float__(self))
        if not _live(self):
            return value
        return _new_scalar(value, (op, (self,)), self.deps)

    return method


def _specializing(name):
    base = getattr(float, name)

    def method(self, *args):
        if _scalar_state is not None:
            _scalar_state["specialized"].update(
                *(a.deps for a in (self, *args) if _live(a))
            )
        return base(float.__float__(self), *map(_plain, args))

    return method


for _name, _op in (
    ("add", operator.add),
    ("sub", operator.sub),
    ("mul", operator.mul),
    ("truediv", operator.truediv),
    ("floordiv", operator.floordiv),
    ("mod", operator.mod),
    ("pow", operator.pow),
):
    setattr(_Scalar, f"__{_name}__", _arith(_op))
    setattr(_Scalar, f"__r{_name}__", _arith(_op, reflected=True))
for _name, _op in (("neg", operator.neg), ("pos", operator.pos), ("abs", operator.abs)):
    setattr(_Scalar, f"__{_name}__", _unary(_op))
for _name in (
    "__bool__",
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__int__",
    "__hash__",
    "__round__",
    "__trunc__",
    "__floor__",
    "__ceil__",
    "__format__",
    "__repr__",
    "__str__",
    "__divmod__",
    "__rdivmod__",
    "is_integer",
    "as_integer_ratio",
    "hex",
):
    setattr(_Scalar, _name, _specializing(_name))


# The functions of ``math`` that compute one float from numbers and do nothing
# else: called on a stand-in, the call is a node of the graph like the
# arithmetic on it, by id.
_FLOAT_MATH = {
    id(getattr(math, n))
    for n in [
        "sqrt",
        "exp",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "asinh",
        "acosh",
        "atanh",
        "pow",
        "fabs",
        "hypot",
        "degrees",
        "radians",
        "erf",
        "erfc",
        "gamma",
        "lgamma",
        "copysign",
        "fmod",
    ]
}
# Builtins that take an object as it is, or read a number only through its
# own methods (which record, or specialize), by id; those of them that call
# another function on what they are given when asked to by keyword.
_OBJECT_BUILTINS = {
    id(f)
    for f in (
        *(
            isinstance,
            issubclass,
            type,
            id,
            callable,
            abs,
            pow,
            round,
            divmod,
            min,
            max,
        ),
        *(sum, sorted, int, bool, str, repr, format, hash, tuple, list, dict, set),
        *(frozenset, zip, enumerate, reversed, iter, next),
    )
}
_KEYED = {id(min), id(max), id(sorted)}
# Methods of builtin types that store or hand on what they are given.
_OBJECT_METHODS = (
    (list, ("append", "insert", "extend")),
    (dict, ("__setitem__", "setdefault", "get", "update", "pop")),
    (set, ("add",)),
    (object, ("__setattr__",)),
)


def _reads_through_methods(callee, keywords: int) -> bool:
    """Whether C code ``callee``, handed a stand-in for a scalar input, leaves
    the number in it alone or reads it by the stand-in's methods: torch's own
    functions (the trace's torch-function mode sees the call), the builtins
    and methods listed above, the ``__new__`` of a builtin container, and a
    class whose objects Python code makes."""
    if id(callee) in _OBJECT_BUILTINS:
        return not (keywords and id(callee) in _KEYED)
    if isinstance(callee, type):
        new, init = callee.__new__, callee.__init__
        python = types.FunctionType
        return (new is object.__new__ or isinstance(new, python)) and (
            init is object.__init__ or isinstance(init, python)
        )
    module = getattr(callee, "__module__", None)
    owner = getattr(callee, "__self__", None)
    if owner is None:
        owner = getattr(callee, "__objclass__", None)
    name = getattr(callee, "__name__", None)
    if isinstance(owner, torch.Tensor) or (
        isinstance(module, str) and module.split(".")[0] == "torch"
    ):
        return True
    if isinstance(owner, type):
        if name == "__new__" and owner in (object, tuple, list, dict, set, frozenset):
            return True
        if any(issubclass(owner, c) and name in ns for c, ns in _OBJECT_METHODS[:3]):
            return True
        module = owner.__module__
    else:
        if any(isinstance(owner, c) and name in ns for c, ns in _OBJECT_METHODS):
            return True
        module = getattr(owner, "__name__", None)
    return isinstance(module, str) and module.split(".")[0] == "torch"


def _scalars_read(*objs) -> None:
    """The stand-ins among ``objs`` (and in the tuples, lists and dicts
    among them) were handed to code that reads the number without them
    seeing it (exec/scalars.rs): the region is checked on the value of the
    inputs each came from."""
    if _scalar_state is not None:
        _scalar_state["specialized"].update(
            *(x.deps for x in _floats_in(list(objs), []) if _live(x))
        )


def _c_call(callee, args, keywords: int, result):
    """The executor's report of a call that ran C code for ``callee`` itself
    with a stand-in among ``args`` (the receiver of a bound method first; the
    last ``keywords`` given by keyword): what the call's result is. A
    function of ``math`` computing a float from numbers gives a stand-in
    computed in the graph from its arguments; code that reads the number in
    another way has the region checked on the value (``_scalars_read``)."""
    live = [x for x in _floats_in(list(args), []) if _live(x)]
    if not live or _scalar_state is None:
        return result
    if callee is type and len(args) == 1:
        # What the program would be told of the float it passed. Of a
        # container that holds one it is told the container's class, which
        # reads nothing of the float.
        return float if type(args[0]) is _Scalar else result
    numbers = all(type(a) in (float, int, _Scalar) for a in args)
    if id(callee) in _FLOAT_MATH and numbers and not keywords and type(result) is float:
        deps = frozenset().union(*(x.deps for x in live))
        expr = (callee, tuple(a if _live(a) else _plain(a) for a in args))
        return _new_scalar(result, expr, deps)
    if not _reads_through_methods(callee, keywords):
        _scalars_read(*live)
    return result


def _has_floats(p) -> bool:
    return p is not None and (
        p[0] == "float" or (p[0] == "tree" and any(c[0] == _FLOAT for c in p[2]))
    )


# Whether _skip_tracer_frames has run.
_tracer_frames_skipped = False


def _skip_tracer_frames() -> None:
    """While a region's body is traced the executor runs the frames under it,
    so that what they read is recorded (torch/_rust/src/exec/reads.rs). The
    trace's own Python is not the body's. The executor leaves the frames of
    this file, of torch.fx and of torch.overrides to CPython and takes the
    frames they enter back (a function mode's handler calls the body's
    function). Those listed here run on CPython with everything they call:
    the float subclass, the handlers of the dispatch modes, the stand-in
    for ``autograd.Function.apply``, whose forward the graph calls anew on
    every run, and what the trace does for itself (the judgment of a
    call's operator, the node for a scalar's value, a refusal): a traced body runs only
    code the optimizer judged, and that is none of the body's."""
    global _tracer_frames_skipped
    if _tracer_frames_skipped:
        return
    _cfg_skip = _rust()._cfg_skip

    own = [
        *vars(_Scalar).values(),
        _RefuseImpure.__torch_dispatch__,
        ProxyTorchDispatchMode.__torch_dispatch__,
        _tracing_apply,
        _refusing_init,
        _opaque_call,
        _scalars_decide_no_size,
        _item_node,
        _refuse,
    ]
    for f in own:
        if hasattr(f, "__code__"):
            _cfg_skip(f, True)
    _tracer_frames_skipped = True


def _plain_tree(x) -> bool:
    t = type(x)
    if t is list or t is tuple:
        return all(map(_plain_tree, x))
    if t is dict:
        return all(map(_plain_tree, x.values()))
    if _made_of(x) is not None:
        # A float in a cell can't be swapped for the trace: it is a value.
        return False
    return not _is_tree(x) and (not isinstance(x, float) or t is float or t is _Scalar)


def _substitute(x, scalars, restore, n, locs, where):
    """x with each float leaf (in _walk's order) replaced by the next of
    `scalars`: lists and dicts changed in place (undone from `restore`:
    (container, key, what was there, what was put there)),
    tuples rebuilt. `n` counts leaves; `locs` gets (arg, leaf index) per
    float."""
    t = type(x)
    if t is float or t is _Scalar:
        locs.append((where[0], n[0] if where[1] else None))
        n[0] += 1
        return next(scalars)
    if t is list or t is dict:
        items = list(x.items()) if t is dict else list(enumerate(x))
        for k, y in items:
            z = _substitute(y, scalars, restore, n, locs, (where[0], True))
            if z is not y:
                restore.append((x, k, y, z))
                x[k] = z
        return x
    if t is tuple:
        new = tuple(
            _substitute(y, scalars, restore, n, locs, (where[0], True)) for y in x
        )
        return new if any(a is not b for a, b in zip(new, x)) else x
    n[0] += 1
    return x


def _floats_in(x, out):
    """Appends the floats in x (args, kwargs: nested lists, tuples, dicts) to
    out, in order."""
    if isinstance(x, float):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for y in x:
            _floats_in(y, out)
    elif isinstance(x, dict):
        for y in x.values():
            _floats_in(y, out)
    return out


# Methods that hand a tensor's values to Python as a list or an array
# without running an operator: a region that held one would give back the
# traced call's values (its trace is refused, as for a branch on a value).
_VALUES_OUT = (torch.Tensor.tolist, torch.Tensor.numpy, torch.Tensor.__array__)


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


def _item_node(t: torch.Tensor):
    """The value of the CPU scalar ``t`` as eager reads it (no sync), and the
    graph node that reads it on every call of the region."""
    with torch.utils._python_dispatch._disable_current_modes():
        value = t.item()
    tracer = _tracer()
    proxy = tracer.create_proxy(
        "call_function",
        torch.ops.aten._local_scalar_dense.default,
        (tracer.unwrap_proxy(t),),
        {},
    )
    proxy.node.meta["val"] = value
    return value, proxy.node


# What a torch function mode is handed for a read of a tensor's ``.data``
# (the stubs give ``data`` as an attribute of an instance: on the class it is
# the descriptor).
_DATA_GETTER = torch.Tensor.data.__get__  # pyrefly: ignore [missing-attribute]


def _read_data(graph: torch.fx.Graph, t: torch.Tensor) -> torch.Tensor:
    """``t.data`` for the body being traced, recorded in ``graph`` as that
    read (``getattr(t, "data")``). make_fx records ``aten.detach``, which is
    another tensor: what ``detach`` gives shares the version counter of
    ``t``, what ``.data`` gives has one of its own, so an in-place operator
    on it writes the memory of ``t`` and counts no version of ``t``. A run
    of the graph as traced reads ``.data`` again, and a graph with such a
    read is given to no block pass (see torch.vm._graph.data_reads)."""
    last = graph._root.prev
    out = _DATA_GETTER(t)
    made = []
    node = last.next
    while node is not graph._root:
        if node.op == "call_function":
            made.append(node)
        node = node.next
    if (
        len(made) != 1
        or made[0].target is not torch.ops.aten.detach.default
        or len(made[0].args) != 1
        or made[0].kwargs
    ):
        raise _refuse("it reads .data of a tensor in a way its trace cannot record")
    made[0].target = getattr
    made[0].args = (made[0].args[0], "data")
    made[0]._rename("data")
    return out


# Where torch keeps the callable it generates for an operator, under the
# operator's name: that callable parses a call's arguments into the
# parameters of one overload of the operator, positions in the operator's
# order and keywords by the parameters' names, and calls it with them.
_BINDINGS = (
    torch._C._VariableFunctions,
    torch._C.TensorBase,
    torch._C._nn,
    torch._C._linalg,
    torch._C._special,
    torch._C._fft,
    torch._C._sparse,
)
# The Python functions of torch that call a binding with the very arguments
# they were called with (torch/_tensor.py: `__pow__` and `__ipow__` are that
# wrapper around the binding, and a torch-function mode is handed the
# wrapper), each with its binding.
_CALLS_BINDING = (
    (torch.Tensor.__pow__, torch._C.TensorBase.pow),
    (torch.Tensor.__ipow__, torch._C.TensorBase.pow_),
)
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


def _floats_at(x, at, out):
    """Appends (where, float) for every float in x, where _floats_in finds
    them: the indices and keys that lead to it."""
    if isinstance(x, float):
        out.append((at, x))
    elif isinstance(x, (list, tuple)):
        for k, y in enumerate(x):
            _floats_at(y, (*at, k), out)
    elif isinstance(x, dict):
        for k, y in x.items():
            _floats_at(y, (*at, k), out)
    return out


def _handed_on(func, made, args, kwargs):
    """The args and kwargs of the one node a call of ``func`` traced
    (``made``: its nodes) with the call's own floats where the node has the
    dispatcher's copies of them, or None: the trace does not show which
    float of the call each float of a node is.

    It shows it for a call that traced ONE node, of an operator that
    ``func`` is the binding of (or the operator itself) and none of whose
    overloads decomposes: the node is then the overload the binding called,
    with the arguments it parsed, and a float of the node is the call's
    float in the same parameter, at the same place in it. Every float of
    the call must be found so, bit for bit, and every float of the node.

    Nothing else shows it. A callee that calls other operators hands them
    numbers of its own: `torch.dropout(x, p, True)` runs `bernoulli_(1 - p)`
    and `div_(1 - p)`, and at p = 0.5 the one float its nodes show (the
    other is the parameter's default, which a node leaves out) is equal to
    p and is not p. A call that names its floats by keyword hands them in
    its own order, not the operator's. And Python code under ``func`` does
    with a float what this mode does not see."""
    if len(made) != 1 or not isinstance(made[0].target, torch._ops.OpOverload):
        return None
    node, op = made[0], made[0].target
    space, _, name = op._schema.name.partition("::")
    func = next((binding for f, binding in _CALLS_BINDING if f is func), func)
    own = func is op or func is op.overloadpacket
    if not own and space == "aten":
        own = any(getattr(holder, name, None) is func for holder in _BINDINGS)
    if not own or _decomposes(op):
        return None
    names = [a.name for a in op._schema.arguments]
    if len(args) > len(names) or len(node.args) > len(names):
        return None
    if not set(kwargs).isdisjoint(names[: len(args)]) or not set(kwargs) <= set(names):
        return None
    call = {**dict(zip(names, args)), **kwargs}
    traced = {**dict(zip(names, node.args)), **node.kwargs}
    put: dict[str, Any] = {}
    for parameter in dict.fromkeys([*names, *traced]):
        value = traced.get(parameter)
        want = _floats_at(value, (), [])
        have = _floats_at(call.get(parameter), (), [])
        # (float.hex: -0.0 is not 0.0, and no method of a stand-in runs.)
        if [(at, float.hex(x)) for at, x in want] != [
            (at, float.hex(x)) for at, x in have
        ]:
            return None
        floats = iter([x for _, x in have])
        put[parameter] = torch.fx.node.map_aggregate(
            value, lambda a: next(floats, a) if isinstance(a, float) else a
        )
    return (
        tuple(put[parameter] for parameter in names[: len(node.args)]),
        {parameter: put[parameter] for parameter in node.kwargs},
    )


class _ScalarArgs(TorchFunctionMode):
    """Puts the _Scalars a torch call is given back into the node the call
    traced: the dispatcher hands make_fx new Python floats. A float of the
    node is the call's float only where the trace shows it (_handed_on: the
    call traced one node, of the operator the callee is the binding of, and
    the float is in the same parameter). Where it does not, or where it is
    not established of the node's operator that no scalar decides a size
    (_scalars_decide_no_size), the region is specialized on those _Scalars
    instead: it is checked on their values."""

    def __init__(self, graph: torch.fx.Graph) -> None:
        super().__init__()
        self.graph = graph
        # Looked up here: an import under the body would be a frame of it.
        self.value_read = _rust()._region_value_read

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _DATA_SIZED_CALLS and any(
            isinstance(a, torch.Tensor) for a in (*args[1:], *kwargs.values())
        ):
            raise _refuse(
                f"it runs {func.__name__} on a tensor of cuts, which makes tensors whose size depends on the data"
            )
        if func in _VALUES_OUT and _scalar_state is not None:
            # The tensor's values, handed to Python as they are: nothing a
            # graph gives back on a later call.
            _scalar_state["specialized"].add(_DATA)
        if func == _DATA_GETTER and len(args) == 1 and not kwargs:
            return _read_data(self.graph, args[0])
        if (
            func is torch.Tensor.item
            and not kwargs
            and len(args) == 1
            and _scalar_state is not None
        ):
            t = args[0]
            if (
                isinstance(t, torch.Tensor)
                and t.device.type == "cpu"
                and t.numel() == 1
            ):
                # A CPU scalar's value: a graph node, so the region reads
                # it on every call.
                value, node = _item_node(t)
                if type(value) is float:
                    # Where the region ends if the run needs the float in
                    # Python (see exec/value_reads.rs).
                    self.value_read()
                    return _new_scalar(value, ("node", node), frozenset([_DATA]))
                _scalar_state["specialized"].add(_DATA)
                return value
        given = _floats_in([args, kwargs], [])
        live = [x for x in given if _live(x)]
        if not live:
            return func(*args, **kwargs)
        last = self.graph._root.prev
        out = func(*args, **kwargs)
        made = []
        node = last.next
        while node is not self.graph._root:
            if node.op == "call_function":
                made.append(node)
            node = node.next
        handed = _handed_on(func, made, args, kwargs)
        if handed is not None and _scalars_decide_no_size(made[0], args, kwargs):
            made[0].args, made[0].kwargs = handed
        elif _scalar_state is not None:
            _scalar_state["specialized"].update(*(x.deps for x in live))
        return out


def _scalars_to_nodes(
    gm: torch.fx.GraphModule, inputs: list[torch.fx.Node], state: dict[str, Any]
) -> list[tuple[Any, list[Any]]]:
    """Replaces the _Scalars of the trace (`state`) in gm's nodes by nodes
    computing them from the float `inputs`, each made before its first use.
    Others (an earlier trace's) are their values. Returns the arithmetic that
    is done on the float inputs alone, in order, for _arithmetic: (op, args)
    with each arg ("input", k), ("step", j) or ("value", number)."""
    made: dict[int, Any] = {}
    steps: list[tuple[Any, list[Any]]] = []
    refs: dict[int, tuple[str, Any]] = {}

    def ref(x):
        if type(x) is _Scalar and x.trace is state:
            return refs.get(id(x))
        return ("value", _plain(x))

    def build(a, before):
        if type(a) is not _Scalar:
            return a
        if a.trace is not state:
            return float.__float__(a)
        if id(a) not in made:
            if a.expr[0] == "input":
                made[id(a)] = inputs[a.expr[1]]
                refs[id(a)] = ("input", a.expr[1])
            elif a.expr[0] == "node":
                made[id(a)] = a.expr[1]
            else:
                op, given = a.expr
                args = tuple(build(x, before) for x in given)
                with gm.graph.inserting_before(before):
                    made[id(a)] = gm.graph.call_function(op, args)
                made[id(a)].meta["val"] = float.__float__(a)
                of = [ref(x) for x in given]
                if None not in of:
                    refs[id(a)] = ("step", len(steps))
                    steps.append((op, of))
        return made[id(a)]

    for node in list(gm.graph.nodes):
        node.args = torch.fx.node.map_aggregate(node.args, lambda a: build(a, node))
        node.kwargs = torch.fx.node.map_aggregate(node.kwargs, lambda a: build(a, node))
    return steps


def _arithmetic(steps):
    """A check that the arithmetic a region does on its float inputs
    (``steps``, from _scalars_to_nodes) can be done on those of a call. In
    eager the same arithmetic raises for a number outside what it takes (a
    division by zero, the root of a negative number), where the code around
    it may catch the error; in a region it would raise from the graph. Such
    a call is not the region's: the code runs as it is."""

    def holds(floats) -> bool:
        done: list[Any] = []
        try:
            for op, args in steps:
                done.append(
                    op(
                        *(
                            floats[x]
                            if kind == "input"
                            else done[x]
                            if kind == "step"
                            else x
                            for kind, x in args
                        )
                    )
                )
        except (ArithmeticError, ValueError):
            return False
        return True

    return holds if steps else None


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
    # ("setattr .grid of a YOLOLayer").
    effects: list[str] = dataclasses.field(default_factory=list)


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
    # Whether the place is traced again: refused for code that had not run.
    later = False


def _refuse(why: str, later: bool = False) -> _Refused:
    """The exception to raise into the code a trace is running, to refuse
    the trace where it is. That code may catch it (an ``except Exception``
    of the program's around the place) and go on, so the executor is told as
    well: it gives the trace up when its body ends, whatever path the code
    took from here, and runs the block as it is."""
    e = _Refused(why)
    e.later = later
    _rust()._region_refuse(e)
    return e


# Makes autograd.Function.apply raise, before the forward runs, while a region
# is traced, unless it's _tracing_apply's: the trace would have the forward's
# ops and lose the backward, and the forward may have effects (torchrec's
# launch collectives). apply makes the Function's ctx (a BackwardCFunction)
# first.
def _refusing_init(ctx, *a, **kw):
    raise _refuse(f"it calls the autograd.Function {ctx._forward_cls.__name__}")


def autocast_on():
    """The autocast dispatch keys that are on, on this thread: those the guard
    that turns autocast off adds to the excluded keys."""
    excluded = torch._C._dispatch_tls_local_exclude_set()
    with torch._C._DisableAutocast():
        return torch._C._dispatch_tls_local_exclude_set() - excluded


def _under(autocast, fn):
    """``fn``, run with the autocast keys ``autocast`` on again. A region's
    graph runs with the autocast keys of its trace off (see trace_region); a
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


_function_apply = torch.autograd.Function.__dict__["apply"]
# The graph's target for each autograd.Function's apply (one per class and
# set of autocast keys it is called under, so that graphs of the same code
# are the same).
_appliers: dict[tuple[type, int], Any] = {}


def _applier(cls, autocast):
    fn = _appliers.get((cls, autocast.raw_repr()))
    if fn is None:
        apply = _under(autocast, _function_apply.__get__(None, cls))

        def fn(*args):
            return apply(*args)

        name = f"apply_{cls.__name__}"
        if name in globals():
            name = f"{name}_{len(_appliers)}"
        fn.__name__ = fn.__qualname__ = name
        # A graph's code calls it as torch._rust_inductor.<name>, as it does
        # anything from torch.
        globals()[name] = fn
        _appliers[cls, autocast.raw_repr()] = fn
    return fn


def _tracing_apply(cls, *args, **kwargs):
    """autograd.Function.apply while a region is traced: one node calling the
    real apply, which the backend's tracing then runs with autograd, so the
    graph keeps the Function's own backward (as Dynamo's
    autograd_function_apply does). Purity has judged its forward."""
    mode = get_proxy_mode()
    if mode is None:
        # Not tracing (a call site that recorded this as its callee while a
        # trace ran, or one inside the Function's own forward): the real apply.
        return _function_apply.__get__(None, cls)(*args, **kwargs)
    if kwargs:
        raise _refuse(f"it calls the autograd.Function {cls.__name__} with keywords")
    target = _applier(cls, autocast_on())
    Backward = torch.autograd.function.BackwardCFunction
    with disable_proxy_modes_tracing():
        del Backward.__init__
        try:
            out = target(*args)
        finally:
            Backward.__init__ = _refusing_init
    tracer = _tracer()
    proxy = tracer.create_proxy(
        "call_function", target, tuple(pytree.tree_map(tracer.unwrap_proxy, args)), {}
    )
    return track_tensor_tree(out, proxy, constant=None, tracer=tracer)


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
    traced: run as it is, and recorded as one graph node calling it."""
    mode = get_proxy_mode()
    if mode is None:
        if _rust()._trace_mode() == "log":
            # No mode is on: the call is one record of the operator log.
            from . import logtrace

            return logtrace.merged(fn, args, kwargs)
        return fn(*args, **kwargs)
    target = _effect(fn, autocast_on())
    # As eager runs it: no tracing modes, its floats plain; the tensors it
    # writes in place backed up, as the trace's own (the executor runs the
    # block again if the trace gives up).
    global _scalar_state
    state, _scalar_state = _scalar_state, None
    try:
        with (
            torch.utils._python_dispatch._disable_current_modes(),
            torch._C.DisableTorchFunction(),
        ):
            with (
                _RefuseImpure(_trace_undo, refuse=False)
                if _trace_undo is not None
                else contextlib.nullcontext()
            ):
                out = fn(*args, **kwargs)
    finally:
        _scalar_state = state
    tracer = _tracer()
    proxy = tracer.create_proxy(
        "call_function",
        target,
        tuple(pytree.tree_map(tracer.unwrap_proxy, args)),
        pytree.tree_map(tracer.unwrap_proxy, kwargs),
    )
    return track_tensor_tree(out, proxy, constant=None, tracer=tracer)


# The record of what the trace that is running does to memory that outlives
# it: its writes to tensors and its draws, in order (undo.py). Everybody who
# knows of a write tells this one record, before the write (_row_writes,
# _RefuseImpure).
_trace_undo: _undo.Undo | None = None


def _row_writes(tensors: list[torch.Tensor], declared: bool, draws: bool) -> None:
    """Told by the executor (exec/covered.rs), before a call of the traced
    body runs whose row of the rule table (exec/rules/torch.rs) says that
    the callee writes the memory of ``tensors``: what calls of that callee
    were measured to write, which
    is more than the operators' schemas say (``batch_norm`` in training
    writes its running statistics; no schema declares it and no version
    counter moves). The trace's record is told of each (undo.py): a trace
    that is given up takes its writes back, the last first, and a body with
    such a call is not one that leaves nothing behind.
    ``declared``: a schema declares every one of these writes; if not, the
    order of reads and writes that the graph's schemas tell is not the
    program's, and the trace's graph gets no host prologue (_compile).
    ``draws``: the row says that the call moves the state of a default
    random generator; the record is told of each of them first.
    Raises, and the trace is then refused, where no trace keeps a record."""
    undo = _trace_undo
    if undo is None:
        raise AssertionError("a row writes tensors and no trace is running")
    if draws:
        for g in _generators((), {}):
            undo.draw(g)
    for t in tensors:
        undo.write(t, declared)


def _generators(args, kwargs) -> list[torch.Generator]:
    """The generators a random operator may draw from: those it is handed,
    wherever among its arguments (most schemas have ``generator`` behind the
    star and a dispatch mode finds it among the keywords; ``poisson`` and
    ``binomial`` are handed theirs by position, however the program passed
    it), else the default one of the CPU and of every CUDA device in use."""
    given = [a for a in (*args, *kwargs.values()) if isinstance(a, torch.Generator)]
    if given:
        return given
    if not torch.cuda.is_initialized():
        return [torch.default_generator]
    return [torch.default_generator, *torch.cuda.default_generators]


def _in_order(x) -> list[Any]:
    """What the list, dict or set ``x`` holds, in its order (of a dict: each
    key, then its value)."""
    return [o for item in x.items() for o in item] if type(x) is dict else list(x)


def _hand_back(as_given: list[tuple[Any, list[Any]]]) -> None:
    """Gives the lists, dicts and sets among a trace's args (``as_given``:
    each with what it held when the trace began, see _in_order) their
    contents back where an instruction of the body filled one, before the
    executor runs the code of a trace that is given up again from those very
    objects. The instructions that fill a display or a call's arguments
    (LIST_EXTEND, LIST_APPEND, DICT_MERGE, DICT_UPDATE, MAP_ADD and those of
    a set) change their container in place, and an earlier block may have
    made it: run a second time they would add the same items again. Only a
    container the executor saw such an instruction fill is given back: what
    anything else did to one meanwhile (the tracer's imports to
    ``sys.modules``) is not the body's to take back. What the body stored or
    appended is taken back first (exec/writes.rs: the last write first), so
    that nothing is taken out of a container that already holds what it
    held. ``as_given`` is left empty."""
    filled = set(_rust()._region_given_up()) if as_given else ()
    for x, items in as_given:
        now = _in_order(x)
        # (What the body put there is counted until the trace's gate: it
        # does not die in here.)
        _rust()._region_keep(now)
        if id(x) not in filled or (
            len(now) == len(items) and all(map(operator.is_, now, items))
        ):
            continue
        if type(x) is list:
            x[:] = items
        else:
            x.clear()
            x.update(zip(items[::2], items[1::2]) if type(x) is dict else items)
    as_given.clear()


# Operators whose result's size depends on the data and whose schema does
# not say so (no ``dynamic_output_shape`` tag), by name. Packing a padded
# sequence reads the lengths from the tensor's memory.
_DATA_SIZED = frozenset({"torchvision::nms", "aten::_pack_padded_sequence"})
# Calls that read where to cut from a tensor's memory (the indices, a packed
# sequence's batch sizes) and run no operator of their own (the dispatcher
# shows only the cuts): seen where they are called, with a tensor to read.
_DATA_SIZED_CALLS = (
    torch.tensor_split,
    torch.Tensor.tensor_split,
    torch._VF._pad_packed_sequence,  # type: ignore[attr-defined]
)


def _data_sized(func, args, kwargs) -> str | None:
    """Why the size of what ``func`` makes of these arguments is not a
    function of the sizes it is given, or None. A region checks the sizes of its inputs
    and takes every size inside for what its trace saw: right for an
    operator whose result's size follows from its arguments' sizes, and for
    no other. Those are the operators tagged ``dynamic_output_shape``
    (``nonzero``, ``masked_select``, the ``unique`` family, ``bincount``,
    ``repeat_interleave`` with a tensor of repeats, ``one_hot``, and
    ``index`` where an index is a mask: with integer indices its result has
    the indices' size), those of ``_DATA_SIZED``, and every operator on a
    tensor that is not strided (a sparse tensor stores as many elements as
    its data has nonzeros)."""
    tensors = [
        x
        for a in (*args, *kwargs.values())
        for x in (a if isinstance(a, (list, tuple)) else (a,))
        if isinstance(x, torch.Tensor)
    ]
    if any(t.layout is not torch.strided for t in tensors):
        return "takes a tensor that is not strided"
    if func._schema.name in _DATA_SIZED:
        return "makes a tensor whose size depends on the data"
    if torch.Tag.dynamic_output_shape not in func.tags:
        return None
    masks = (torch.bool, torch.uint8)
    if func is torch.ops.aten.index.Tensor and all(
        t.dtype not in masks for t in tensors[1:]
    ):
        return None
    return "makes a tensor whose size depends on the data"


class _RefuseImpure(TorchDispatchMode):
    """Raises before an op a region can't hold runs: a collective, one
    reading a tensor's value, or one whose result's size depends on the data
    (see _data_sized; and after one that made a tensor that is not strided),
    and gives the trace up when an op raises an error of its own.
    The executor then runs the block as usual,
    which is only sound if nothing it did under tracing had an effect: so
    the trace's record (``undo``, see undo.py) is told of each tensor an op
    may write (stays.written), and of each generator a random op may draw
    from, before the op runs, for the caller to take back."""

    def __init__(self, undo: _undo.Undo, refuse: bool = True) -> None:
        super().__init__()
        self.undo = undo
        self.refuse = refuse

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if self.refuse and (
            func.namespace in ("c10d", "_c10d_functional")
            or torch.Tag.data_dependent_output in func.tags
        ):
            raise _refuse(f"it runs {func}")
        kwargs = kwargs or {}
        if self.refuse and (why := _data_sized(func, args, kwargs)) is not None:
            raise _refuse(f"it runs {func}, which {why}")
        if torch.Tag.nondeterministic_seeded in func.tags:
            for g in _generators(args, kwargs):
                self.undo.draw(g)
        for t, declared, out in _stays.written(func, args, kwargs):
            self.undo.write(t, declared, grows=out)
        try:
            out = func(*args, **kwargs)
        except _Refused:
            raise
        except Exception as e:
            # The program may catch it and go another way, which is then the
            # way of this call alone: the error may be the trace's own, or
            # depend on the data (an index out of range). No region.
            _refuse(f"{func} raised {type(e).__name__}")
            raise
        if (
            self.refuse
            and isinstance(out, torch.Tensor)
            and out.layout is not torch.strided
        ):
            raise _refuse(f"it runs {func}, which makes a tensor that is not strided")
        return out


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
    made (a kernel it swapped in, a lowering) is the pass's to show."""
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
# checked by metadata, or a float, checked by value once the trace
# specialized on it), or checked by value or identity.
_TENSOR, _VALUE, _IS, _FLOAT = 0, 1, 2, 3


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


def _leaf_check(leaf, where, scalars=False):
    if scalars and _is_float(leaf):
        return (_FLOAT, None)
    if isinstance(leaf, torch.Tensor):
        return (_TENSOR, _meta(leaf, where))
    if type(leaf) in _IMMUTABLE or isinstance(leaf, torch.Size):
        return (_VALUE, (type(leaf), leaf))
    if isinstance(leaf, (list, dict, set)):
        raise _Refused(f"{where} holds a {type(leaf).__name__}")
    return (_IS, _Pinned(leaf))


def _plan(args, unused, span=False, scalars=False):
    """What the guard checks (Rust) and what func reads and checks (Python),
    by arg: ("tensor",), ("float", value or None), ("equal", type, value) for
    an immutable value that isn't a number, ("tree", spec, leaf
    checks, a TreeChecks or None: see rust.TreeChecks) or None (nothing). Args at `unused` the block doesn't read, or
    only passes on. With `scalars`, floats (and those in plain containers)
    are graph inputs."""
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
            # what Python code reads of the tensor is no part of the graph).
            _meta(a, f"arg {i}")
            checks.append(("tensor", i, a))
            plan.append(("tensor",))
        elif scalars and _is_float(a):
            plan.append(("float", None))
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
            plain = scalars and _plain_tree(a)
            leaf_checks = [_leaf_check(x, f"arg {i}", plain) for x in leaves]
            fast = None
            if all(c[0] != _FLOAT for c in leaf_checks) and not any(
                _has_number(s[2]) for s in keyed
            ):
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
                p[1] is not None and not _same_value(float.__float__(a), float, p[1])
            ):
                if why is not None:
                    why.append(f"arg {i} (float)")
                return None
            floats.append(float.__float__(a))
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
            elif kind == _FLOAT:
                ok = _is_float(leaf) and (
                    want is None or _same_value(float.__float__(leaf), float, want)
                )
                if ok:
                    floats.append(float.__float__(leaf))
            else:
                ok = want.holds(leaf)
            if not ok:
                if why is not None:
                    why.append(
                        f"arg {i} leaf {k} ({type(leaf).__name__}, checked by {('meta', 'value', 'identity', 'float value')[kind]})"
                    )
                return None
    return inputs + floats


@functools.cache
def _fx_wrapper_code():
    from torch.fx._symbolic_trace import _create_wrapped_func

    return _create_wrapped_func(len).__code__


def _template(o, args, tensor_outs, objects, old):
    if o is NULL:
        return ("null",)
    for i, a in enumerate(args):
        if o is a:
            return ("arg", i)
    if type(o) is _Scalar:
        tensor_outs.append(o)
        return ("out", len(tensor_outs) - 1)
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
        objects.append(functools.partial(_dataclass, type(o), names))
        return (
            "call",
            len(objects) - 1,
            [_template(getattr(o, n), args, tensor_outs, objects, old) for n in names],
        )
    if _is_tree(o):
        # What a region hands back is made by pytree from what the node
        # holds, one level at a time: a list in a namedtuple goes by the
        # rules above (one that was there before is the object itself). Only
        # where that makes an object of the output's own class (pytree does
        # not know a subclass of a container).
        node = pytree.SUPPORTED_NODES.get(pytree._get_node_type(o))
        held, context = node.flatten_fn(o) if node is not None else ((), None)
        if node is None or type(node.unflatten_fn(held, context)) is not type(o):
            raise _Refused(
                f"an output is a {type(o).__name__}, which a region cannot make again"
            )
        objects.append(functools.partial(_unflatten, node.unflatten_fn, context))
        return (
            "call",
            len(objects) - 1,
            [_template(x, args, tensor_outs, objects, old) for x in held],
        )
    if isinstance(o, types.FunctionType) and o.__code__ is _fx_wrapper_code():
        # A function fx.wrap registered, which make_fx patches while tracing.
        o = inspect.unwrap(o, stop=lambda f: f.__code__ is not _fx_wrapper_code())
    if isinstance(o, types.FunctionType) and "<locals>" in o.__code__.co_qualname:
        # Maybe made by the run (a new closure each time), not pinnable.
        raise _Refused(f"an output is a local function {o.__qualname__}")
    if not isinstance(o, _PINNABLE):
        raise _Refused(f"an output is a {type(o).__name__}")
    # Read from the objects the guard pins (a submodule, a bound method), which
    # are assumed not to be reassigned, like the parameters a region holds.
    objects.append(o)
    return ("obj", len(objects) - 1)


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


def _init_fields(o) -> list[str] | None:
    """The fields of dataclass instance o, if its class's generated __init__
    sets only those."""
    cls = type(o)
    if not dataclasses.is_dataclass(cls) or hasattr(cls, "__post_init__"):
        return None
    code = getattr(cls.__init__, "__code__", None)
    if code is None or "__create_fn__" not in code.co_qualname:
        return None
    names = [f.name for f in dataclasses.fields(cls)]
    if any(not f.init for f in dataclasses.fields(cls)) or set(
        getattr(o, "__dict__", ())
    ) != set(names):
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


def _split_host(gm: torch.fx.GraphModule, example: list[Any], consts: list[Any]):
    """Splits a graph that reads CPU tensors' values (`.item()`) into a host
    prologue and the rest: the prologue runs the reads, what they read from
    (CPU ops, and the in-place ops before them on what they read) and the
    Python arithmetic on their values, and the rest takes the floats it needs
    from the prologue as inputs, after the graph's first inputs (``example``;
    before the constants). So block passes, which trace with fake tensors,
    see no reads. Returns (prologue, rest, the float values of the trace) or
    None if a read can't move first (it reads a GPU tensor's copy, or the
    order in which memory is read and written would not be the program's).

    The prologue runs before the rest, each in the program's order. That is
    the program's order for the whole only if the two do not meet in
    memory: every operator that writes memory a node of the prologue is
    handed, and comes before it, is in the prologue too, and nothing
    outside it is handed, before a write of the prologue, memory that write
    may reach. Memory, not nodes (_same_memory): a write through a view,
    through ``detach()`` or through ``.data`` is a write to the tensor a
    read reads. A call of anything that is no operator (a call a cfg pass
    merged as it is, a custom autograd Function) reads and writes what the
    graph does not show: nothing of the prologue comes behind one. Where
    the order cannot be kept the graph is not split: the read stays where
    the program has it."""

    def cpu(n):
        v = n.meta.get("val")
        return not isinstance(v, torch.Tensor) or v.device.type == "cpu"

    def written(n):
        if not isinstance(n.target, torch._ops.OpOverload):
            return []
        out = []
        for i, a in enumerate(n.target._schema.arguments):
            if a.alias_info is not None and a.alias_info.is_write:
                x = n.args[i] if i < len(n.args) else n.kwargs.get(a.name)
                out.extend(
                    y for y in pytree.tree_leaves(x) if isinstance(y, torch.fx.Node)
                )
        return out

    traced_tensors = [t for t in example + consts if isinstance(t, torch.Tensor)]
    if any(
        t.layout is not torch.strided or t.is_conj() or t.is_neg()
        for t in traced_tensors
    ):
        # Which memory a write reaches is said of strided tensors whose
        # memory is their values (_same_memory): no prologue for others.
        return None
    mem_of, tensor_nodes = _same_memory(gm, example + consts)
    order = {n: i for i, n in enumerate(gm.graph.nodes)}
    # By memory: the nodes that write it, and the nodes that are handed it.
    writers: dict[torch.fx.Node, list[torch.fx.Node]] = {}
    handed_to: dict[torch.fx.Node, list[torch.fx.Node]] = {}
    for n in gm.graph.nodes:
        for x in written(n):
            writers.setdefault(mem_of[x], []).append(n)
        for a in n.all_input_nodes:
            handed_to.setdefault(mem_of[a], []).append(n)
    reads = [n for n in gm.graph.nodes if n.target in _SKIP_OPS]
    host: set[torch.fx.Node] = set()
    todo = [(n, len(order)) for n in reads]
    while todo:
        n, before = todo.pop()
        todo.extend(
            (w, order[w])
            for w in writers.get(mem_of[n], ())
            if order[w] < before and w not in host
        )
        if n.op != "call_function" or n in host:
            continue
        if not cpu(n) or not all(cpu(a) for a in n.all_input_nodes):
            return None
        host.add(n)
        todo.extend((a, order[n]) for a in n.all_input_nodes)
    for n in gm.graph.nodes:
        if (
            n.op == "call_function"
            and n not in host
            and not isinstance(n.meta.get("val"), torch.Tensor)
            and n.all_input_nodes
            and all(a in host or a.op == "placeholder" for a in n.all_input_nodes)
            and any(a in host for a in n.all_input_nodes)
        ):
            host.add(n)
    opaque = [
        order[n]
        for n in gm.graph.nodes
        if n.op == "call_function"
        and n.target not in (getattr, operator.getitem)
        and not isinstance(n.target, torch._ops.OpOverload)
        and (
            isinstance(n.target, _Effect)
            or not tensor_nodes.isdisjoint((n, *n.all_input_nodes))
        )
    ]
    if opaque and any(order[h] > min(opaque) for h in host):
        return None
    for h in host:
        # In front of it, and not in the prologue: nothing that writes what
        # it is handed, and nothing that is handed what it writes.
        in_front = [w for a in h.all_input_nodes for w in writers.get(mem_of[a], ())]
        in_front += [u for x in written(h) for u in handed_to.get(mem_of[x], ())]
        if any(
            u not in host and u.op != "output" and order[u] < order[h] for u in in_front
        ):
            return None
    shared: dict[torch.fx.Node, None] = {}
    for n in gm.graph.nodes:
        if n not in host:
            for a in n.all_input_nodes:
                if a in host:
                    shared[a] = None
    if any(type(a.meta.get("val")) is not float for a in shared):
        return None
    pro = torch.fx.Graph()
    env: dict[torch.fx.Node, torch.fx.Node] = {}
    for n in gm.graph.nodes:
        if n.op == "placeholder" or n in host:
            env[n] = pro.node_copy(n, env.__getitem__)
            if n.target in _SKIP_OPS:
                # Tensor.item skips OpOverload.__call__.
                env[n].op, env[n].target = "call_method", "item"
            elif isinstance(
                n.target, torch._ops.OpOverload
            ) and n.target.overloadpacket.__name__.startswith("_foreach_"):
                # torch's own binding converts a tensor list faster than
                # OpOverload's (it picks the same overload from the args).
                env[n].target = getattr(
                    torch, n.target.overloadpacket.__name__, n.target
                )
    pro.output(tuple(env[a] for a in shared))
    _dedupe_reads(pro)
    _memo_chains(pro)
    placeholders = list(gm.graph.find_nodes(op="placeholder"))
    anchor = placeholders[len(example) - 1] if example else None
    for i, a in enumerate(shared):
        if anchor is None:
            with gm.graph.inserting_before(next(iter(gm.graph.nodes))):
                ph = gm.graph.placeholder(f"host_{i}")
        else:
            with gm.graph.inserting_after(anchor):
                ph = gm.graph.placeholder(f"host_{i}")
        ph.meta["val"] = a.meta["val"]
        anchor = ph
        a.replace_all_uses_with(ph)
    for n in reversed(list(gm.graph.nodes)):
        if n in host:
            gm.graph.erase_node(n)
    gm.graph.lint()
    gm.recompile()
    return torch.fx.GraphModule(gm, pro), gm, [a.meta["val"] for a in shared]


def _dedupe_reads(pro: torch.fx.Graph) -> None:
    """Has a host prologue's `.item()` of a tensor reuse an earlier read of
    the same tensor when nothing wrote in between (Adam reads each step count
    twice)."""
    seen: dict[torch.fx.Node, torch.fx.Node] = {}
    for n in list(pro.nodes):
        if n.op == "call_method" and n.target == "item":
            first = seen.setdefault(n.args[0], n)
            if first is not n:
                n.replace_all_uses_with(first)
                pro.erase_node(n)
        elif (
            isinstance(n.target, torch._ops.OpOverload)
            and n.target._schema.is_mutable
            or callable(n.target)
            and getattr(n.target, "__name__", "").endswith("_")
        ):
            seen.clear()
    pro.lint()


_SCALAR_OPS = {
    v for k, v in vars(operator).items() if not k.startswith("_") and callable(v)
}


def _run_chains(template, reads, *shared):
    """`template(r, *shared)` (a tuple) for each of `reads`, flattened, run
    once per distinct value (Python floats: the same value, the same
    result; -0.0 and NaN, which a dict can't tell apart, run each time)."""
    out = []
    seen: dict[Any, tuple[Any, ...]] = {}
    for r in reads:
        if r == 0 or r != r:
            out.extend(template(r, *shared))
            continue
        got = seen.get(r)
        if got is None:
            got = seen[r] = template(r, *shared)
        out.extend(got)
    return out


def _chains_target(template: torch.fx.GraphModule) -> Callable[..., list[Any]]:
    """`_run_chains` of `template`, as a function a graph's code calls by its
    qualified name (torch._rust_inductor._chains_N)."""
    name = f"_chains_{len(_chain_templates)}"
    _chain_templates.append(template)

    def run(reads, *shared):
        return _run_chains(template, reads, *shared)

    run.__name__ = run.__qualname__ = name
    run.__module__ = __name__
    globals()[name] = run
    return run


_chain_templates: list[torch.fx.GraphModule] = []


def _memo_chains(pro: torch.fx.Graph) -> None:
    """Replaces the host prologue's arithmetic chains that are the same for
    each value read (Adam's bias corrections: one chain per parameter, on
    step counts that are mostly equal) by one `_run_chains` per group."""
    reads = [n for n in pro.nodes if n.op == "call_method" and n.target == "item"]
    if len(reads) < 8:
        return
    order = {n: i for i, n in enumerate(pro.nodes)}
    tainted = set(reads)
    for n in pro.nodes:
        if any(a in tainted for a in n.all_input_nodes):
            tainted.add(n)
    owner: dict[torch.fx.Node, torch.fx.Node] = {r: r for r in reads}
    for n in pro.nodes:
        if n.op != "call_function" or n.target not in _SCALAR_OPS or n in owner:
            continue
        chain_deps = {owner[a] for a in n.all_input_nodes if a in owner}
        # Its other inputs must not depend on a read at all (shared values).
        if len(chain_deps) == 1 and all(
            a in owner or a not in tainted for a in n.all_input_nodes
        ):
            owner[n] = chain_deps.pop()
    chains: dict[torch.fx.Node, list[torch.fx.Node]] = {r: [] for r in reads}
    for n in pro.nodes:
        if n in owner and n is not owner[n]:
            chains[owner[n]].append(n)
    groups: dict[
        Any,
        list[
            tuple[
                torch.fx.Node,
                list[torch.fx.Node],
                list[torch.fx.Node],
                list[torch.fx.Node],
            ]
        ],
    ] = {}
    for r, nodes in chains.items():
        members = {r, *nodes}
        index = {x: i for i, x in enumerate(nodes)}
        shared: list[torch.fx.Node] = []

        def canon(a):
            if a is r:
                return ("R",)
            if isinstance(a, torch.fx.Node):
                if a in index:
                    return ("C", index[a])
                if a not in shared:
                    shared.append(a)
                return ("S", a)
            if type(a) is float:
                return ("F", a.hex())
            if type(a) in (int, bool, type(None)):
                return ("L", type(a), a)
            return None

        sig = []
        for x in nodes:
            args = tuple(canon(a) for a in x.args)
            if x.kwargs or any(c is None for c in args):
                break
            sig.append((x.target, args))
        else:
            exports = [x for x in (r, *nodes) if any(u not in members for u in x.users)]
            key = (tuple(sig), tuple((r, *nodes).index(x) for x in exports))
            groups.setdefault(key, []).append((r, nodes, exports, shared))
    for (sig, export_pos), group in groups.items():
        if len(group) < 4 or not sig:
            continue
        r0, nodes0, _, shared0 = group[0]
        template = torch.fx.Graph()
        env: dict[torch.fx.Node, torch.fx.Node] = {r0: template.placeholder("r")}
        for i, x in enumerate(shared0):
            env[x] = template.placeholder(f"s{i}")
        for x in nodes0:
            env[x] = template.node_copy(x, env.__getitem__)
        template.output(tuple(env[(r0, *nodes0)[k]] for k in export_pos))
        fn = _chains_target(torch.fx.GraphModule(torch.nn.Module(), template))
        users = [
            u
            for _, nodes, exports, _ in group
            for x in exports
            for u in x.users
            if u not in owner
        ]
        first_use = min(users, key=order.__getitem__)
        with pro.inserting_before(first_use):
            run = pro.call_function(fn, ([r for r, *_ in group], *shared0))
            k = 0
            for r, nodes, exports, _ in group:
                for x in exports:
                    g = pro.call_function(operator.getitem, (run, k))
                    g.meta = dict(x.meta)
                    x.replace_all_uses_with(g, delete_user_cb=lambda u: u not in owner)
                    k += 1
        for r, nodes, _, _ in group:
            for x in reversed(nodes):
                if not x.users:
                    pro.erase_node(x)
        stats["chains"] = stats.get("chains", 0) + len(group)
    pro.lint()


def _unwritten(consts):
    """For each constant under a torch.vm.Unwritten that holds, the version
    counter it is to keep; None for the others."""
    if block_pipeline is None:
        return [None] * len(consts)
    from torch.vm._unwritten import watched

    return [watched(c) for c in consts]


def _const_homes(args, consts):
    """Where a region's constants (the tensors its body read that aren't
    inputs) are kept by what it was given: (dict, key, tensor) for each one
    that is a parameter, a buffer or an attribute of a module among ``args``
    (or of a submodule), or an attribute of another object among them. The
    region only runs while each of those still holds its tensor: they are
    added to its reads (see trace_region)."""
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


def _tree_holders(args, plan):
    """The containers, pytree nodes and functions made of parts (see
    _made_of; with their cells) inside the args a region reads as trees (with
    the nodes' own ``__dict__``): what `func` checks by structure and leaf on
    every call."""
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
            node = pytree.SUPPORTED_NODES.get(t)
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
    with no such way to it: inside a pytree node, a namedtuple or a function
    made of parts, a cell, a node's own ``__dict__``."""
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
            node = pytree.SUPPORTED_NODES.get(t)
            attrs = getattr(x, "__dict__", None)
            if attrs is not None:
                unplaced.add(id(attrs))
            inside.extend(node.flatten_fn(x)[0] if node is not None else _flatten(x)[0])
        else:
            continue
        if t is not tuple:
            placed.append((x, i, list(steps)))
    unplaced.update(map(id, _tree_holders(inside, [("tree",)] * len(inside))))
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
    see _places), which func asks of every call. A holder the reads lead to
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
        floats.extend(_types.FloatType(c[1]) for c in p[2] if c[0] == _FLOAT)
    return out + floats + [_types.exact(c, const=True) for c in consts]


def _overlap(tensors, consts, gm, lowered, unlowered=None):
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
    results only the graph as traced makes, ``unlowered``: see results.py)."""
    passed = lowered and _passed(gm, unlowered)
    named = _stays.names(gm) if passed else None
    if named is not None:
        raise _Refused(
            f"{named}, and what a lowering makes has its tensors' own elements"
        )
    overlap = _rust().Overlap(tensors, consts, lowered and _stays.writes(gm))
    if overlap.unplaced is not None:
        raise _Refused(overlap.unplaced)
    return overlap


def _passed(gm, unlowered) -> bool:
    """Whether block passes are given the graph of a trace that is not on a
    list that runs every graph as traced. ``unlowered``: why not, if the
    results of the traced call are what no lowering hands back (results.py)."""
    if block_pipeline is None:
        return True
    return unlowered is None and block_pipeline.lowers(gm)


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
    name, gm, example, consts, args, plan, types, shares, undeclared, unlowered=None
):
    """What a region runs for its graph, whether the graph's reads of
    values run first, in a prologue of their own (_split_host), and whether
    a lowering has taken the execution over (Pipeline.__call__: the one
    place that says so; without a pipeline Inductor has). ``shares``:
    how the traced call's tensors stand in memory, as a key (_overlap).
    ``undeclared``: a call of the trace wrote a tensor that no schema says it
    writes (_row_writes): no prologue then, since _split_host orders reads
    and writes by the schemas of the graph's operators. ``unlowered``: why
    block passes are not given the graph, if the results of the traced call
    are what no lowering hands back (results.py)."""
    from torch._inductor.compile_fx import compile_fx

    if block_pipeline is None:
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
        return _compiled[key][0], False, True
    split = (
        _split_host(gm, example, consts)
        if not undeclared and any(n.target in _SKIP_OPS for n in gm.graph.nodes)
        else None
    )
    if split is not None:
        prologue, gm, floats = split
        k = len(example)
        types = _input_types(args, plan, types, consts)
        rest, taken_over = _compile_vm(
            name,
            gm,
            example + floats,
            consts,
            types[:k] + [_vm_types().FloatType() for _ in floats] + types[k:],
            shares,
            unlowered,
        )

        def run(*inputs):
            return rest(*inputs[:k], *prologue(*inputs), *inputs[k:])

        return run, True, taken_over
    types = _input_types(args, plan, types, consts)
    compiled, taken_over = _compile_vm(
        name, gm, example, consts, types, shares, unlowered
    )
    return compiled, False, taken_over


def _vm_types():
    from torch.vm import _types

    return _types


def _compile_vm(name, gm, example, consts, input_types, shares, unlowered=None):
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
    # and given to block passes or not for the same reason.
    named = _named(gm)
    key = (
        block_pipeline,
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
    )
    own = (*key, tuple(map(id, consts)))
    for k in (key, own):
        # What a pass kept under torch.vm.Unwritten stands while those guards do.
        if k in _compiled and _compiled[k][2] == _unwritten(consts):
            stats["reused"] += 1
            return _compiled[k][0], _compiled[k][4]
    compiled, const_read, taken_over = block_pipeline(
        name, gm, example + consts, input_types, unlowered
    )
    # Keeps the constants, and what the code names, alive while their ids key
    # the entry.
    entry = (compiled, consts, _unwritten(consts), named, taken_over)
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
}


def _dropped(func, why: str) -> None:
    """The region whose function is ``func`` was dropped by its place (see
    exec/region.rs's Variants::room and Table::reap). "barren": it never
    ran, and neither did the regions traced after it, each for another
    object or value where the place tells its regions apart; "settled": it
    never ran again, like most regions of its place that had the time to;
    "gone": an object it is found or checked by died. Its trace is no region
    any more, and what the trace read is let go."""
    record = func.record
    record.state = "refused"
    record.why = _DROPPED[why]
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


def _held(outs, old, given, args=(), pinned=(), rebuilt=None) -> list[Any]:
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
    an argument is another tuple on every call.

    A bound method is the trace's own object wherever a region hands it on.
    One that was there before (a read leads to the method itself) is the
    program's. One that an attribute load of the run bound is the right one
    on a later call only if what it is bound to is found again as the same
    object, by a read or as one of the arguments that are checked by
    identity (``args`` at ``pinned``). Bound to anything else (a list the
    run made, a tensor it computed, an argument found by its structure), it
    raises _Refused."""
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
        if plain or names:
            if id(x) in seen or id(x) in old:
                continue
            seen.add(id(x))
            if not made(x):
                if not known(x, given):
                    raise _Refused(
                        f"it hands on a {type(x).__name__} that its run is not seen to make "
                        "and that none of its reads leads to"
                    )
                old[id(x)] = True
                held.append(x)
                continue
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


def _lost(reads, held, given) -> str | None:
    """Why a region cannot hand back one of ``held`` (see _held), or None:
    nothing its trace read, which is what is checked before the region is
    entered, leads to the object, so a later call might use another one in
    its place."""
    for x in held if reads is not None else ():
        if not reads.knows(x, given):
            return f"it hands on a {type(x).__name__} that was there before it ran and that none of its reads leads to"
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
        if isinstance(x, (list, tuple, set)):
            todo.extend(x)
        elif isinstance(x, dict):
            todo.extend(x.values())
        elif type(x) in _LOOPS:
            todo.extend(_made_from(x))
        elif names:
            todo.extend(getattr(x, n) for n in names)
    return False


def trace_region(
    name: str,
    args: tuple[Any, ...],
    unused: list[int],
    span: bool = False,
    types: list[Any] | None = None,
    asked: bool = False,
):
    """Runs the block being traced (via torch._rust._region_body) and returns
    (func, outputs, objects, checks, reads, quick checks, keys, writes) for
    its region, or None. A None before
    the body ran leaves running it to the executor. A span's region (`span`)
    makes the checks itself. ``types``: what the VM recorded at each arg over
    the runs before (see torch.vm.Type). ``asked``: a span a cfg pass asked
    for (``merge_blocks``), a region however few ops it runs. The modules
    built on the way are the engine's own (see _OwnModules)."""
    with _OwnModules() as own:
        return _trace_region(own, name, args, unused, span, types, asked)


def _trace_region(
    own: _OwnModules,
    name: str,
    args: tuple[Any, ...],
    unused: list[int],
    span: bool,
    types: list[Any] | None,
    asked: bool,
):
    _region_body, _region_reads = _rust()._region_body, _rust()._region_reads

    allow = os.environ.get("TORCH_RUST_REGION_ALLOW")
    if allow is not None and not re.search(allow, name):
        return None
    # A mode, a transform or a tracer of the program is to see the program's
    # own calls: a trace under one would keep what it did, and a region makes
    # no calls (see exec/ambient.rs: no region is entered under one either).
    not_neutral = _rust()._not_neutral()
    if not_neutral is not None:
        stats["refused"] += 1
        _traced(name, "refused", not_neutral)
        return None
    # The word the region will be for (exec/region.rs takes the same).
    word = _rust()._ambient_word()
    try:
        checks, plan = _plan(
            args, set(unused), span, scalars=block_pipeline is not None
        )
        example = _inputs(args, plan)
        own_checks = _span_checks(checks) if span else []
    except _Refused as e:
        stats["refused"] += 1
        _traced(name, "refused", str(e))
        if DEBUG:
            print(f"region {name}: refused: {e}")
        return None
    if example is None:
        raise AssertionError(f"region {name}: the inputs don't match their own trace")
    if os.environ.get("TORCH_RUST_REGION_DEBUG") == "2":
        kinds = [
            p[0] if p else ("unread" if i in unused else "checked")
            for i, p in enumerate(plan)
        ]
        print(
            f"region {name}: args {[(type(a).__name__, k) for a, k in zip(args, kinds)]}"
        )

    result: dict[str, Any] = {}
    # The writes of the traced run to what outlives it (see torch/vm/_writes.py).
    written = _writes.Written()
    # The args as the call found them: a list among them may be one the body
    # appends to, and what a region's place asks first is of the call's entry.
    given = tuple(list(a) if type(a) is list else a for a in args)
    Backward = torch.autograd.function.BackwardCFunction
    if "__init__" in Backward.__dict__:
        raise AssertionError("expected BackwardCFunction to inherit __init__")

    # Whatever of the program's the tracer holds from before the body ran is
    # counted by the engine until the trace's gate (exec/foreign.rs): an
    # object the body lets go of dies there, where the code its death runs
    # is seen, and not somewhere in this function.
    keep = _rust()._region_keep
    keep((args, given, checks, plan, example))
    pinned = {c[1] for c in checks if c[0] == "is"}
    unpinned = _old_containers([a for i, a in enumerate(args) if i not in pinned])
    # By id: whether only args the guard pins hold it.
    old: dict[int, Any] = {
        k: k not in unpinned for k in _old_containers([args[i] for i in pinned])
    }
    old.update(dict.fromkeys(unpinned, False))
    old.update(_paths(args, plan))
    # The holders inside the args, where the call hands them over.
    placed, unplaced = _places(args, plan)
    n_floats = sum(1 for p in plan if p is not None and p[0] == "float") + sum(
        1
        for p in plan
        if p is not None and p[0] == "tree"
        for c in p[2]
        if c[0] == _FLOAT
    )
    n_tensors = len(example) - n_floats
    # What the traced run does to memory that outlives it (undo.py).
    undo = _undo.Undo()
    # The lists, dicts and sets among the args, each with what it holds as
    # the call hands it over (see _hand_back).
    as_given = [(a, _in_order(a)) for a in args if type(a) in (list, dict, set)]
    locs: list[Any] = []
    state = {"specialized": set()}
    # The dataclass instances the run made that the region builds anew.
    rebuilt: list[Any] = []

    # What was there before the run for sure: the arguments, and what a
    # tuple or a list among them holds.
    roots = [*args, *(i for a in args if isinstance(a, (tuple, list)) for i in a)]
    keep((old, unpinned, tuple(as_given), roots, placed))
    in_vm = block_pipeline is not None
    _skip_tracer_frames()
    # The trace records below autocast: the graph holds the casts autocast
    # made, and what an operator autocast treated ran with it off. Run with
    # autocast on, its operators would be treated a second time: func runs it
    # with the autocast keys that are on now turned off. (A region is only
    # entered in the autocast state of its trace: see exec/reads.rs.)
    autocast = autocast_on()
    below_autocast = bool(autocast.raw_repr())

    fx_tracers: list[PythonKeyTracer] = []

    def body(*xs):
        global _scalar_state, _trace_undo
        fx_tracers.append(_tracer())
        # make_fx tracks the input tensors by identity, wherever args hold them;
        # floats are swapped for _Scalars of their placeholders.
        call_args, restore = args, []
        if in_vm:
            _scalar_state = state
        if n_floats:
            scalars = iter(
                [
                    _new_scalar(v, ("input", k), frozenset([k]))
                    for k, v in enumerate(xs[n_tensors:])
                ]
            )
            call_args = tuple(
                _substitute(a, scalars, restore, [0], locs, (i, p[0] == "tree"))
                if _has_floats(p)
                else a
                for i, (a, p) in enumerate(zip(args, plan))
            )
        try:
            _rust()._region_own(_writes.own(_tracer()))
            _rust()._region_callbacks(_writes.callbacks(_tracer()))
            # What is bound on the program's classes for the trace alone (by
            # fx, and below): a class read under one of these names is
            # checked on what it has once they are taken off again.
            module = vars(torch.nn.Module)
            fx_bound = (module.get("__call__"), module.get("__getattr__"))
            _rust()._region_bound(
                [f for f in fx_bound if hasattr(f, "_fx_already_patched")]
                + [_refusing_init, applying]
            )
            before = _contents(call_args)
            keep((call_args, restore, before))
            scalar_args = (
                _ScalarArgs(_tracer().graph) if in_vm else contextlib.nullcontext()
            )
            with scalar_args, _RefuseImpure(undo):
                _trace_undo = undo
                try:
                    with own.program(_tracer().root):
                        outs = _region_body(*call_args)
                finally:
                    _trace_undo = None
                    result["undeclared"] = undo.undeclared
            # The tensors fx lifted out of the body as constants are the
            # program's too (the tracer's root module holds them). The
            # tracer's own modules are not kept: what their death runs (a
            # table of Dynamo's takes them out) is no code of the program's.
            root = _tracer().root
            lifted = [v for v in vars(root).values() if isinstance(v, torch.Tensor)]
            keep((lifted, list(root.parameters()), list(root.buffers())))
            # The executor goes on from where the body left off: what it did
            # stands even if no region comes of it.
            result["repeatable"] = undo.empty()
            keep(undo.kept())
            undo.clear()
            as_given.clear()
            # In this order (exec/reads.rs): the record of the run's writes
            # lets go of what its stores replaced, and a finalizer that runs
            # for it changes what it changes; then, with the stand-ins where
            # the body found them or wrote them, what the run read that is
            # no longer as it was read and that its own writes do not
            # explain is noted (both in _region_settled); only then do the
            # writes turn into what a region makes again. And which tensors
            # are the trace's own, while it still knows: its inputs and the
            # results of the operators it recorded.
            _rust()._region_settled(list(fx_tracers[-1].tensor_tracker.keys()))
            # The record is taken here; the places it wrote to keep the
            # stand-ins until the writes are planned (below: a float inside
            # a list the run stored is described by the stand-in it is, not
            # by the number of this call), and are given their floats on
            # every way out (finally).
            written.record(_rust()._region_writes())
            # A comprehension's loop body adds to a container it was given
            # (which purity doesn't see): a region would skip that, unless
            # the change is one of the writes it makes again.
            for x, items in before.values():
                if id(x) not in written.targets and _contents([x])[id(x)][1] != items:
                    result["refused"] = f"it changes a {type(x).__name__} it was given"
                    return []
            # A container or an iterator that was there before the run is
            # handed back as the object it is, never as a copy, whatever the
            # run came by it through; and so is one the run stored into
            # something that outlives it (a region makes that write again).
            tensor_outs: list[Any] = []
            objects: list[Any] = []

            def made(x):
                # What a region builds anew, or what dies with the run.
                kind = isinstance(x, (list, dict, set)) or _init_fields(x)
                return bool(kind) and _rust()._region_made(x)

            try:
                stored = [
                    v
                    for _, target, vs in written.recorded
                    if not made(target)
                    for v in vs
                ]
                handed = [*outs, *stored]
                result["held"] = _held(handed, old, roots, call_args, pinned, rebuilt)
            except _Refused as e:
                result["refused"] = str(e)
                return []
            # (A block that ends in front of a call hands on what the call
            # is to be handed, next to its locals: `out.append(y)` with the
            # list `out` made in the block.)
            if _shared_container(outs, old):
                result["refused"] = "its outputs share a container"
                return []

            def describe(o):
                return _template(o, call_args, tensor_outs, objects, old)

            try:
                result["outputs"] = [describe(o) for o in outs]
                written.plan(
                    outs, call_args, old, objects, describe, _shared_container, made
                )
            except (_Refused, _writes.Unrepeatable) as e:
                result["refused"] = str(e)
                return []
            result["objects"] = objects
            result["tensors"] = tensor_outs
            return tensor_outs
        finally:
            _scalar_state = None
            try:
                # A body that ran to its end stands, whatever becomes of the
                # trace (an error of the code above, an interrupt): on every
                # way out, what it wrote holds plain values.
                if _rust()._region_stood():
                    if written.taken:
                        written.finish(_plain_result)
                    else:
                        written.take(_rust()._region_writes(), _plain_result)
            except BaseException as e:
                # A place that keeps a stand-in: the executor raises this
                # in the program (exec/writes.rs's stood).
                _rust()._region_not_plain(e)
                raise
            finally:
                for container, k, v, stand_in in reversed(restore):
                    # Only where the stand-in still is: a slot the body wrote
                    # to (or took out) keeps what the body left there.
                    try:
                        if container[k] is stand_in:
                            container[k] = v
                    except (KeyError, IndexError):
                        pass

    applying = classmethod(_tracing_apply)
    Backward.__init__ = _refusing_init
    torch.autograd.Function.apply = applying
    try:
        # An explicit (empty) table: without one make_fx turns `detach` into
        # an alias, and the region's graph, which autograd differentiates
        # again when it runs, would let gradients through where the program
        # cut them.
        gm = make_fx(body, decomposition_table={}, tracing_mode="real")(*example)
    except Exception as e:
        # The executor runs the block again from its start: what the trace
        # wrote in place and drew is taken back first, the last first (the
        # block's writes and draws are then the ones eager makes, once).
        # Not for a body that ran to its end: its run stands, and the
        # executor goes on behind it, whatever failed here afterwards.
        if not _rust()._region_stood():
            undo.back()
            _hand_back(as_given)
        if _shadow.on():
            _shadow.gave_up(name, example, n_tensors, e)
        if isinstance(e, _Refused):
            _traced(name, "not yet" if e.later else "refused", str(e))
        else:
            _traced(name, "gave up", f"{type(e).__name__}: {e}")
        raise
    finally:
        del Backward.__init__
        torch.autograd.Function.apply = _function_apply
        # fx tracks the tensors of the traced call by weak reference, each
        # with a callback (Python code) for the tensor's death, and the
        # tracker lives on in garbage until the collector next runs. Until
        # then a tensor of the program's that dies would run the callback
        # under whichever instruction of the program is running, and the
        # executor would take it for something that instruction does.
        for tracer in fx_tracers:
            tracer.tensor_tracker.clear()
            tracer.script_object_tracker.clear()
    stats["traced"] += 1
    # What the body read from outside its args (see exec/reads.rs).
    reads, unchecked = _region_reads(_tree_holders(args, plan))
    # A container the region hands back as it is, and an object it writes to
    # and holds itself, are the right ones on a later call only if what the
    # run read leads to them.
    unchecked = (
        unchecked
        or _lost(reads, result.get("held", ()), roots)
        or written.unreachable(reads, roots)
    )
    if reads is None and unchecked is None:
        unchecked = "its reads were not recorded"
    if unchecked is not None:
        result.setdefault("refused", unchecked)
    # Whether the code is planned again with its regions ending in front of
    # the read: the place as it is goes, and gets no row.
    cut_at_read = False
    if _DATA in state["specialized"]:
        result["refused"] = "it branches on a value it reads from a tensor"
        cut_at_read = _rust()._region_value_needed()
    elif in_vm:
        result["arithmetic"] = _arithmetic(
            _scalars_to_nodes(
                gm, list(gm.graph.find_nodes(op="placeholder"))[n_tensors:], state
            )
        )
        for k in state["specialized"]:
            (i, leaf), value = locs[k], example[n_tensors + k]
            where = f"arg {i}" if leaf is None else f"arg {i}, leaf {leaf}"
            result.setdefault("values", []).append(f"{where} (float) == {value!r}")
            if leaf is None:
                plan[i] = ("float", value)
            else:
                plan[i][2][leaf] = (_FLOAT, value)
    if _shadow.on():
        _shadow.meter(name, gm, example, n_tensors, result)
    if "refused" in result:
        stats["refused"] += 1
        if not cut_at_read:
            _traced(name, "refused", result["refused"])
        if DEBUG:
            print(f"region {name}: refused: {result['refused']}")
        return None
    # A parameter only dead code reads would still be an input whose
    # AccumulateGrad the backward runs (with no gradient), which DDP counts as
    # the parameter being used, unlike eager: dead code's parameters are
    # dropped (AOT lifts every parameter of the module), and an input nothing
    # reads goes in detached.
    # (A call that writes to an argument its schema does not mark is not
    # dead when nothing reads its results: stays.UNDECLARED.)
    gm.graph.eliminate_dead_code(lambda n: n.is_impure() or _stays.unmarked(n))
    gm.recompile()
    read = {n.target for n in gm.graph.find_nodes(op="get_attr")}
    for k in [*gm._parameters, *gm._buffers]:
        if k not in read:
            delattr(gm, k)
    # Of the inputs that are one tensor the trace, which knows a tensor by its
    # identity, read the last: the others are that tensor too, not unread.
    pairs = list(zip(gm.graph.find_nodes(op="placeholder"), example))
    used = {id(x) for n, x in pairs if n.users}
    is_tensor = [isinstance(n.meta.get("val"), torch.Tensor) for n, _ in pairs]
    unread = [i for i, (_, x) in enumerate(pairs) if is_tensor[i] and id(x) not in used]
    ops = [n for n in gm.graph.nodes if n.op == "call_function"]
    if any(n.target in _SKIP_OPS and not (in_vm and _cpu_read(n)) for n in ops):
        stats["refused"] += 1
        _traced(name, "refused", "it reads a tensor's value")
        if DEBUG:
            print(f"region {name}: refused: reads a tensor's value")
        return None
    n_ops = sum(1 for n in ops if n.target is not operator.getitem)
    if n_ops < MIN_OPS and not asked:
        stats["small"] += 1
        _traced(name, "too small", f"{n_ops} ops, fewer than {MIN_OPS}", ops=n_ops)
        if DEBUG:
            print(f"region {name}: {n_ops} ops, too small")
        return None
    return _region_of_graph(
        name=name,
        gm=gm,
        example=example,
        n_tensors=n_tensors,
        args=args,
        plan=plan,
        types=types,
        reads=reads,
        result=result,
        written=written,
        n_ops=n_ops,
        own_checks=own_checks,
        unread=unread,
        rebuilt=rebuilt,
        placed=placed,
        unplaced=unplaced,
        word=word,
        autocast=autocast,
        below_autocast=below_autocast,
        given=given,
        checks=checks,
    )


def _region_of_graph(
    *,
    name,
    gm,
    example,
    n_tensors,
    args,
    plan,
    types,
    reads,
    result,
    written,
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
    written: the end of every trace, whichever way its graph was made
    (make_fx in ``_trace_region``, the operator log in logtrace.py).
    ``example``: the graph's inputs, the first ``n_tensors`` of them
    tensors. ``result``: of the traced call, "tensors" (its results),
    "outputs" and "objects" (their description), and where given
    "undeclared", "values", "arithmetic", "repeatable", "floats" (the
    graph's scalar inputs computed from a call's float arguments, or None:
    a miss; logtrace.py). The other
    arguments are what the trace read before its body ran, by the names
    ``_trace_region`` has for them."""
    lowered = block_pipeline is None or not block_pipeline.as_traced
    try:
        consts = _lift_constants(gm)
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
                if block_pipeline is None:
                    raise _Refused(f"{e}, and its graph is lowered") from None
                unlowered = f"{e}, which only the graph as traced makes"
        overlap = _overlap(example[:n_tensors], consts, gm, lowered, unlowered)
    except _Refused as e:
        stats["refused"] += 1
        _traced(name, "refused", str(e))
        if DEBUG:
            print(f"region {name}: refused: {e}")
        return None
    shares = overlap.key()
    undeclared = result.get("undeclared", True) or any(
        _stays.unmarked(n) for n in gm.graph.nodes
    )
    compiled, hosted, taken_over = _compile(
        name, gm, example, consts, args, plan, types, shares, undeclared, unlowered
    )
    if not taken_over:
        # Operators run the graph, as traced or as passes rewrote it: its
        # results are where they made them.
        handed = None
    if overlap.two_storages and (lowered or hosted):
        # What is made of a graph, and a graph whose reads of values run
        # first (_same_memory), know shared memory by its storage.
        stats["refused"] += 1
        why = "two of its tensors overlap in two storages"
        _traced(name, "refused", f"{why}: only the graph as traced runs on that")
        return None
    checked = False
    bound: Any = None
    identity: Any = None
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
        holders = _tree_holders(args, plan)
        unled = reads.forget([*holders, *rebuilt, *its_dicts])
        # What is forgotten is forgotten of an object: of one the run came
        # by a second way, the reads of that way are gone with it, and are
        # the argument's only on a call that brings that object.
        if unled is None:
            unled, identity = _one_or_two(reads, holders, placed, unplaced)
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
        checked = reads.constants(consts, _unwritten(consts)) == len(consts)
        if checked and bind is not None:
            from torch.vm._bound import Binding

            bound = Binding(bind, consts)
            reads.bound(bound.rebind)
    if reads is not None:
        # After `forget`: an input the body also read from somewhere is the
        # one tensor the graph has for both.
        overlap.also_read(example[:n_tensors], reads.values(example[:n_tensors]))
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

    arithmetic = result.get("arithmetic")
    scalars = result.get("floats")
    # The graph as traced: what a pass made of it raises errors of its own.
    as_traced = block_pipeline is not None and block_pipeline.as_traced
    repeatable = as_traced and result.get("repeatable", False)
    lent = _results.lent

    def func(region_args):
        if own_checks and not _span_holds(own_checks, region_args):
            record.misses["an argument"] = record.misses.get("an argument", 0) + 1
            if COUNT:
                counts[f"{name} CHECK"] = counts.get(f"{name} CHECK", 0) + 1
            return None
        why = [] if DEBUG else None
        inputs = _inputs(region_args, plan, why)
        if inputs is not None and identity is not None:
            if not identity.holds(region_args):
                inputs, why = None, ["which of its arguments' objects are one object"]
        if inputs is not None and overlap is not None and not overlap.holds(inputs):
            inputs, why = None, ["how its tensors share memory"]
        if (
            inputs is not None
            and arithmetic is not None
            and not arithmetic(inputs[n_tensors:])
        ):
            inputs, why = None, ["a number its arithmetic does not take"]
        if inputs is not None and scalars is not None:
            made = scalars(inputs[n_tensors:])
            if made is None:
                inputs, why = None, ["a number its arithmetic does not take"]
            else:
                inputs = inputs[:n_tensors] + made
        if inputs is not None:
            for i in unread:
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
        call, rest = (compiled, consts) if bound is None else (bound.call, ())
        # A region that copies its results out is one more of the thread
        # that holds a lowering's memory, until it has copied or leaves
        # another way (results.py, "Whose turn it is").
        turn = lent.depth if handed is not None else None
        try:
            if turn is not None:
                lent.depth = turn + 1
            if not below_autocast:
                out = _run_graph(record, repeatable, call, *inputs, *rest)
            else:
                with torch._C._ExcludeDispatchKeyGuard(autocast):
                    out = _run_graph(record, repeatable, call, *inputs, *rest)
            if handed is None or out is None:
                return out
            return _results.hand_out(out, (*inputs, *consts), handed)
        finally:
            if turn is not None:
                lent.depth = turn

    # For _dropped.
    func.record = record  # type: ignore[attr-defined]
    quick = _quick(given, plan, own_checks)
    keys = _keys(given, plan, checks)
    return (
        func,
        result["outputs"],
        result["objects"],
        checks,
        reads,
        quick,
        keys,
        written.templates,
    )
