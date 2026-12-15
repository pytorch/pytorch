"""DSA: Dynamo Stub Assembler (after V8's CodeStubAssembler).

Builtins are host Python that Dynamo runs instead of tracing: control state (ints,
lists) is plain Python, and every operation on a user value goes through `dsa.*`.
DSA hides Dynamo internals: iterator protocol, guards, observed exceptions,
side-effect tracking.

Rules for authors:
- Register a builtin with `@dsa_builtin(original)`. Its function takes `dsa` first,
  then the parameters of `original` (checked when `original` has a signature).
- User values are opaque `Value` handles; only `dsa.*` ops read or build them, so a
  decision about an input always installs its guard. Arguments are handles, or Python
  defaults when not passed. Values DSA cannot model graph break.
- Builtin modules import nothing from torch._dynamo except this package (lint rule).
- An iterator builtin is a host generator function. The code before its first
  `yield` is the eager part (argument checks, iter() calls) and runs at call time;
  each later `yield value` is one __next__. It ends with `return`. The first yield is
  bare, or yields a state object read by the length_hint / repr / rebuild hooks.
- The iterator is rebuilt from its constructor call only before its first next() and
  if it consumed no input. A `rebuild(dsa, state, steps) -> Call | None` hook rebuilds
  it from `state` instead (e.g. from a snapshot pool).
- `for item in dsa.iterate(it)` drains an iterator. `dsa.next(it)` raises the host
  StopIteration at the end. Catch it with try/except right at the call. Never call
  `dsa.next` inside host map()/filter()/generator expressions, or let StopIteration
  escape a generator: there it is swallowed or turned into RuntimeError.
- DSA code runs under config.patch(nested_graph_breaks=False).
"""

import functools
import inspect
import operator
from collections.abc import Callable
from typing import Any, NamedTuple, NoReturn, ParamSpec, TYPE_CHECKING, TypeVar

from torch._dynamo import config, graph_break_hints
from torch._dynamo.bytecode_transformation import (
    create_call_function_ex,
    create_instruction,
)
from torch._dynamo.decorators import substitute_in_graph
from torch._dynamo.exc import (
    handle_observed_exception,
    ObservedException,
    ObservedUserStopIteration,
    raise_observed_exception,
    unimplemented,
)
from torch._dynamo.utils import tracked_repr
from torch._dynamo.variables import (
    ConstantVariable,
    ListVariable,
    SymNodeVariable,
    TupleVariable,
)
from torch._dynamo.variables.base import Method, ValueMutationNew, VariableTracker
from torch._dynamo.variables.iter import IteratorVariable, MAX_ITERATOR_LIMIT


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

from torch._dynamo.variables.object_protocol import (
    generic_getiter,
    generic_is_true,
    pycallable_check,
    pyiter_next,
    pynumber_add,
)


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _no_nested_graph_breaks(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """config.patch(nested_graph_breaks=False), skipped when it is already off (the
    default): entering a config patch on every next() was ~30% of compile time."""
    patched = config.patch(nested_graph_breaks=False)(fn)

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        if config.nested_graph_breaks:
            return patched(*args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper


class Value:
    """Opaque handle to a VT, the only form in which DSA code sees user values."""

    __slots__ = ("_vt",)

    def __init__(self, vt: VariableTracker) -> None:
        self._vt = vt


def _vt(x):
    """The VT behind a handle; host values (Python defaults) pass through."""
    return x._vt if type(x) is Value else x


class _SeqIter:
    """iter() of an exact tuple / list VT, stepped in host Python: no iterator VT and no
    per-step side-effect tracking. It aliases the list's items like ListIteratorVariable,
    so mutations of the list during iteration are seen. Only DSA code holds it."""

    __slots__ = ("items", "index", "kind")

    def __init__(self, items, kind):
        self.items: list[VariableTracker] = items  # VTs, not handles
        self.index, self.kind = 0, kind


class DSA:
    def __init__(self, tx):
        self.tx = tx
        # iterators made by self.iter(); next() on any other one consumes an input
        self._own_iters = {}
        self.consumed_input = False

    # --- iterator protocol ---
    def iter(self, x):
        """iter(x) -> iterator (observed TypeError if not iterable)."""
        vt = x._vt.realize()
        if type(vt) is TupleVariable or type(vt) is ListVariable:
            return _SeqIter(vt.items, vt.python_type())
        it = generic_getiter(self.tx, vt)
        if it is not vt:
            self._own_iters[id(it)] = it
        return Value(it)

    def next(self, it):
        """next(it) -> Value; raises the host StopIteration when the iterator is exhausted."""
        if type(it) is _SeqIter:
            i = it.index
            if i < len(it.items):
                it.index = i + 1
                return Value(it.items[i])
            it.items = []  # an exhausted list iterator stays exhausted
            raise StopIteration
        vt = it._vt
        if id(vt) not in self._own_iters:
            self.consumed_input = True
        try:
            return Value(pyiter_next(self.tx, vt))
        except ObservedUserStopIteration:
            handle_observed_exception(self.tx)
        raise StopIteration

    def iterate(self, it):
        """Host generator over the remaining items of the iterator `it`."""
        if type(it) is _SeqIter:
            while it.index < len(it.items):
                it.index += 1
                yield Value(it.items[it.index - 1])
            it.items = []
            return
        while True:
            try:
                item = self.next(it)
            except StopIteration:
                return
            yield item

    def unpack(self, x):
        """tuple(x) as a host list of handles."""
        return list(self.iterate(self.iter(x)))

    # --- static values ---
    def static(self, x):
        """Python constant of x (x may already be a host value); graph break if not static."""
        x = _vt(x)
        if not isinstance(x, VariableTracker):
            return x
        if x.is_python_constant():
            return x.as_python_constant()
        unimplemented(
            gb_type="DSA: non-constant argument",
            context=str(x),
            explanation="A DSA builtin needs a constant value here.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def is_static(self, x):
        """Whether static(x) would succeed."""
        x = _vt(x)
        return not isinstance(x, VariableTracker) or x.is_python_constant()

    def is_none(self, x):
        return self.is_static(x) and self.static(x) is None

    def index(self, x):
        """operator.index(x) as a host int; specializes SymInts; observed TypeError otherwise."""
        x = _vt(x)
        if isinstance(x, VariableTracker) and not (
            x.is_python_constant() or isinstance(x, SymNodeVariable)
        ):
            x = VariableTracker.build(self.tx, operator.index).call_function(
                self.tx, [x], {}
            )
        if isinstance(x, SymNodeVariable) and x.python_type() is int:
            return int(x.evaluate_expr(self.tx.output))
        v = self.static(x)
        try:
            return operator.index(v)
        except TypeError as e:
            self.raise_(TypeError, str(e))

    def type(self, x):
        """type(x) as a host type (guards like `type(x)` in user code)."""
        type_vt = VariableTracker.build(self.tx, type)
        return self.static(type_vt.call_function(self.tx, [_vt(x)], {}))

    def is_number(self, x):
        """PyNumber_Check(x): nb_index / nb_int / nb_float or complex."""
        vt = _vt(x)
        if isinstance(vt, SymNodeVariable) or (
            isinstance(vt, VariableTracker) and vt.is_tensor()
        ):
            return True
        t = self.type(x)
        return any(
            hasattr(t, m) for m in ("__index__", "__int__", "__float__")
        ) or issubclass(t, complex)

    # --- building values ---
    def const(self, v):
        return Value(ConstantVariable.create(v))

    def value(self, x):
        """x as a handle: a Python default becomes a constant."""
        return x if type(x) is Value else self.const(x)

    def tuple(self, items):
        return Value(TupleVariable([_vt(i) for i in items]))

    def iterator(self, gen, cpython_type):
        """An iterator over the host generator `gen`, which shares this DSA."""
        return Value(DSAGeneratorVariable(gen, self, cpython_type))

    # --- calls / object protocol ---
    def call(self, f, *args):
        vt_args = [_vt(a) for a in args]
        return Value(_vt(f).call_function(self.tx, vt_args, {}))

    def call_checked(self, f, *args):
        """f(*args), raising CPython's TypeError when f is not callable."""
        vt = _vt(f)
        try:
            is_callable = pycallable_check(vt.python_type())
        except NotImplementedError:
            is_callable = True
        if not is_callable:
            self.raise_(TypeError, f"'{vt.python_type_name()}' object is not callable")
        return self.call(f, *args)

    def truthy(self, x):
        """PyObject_IsTrue(x) as a host bool; specializes SymBools; graph-breaks on data-dependent values."""
        x = _vt(x)
        if not isinstance(x, VariableTracker):
            return bool(x)
        if x.is_python_constant():
            return bool(x.as_python_constant())
        if isinstance(x, SymNodeVariable):
            return bool(x.evaluate_expr(self.tx.output))
        if x.is_tensor():
            unimplemented(
                gb_type="DSA: data-dependent truth value",
                context=str(x),
                explanation="Truth value of a tensor inside a DSA builtin.",
                hints=[],
            )
        v = generic_is_true(self.tx, x)
        return bool(
            v.evaluate_expr(self.tx.output)
            if isinstance(v, SymNodeVariable)
            else v.as_python_constant()
        )

    def add(self, a, b):
        return Value(pynumber_add(self.tx, _vt(a), _vt(b)))

    def eq_bool(self, a, b):
        """PyObject_RichCompareBool(a, b, Py_EQ): identity first, then ==."""
        a, b = _vt(a), _vt(b)
        if a is b:
            return True
        if a.is_python_constant() and b.is_python_constant():
            av, bv = a.as_python_constant(), b.as_python_constant()
            if av is bv:
                return True
            if ConstantVariable.is_literal(av) and ConstantVariable.is_literal(bv):
                return av == bv  # literal types: host == is exact
        eq = VariableTracker.build(self.tx, operator.eq)
        return self.truthy(eq.call_function(self.tx, [a, b], {}))

    def repr(self, x):
        return tracked_repr(self.tx, _vt(x))

    # --- exceptions ---
    def raise_(self, exc_type, *args) -> NoReturn:
        raise_observed_exception(exc_type, self.tx, args=list(args))


class Call(NamedTuple):
    """fn(*args, **kwargs) for reconstruct."""

    fn: object
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class DSAGeneratorVariable(IteratorVariable):
    """Iterator VT over a host generator written with DSA. The iteration state lives in
    the generator, so the iterator is reconstructed (as fn(*args, **kwargs)) only
    before its first next(). `state` is what the eager part yields (usually None);
    the optional hooks length_hint(dsa, state) / repr(dsa, state) read it."""

    _nonvar_fields = {
        "gen",
        "dsa",
        "cpython_type",
        "fn",
        "state",
        "length_hint",
        "repr",
        "rebuild",
        "steps",
        "failed",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        gen,
        dsa,
        cpython_type,
        fn=None,
        args=(),
        kwargs=None,
        state=None,
        length_hint=None,
        repr=None,
        rebuild=None,
        **options,
    ):
        # sourced: VariableBuilder calls track_mutable
        if options.get("source") is None:
            options.setdefault("mutation_type", ValueMutationNew())
        super().__init__(**options)
        self.gen, self.dsa, self.cpython_type = gen, dsa, cpython_type
        self.fn, self.args, self.kwargs = fn, tuple(args), dict(kwargs or {})
        self.state, self.length_hint, self.repr = state, length_hint, repr
        self.rebuild = rebuild
        self.steps = 0
        self.failed = False

    @classmethod
    def start(cls, dsa, gen_fn, cpython_type, fn, args, kwargs, **options):
        """Call gen_fn and run its eager part (up to the first `yield`)."""
        handles = {k: Value(v) for k, v in (kwargs or {}).items()}
        gen = gen_fn(dsa, *map(Value, args), **handles)
        try:
            state = next(gen)
        finally:
            # a suspended generator keeps dsa alive; tp_iternext sets tx per step
            dsa.tx = None
        hooks = getattr(gen_fn, "__dsa_hooks__", {})
        return cls(gen, dsa, cpython_type, fn, args, kwargs, state, **hooks, **options)

    def python_type(self):
        return self.cpython_type

    def _length_hint(self, tx, args, kwargs):
        if self.length_hint is None:
            name = f"{self.cpython_type.__module__}.{self.cpython_type.__qualname__}"
            raise_observed_exception(
                AttributeError,
                tx,
                args=[f"'{name}' object has no attribute '__length_hint__'"],
            )
        return _vt(self.length_hint(DSA(tx), self.state))

    tp_methods = {"__length_hint__": Method(_length_hint)}

    def _check_resumable(self):
        if self.gen.gi_running:
            unimplemented(
                gb_type="DSA iterator re-entered",
                context=self.cpython_type.__name__,
                explanation="next() was called on a DSA iterator from inside its own next().",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if self.failed:
            unimplemented(
                gb_type="DSA iterator resumed after an exception",
                context=self.cpython_type.__name__,
                explanation="An exception escaped this DSA iterator's next(). CPython "
                "can keep iterating, but the host generator is closed.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

    def _check_limit(self):
        if self.steps >= MAX_ITERATOR_LIMIT:
            unimplemented(
                gb_type="DSA iterator limit exceeded",
                context=self.cpython_type.__name__,
                explanation="Dynamo stepped a DSA iterator too many times. This could mean "
                "that we have attempted to trace an infinite iterator.",
                hints=[*graph_break_hints.USER_ERROR],
            )

    @_no_nested_graph_breaks
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_resumable()
        self._check_limit()
        tx.output.side_effects.mutation(self)
        # tee / groupby siblings share self.dsa and can resume each other from user code
        # inlined in a deeper frame; restore the caller's tx so it never sees a finished one
        prev_tx, self.dsa.tx = self.dsa.tx, tx
        try:
            item = next(self.gen)
        except StopIteration:
            self.steps += 1
            raise_observed_exception(StopIteration, tx)
        except ObservedException:
            self.failed = True
            raise
        finally:
            self.dsa.tx = prev_tx
        self.steps += 1
        return _vt(item)

    @_no_nested_graph_breaks
    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.repr is not None:
            return ConstantVariable.create(self.repr(DSA(tx), self.state))
        if self.cpython_type.__repr__ is not object.__repr__:
            unimplemented(
                gb_type="DSA iterator repr",
                context=self.cpython_type.__name__,
                explanation="Dynamo does not model the repr of this itertools object.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        return super().tp_repr_impl(tx)

    def reconstruct(self, codegen):
        call = None
        if self.failed:
            pass  # CPython iterators differ on what state an exception leaves
        elif self.rebuild is not None:
            call = self.rebuild(DSA(codegen.tx), self.state, self.steps)
        elif not (self.steps or self.fn is None or self.dsa.consumed_input):
            call = Call(self.fn, self.args, self.kwargs)
        if call is None:
            reason = (
                "it was not made by a call Dynamo can replay (e.g. a tee() or groupby() part)"
                if self.fn is None and self.rebuild is None
                else "an exception escaped its next()"
                if self.failed
                else "it was advanced or consumed its input, and its state lives in a host generator"
            )
            unimplemented(
                gb_type="DSA iterator escaped mid-iteration",
                context=self.cpython_type.__name__,
                explanation=f"Dynamo cannot rebuild this DSA iterator: {reason}.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        self._codegen_call(codegen, call)

    def _codegen_call(self, codegen, call):
        fn = call.fn
        mod = fn.__module__ if isinstance(fn, type) else fn.__self__.__module__
        head, *attrs = fn.__qualname__.split(".")

        def load_fn():
            codegen.load_import_from(mod, head)
            for attr in attrs:
                codegen.extend_output([codegen.create_load_attr(attr)])

        codegen.add_push_null(load_fn, call_function_ex=True)
        for a in call.args:
            codegen(_vt(a))
        codegen.extend_output([create_instruction("BUILD_TUPLE", arg=len(call.args))])
        for k, v in call.kwargs.items():
            codegen.extend_output([codegen.create_load_const(k)])
            codegen(_vt(v))
        codegen.extend_output(
            [
                create_instruction("BUILD_MAP", arg=len(call.kwargs)),
                *create_call_function_ex(True, False),
            ]
        )


def _check_signature(original, fn):
    try:
        want = inspect.signature(original)
    except ValueError:
        return  # some builtins have no signature (islice, repeat)
    got = inspect.Signature(list(inspect.signature(fn).parameters.values())[1:])
    if got != want:
        raise TypeError(
            f"Signature mismatch between {original} and {fn}: {want} != {got}"
        )


def dsa_builtin(
    original: Any, *, length_hint=None, repr=None, rebuild=None
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register `fn` as Dynamo's replacement for `original`. Dynamo runs it (through
    `__dsa_call__`) instead of tracing it. A generator builtin becomes a
    DSAGeneratorVariable with the optional length_hint / repr / rebuild hooks."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        _check_signature(original, fn)
        # reuse the polyfill registry; its check would trip on the leading `dsa`
        wrapped = substitute_in_graph(
            original,
            is_embedded_type=isinstance(original, type),
            skip_signature_check=True,
        )(fn)
        is_gen = inspect.isgeneratorfunction(fn)
        sig = inspect.signature(fn)

        @_no_nested_graph_breaks
        def call(tx, args, kwargs):
            try:
                sig.bind(None, *args, **kwargs)
            except TypeError:
                # CPython parses the arguments before it iterates them, so a call with
                # placeholders gives its own message for a bad call shape.
                try:
                    original(*[()] * len(args), **dict.fromkeys(kwargs, ()))
                except TypeError as e:
                    raise_observed_exception(TypeError, tx, args=[str(e)])
                except Exception:
                    pass
                unimplemented(
                    gb_type="DSA: unsupported call shape",
                    context=f"{fn.__name__}(*{args}, **{kwargs})",
                    explanation="Dynamo cannot reproduce CPython's error for this call.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
            dsa = DSA(tx)
            if not is_gen:
                handles = {k: Value(v) for k, v in kwargs.items()}
                return _vt(fn(dsa, *map(Value, args), **handles))
            # classmethod constructors (chain.from_iterable) make the owner type
            typ = original if isinstance(original, type) else original.__self__
            return DSAGeneratorVariable.start(dsa, fn, typ, original, args, kwargs)

        fn.__dsa_call__ = call  # type: ignore[attr-defined]
        fn.__dsa_hooks__ = {  # type: ignore[attr-defined]
            "length_hint": length_hint,
            "repr": repr,
            "rebuild": rebuild,
        }
        return wrapped

    return deco
