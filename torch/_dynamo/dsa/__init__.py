"""DSA: Dynamo Stub Assembler (after V8's CodeStubAssembler).

Builtins are written as host Python over static values (ints, tuples, lists of VTs)
plus explicit `dsa.*` calls on VTs. DSA hides Dynamo internals: iterator protocol,
observed exceptions, side-effect tracking.

Rules for authors:
- A DSA builtin is a normal polyfill (`@substitute_in_graph(fn, ...)`) whose function
  takes `dsa` first, marked with `@dsa_polyfill` on top. It gets VT args (or Python
  defaults). Values DSA cannot model graph break (`unimplemented`).
- An iterator builtin is a host generator function. The code before its first
  `yield` is the eager part (argument checks, iter() calls) and runs at call time;
  each later `yield value` is one __next__. It ends with `return`. The first yield is
  bare, or yields a state object read by the length_hint / repr / rebuild hooks.
- The iterator is rebuilt from its constructor call only before its first next() and
  if it consumed no input. A `rebuild(dsa, state, steps) -> Call | None` hook rebuilds
  it from `state` instead (e.g. from a snapshot pool).
- `for item in dsa.iterate(it)` drains an iterator VT. `dsa.next(it)` raises the host
  StopIteration at the end. Catch it with try/except right at the call. Never call
  `dsa.next` inside host map()/filter()/generator expressions, or let StopIteration
  escape a generator: there it is swallowed or turned into RuntimeError.
- Read types / attributes of VTs only through DSA ops (they install guards).
- DSA code runs under config.patch(nested_graph_breaks=False).
"""

import functools
import inspect
import operator
from typing import NamedTuple

from torch._dynamo import config, graph_break_hints
from torch._dynamo.bytecode_transformation import (
    create_call_function_ex,
    create_instruction,
)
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
from torch._dynamo.variables.object_protocol import (
    generic_getiter,
    generic_is_true,
    pycallable_check,
    pyiter_next,
    pynumber_add,
)


def _no_nested_graph_breaks(fn):
    """config.patch(nested_graph_breaks=False), skipped when it is already off (the
    default): entering a config patch on every next() was ~30% of compile time."""
    patched = config.patch(nested_graph_breaks=False)(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if config.nested_graph_breaks:
            return patched(*args, **kwargs)
        return fn(*args, **kwargs)

    return wrapper


class _SeqIter:
    """iter() of an exact tuple / list VT, stepped in host Python: no iterator VT and no
    per-step side-effect tracking. It aliases the list's items like ListIteratorVariable,
    so mutations of the list during iteration are seen. Only DSA code holds it."""

    __slots__ = ("items", "index", "kind")

    def __init__(self, items, kind):
        self.items, self.index, self.kind = items, 0, kind


class DSA:
    def __init__(self, tx):
        self.tx = tx
        # iterators made by self.iter(); next() on any other one consumes an input
        self._own_iters = {}
        self.consumed_input = False

    # --- iterator protocol ---
    def iter(self, x):
        """iter(x) -> iterator VT (observed TypeError if not iterable)."""
        x = x.realize()
        if type(x) is TupleVariable or type(x) is ListVariable:
            return _SeqIter(x.items, x.python_type())
        it = generic_getiter(self.tx, x)
        if it is not x:
            self._own_iters[id(it)] = it
        return it

    def next(self, it):
        """next(it) -> VT; raises the host StopIteration when the iterator is exhausted."""
        if type(it) is _SeqIter:
            i = it.index
            if i < len(it.items):
                it.index = i + 1
                return it.items[i]
            it.items = []  # an exhausted list iterator stays exhausted
            raise StopIteration
        if id(it) not in self._own_iters:
            self.consumed_input = True
        try:
            return pyiter_next(self.tx, it)
        except ObservedUserStopIteration:
            handle_observed_exception(self.tx)
        raise StopIteration

    def iterate(self, it):
        """Host generator over the remaining items of the iterator VT `it`."""
        if type(it) is _SeqIter:
            while it.index < len(it.items):
                it.index += 1
                yield it.items[it.index - 1]
            it.items = []
            return
        while True:
            try:
                item = self.next(it)
            except StopIteration:
                return
            yield item

    def unpack(self, x):
        """tuple(x) as a host list of VTs."""
        return list(self.iterate(self.iter(x)))

    # --- static values ---
    def static(self, x):
        """Python constant of x (x may already be a host value); graph break if not static."""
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

    def is_none(self, x):
        return x is None or (x.is_python_constant() and x.as_python_constant() is None)

    def index(self, x):
        """operator.index(x) as a host int; specializes SymInts; observed TypeError otherwise."""
        if isinstance(x, VariableTracker) and not (
            x.is_python_constant() or isinstance(x, SymNodeVariable)
        ):
            x = self.call(VariableTracker.build(self.tx, operator.index), x)
        if isinstance(x, SymNodeVariable) and x.python_type() is int:
            return int(x.evaluate_expr(self.tx.output))
        v = self.static(x)
        try:
            return operator.index(v)
        except TypeError as e:
            self.raise_(TypeError, str(e))

    def type(self, x):
        """type(x) as a host type (guards like `type(x)` in user code)."""
        return self.static(self.call(VariableTracker.build(self.tx, type), x))

    # --- building values ---
    def const(self, v):
        return ConstantVariable.create(v)

    def tuple(self, items):
        return TupleVariable(list(items))

    # --- calls / object protocol ---
    def call(self, f, *args):
        return f.call_function(self.tx, list(args), {})

    def call_checked(self, f, *args):
        """f(*args), raising CPython's TypeError when f is not callable."""
        try:
            is_callable = pycallable_check(f.python_type())
        except NotImplementedError:
            is_callable = True
        if not is_callable:
            self.raise_(TypeError, f"'{f.python_type_name()}' object is not callable")
        return self.call(f, *args)

    def truthy(self, x):
        """PyObject_IsTrue(x) as a host bool; specializes SymBools; graph-breaks on data-dependent values."""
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
        return pynumber_add(self.tx, a, b)

    def eq_bool(self, a, b):
        """PyObject_RichCompareBool(a, b, Py_EQ): identity first, then ==."""
        if a is b:
            return True
        if a.is_python_constant() and b.is_python_constant():
            av, bv = a.as_python_constant(), b.as_python_constant()
            if av is bv:
                return True
            if ConstantVariable.is_literal(av) and ConstantVariable.is_literal(bv):
                return av == bv  # literal types: host == is exact
        return self.truthy(self.call(VariableTracker.build(self.tx, operator.eq), a, b))

    def repr(self, x):
        return tracked_repr(self.tx, x)

    # --- exceptions ---
    def raise_(self, exc_type, *args):
        raise_observed_exception(exc_type, self.tx, args=list(args))


class Call(NamedTuple):
    """fn(*args, **kwargs) for reconstruct."""

    fn: object
    args: tuple
    kwargs: dict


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
        self.fn, self.args, self.kwargs = fn, list(args), dict(kwargs or {})
        self.state, self.length_hint, self.repr = state, length_hint, repr
        self.rebuild = rebuild
        self.steps = 0
        self.failed = False

    @classmethod
    def start(cls, dsa, gen_fn, cpython_type, fn, args, kwargs, **options):
        """Call gen_fn and run its eager part (up to the first `yield`)."""
        gen = gen_fn(dsa, *args, **kwargs)
        state = next(gen)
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
        return self.length_hint(DSA(tx), self.state)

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
    def tp_iternext_impl(self, tx):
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
        return item

    @_no_nested_graph_breaks
    def tp_repr_impl(self, tx):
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
            codegen(a)
        codegen.extend_output([create_instruction("BUILD_TUPLE", arg=len(call.args))])
        for k, v in call.kwargs.items():
            codegen.extend_output([codegen.create_load_const(k)])
            codegen(v)
        codegen.extend_output(
            [
                create_instruction("BUILD_MAP", arg=len(call.kwargs)),
                *create_call_function_ex(True, False),
            ]
        )


def dsa_polyfill(wrapped=None, *, length_hint=None, repr=None, rebuild=None):
    """Mark a @substitute_in_graph polyfill as written with DSA: PolyfilledFunctionVariable
    runs it through `__dsa_call__` instead of inlining it. A generator polyfill becomes
    a DSAGeneratorVariable with the optional length_hint / repr / rebuild hooks."""

    def deco(wrapped):
        fn = wrapped.__torch_dynamo_polyfill__
        original = wrapped.__torch_dynamo_original__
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
                return fn(dsa, *args, **kwargs)
            # classmethod constructors (chain.from_iterable) make the owner type
            typ = original if isinstance(original, type) else original.__self__
            return DSAGeneratorVariable.start(dsa, fn, typ, original, args, kwargs)

        fn.__dsa_call__ = call
        fn.__dsa_hooks__ = {
            "length_hint": length_hint,
            "repr": repr,
            "rebuild": rebuild,
        }
        return wrapped

    return deco if wrapped is None else deco(wrapped)
