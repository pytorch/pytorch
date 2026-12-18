"""
This module provides iterator-related variable tracking functionality for Dynamo.
It implements variable classes for handling Python iterators and itertools functions
during symbolic execution and tracing.

The module includes:
- Base iterator variable classes for tracking iterator state
- Implementations of built-in iterators (zip, map, filter)
- Support for itertools functions (product, groupby, count, etc.)
- Mutation tracking and reconstruction capabilities for iterator operations

These classes integrate with Dynamo's variable tracking system to enable proper
handling of iterator operations during code transformation and optimization.
"""

import collections
import inspect
import itertools
import math
import operator
import sys
from typing import Any, TYPE_CHECKING

from .. import config, graph_break_hints, polyfills, variables
from ..bytecode_transformation import (
    create_build_tuple,
    create_call_function,
    create_call_function_ex,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedUserStopIteration,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    TorchDynamoException,
    unimplemented,
)
from ..utils import raise_args_mismatch, tracked_repr, unpack_iterable
from .base import Method, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .hashable import HashableTracker
from .object_protocol import (
    generic_getiter,
    pyiter_next,
    pyiter_next_or_none,
    pylong_as_ssize_t,
    pynumber_index,
)


# chain.from_iterable is a method descriptor that creates a new object on each
# attribute access (a is b → False). Capture once at import time for stable
# identity comparisons in ItertoolsVariable.call_function.
_CHAIN_FROM_ITERABLE = itertools.chain.from_iterable

# repeat(object, times=-1); itertools.repeat has no introspectable signature, so
# declare one to bind args/kwargs. `times` defaults to None to mark the unbounded
# form (CPython's cnt == -1).
_REPEAT_SIGNATURE = inspect.Signature(
    [
        inspect.Parameter("object", inspect.Parameter.POSITIONAL_OR_KEYWORD),
        inspect.Parameter(
            "times", inspect.Parameter.POSITIONAL_OR_KEYWORD, default=None
        ),
    ]
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


MAX_ITERATOR_LIMIT = 100 * 1024  # 100k


def _next_from_each(
    tx: "InstructionTranslatorBase",
    fn_name: str,
    iterators: list[VariableTracker],
    strict: bool,
) -> list[VariableTracker]:
    """One item from each iterator, as zip_next and map_next pull them.

    Without strict, an exhausted iterator's StopIteration propagates as is,
    value included. With strict=True, every iterator must run out on the same
    step; otherwise this raises CPython's ValueError, whose argument numbers
    are 1-based.
    https://github.com/python/cpython/blob/v3.14.0/Python/bltinmodule.c#L3216-L3258
    """
    items = []
    for i, it in enumerate(iterators):
        try:
            items.append(pyiter_next(tx, it))
            continue
        except ObservedUserStopIteration:
            if not strict:
                raise
        handle_observed_exception(tx)
        if i:
            plural = " " if i == 1 else "s 1-"
            msg = f"{fn_name}() argument {i + 1} is shorter than argument{plural}{i}"
            raise_value_error(tx, msg)
        for j in range(1, len(iterators)):
            if pyiter_next_or_none(tx, iterators[j]) is not None:
                plural = " " if j == 1 else "s 1-"
                msg = f"{fn_name}() argument {j + 1} is longer than argument{plural}{j}"
                raise_value_error(tx, msg)
        raise_observed_exception(StopIteration, tx)
    return items


class ItertoolsVariable(VariableTracker):
    def __init__(self, value: Any, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.value = value

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def __repr__(self) -> str:
        return f"ItertoolsVariable({self.value})"

    def as_python_constant(self) -> Any:
        return self.value

    def get_real_python_backed_value(self) -> Any:
        return self.value

    def _from_iterable(
        self,
        tx: "InstructionTranslatorBase",
        args: list["VariableTracker"],
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker | None":
        from .builder import SourcelessBuilder

        # Only itertools.chain has from_iterable; declining (None) falls
        # through to the generic protocol for other itertools callables.
        if self.value is not itertools.chain:
            return None
        return SourcelessBuilder.create_internal_itertools(
            _CHAIN_FROM_ITERABLE
        ).call_function(tx, args, kwargs)

    tp_methods = {
        "from_iterable": Method(_from_iterable),
    }

    # Legacy itertools constructors are modeled in host Python and have no
    # resumable frame. Polyfilled itertools bypass this class.
    @config.patch(nested_graph_breaks=False)
    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list["VariableTracker"],
        kwargs: "dict[str, VariableTracker]",
    ) -> "VariableTracker":
        # See also: module `torch._dynamo.polyfills.itertools`

        if self.value is itertools.chain and not kwargs:
            # Wrap args in a ListIteratorVariable so sub-iterables are pulled lazily.
            # generic_getiter on each sub-iterable is deferred to tp_iternext_impl,
            # matching CPython's behavior (iter() on each arg is lazy, not at construction).
            source = variables.ListIteratorVariable(
                list(args), mutation_type=ValueMutationNew()
            )
            return ChainVariable.create(source)
        elif self.value is _CHAIN_FROM_ITERABLE and not kwargs and len(args) == 1:
            # Convert outer iterable to iterator; each sub-iterable converted lazily.
            source = generic_getiter(tx, args[0])
            return ChainVariable.create(source)
        elif self.value is itertools.zip_longest:
            fillvalue_vt = kwargs.pop("fillvalue", ConstantVariable.create(None))
            if kwargs:
                unimplemented(
                    gb_type="Unsupported kwargs for itertools.zip_longest",
                    context=f"call_function {self} {args} {kwargs}",
                    explanation=f"Expected kwargs: 'fillvalue', but got "
                    f"{','.join(set(kwargs.keys()) - {'fillvalue'})}",
                    hints=[*graph_break_hints.USER_ERROR],
                )
            iterables = [generic_getiter(tx, arg) for arg in args]
            return ZipLongestVariable.create(iterables, fillvalue=fillvalue_vt)
        elif self.value is itertools.product:
            # product_new parses kwargs with PyArg_ParseTupleAndKeywords("|n").
            if len(kwargs) > 1:
                raise_type_error(
                    tx,
                    f"product() takes at most 1 keyword argument ({len(kwargs)} given)",
                )
            for kw in kwargs:
                if kw != "repeat":
                    if sys.version_info >= (3, 13):
                        msg = f"product() got an unexpected keyword argument '{kw}'"
                    else:
                        msg = f"'{kw}' is an invalid keyword argument for product()"
                    raise_type_error(tx, msg)

            r = 1
            if "repeat" in kwargs:
                # The Py_ssize_t converter, then product's own sign check.
                r = pylong_as_ssize_t(tx, pynumber_index(tx, kwargs["repeat"]))
                if r < 0:
                    msg = "repeat argument cannot be negative"
                    raise_observed_exception(ValueError, tx, args=[msg])
            pools = (
                () if r == 0 else tuple(tuple(unpack_iterable(tx, arg)) for arg in args)
            )
            return ProductVariable.create(pools, repeat=r)
        elif self.value is itertools.groupby:
            if any(kw != "key" for kw in kwargs):
                unimplemented(
                    gb_type="Unsupported kwargs for itertools.groupby",
                    context=f"call_function {self} {args} {kwargs}",
                    explanation=f"Expected kwargs: 'key', but got "
                    f"{','.join(set(kwargs.keys()) - {'key'})}",
                    hints=[*graph_break_hints.USER_ERROR],
                )

            def retrieve_const_key(key: VariableTracker) -> Any:
                from ..utils import specialize_symnode

                # Unwrap LazyVariableTracker to get the underlying variable
                key = specialize_symnode(key)
                if isinstance(key, variables.SymNodeVariable):
                    return key.evaluate_expr()
                elif key.is_python_constant():
                    return key.as_python_constant()
                else:
                    unimplemented(
                        gb_type="Unsupported key type for itertools.groupby",
                        context=f"call_function {self} {args} {kwargs}",
                        explanation="Dynamo does not know how to trace "
                        f"itertools.groupby with key type: {str(type(key))}. "
                        "We only support grouping keys that are constants (int, float, str, etc.)",
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )

            if len(args) != 1:
                unimplemented(
                    gb_type="Unsupported arguments for itertools.groupby",
                    context=f"call_function {self} {args} {kwargs}",
                    explanation="Dynamo does not know how to trace "
                    f"itertools.groupby with args: {args} and kwargs: {kwargs}. "
                    "itertools.groupby expects an iterable to group and an "
                    "optional key function to determine groupings.",
                    hints=[
                        "Make sure the arguments to itertools.groupby are correct.",
                        *graph_break_hints.SUPPORTABLE,
                    ],
                )
            seq = unpack_iterable(tx, args[0])

            if "key" in kwargs:

                def keyfunc(x: VariableTracker) -> Any:
                    return retrieve_const_key(
                        kwargs.get("key").call_function(tx, [x], {})  # type: ignore[union-attr]
                    )

            else:

                def keyfunc(x: VariableTracker) -> Any:
                    return retrieve_const_key(x)

            result = []
            try:
                for k, v in itertools.groupby(seq, key=keyfunc):
                    result.append(
                        variables.TupleVariable(
                            [
                                (
                                    variables.ConstantVariable.create(k)
                                    if variables.ConstantVariable.is_literal(k)
                                    else k
                                ),
                                variables.ListIteratorVariable(
                                    list(v), mutation_type=ValueMutationNew()
                                ),
                            ],
                            mutation_type=ValueMutationNew(),
                        )
                    )
            except TorchDynamoException:
                raise
            except Exception as e:
                unimplemented(
                    gb_type="Unexpected failure during itertools.groupby() iteration",
                    context=f"call_function {self} {args} {kwargs}",
                    explanation="Unexpected failure in invoking function during groupby",
                    hints=[*graph_break_hints.SUPPORTABLE],
                    from_exc=e,
                )
            return variables.ListIteratorVariable(
                result,  # type: ignore[arg-type]
                mutation_type=ValueMutationNew(),
            )
        elif self.value is itertools.repeat:
            # ref: repeat_new in itertoolsmodule.c. A user-supplied negative
            # `times` is clamped to 0; an absent `times` means unbounded.
            try:
                bound = _REPEAT_SIGNATURE.bind(*args, **kwargs)
            except TypeError:
                raise_args_mismatch(tx, "repeat")
            item = bound.arguments["object"]
            times = bound.arguments.get("times")
            if times is None:
                return RepeatIteratorVariable.create(item)
            if not times.is_python_constant():
                return tx.inline_user_function_return(
                    VariableTracker.build(tx, polyfills.repeat),
                    [item, times],
                    {},
                )
            times_val = times.as_python_constant()
            if not isinstance(times_val, int):
                raise_type_error(
                    tx,
                    f"'{times.python_type_name()}' object cannot be interpreted "
                    "as an integer",
                )
            return RepeatIteratorVariable.create(item, times=max(times_val, 0))
        elif self.value is itertools.count:
            # count(start=0, step=1): let Python's own argument binding validate
            # the call. Anything it rejects (extra args, duplicate/unknown
            # kwargs) falls through to a graph break so eager raises the
            # CPython TypeError.
            def count_sig(start: Any = 0, step: Any = 1) -> tuple[Any, Any]:
                return start, step

            try:
                item, step = count_sig(*args, **kwargs)
            except TypeError:
                return super().call_function(tx, args, kwargs)
            return variables.CountIteratorVariable.create(item, step)
        else:
            return super().call_function(tx, args, kwargs)


class IteratorVariable(VariableTracker):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        unimplemented(
            gb_type="Unimplemented next() call",
            context=f"next({self})",
            explanation="This abstract method must be implemented",
            hints=[*graph_break_hints.DYNAMO_BUG],
        )

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        """Iterators are their own iterator."""
        return self


class ChainVariable(IteratorVariable):
    """
    Represents itertools.chain(*iterables) — yields one item per tp_iternext_impl call.

    Uses a source_iterator that yields raw sub-iterables (not yet converted to
    iterators). Conversion happens lazily in tp_iternext_impl so that non-iterable
    args raise TypeError at iteration time, matching CPython's behavior.
    """

    # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c#L225-L310
    _cpython_type = itertools.chain

    def __init__(
        self,
        source_iterator: "VariableTracker",
        current: "VariableTracker | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # source_iterator yields raw sub-iterables; converted lazily per tp_iternext_impl
        self.source_iterator = source_iterator
        # current sub-iterator (None = not started or just exhausted a sub-iterable)
        self.current = current

    @staticmethod
    def create(source_iterator: VariableTracker) -> "ChainVariable":
        return ChainVariable(source_iterator, mutation_type=ValueMutationNew())

    def python_type(self) -> type:
        return itertools.chain

    @config.patch(nested_graph_breaks=False)
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        if not self.is_mutable():
            raise AssertionError("ChainVariable must be mutable for next()")
        while True:
            if self.current is None:
                # Pull next sub-iterable from source (source is always an iterator)
                next_raw = pyiter_next_or_none(tx, self.source_iterator)
                if next_raw is None:
                    raise_observed_exception(StopIteration, tx)
                # Convert sub-iterable to iterator lazily — may raise TypeError
                it = generic_getiter(tx, next_raw)
                tx.output.side_effects.mutation(self)
                self.current = it
            item = pyiter_next_or_none(tx, self.current)
            if item is not None:
                return item
            tx.output.side_effects.mutation(self)
            self.current = None

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Reconstruct as itertools.chain(current, itertools.chain.from_iterable(source))
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(itertools),
                    codegen.create_load_attr("chain"),
                ]
            )
        )
        if self.current is not None:
            codegen(self.current)
        # chain.from_iterable(source_iterator) for remaining sub-iterables
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(itertools),
                    codegen.create_load_attr("chain"),
                    codegen.create_load_attr("from_iterable"),
                ]
            )
        )
        codegen(self.source_iterator)
        codegen.extend_output(create_call_function(1, False))
        n_args = (1 if self.current is not None else 0) + 1
        codegen.extend_output(create_call_function(n_args, False))


def _rebuild_product(
    pools: tuple[tuple[Any, ...], ...], repeat: int, consumed: int
) -> itertools.product:
    it = itertools.product(*pools, repeat=repeat)
    if consumed:
        # Skip the consumed prefix without fetching the next tuple.
        next(itertools.islice(it, consumed, consumed), None)
    return it


class ProductVariable(IteratorVariable):
    _cpython_type = itertools.product

    _nonvar_fields = {
        "repeat",
        "total",
        "consumed",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        pools: tuple[tuple[VariableTracker, ...], ...],
        repeat: int,
        total: int | None = None,
        consumed: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.pools = pools
        self.repeat = repeat
        self.consumed = consumed
        # Rebuild the cursor so clones can advance independently.
        self.value = _rebuild_product(pools, repeat, consumed)
        self.total = math.prod(map(len, pools)) ** repeat if total is None else total

    @staticmethod
    def create(
        pools: tuple[tuple[VariableTracker, ...], ...], *, repeat: int
    ) -> "ProductVariable":
        return ProductVariable(pools, repeat=repeat, mutation_type=ValueMutationNew())

    def python_type(self) -> type:
        return itertools.product

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if not self.is_mutable():
            raise AssertionError("ProductVariable must be mutable for next()")
        if self.consumed >= self.total:
            raise_observed_exception(StopIteration, tx)
        if self.consumed >= MAX_ITERATOR_LIMIT:
            unimplemented(
                gb_type="itertools.product iterator limit exceeded",
                context=f"next({self})",
                explanation=f"Dynamo reached its limit of {MAX_ITERATOR_LIMIT} tuples.",
                hints=["Consume fewer tuples inside the compiled function."],
            )
        tx.output.side_effects.mutation(self)
        item = next(self.value)
        self.consumed += 1
        return variables.TupleVariable(list(item))

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from(__name__, "_rebuild_product")
        )
        for pool in self.pools:
            codegen.foreach(pool)
            codegen.append_output(create_build_tuple(len(pool)))
        codegen.append_output(create_build_tuple(len(self.pools)))
        codegen.append_output(codegen.create_load_const(self.repeat))
        codegen.append_output(codegen.create_load_const(self.consumed))
        codegen.call_function(3, False)


class RepeatIteratorVariable(IteratorVariable):
    # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c
    # repeat carries a `cnt` count: -1 means unbounded; CPython's repeat_new
    # clamps a user-supplied negative `times` to 0. We model that with `times`
    # (None == unbounded) and a `remaining` counter consumed by next().
    _nonvar_fields = {
        "times",
        "remaining",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        item: VariableTracker,
        times: int | None = None,
        remaining: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.item = item
        self.times = times
        self.remaining = times if remaining is None else remaining

    @staticmethod
    def create(
        item: VariableTracker, *, times: int | None = None
    ) -> "RepeatIteratorVariable":
        return RepeatIteratorVariable(
            item, times=times, mutation_type=ValueMutationNew()
        )

    def python_type(self) -> type:
        return itertools.repeat

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c repeat_next
        if self.remaining is None:
            return self.item
        if not self.is_mutable():
            raise AssertionError("bounded RepeatIteratorVariable must be mutable")
        if self.remaining == 0:
            raise_observed_exception(StopIteration, tx)
        tx.output.side_effects.mutation(self)
        self.remaining -= 1
        return self.item

    def repeat_length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: repeat_len in itertoolsmodule.c (exposed as __length_hint__);
        # raises TypeError for the unbounded form ("len() of unsized object").
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        if self.times is None:
            raise_type_error(tx, "len() of unsized object")
        return ConstantVariable.create(self.remaining)

    tp_methods = {
        "__length_hint__": Method(repeat_length_hint),
    }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        item_repr = tracked_repr(tx, self.item)
        if self.times is None:
            return ConstantVariable.create(f"repeat({item_repr})")
        return ConstantVariable.create(f"repeat({item_repr}, {self.remaining})")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(itertools),
                    codegen.create_load_attr("repeat"),
                ]
            )
        )
        codegen(self.item)
        if self.times is None:
            codegen.extend_output(create_call_function(1, False))
        else:
            codegen(ConstantVariable.create(self.remaining))
            codegen.extend_output(create_call_function(2, False))


class CountIteratorVariable(IteratorVariable):
    # advance_count tracks how many next() calls were made during tracing,
    # used by side_effects.py to replay them on the real iterator post-execution.
    _nonvar_fields = {
        "advance_count",
        *IteratorVariable._nonvar_fields,
    }

    def python_type(self) -> type:
        return itertools.count

    def __init__(
        self,
        item: int | VariableTracker = 0,
        step: int | VariableTracker = 1,
        advance_count: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(item, VariableTracker):
            item = ConstantVariable.create(item)
        if not isinstance(step, VariableTracker):
            step = ConstantVariable.create(step)
        self.item = item
        self.step = step
        self.advance_count = advance_count

    @staticmethod
    def create(
        item: int | VariableTracker = 0, step: int | VariableTracker = 1
    ) -> "CountIteratorVariable":
        return CountIteratorVariable(item, step, mutation_type=ValueMutationNew())

    @config.patch(nested_graph_breaks=False)
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c#L4189-L4216
        if not self.is_mutable():
            raise AssertionError("CountIteratorVariable must be mutable for next()")
        old_item = self.item
        tx.output.side_effects.mutation(self)
        self.item = self.item.call_method(tx, "__add__", [self.step], {})
        self.advance_count += 1
        return old_item

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c#L4218-L4243
        cnt = tracked_repr(tx, self.item)
        # Suppress step in the repr when it is an integer equal to 1.
        step = (
            self.step.as_python_constant() if self.step.is_python_constant() else None
        )
        if isinstance(step, int) and step == 1:
            return ConstantVariable.create(f"count({cnt})")
        return ConstantVariable.create(f"count({cnt}, {tracked_repr(tx, self.step)})")

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(itertools),
                    codegen.create_load_attr("count"),
                ]
            )
        )
        codegen(self.item)
        codegen(self.step)
        codegen.extend_output(create_call_function(2, False))


class ZipVariable(IteratorVariable):
    """
    Represents zip(*iterables)
    """

    # PyZip_Type: https://github.com/python/cpython/blob/v3.13.0/Python/bltinmodule.c#L3011
    _cpython_type = zip

    _nonvar_fields = {
        "strict",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        iterable: VariableTracker,
        strict: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(iterable, variables.TupleVariable):
            raise AssertionError(f"Expected a tuple of iterables, got {type(iterable)}")
        # can be list[Variable] or VariableTracker (with next_variable implemented)
        self.iterable = iterable
        self.strict = strict

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        args: tuple[VariableTracker, ...],
        *,
        strict: VariableTracker,
    ) -> "ZipVariable":
        items = []
        for arg in args:
            items.append(generic_getiter(tx, arg))
        iter_args = variables.TupleVariable(items, mutation_type=ValueMutationNew())
        return ZipVariable(
            iter_args,
            strict=strict.as_python_constant(),
            mutation_type=ValueMutationNew(),
        )

    def python_type(self) -> type[zip]:  # type: ignore[type-arg]
        return zip

    @config.patch(nested_graph_breaks=False)
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Python/bltinmodule.c#L2906-L2994
        if not self.is_mutable():
            raise AssertionError("ZipVariable must be mutable for next()")
        tuplesize = len(self.iterable.items)
        if tuplesize == 0:
            raise_observed_exception(StopIteration, tx)
        items = _next_from_each(tx, "zip", self.iterable.items, self.strict)
        return variables.TupleVariable(items)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from("builtins", "zip"), call_function_ex=True
        )
        codegen(self.iterable)
        codegen.extend_output(
            [
                codegen.create_load_const("strict"),
                codegen.create_load_const(self.strict),
                create_instruction("BUILD_MAP", arg=1),
                *create_call_function_ex(True, False),
            ]
        )


class ZipLongestVariable(IteratorVariable):
    """
    Represents itertools.zip_longest(*iterables, fillvalue=None)
    """

    # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c#L2822-L2887
    _cpython_type = itertools.zip_longest

    _nonvar_fields = {
        "exhausted",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        iterables: "list[VariableTracker]",
        fillvalue: "VariableTracker",
        exhausted: "list[bool] | None" = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.iterables = iterables
        self.fillvalue = fillvalue
        self.exhausted = (
            exhausted if exhausted is not None else [False] * len(iterables)
        )

    @staticmethod
    def create(
        iterables: list[VariableTracker], *, fillvalue: VariableTracker
    ) -> "ZipLongestVariable":
        return ZipLongestVariable(
            iterables, fillvalue=fillvalue, mutation_type=ValueMutationNew()
        )

    def python_type(self) -> type:
        return itertools.zip_longest

    @config.patch(nested_graph_breaks=False)
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        # ref: https://github.com/python/cpython/blob/3.13/Modules/itertoolsmodule.c#L2737-L2808
        if not self.is_mutable():
            raise AssertionError("ZipLongestVariable must be mutable for next()")
        if all(self.exhausted):
            raise_observed_exception(StopIteration, tx)
        values = []
        # CPython: when the last active iterator exhausts, return without yielding.
        any_active = False
        for i, it in enumerate(self.iterables):
            if self.exhausted[i]:
                values.append(self.fillvalue)
            else:
                item = pyiter_next_or_none(tx, it)
                if item is not None:
                    values.append(item)
                    any_active = True
                else:
                    tx.output.side_effects.mutation(self)
                    self.exhausted[i] = True
                    values.append(self.fillvalue)
        if not any_active:
            raise_observed_exception(StopIteration, tx)
        return variables.TupleVariable(values)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(itertools),
                    codegen.create_load_attr("zip_longest"),
                ]
            ),
            call_function_ex=True,
        )
        for i, it in enumerate(self.iterables):
            if not self.exhausted[i]:
                codegen(it)
            else:
                codegen.add_push_null(
                    lambda: codegen.load_import_from("builtins", "iter")
                )
                codegen.extend_output(
                    [
                        create_instruction("BUILD_TUPLE", arg=0),
                        *create_call_function(1, False),
                    ]
                )
        codegen.extend_output(
            [create_instruction("BUILD_TUPLE", arg=len(self.iterables))]
        )
        codegen.extend_output([codegen.create_load_const("fillvalue")])
        codegen(self.fillvalue)
        codegen.extend_output(
            [
                create_instruction("BUILD_MAP", arg=1),
                *create_call_function_ex(True, False),
            ]
        )


class MapVariable(IteratorVariable):
    """
    Represents map(fn, *iterables)
    """

    # PyMap_Type: https://github.com/python/cpython/blob/v3.13.0/Python/bltinmodule.c#L1484
    _cpython_type = map

    _nonvar_fields = {
        "strict",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        fn: VariableTracker,
        iterables: VariableTracker,
        strict: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fn = fn
        if not isinstance(iterables, variables.TupleVariable):
            raise AssertionError(
                f"Expected a tuple of iterables, got {type(iterables)}"
            )
        self.iterable = iterables
        self.strict = strict

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase",
        fn: VariableTracker,
        seqs: tuple[VariableTracker, ...],
        *,
        strict: VariableTracker,
    ) -> "MapVariable":
        iterables = [generic_getiter(tx, seq) for seq in seqs]
        iter_args = variables.TupleVariable(iterables, mutation_type=ValueMutationNew())
        return MapVariable(
            fn,
            iter_args,
            strict=strict.as_python_constant(),
            mutation_type=ValueMutationNew(),
        )

    def python_type(self) -> type:
        return map

    @config.patch(nested_graph_breaks=False)
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Python/bltinmodule.c#L1409-L1450
        if not self.is_mutable():
            raise AssertionError("MapVariable must be mutable for next()")

        items = _next_from_each(tx, "map", self.iterable.items, self.strict)
        # type: ignore[attr-defined]
        return self.fn.call_function(tx, items, {})

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from("builtins", "map"), call_function_ex=True
        )
        codegen(variables.TupleVariable([self.fn, *self.iterable.items]))
        if self.strict:
            if sys.version_info < (3, 14):
                raise AssertionError(
                    "Unexpected bug: map(strict=True) requires Python 3.14+"
                )
            codegen.extend_output(
                [
                    codegen.create_load_const("strict"),
                    codegen.create_load_const(self.strict),
                    create_instruction("BUILD_MAP", arg=1),
                    *create_call_function_ex(True, False),
                ]
            )
        else:
            codegen.extend_output(create_call_function_ex(False, False))


class FilterVariable(IteratorVariable):
    """
    Represents filter(fn, iterable)
    """

    # PyFilter_Type: https://github.com/python/cpython/blob/v3.13.0/Python/bltinmodule.c#L630
    _cpython_type = filter

    def __init__(
        self,
        fn: VariableTracker,
        iterable: VariableTracker,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.fn = fn
        self.iterable = iterable

    @staticmethod
    def create(
        tx: "InstructionTranslatorBase", fn: VariableTracker, seq: VariableTracker
    ) -> "FilterVariable":
        return FilterVariable(
            fn,
            generic_getiter(tx, seq),
            mutation_type=ValueMutationNew(),
        )

    def python_type(self) -> type:
        return filter

    @config.patch(nested_graph_breaks=False)
    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Python/bltinmodule.c#L573-L606
        # A do-while loop to find elements that make fn return true
        while True:
            item = pyiter_next(tx, self.iterable)
            if self.fn.is_constant_none():
                res = item
            else:
                res = self.fn.call_function(tx, [item], {})
            from .builder import SourcelessBuilder

            pred_res = SourcelessBuilder.create_internal_user_function(
                polyfills.predicate
            ).call_function(tx, [res], {})
            if pred_res.as_python_constant():
                return item

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "filter"))
        codegen(self.fn)
        codegen(self.iterable)
        codegen.extend_output(create_call_function(2, False))


class DictViewIterator(IteratorVariable):
    """Base class for iterators over a dict's or a set's items.

    Subclasses pick what each step yields and declare the CPython iterator
    type they model; python_type() reports exactly that type.
    """

    def __init__(
        self, items: dict[HashableTracker, VariableTracker], **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self._iter = iter(items.items())

    @classmethod
    def create(
        cls, items: dict[HashableTracker, VariableTracker]
    ) -> "DictViewIterator":
        return cls(items)

    def yield_item(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        value: VariableTracker,
    ) -> VariableTracker:
        raise NotImplementedError

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # dictiter_iternextkey/value/item and setiter_iternext:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5125-L5578
        try:
            key, value = next(self._iter)
        except (RuntimeError, StopIteration) as e:
            raise_observed_exception(
                type(e),
                tx,
                args=[VariableTracker.build(tx, a) for a in e.args],
            )
        return self.yield_item(tx, key, value)

    def dict_view_iter_length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # dictiter_len/setiter_len: __length_hint__ returns the number of
        # not-yet-consumed elements. self._iter is a live Python iterator over
        # the captured items, so its own length hint already reflects any
        # next() calls made during tracing.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        return ConstantVariable.create(operator.length_hint(self._iter))

    tp_methods = {
        "__length_hint__": Method(dict_view_iter_length_hint),
    }

    def python_type(self) -> type:
        # Read the class's own attribute: an inherited one would be another
        # iterator's type, or VariableTracker's default of object.
        cpython_type = vars(type(self)).get("_cpython_type")
        if not isinstance(cpython_type, type):
            raise AssertionError(f"{type(self).__name__} must declare _cpython_type")
        return cpython_type


class DictKeysIterator(DictViewIterator):
    # iter(d) and iter(d.keys()) are both dict_keyiterator.
    _cpython_type = type(iter({}))

    def yield_item(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        value: VariableTracker,
    ) -> VariableTracker:
        return key.vt


class DictValuesIterator(DictViewIterator):
    _cpython_type = type(iter({}.values()))

    def yield_item(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        value: VariableTracker,
    ) -> VariableTracker:
        return value


class DictItemsIterator(DictViewIterator):
    _cpython_type = type(iter({}.items()))

    def yield_item(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        value: VariableTracker,
    ) -> VariableTracker:
        return VariableTracker.build(tx, (key.vt, value))


# OrderedDict has one iterator type for its keys, values and items.
_ORDERED_DICT_ITERATOR_TYPE = type(iter(collections.OrderedDict()))


class OrderedDictKeysIterator(DictKeysIterator):
    _cpython_type = _ORDERED_DICT_ITERATOR_TYPE


class OrderedDictValuesIterator(DictValuesIterator):
    _cpython_type = _ORDERED_DICT_ITERATOR_TYPE


class OrderedDictItemsIterator(DictItemsIterator):
    _cpython_type = _ORDERED_DICT_ITERATOR_TYPE


class SetIterator(DictKeysIterator):
    _cpython_type = type(iter(set()))
