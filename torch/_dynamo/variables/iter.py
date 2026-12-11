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
import functools
import gc
import inspect
import itertools
import operator
import sys
from collections.abc import Iterator, Reversible
from typing import Any, cast, TYPE_CHECKING

from .. import config, graph_break_hints, polyfills, variables
from ..bytecode_transformation import (
    create_call_function,
    create_call_function_ex,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedException,
    ObservedRuntimeError,
    ObservedUserStopIteration,
    raise_observed_exception,
    raise_type_error,
    raise_value_error,
    TorchDynamoException,
    unimplemented,
)
from ..guards import _method_identity_guards_filtered, GuardBuilder, install_guard
from ..source import (
    GlobalSource,
    is_from_global_source,
    is_from_local_source,
    is_from_optimizer_source,
    is_from_skip_guard_source,
    LocalSource,
    TempLocalSource,
)
from ..utils import raise_args_mismatch, tracked_repr, unpack_iterable
from .base import Method, ValueMutationExisting, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .hashable import HashableTracker, ordered_key_iteration
from .object_protocol import generic_getiter, pyiter_next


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
    from torch._guards import Source


MAX_ITERATOR_LIMIT = 100 * 1024  # 100k


def is_iterator_exhausted(
    tx: "InstructionTranslatorBase", iterator: VariableTracker
) -> bool:
    try:
        pyiter_next(tx, iterator)
        return False
    except ObservedUserStopIteration:
        handle_observed_exception(tx)
        return True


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
            if any(kw != "repeat" for kw in kwargs):
                unimplemented(
                    gb_type="Unsupported kwargs for itertools.product",
                    context=f"call_function {self} {args} {kwargs}",
                    explanation=f"Expected kwargs: 'repeat', but got "
                    f"{','.join(set(kwargs.keys()) - {'repeat'})}",
                    hints=[*graph_break_hints.USER_ERROR],
                )

            if "repeat" in kwargs:
                r = kwargs["repeat"].as_python_constant()
            else:
                r = 1
            seqs: list[list[VariableTracker]] = (
                [] if r == 0 else [unpack_iterable(tx, arg) for arg in args]
            )
            items = [
                variables.TupleVariable(list(item))
                for item in itertools.product(*seqs, repeat=r)
            ]
            return variables.ListIteratorVariable(
                items,  # type: ignore[arg-type]
                mutation_type=ValueMutationNew(),
            )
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
                try:
                    next_raw = pyiter_next(tx, self.source_iterator)
                except ObservedUserStopIteration:
                    handle_observed_exception(tx)
                    raise_observed_exception(StopIteration, tx)
                # Convert sub-iterable to iterator lazily — may raise TypeError
                it = generic_getiter(tx, next_raw)
                tx.output.side_effects.mutation(self)
                self.current = it
            try:
                return pyiter_next(tx, self.current)
            except ObservedUserStopIteration:
                handle_observed_exception(tx)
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


class RepeatIteratorVariable(IteratorVariable):
    _cpython_type = itertools.repeat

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
    _cpython_type = itertools.count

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

        items = []
        for i in range(tuplesize):
            it = self.iterable.items[i]
            try:
                items.append(pyiter_next(tx, it))
            except ObservedUserStopIteration:
                if not self.strict:
                    raise

                if i > 0:
                    raise_value_error(
                        tx, f"zip() argument {i} shorter than previous arguments"
                    )

                # In strict mode, if any iterable is exhausted, all must be exhausted
                for j in range(i + 1, tuplesize):
                    it_j = self.iterable.items[j]
                    if is_iterator_exhausted(tx, it_j):
                        continue
                    break
                else:
                    # all iterables exhausted, raise StopIteration
                    raise

                handle_observed_exception(tx)  # StopIteration
                raise_value_error(
                    tx, f"zip() argument {i} is longer than previous arguments"
                )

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
                try:
                    values.append(pyiter_next(tx, it))
                    any_active = True
                except ObservedUserStopIteration:
                    handle_observed_exception(tx)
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

        tuplesize = len(self.iterable.items)

        items = []
        for i in range(tuplesize):
            it = self.iterable.items[i]
            try:
                items.append(pyiter_next(tx, it))
            except ObservedUserStopIteration:
                if not self.strict:
                    raise

                handle_observed_exception(tx)  # StopIteration

                if i:
                    raise_value_error(
                        tx,
                        f"map() argument {i + 1} shorter than argument {i}",
                    )

                # In strict mode, if any iterable is exhausted, all must be exhausted.
                for j in range(1, tuplesize):
                    it_j = self.iterable.items[j]
                    if not is_iterator_exhausted(tx, it_j):
                        raise_value_error(
                            tx, f"map() argument {j + 1} is longer than argument {j}"
                        )

                raise_observed_exception(StopIteration, tx)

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


def _frozendict_view_iterator(
    view: Reversible[Any], reverse: bool, position: int
) -> Iterator[Any]:
    iterator = reversed(view) if reverse else iter(view)
    for _ in range(position):
        next(iterator, None)
    return iterator


class DictViewIterator(IteratorVariable):
    """Base class for dict view iterators (keys, values, or items)."""

    _nonvar_fields = {
        "view_type",
        "reverse",
        "_initial_size",
        "_frozen_position",
        *IteratorVariable._nonvar_fields,
    }

    view_type: str = "keys"
    linked_order = False

    def __init__(
        self,
        iterator: Iterator[Any],
        *,
        view_type: str,
        initial_size: int,
        reverse: bool = False,
        owner: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.view_type = view_type
        self.reverse = reverse
        self.owner = owner
        self._initial_size = initial_size
        self._iter = iterator
        self._frozen_position = (
            0
            if isinstance(owner, variables.BaseDictViewVariable)
            and isinstance(owner.dv_dict, variables.FrozenDictVariable)
            else None
        )

    @classmethod
    def create(
        cls,
        items: "dict[HashableTracker, VariableTracker] | variables.BaseDictViewVariable",
        *,
        ordered: bool = False,
        owner: VariableTracker | None = None,
        reverse: bool = False,
    ) -> "DictViewIterator":
        kind = cls.view_type
        if isinstance(items, variables.BaseDictViewVariable):
            owner, ordered, kind = items, items.is_ordered, cast(str, items.kv)
            items = items.iteration_items
        iterator = OrderedDictIterator if ordered else cls
        if not iterator.linked_order and isinstance(items, dict):
            view = getattr(dict, kind)(items)
        else:
            view = items if kind == "keys" else getattr(items, kind)()
        return iterator(
            reversed(view) if reverse else iter(view),
            initial_size=len(items),
            view_type=kind,
            owner=owner,
            reverse=reverse,
        )

    @staticmethod
    def _reconstruction_blocker(
        tx: "InstructionTranslatorBase", container: VariableTracker
    ) -> str | None:
        from .dicts import ConstDictVariable, DunderDictVariable
        from .sets import BaseSetVariable

        def guard_distinct(left: "Source", right: "Source") -> str | None:
            if _method_identity_guards_filtered(tx) or any(
                is_from_skip_guard_source(s)
                or is_from_optimizer_source(s)
                or not (is_from_local_source(s) or is_from_global_source(s))
                for s in (left, right)
            ):
                return f"cannot guard against an alias of {right.name}"
            check = functools.partial(GuardBuilder.NOT_DUPLICATE_INPUT, source_b=right)
            install_guard(left.make_guard(check))
            return None

        def guarded_type(var: VariableTracker) -> type | None:
            if _method_identity_guards_filtered(tx):
                return None
            if var.source and any(
                g.create_fn in (GuardBuilder.TYPE_MATCH, GuardBuilder.CLASS_MATCH)
                for g in tx.output.guards.get_guards_for_source(var.source)
            ):
                return tx.output.source_types.get(var.source)
            return None

        # Stack reconstruction precedes replay of mutations to a live input.
        side_effects = tx.output.side_effects
        if not container.source:
            if isinstance(container, DunderDictVariable):
                # Reconstructing a new object's namespace emits a copy of its entries.
                return "new instance namespace"
            mutations = side_effects.store_attr_mutations
            bindings = (variables.CellVariable, variables.NewGlobalVariable)
            for owner, attrs in mutations.items():
                if (
                    isinstance(owner, bindings)
                    or attrs.get("__dict__") is not container
                ):
                    continue
                owner_type = guarded_type(owner)
                # A write to another input can target this namespace on a cache hit.
                for target, writes in mutations.items():
                    if writes.keys() <= {"__dict__"} or isinstance(target, bindings):
                        continue
                    if owner is target:
                        return "pending attribute write to a rebound instance namespace"
                    left, right = owner.source, target.source
                    if not left or not right:
                        continue
                    if any(isinstance(s, TempLocalSource) for s in (left, right)):
                        continue
                    if owner_type is not None:
                        target_type = guarded_type(target)
                        if target_type is not None and target_type is not owner_type:
                            continue
                    if reason := guard_distinct(left, right):
                        return reason
            return None
        if side_effects.is_modified(container):
            return f"pending mutation of {container.source.name}"
        if issubclass(container.python_type(), dict):
            # A dict input can alias an instance namespace or the globals on a cache hit.
            for var, attrs in side_effects.store_attr_mutations.items():
                if attrs and not isinstance(var, variables.CellVariable):
                    return f"possible alias of a namespace with a pending write to {next(iter(attrs))!r}"
        if isinstance(container, DunderDictVariable):
            modified_sources = side_effects.mutated_dict_sources
            if modified_sources:
                namespace = container.items.get_example_value_dict(container.items.item)
                if type(namespace) is not dict:
                    return "cannot exclude aliases of a modified namespace"
                # Only read frame bindings here. Resolving an arbitrary attribute
                # could invoke user code while checking for an alias.
                frame = tx.output.root_tx
                for src in modified_sources:
                    if type(src) is LocalSource:
                        binding = frame.f_locals.get(src.local_name)
                    elif type(src) is GlobalSource:
                        binding = frame.f_globals.get(src.global_name)
                    else:
                        return f"cannot exclude an alias of {src.name}"
                    if type(binding) is not dict or binding is namespace:
                        return f"possible alias of modified mapping {src.name}"
        else:
            modified_sources = (
                var.source
                for var in side_effects.id_to_variable.values()
                if isinstance(var, (ConstDictVariable, BaseSetVariable))
                and isinstance(var.mutation_type, ValueMutationExisting)
                and var.mutation_type.is_modified
                and var.python_type() is container.python_type()
                and var.source is not None
            )
        for source in modified_sources:
            if reason := guard_distinct(container.source, source):
                return reason
        return None

    def reconstruct(self, codegen: "PyCodegen") -> None:
        from .dicts import BaseDictViewVariable, ConstDictVariable, DictKeysVariable
        from .sets import BaseSetVariable

        owner = self.owner
        if self._frozen_position is not None:
            codegen.add_push_null(
                lambda: codegen.load_import_from(__name__, "_frozendict_view_iterator")
            )
            codegen(owner)
            codegen.append_output(codegen.create_load_const(self.reverse))
            codegen.append_output(codegen.create_load_const(self._frozen_position))
            codegen.call_function(3, False)
            return
        container = owner.dv_dict if isinstance(owner, BaseDictViewVariable) else owner
        if not isinstance(container, (ConstDictVariable, BaseSetVariable)):
            return super().reconstruct(codegen)
        if reason := self._reconstruction_blocker(codegen.tx, container):
            unimplemented(
                gb_type="Cannot reconstruct a live container iterator",
                context=reason,
                explanation="Rebuilding the iterator could change its backing container or the mutations it observes.",
                hints=[
                    "Consume the iterator before returning or reaching a graph break, or create it outside torch.compile.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        if isinstance(container, ConstDictVariable):
            size = container.item_count()
        elif (
            isinstance(container, variables.FrozensetVariable)
            and container.input_members is not None
        ):
            size = len(container.input_members)
        else:
            size = len(container.items)
        if size != self._initial_size:
            return super().reconstruct(codegen)
        if self.linked_order:
            try:
                # A move can invalidate an OrderedDict iterator without changing its size.
                with ordered_key_iteration("identity"):
                    self._iter.__reduce__()
            except RuntimeError:
                return super().reconstruct(codegen)
        if isinstance(owner, ConstDictVariable):
            owner = DictKeysVariable.create(owner)
            owner.is_ordered = self.linked_order

        def load_iter() -> None:
            if isinstance(owner, (variables.SetVariable, variables.FrozensetVariable)):
                base = set if isinstance(owner, variables.SetVariable) else frozenset
                codegen.load_import_from("builtins", base.__name__)
                codegen.load_attr("__iter__")
            else:
                method = "reversed" if self.reverse else "iter"
                codegen.load_import_from("builtins", method)

        codegen.add_push_null(load_iter)
        codegen(owner)
        codegen.extend_output(create_call_function(1, False))

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # dictiter_iternextitem: https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5538-L5578
        # dictiter_iternextkey: https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5125-L5144
        # dictiter_iternextvalue: https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5248-L5267
        if self._frozen_position is not None:
            # Include an exhausted next() call, which releases the iterator's owner.
            self._frozen_position += 1
        else:
            # Mutable containers can only reconstruct fresh iterators.
            self.owner = None
        try:
            if self.linked_order:
                with ordered_key_iteration("trace"):
                    item = next(self._iter)
            else:
                item = next(self._iter)

            if self.view_type == "keys":
                return item.vt
            elif self.view_type == "items":
                k, v = item
                return VariableTracker.build(tx, (k.vt, v))
            return item
        except TorchDynamoException:
            raise
        except KeyError as e:
            raise_observed_exception(KeyError, tx, args=[e.args[0].vt])
        except (RuntimeError, StopIteration) as e:
            raise_observed_exception(
                type(e),
                tx,
                args=[VariableTracker.build(tx, a) for a in e.args],
            )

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
        if self.reverse:
            return type(self._iter)
        if self.view_type == "keys":
            return type(iter({}))
        elif self.view_type == "values":
            return type(iter({}.values()))
        else:  # items
            return type(iter({}.items()))


class DictReverseIterator(DictViewIterator):
    _cpython_type = (
        type(reversed({}.keys())),
        type(reversed({}.values())),
        type(reversed({}.items())),
    )

    @classmethod
    def from_view(
        cls, tx: "InstructionTranslatorBase", view: "variables.BaseDictViewVariable"
    ) -> "DictReverseIterator":
        return cls(view, modified=tx.output.side_effects.is_modified(view.dv_dict))

    def __init__(
        self, view: "variables.BaseDictViewVariable", *, modified: bool
    ) -> None:
        owner = view.dv_dict
        if view.kv is None or not isinstance(owner, variables.ConstDictVariable):
            raise AssertionError("expected a mutable dictionary view")
        self.linked_order = view.is_ordered
        super().__init__(
            reversed(view.view_items),
            initial_size=len(view.iteration_items),
            view_type=view.kv,
            reverse=True,
            mutation_type=ValueMutationNew(),
        )
        self.view = view
        self.advance_count = 0
        self.advanced_after_write = False
        self.initial_deletions = owner.key_deletions
        self.linked_size = len(owner.items) if self.linked_order else None
        self.exhausted = False
        self.invalidated = False
        if not self.linked_order:
            self.creation_keys = tuple(
                id(key.vt) for key in dict.keys(self.view.iteration_items)
            )
            self.can_rebuild_from_source = (
                not owner.source
                or not modified
                or self.creation_keys == tuple(map(id, owner.original_items))
            )

    def _check_storage_cursor(self, prior_deletions: int = 0) -> None:
        owner = cast("variables.ConstDictVariable", self.view.dv_dict)
        if (
            owner.source
            and owner.key_deletions != prior_deletions
            and not (self.exhausted or self.invalidated)
        ):
            # A compact tracker dict has no record of holes in the input's entry array.
            # Replaying pending writes before resuming the iterator can also erase them.
            unimplemented(
                gb_type="Reverse dictionary iteration after key deletion",
                context="reverse iterator over input dictionary storage",
                explanation="Dynamo cannot preserve this iterator's position after a key deletion.",
                hints=["Perform the dictionary mutation outside the compiled region."],
                cache_eager=True,
            )

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if not self.linked_order and len(self.view.iteration_items) == len(
            self.creation_keys
        ):
            self._check_storage_cursor(self.initial_deletions)
        try:
            item = super().tp_iternext_impl(tx)
        except ObservedException as exc:
            if self.linked_order:
                self.exhausted = True
                owner = self.view.dv_dict
                retained = tx.output.cleared_ordered_dict_iterators
                # The node lookup clears only the cursor. The value lookup also
                # releases the owner, as does advancing a cleared cursor.
                refs = gc.get_referents(self._iter)
                if any(ref is owner.items for ref in refs) and not any(
                    isinstance(ref, HashableTracker) for ref in refs
                ):
                    retained[owner].add(self)
                elif owner in retained:
                    retained[owner].discard(self)
            elif isinstance(exc, ObservedUserStopIteration):
                self.exhausted = True
            elif isinstance(exc, ObservedRuntimeError):
                self.invalidated = True
            raise
        self.advance_count += 1
        self.advanced_after_write |= tx.output.side_effects.is_modified(
            self.view.dv_dict
        )
        return item

    def python_type(self) -> type:
        return type(self._iter)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        owner = self.view.dv_dict
        advance_count = self.advance_count
        if self in codegen.tx.output.cleared_ordered_dict_iterators.get(owner, ()):
            if type(owner) is not variables.OrderedDictVariable or owner.source:
                raise NotImplementedError
            codegen(owner)
            codegen.pop_top()
            codegen(self)
            return
        if self.linked_order:
            from .dicts import _is_atomic_dict_value

            # Replaying next() on an OrderedDict can call user hash or equality again.
            if not (self.exhausted or self.invalidated):
                if owner.source and codegen.tx.output.side_effects.is_modified(owner):
                    raise NotImplementedError
                # Returning the last key clears the cursor but retains its owner until next().
                if advance_count == self.linked_size:
                    advance_count = len(owner.items)
                if advance_count and not all(
                    _is_atomic_dict_value(k.vt) for k in dict.keys(owner.items)
                ):
                    raise NotImplementedError
                try:
                    # A move followed by its inverse still invalidates a pending iterator.
                    with ordered_key_iteration("identity"):
                        self._iter.__reduce__()
                except RuntimeError:
                    raise NotImplementedError from None
        else:
            self._check_storage_cursor()
            if not self.exhausted and (
                self.invalidated
                or not self.can_rebuild_from_source
                or (
                    (not owner.source or self.advanced_after_write)
                    and self.creation_keys
                    != tuple(id(k.vt) for k in dict.keys(self.view.iteration_items))
                )
            ):
                # The stack is restored before pending dictionary mutations are replayed.
                # Reversing the owner at that point would start at the wrong position.
                super().reconstruct(codegen)
        codegen.add_push_null(
            lambda: codegen.load_import_from(__name__, "_restore_dict_reverse_iterator")
        )
        if self.linked_order and (self.exhausted or self.invalidated):
            # This iterator already released its owner.
            codegen(ConstantVariable.create(None))
        else:
            codegen(self.view)
        codegen(ConstantVariable.create(advance_count))
        codegen(ConstantVariable.create(self.exhausted))
        codegen.call_function(3, False)


def _restore_dict_reverse_iterator(view, advance_count: int, exhausted: bool):
    if view is None:
        it = reversed(collections.OrderedDict())
        next(it, None)
        return it
    it = reversed(view)
    if exhausted:
        collections.deque(it, maxlen=0)
    else:
        for _ in range(advance_count):
            next(it)
    return it


class DictIterator(DictViewIterator):
    _cpython_type = type(iter({}))
    view_type = "keys"


class DictKeysIterator(DictViewIterator):
    _cpython_type = type(iter({}.keys()))
    view_type = "keys"


class DictValuesIterator(DictViewIterator):
    _cpython_type = type(iter({}.values()))
    view_type = "values"


class DictItemsIterator(DictViewIterator):
    _cpython_type = type(iter({}.items()))
    view_type = "items"


_ORDERED_DICT_ITERATOR_TYPE = type(iter(collections.OrderedDict().items()))


class OrderedDictIterator(DictViewIterator):
    linked_order = True
    _cpython_type = _ORDERED_DICT_ITERATOR_TYPE
    view_type = "items"

    def python_type(self) -> type:
        return _ORDERED_DICT_ITERATOR_TYPE


_SET_ITERATOR_TYPE = type(iter(set()))


class SetIterator(DictViewIterator):
    _cpython_type = _SET_ITERATOR_TYPE
    view_type = "keys"

    @classmethod
    def from_stored_members(
        cls, members: list[VariableTracker], owner: VariableTracker
    ) -> "SetIterator":
        return cls(
            iter(members), initial_size=len(members), view_type="elements", owner=owner
        )

    def python_type(self) -> type:
        return _SET_ITERATOR_TYPE
