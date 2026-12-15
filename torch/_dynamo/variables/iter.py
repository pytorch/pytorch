"""
This module provides iterator-related variable tracking functionality for Dynamo.
It implements variable classes for handling Python iterators
during symbolic execution and tracing.

The module includes:
- Base iterator variable classes for tracking iterator state
- Implementations of built-in iterators (zip, map, filter)
- Mutation tracking and reconstruction capabilities for iterator operations

These classes integrate with Dynamo's variable tracking system to enable proper
handling of iterator operations during code transformation and optimization.
"""

import collections
import operator
import sys
from typing import Any, TYPE_CHECKING

from .. import config, graph_break_hints, polyfills, variables
from ..bytecode_transformation import (
    create_call_function,
    create_call_function_ex,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedUserStopIteration,
    raise_observed_exception,
    raise_value_error,
    unimplemented,
)
from .base import Method, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .hashable import HashableTracker
from .object_protocol import generic_getiter, pyiter_next, pyiter_next_or_none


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
