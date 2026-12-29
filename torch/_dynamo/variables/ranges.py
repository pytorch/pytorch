"""
Variable tracking for `range` (`RangeVariable`) and range iterators in Dynamo.
"""

import operator
import sys
from typing import Any, Optional, TYPE_CHECKING

from torch._guards import ReconstructionStatus

from .. import polyfills, variables
from ..bytecode_transformation import create_call_function
from ..exc import raise_observed_exception, raise_type_error
from ..utils import guard_if_dyn, iter_contains, range_iterator, specialize_symnode
from .base import Member, Method, readonly_setter, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .iter import IteratorVariable
from .object_protocol import (
    maybe_get_python_type,
    pyindex_check,
    pynumber_index,
    pyslice_check,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class RangeVariable(VariableTracker):  # noqa: RVT001
    # PyRange_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/rangeobject.c#L767
    _cpython_type = range
    _index_not_found_msg = "sequence.index(x): x not in sequence"

    def __init__(self, items: list[VariableTracker], **kwargs: Any) -> None:
        items_to_map = items
        start = variables.ConstantVariable.create(0)
        stop = None
        step = variables.ConstantVariable.create(1)

        if len(items_to_map) == 1:
            (stop,) = items_to_map
        elif len(items_to_map) == 2:
            start, stop = items_to_map
        elif len(items_to_map) == 3:
            start, stop, step = items_to_map
        else:
            raise AssertionError

        def maybe_as_int(x: VariableTracker) -> VariableTracker:
            return (
                ConstantVariable.create(int(x.as_python_constant()))
                if x.is_python_constant()
                else x
            )

        # cast each argument to an integer
        start = maybe_as_int(start)
        step = maybe_as_int(step)
        stop = maybe_as_int(stop)

        if stop is None:
            raise AssertionError("stop must not be None after parsing range arguments")
        super().__init__(**kwargs)
        # The bounds, not the elements: range stores start, stop and step.
        self.items: list[VariableTracker] = [start, stop, step]

    def debug_repr(self) -> str:
        repr = f"range({self.start()}, {self.stop()}"
        if self.step() != 1:
            repr += f", {self.step()}"
        repr += ")"
        return repr

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: range_repr in https://github.com/python/cpython/blob/6280bb547840b609feedb78887c6491af75548e8/Objects/rangeobject.c#L673-L691
        return VariableTracker.build(tx, self.debug_repr())

    def python_type(self) -> type:
        return range

    # range math needs concrete bounds; with assume_static_by_default=False a
    # range object's start/stop/step are wrapped as symbolic ints, so specialize
    # them (installing a guard) rather than assuming a plain constant.
    def start(self) -> int:
        return guard_if_dyn(self.items[0])

    def stop(self) -> int:
        return guard_if_dyn(self.items[1])

    def step(self) -> int:
        return guard_if_dyn(self.items[2])

    def nb_bool_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: range_bool in https://github.com/python/cpython/blob/v3.13.0/Objects/rangeobject.c#L740-L744
        return ConstantVariable.create(self.range_length() != 0)

    def range_length(self) -> int:
        lo = self.start()
        hi = self.stop()
        step = self.step()

        if step == 0:
            raise AssertionError("step must not be zero")
        if step > 0 and lo < hi:
            return 1 + (hi - 1 - lo) // step
        elif step < 0 and lo > hi:
            return 1 + (lo - 1 - hi) // (0 - step)
        else:
            return 0

    def _get_slice_indices(self, length: int, slice: slice) -> list[int]:
        step_is_negative = 0

        if slice.step is None:
            step = 1
            step_is_negative = False
        else:
            step = slice.step
            step_is_negative = slice.step < 0

        # Find lower and upper bounds for start and stop.
        if step_is_negative:
            lower = -1
            upper = length + lower
        else:
            lower = 0
            upper = length

        # Compute start
        if slice.start is None:
            start = upper if step_is_negative else lower
        else:
            start = slice.start

        if start < 0:
            start += length
            if start < lower:
                start = lower
        else:
            if start > upper:
                start = upper

        # Compute stop.
        if slice.stop is None:
            stop = lower if step_is_negative else upper

        else:
            stop = slice.stop

            if stop < 0:
                stop += length
                if stop < lower:
                    stop = lower
            else:
                if stop > upper:
                    stop = upper

        return [start, stop, step]

    def apply_index(
        self, tx: "InstructionTranslatorBase", index: int
    ) -> VariableTracker:
        length = self.range_length()
        if index < 0:
            index = length + index

        if index < 0 or index >= length:
            raise_observed_exception(
                IndexError,
                tx,
                args=["range object index out of range"],
            )

        return VariableTracker.build(tx, self.start() + (index * self.step()))

    def apply_slice(self, slice: slice) -> "RangeVariable":
        (slice_start, slice_stop, slice_step) = self._get_slice_indices(
            self.range_length(), slice
        )

        def compute_item(index: int) -> int:
            return self.start() + (index * self.step())

        sub_step = self.step() * slice_step
        sub_start = compute_item(slice_start)
        sub_stop = compute_item(slice_stop)

        result = RangeVariable(
            [
                variables.ConstantVariable.create(x)
                for x in [sub_start, sub_stop, sub_step]
            ],
            mutation_type=ValueMutationNew() if self.mutation_type else None,
        )
        return result

    def as_python_constant(self) -> range:
        return range(*[x.as_python_constant() for x in self.items])

    def is_python_constant(self) -> bool:
        return all(x.is_python_constant() for x in self.items)

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # range_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/rangeobject.c#L729-L748
        arg_type = maybe_get_python_type(arg)
        if pyindex_check(arg_type):
            i = pynumber_index(tx, arg)
            return self.apply_index(tx, i.as_python_constant())
        elif pyslice_check(arg):
            index = arg.as_index_slice(tx)
            if index.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            return self.apply_slice(index)
        raise_type_error(
            tx,
            f"range indices must be integers or slices, not {arg.python_type_name()}",
        )

    def as_proxy(self) -> range:
        return self.python_type()(*[x.as_proxy() for x in self.items])

    def unpack_var_sequence(
        self, tx: Optional["InstructionTranslatorBase"] = None
    ) -> list[VariableTracker]:
        rng = range(self.start(), self.stop(), self.step())
        return [variables.ConstantVariable.create(x) for x in rng]

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for range objects."""
        length = self.range_length()
        if length > sys.maxsize:
            raise_observed_exception(OverflowError, tx)
        return VariableTracker.build(tx, length)

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.sq_length_impl(tx)

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not RangeVariable or "range" in codegen.tx.f_globals:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "range"))
        codegen.foreach(self.items)
        codegen.extend_output(create_call_function(3, False))

    def range_equals(self, other: "RangeVariable") -> bool:
        # ref: https://github.com/python/cpython/blob/62a6e898e017c9878490544f6a227b8a187a949c/Objects/rangeobject.c#L514-L553  (range_equals)
        r0, r1 = self, other
        if r0 is r1:
            return True
        if r0.range_length() != r1.range_length():
            return False
        if r0.range_length() == 0:
            return True
        if r0.start() != r1.start():
            return False
        if r0.range_length() == 1:
            return True
        return r0.step() == r1.step()

    def range_count(self, x: VariableTracker) -> int:
        # `count` and `sq_contains_impl` only send exact ints and bools here;
        # other needles use equality-based iteration.
        # range_contains_long: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L436-L480
        x = specialize_symnode(x).as_python_constant()

        start, stop, step = self.start(), self.stop(), self.step()

        if step == 0:
            return 0

        in_range = (start <= x < stop) if step > 0 else (stop < x <= start)

        if in_range:
            re = ((x - start) % step) == 0
            return int(re)
        return 0

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # range_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/rangeobject.c#L729-L748
        return self.getitem_const(tx, key)

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # range_contains: https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/rangeobject.c#L482-L490
        if maybe_get_python_type(item) in (int, bool):
            return VariableTracker.build(tx, bool(self.range_count(item)))
        rng = range(self.start(), self.stop(), self.step())
        return iter_contains((ConstantVariable.create(x) for x in rng), item, tx)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/rangeobject.c#L896-L927
        if not all(var.is_python_constant() for var in self.items):
            # Can't represent a `range_iterator` without well defined bounds
            return variables.misc.DelayGraphBreakVariable(
                msg="Cannot create range_iterator: bounds (start, stop, step) must be fully defined as concrete constants.",
            )
        return RangeIteratorVariable(
            self.start(), self.stop(), self.step(), self.range_length()
        )

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # range_item: https://github.com/python/cpython/blob/62a6e898e01/Objects/rangeobject.c#L405-L416
        # CPython's sq_item takes Py_ssize_t (already int from generic_getitem's
        # nb_index_impl).  Unlike mp_subscript (range_subscript), no slices.
        index = key.as_python_constant()
        return self.apply_index(tx, index)

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """range_richcompare: eq/ne via range_equals, NotImplemented for ordering.

        https://github.com/python/cpython/blob/e76aa128fe/Objects/rangeobject.c#L472
        """
        from .builder import SourcelessBuilder

        if op not in ("__eq__", "__ne__"):
            return ConstantVariable.create(NotImplemented)
        try:
            if other.python_type() is not range:
                return ConstantVariable.create(NotImplemented)
        except NotImplementedError:
            return ConstantVariable.create(NotImplemented)

        if isinstance(other, RangeVariable):
            cmp = self.range_equals(other)
        else:
            cmp = False

        if op == "__eq__":
            return SourcelessBuilder.create(tx, cmp)
        else:
            return SourcelessBuilder.create(tx, not cmp)

    def _specialize_bounds(self) -> "RangeVariable":
        # Specialize symbolic bounds before using the guarded iterator path.
        return RangeVariable([specialize_symnode(item) for item in self.items])

    def count(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        # Only exact ints and bools use CPython's arithmetic fast path.
        if maybe_get_python_type(args[0]) not in (int, bool):
            return VariableTracker.build(tx, operator.countOf).call_function(
                tx, [self._specialize_bounds(), args[0]], kwargs
            )

        return SourcelessBuilder.create(tx, self.range_count(*args))

    def index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c (range_index)
        if maybe_get_python_type(args[0]) not in (int, bool):
            iterator = self._specialize_bounds().tp_iter_impl(tx)
            if isinstance(iterator, variables.misc.DelayGraphBreakVariable):
                return iterator.call_function(tx, [], {})
            return tx.inline_user_function_return(
                VariableTracker.build(tx, polyfills.index),
                [iterator, args[0]],
                {"not_found_msg": ConstantVariable.create(self._index_not_found_msg)},
            )
        x = specialize_symnode(args[0]).as_python_constant()
        start, stop, step = self.start(), self.stop(), self.step()
        in_range = (start <= x < stop) if step > 0 else (stop < x <= start)
        if in_range and ((x - start) % step) == 0:
            return VariableTracker.build(tx, (x - start) // step)
        raise_observed_exception(
            ValueError,
            tx,
            args=[f"{x} is not in range"],
        )

    def range_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # range.__reversed__: range_iterator with reversed bounds.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/rangeobject.c (range_reverse)
        length = self.range_length()
        start = self.start()
        step = self.step()
        new_start = start + (length - 1) * step
        new_step = -step
        return RangeIteratorVariable(new_start, 0, new_step, length)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/rangeobject.c#L781-L787
    tp_methods = {
        "count": Method(count),
        "index": Method(index),
        "__reversed__": Method(range_reversed),
    }

    # range_members: start/stop/step are Py_READONLY _Py_T_OBJECT members.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/rangeobject.c (range_members)
    tp_members = {
        "start": Member(lambda s, _: s.items[0], readonly_setter),
        "stop": Member(lambda s, _: s.items[1], readonly_setter),
        "step": Member(lambda s, _: s.items[2], readonly_setter),
    }

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # CPython range_hash: https://github.com/python/cpython/blob/e76aa128fe/Objects/rangeobject.c#L572
        # Symbolic bounds are specialized, as SymNodeVariable.tp_hash_impl does.
        return hash(self._specialize_bounds().as_python_constant()), False


class RangeIteratorVariable(IteratorVariable):  # noqa: RVT001
    # PyRangeIter_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/rangeobject.c#L896
    _cpython_type = type(iter(range(0)))

    def __init__(
        self, start: int, stop: int, step: int, len_: int, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.start = start
        self.stop = stop
        self.step = step
        self.len = len_

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Range iterators are their own iterator."""
        return self

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/rangeobject.c#L1072-L1091
        if self.len <= 0:
            raise_observed_exception(StopIteration, tx)

        self.len -= 1
        current = self.start
        self.start += self.step
        return VariableTracker.build(tx, current)

    def setstate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # rangeiter_setstate clamps the arg against the current remaining
        # length, then advances: r->start += arg*step; r->len -= arg.
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/rangeobject.c#L1093-L1107
        arg = args[0].as_python_constant()
        index = min(max(arg, 0), self.len)
        self.start += index * self.step
        self.len -= index
        return ConstantVariable.create(None)

    def length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # rangeiter_len: remaining items.
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/rangeobject.c#L1109-L1115
        return ConstantVariable.create(self.len)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/rangeobject.c#L948-L953
    tp_methods = {
        "__setstate__": Method(setstate),
        "__length_hint__": Method(length_hint),
    }

    def python_type(self) -> type:
        return range_iterator

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # starting in 3.15 GET_ITER creates virtual iterators (see https://github.com/python/cpython/issues/145668), so use builtin iter instead
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "iter"))
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "range"))
        codegen.append_output(codegen.create_load_const(self.start))
        codegen.append_output(codegen.create_load_const(self.stop))
        codegen.append_output(codegen.create_load_const(self.step))
        codegen.extend_output(create_call_function(3, False))
        codegen.extend_output(create_call_function(1, False))
