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
from .tensor import SymNodeVariable


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


def compute_range_length(start: int, stop: int, step: int) -> int:
    # compute_range_length: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L224
    lo, hi = (start, stop) if step > 0 else (stop, start)
    return 0 if lo >= hi else (hi - lo - 1) // abs(step) + 1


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
        # clone() passes every attribute; the length always follows the bounds.
        kwargs.pop("length", None)
        super().__init__(**kwargs)
        # The bounds, not the elements: range stores start, stop and step.
        self.items: list[VariableTracker] = [start, stop, step]
        # rangeobject.length. None until range_length() specializes the bounds,
        # because symbolic bounds must not be guarded on before they are needed.
        self.length: int | None = None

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
        if self.is_python_constant():
            return ConstantVariable.create(self.range_length() != 0)
        lo, hi = self._lo_hi_proxies()
        return SymNodeVariable.create(tx, lo < hi)

    def _lo_hi_proxies(self) -> tuple[Any, Any]:
        start, stop = self.items[0].as_proxy(), self.items[1].as_proxy()
        return (start, stop) if self.step() > 0 else (stop, start)

    def range_length(self) -> int:
        if self.length is None:
            step = self.step()
            if step == 0:
                raise AssertionError("step must not be zero")
            self.length = compute_range_length(self.start(), self.stop(), step)
        return self.length

    def compute_item(self, i: int) -> int:
        return self.start() + i * self.step()

    def compute_range_item(
        self, tx: "InstructionTranslatorBase", arg: int
    ) -> VariableTracker:
        # compute_range_item: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L334
        length = self.range_length()
        i = length + arg if arg < 0 else arg
        if i < 0 or i >= length:
            msg = "range object index out of range"
            raise_observed_exception(IndexError, tx, args=[msg])
        return VariableTracker.build(tx, self.compute_item(i))

    def compute_slice(self, slice: slice) -> "RangeVariable":
        # compute_slice: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L398
        # slice.indices is _PySlice_GetLongIndices.
        start, stop, step = slice.indices(self.range_length())
        bounds = self.compute_item(start), self.compute_item(stop), self.step() * step
        return RangeVariable(
            [ConstantVariable.create(x) for x in bounds],
            mutation_type=ValueMutationNew() if self.mutation_type else None,
        )

    def as_python_constant(self) -> range:
        return range(*[x.as_python_constant() for x in self.items])

    def is_python_constant(self) -> bool:
        return all(x.is_python_constant() for x in self.items)

    def _symbolic_contains_long(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # range_contains_long as one symbolic expression.
        step = self.step()
        # A constant can be a bool, which a SymInt does not compare with.
        ob = item.as_proxy()
        if item.is_python_constant():
            ob = int(item.as_python_constant())
        start, stop = self.items[0].as_proxy(), self.items[1].as_proxy()
        checks = [start <= ob, ob < stop] if step > 0 else [stop < ob, ob <= start]
        if abs(step) != 1:
            checks.append((ob - start) % abs(step) == 0)

        result: VariableTracker = ConstantVariable.create(True)
        for check in checks:
            if isinstance(check, bool):
                vt: VariableTracker = ConstantVariable.create(check)
            else:
                vt = SymNodeVariable.create(tx, check)
            if vt.is_constant_match(False):
                return vt
            if result.is_python_constant():
                result = vt
            elif not vt.is_python_constant():
                both = result.as_proxy() & vt.as_proxy()
                result = SymNodeVariable.create(tx, both)
        return result

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # range_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/rangeobject.c#L729-L748
        arg_type = maybe_get_python_type(arg)
        if pyindex_check(arg_type):
            i = pynumber_index(tx, arg)
            return self.compute_range_item(tx, i.as_python_constant())
        elif pyslice_check(arg):
            index = arg.as_index_slice(tx)
            if index.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            return self.compute_slice(index)
        raise_type_error(
            tx,
            f"range indices must be integers or slices, not {arg.python_type_name()}",
        )

    def as_proxy(self) -> range:
        # range() cannot hold a Proxy, so symbolic bounds are specialized.
        return range(self.start(), self.stop(), self.step())

    def unpack_var_sequence(
        self, tx: Optional["InstructionTranslatorBase"] = None
    ) -> list[VariableTracker]:
        rng = range(self.start(), self.stop(), self.step())
        return [variables.ConstantVariable.create(x) for x in rng]

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for range objects."""
        if self.length is None and not self.is_python_constant():
            # compute_range_length, guarding only on whether the range is empty.
            if not guard_if_dyn(self.nb_bool_impl(tx)):
                return ConstantVariable.create(0)
            lo, hi = self._lo_hi_proxies()
            step = abs(self.step())
            length = hi - lo if step == 1 else (hi - lo - 1) // step + 1
            return SymNodeVariable.create(tx, length)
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
        # range_equals: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L508
        if self is other:
            return True
        length = self.range_length()
        if length != other.range_length():
            return False
        if length == 0:
            return True
        if self.start() != other.start():
            return False
        if length == 1:
            return True
        return self.step() == other.step()

    def range_contains_long(self, ob: int) -> bool:
        # range_contains_long: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L438
        start, stop, step = self.start(), self.stop(), self.step()
        in_bounds = start <= ob < stop if step > 0 else stop < ob <= start
        return in_bounds and (ob - start) % step == 0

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
            if self.is_python_constant() and item.is_python_constant():
                ob = item.as_python_constant()
                return ConstantVariable.create(self.range_contains_long(ob))
            return self._symbolic_contains_long(tx, item)
        return iter_contains(self.unpack_var_sequence(tx), item, tx)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/rangeobject.c#L896-L927
        return RangeIteratorVariable(self.start(), self.step(), self.range_length())

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # range_item: https://github.com/python/cpython/blob/62a6e898e01/Objects/rangeobject.c#L405-L416
        # CPython's sq_item takes Py_ssize_t (already int from generic_getitem's
        # nb_index_impl).  Unlike mp_subscript (range_subscript), no slices.
        return self.compute_range_item(tx, key.as_python_constant())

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

        ob = specialize_symnode(args[0]).as_python_constant()
        return SourcelessBuilder.create(tx, int(self.range_contains_long(ob)))

    def index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c (range_index)
        if maybe_get_python_type(args[0]) not in (int, bool):
            iterator = self.tp_iter_impl(tx)
            return tx.inline_user_function_return(
                VariableTracker.build(tx, polyfills.index),
                [iterator, args[0]],
                {"not_found_msg": ConstantVariable.create(self._index_not_found_msg)},
            )
        x = specialize_symnode(args[0]).as_python_constant()
        if self.range_contains_long(x):
            return VariableTracker.build(tx, (x - self.start()) // self.step())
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
        # range_reverse: https://github.com/python/cpython/blob/v3.13.5/Objects/rangeobject.c#L1182
        length = self.range_length()
        return RangeIteratorVariable(
            self.compute_item(length - 1), -self.step(), length
        )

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

    def __init__(self, start: int, step: int, len_: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.start = start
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
        # rangeiter_reduce: the stop follows from the remaining length.
        stop = self.start + self.len * self.step
        codegen.append_output(codegen.create_load_const(stop))
        codegen.append_output(codegen.create_load_const(self.step))
        codegen.extend_output(create_call_function(3, False))
        codegen.extend_output(create_call_function(1, False))
