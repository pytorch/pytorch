"""
Variable tracking for `collections.deque` (`DequeVariable`) and its iterators
in Dynamo.
"""

import collections
import functools
import itertools
import operator
import sys
from typing import Any, TYPE_CHECKING

from torch._guards import ReconstructionStatus

from ..bytecode_transformation import (
    create_call_function,
    create_call_method,
    create_dup_top,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedUserStopIteration,
    raise_observed_exception,
    raise_type_error,
)
from ..guards import GuardBuilder, install_guard
from ..utils import (
    check_positional,
    deque_iterator,
    deque_rev_iterator,
    iter_contains,
    no_keywords,
    raise_args_mismatch,
    tracked_repr,
    unpack_and_apply_fn,
    unpack_iterable,
)
from .base import GetSet, Method, readonly_setter, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .iter import IteratorVariable
from .lists import _seq_index_or_raise, _seq_richcompare
from .object_protocol import (
    _pynumber_index,
    pylong_as_ssize_t,
    pynumber_as_ssize_t,
    repr_guard,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


class DequeVariable(VariableTracker):  # noqa: RVT001
    # deque_spec: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L1866
    # tp_hash = PyObject_HashNotImplemented (unhashable)
    _cpython_type = collections.deque
    _index_not_found_msg = (
        "deque.index(x): x not in deque"
        if sys.version_info >= (3, 14)
        else "{!r} is not in deque"
    )
    _remove_not_found_msg = (
        "deque.remove(x): x not in deque"
        if sys.version_info >= (3, 14)
        else "{!r} is not in deque"
    )

    _nonvar_fields = {
        "state",
        "_checking_python_constant",
        "_reconstructing",
        *VariableTracker._nonvar_fields,
    }
    _reconstructing: bool = False

    def _rotate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # deque_rotate: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L927
        # rotate(n=1, /) shifts n steps to the right (left if n < 0). n is
        # resolved through nb_index. A deque of length <= 1 is a no-op. A
        # non-mutable deque declines (returns None) so dispatch falls through
        # to the object protocol, matching the old is_mutable() guard.
        if not self.is_mutable():
            return None
        # deque.rotate is METH_FASTCALL, so the flags derived from ml_flags
        # reject kwargs but cannot bound the positional count; deque_rotate
        # does that itself with _PyArg_CheckPositional.
        check_positional(tx, "rotate", len(args), 0, 1)
        n_vt = args[0] if args else ConstantVariable.create(1)
        n = pylong_as_ssize_t(tx, _pynumber_index(tx, n_vt))
        length = len(self.items)
        if length > 1:
            tx.output.side_effects.mutation(self)
            k = n % length
            if k != 0:
                self.items[:] = self.items[-k:] + self.items[:-k]
            self.state += 1
        return ConstantVariable.create(None)

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        return _seq_richcompare(self, tx, other, op, collections.deque)

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from ..exc import raise_type_error

        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    @staticmethod
    def validate_maxlen(
        tx: "InstructionTranslatorBase", maxlen: VariableTracker
    ) -> VariableTracker:
        # deque_init: maxlenobj != Py_None is run through PyLong_AsSsize_t, and
        # the deque keeps that ssize_t, not the object it was handed.
        # https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L1729-L1738
        if isinstance(maxlen, ConstantVariable) and maxlen.value is None:
            return maxlen
        val = pylong_as_ssize_t(tx, maxlen)
        if val < 0:
            raise_observed_exception(
                ValueError, tx, args=["maxlen must be non-negative"]
            )
        return ConstantVariable.create(val)

    def __init__(
        self,
        items: list[VariableTracker],
        maxlen: VariableTracker | None = None,
        **kwargs: Any,
    ) -> None:
        if maxlen is None:
            maxlen = ConstantVariable.create(None)
        if not maxlen.is_python_constant():
            raise AssertionError(
                f"maxlen must be a constant, got: {maxlen.debug_repr()}"
            )
        self.maxlen = maxlen
        items = list(items)
        maxlen_val = self.maxlen.as_python_constant()
        if maxlen_val is not None:
            # maxlen == 0 must empty the deque; items[-0:] would keep everything.
            items = items[-maxlen_val:] if maxlen_val != 0 else items[:0]
        kwargs.pop("_checking_python_constant", None)
        super().__init__(**kwargs)
        if not all(isinstance(x, VariableTracker) for x in items):
            raise AssertionError("all items must be VariableTracker instances")
        self.items: list[VariableTracker] = items
        # re-entrancy guard for is_python_constant against a self-referential deque.
        self._checking_python_constant = False
        # Mirrors CPython deque->state: bumped on every structural mutation so
        # deque iterators can detect mutation during iteration.
        self.state = 0

    def python_type(self) -> type:
        return collections.deque

    def _as_proxy(self) -> list[Any]:
        return [x.as_proxy() for x in self.items]

    def as_proxy(self) -> Any:
        return self.python_type()(self._as_proxy())

    def debug_repr_helper(self, prefix: str, suffix: str) -> str:
        return prefix + ", ".join(i.debug_repr() for i in self.items) + suffix

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(self.items)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(tx, len(self.items))

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # deque_contains: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L1131
        # TODO(dynamo-team): Replace iter_contains by a proper impl. once we
        # implement PyObject_RichCompare
        return iter_contains(self.items, item, tx)

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # deque has no mp_subscript: d[i] is PySequence_GetItem, which adds
        # the length to a negative index before deque_item.
        index = pynumber_as_ssize_t(tx, arg).as_python_constant()
        if index < 0:
            index += len(self.items)
        return self.sq_item_impl(tx, ConstantVariable.create(index))

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # deque_item: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L1888
        # CPython's sq_item takes Py_ssize_t (already int from generic_getitem's
        # nb_index_impl).  deque has no mp_subscript, so this is the real path.
        index = key.as_python_constant()
        try:
            return self.items[index]
        except IndexError:
            raise_observed_exception(IndexError, tx, args=["deque index out of range"])

    def sq_ass_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c (deque_ass_item)
        if not self.is_mutable():
            return super().sq_ass_item_impl(tx, key, value)
        # value=None signals delete (CPython NULL sentinel).
        # Callers (pysequence_setitem/delitem and getindex via the sq_ass_item
        # slot wrappers) already wrap negative indices, matching CPython's
        # deque_ass_item which receives an already-adjusted index and only
        # range-checks. Re-adjusting here would wrap an out-of-range negative
        # back into range and silently hit the wrong element.
        idx = key.nb_index_impl(tx).as_python_constant()
        length = len(self.items)
        if not (0 <= idx < length):
            raise_observed_exception(IndexError, tx, args=["deque index out of range"])
        tx.output.side_effects.mutation(self)
        if value is None:
            # deque_ass_item_lock_held bumps deque->state only on the delete
            # path (deque_del_item); the set path (Py_SETREF) does not bump.
            self.state += 1
            self.items.__delitem__(idx)
        else:
            self.items[idx] = value
        return ConstantVariable.create(None)

    def sq_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # Implements PySequence_Concat for deque
        # ref: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L691-L699

        if not issubclass(other.python_type(), collections.deque):
            raise_type_error(
                tx,
                f"can only concatenate deque (not '{other.python_type_name()}') to deque",
            )

        return DequeVariable(
            self.items + unpack_iterable(tx, other),
            maxlen=self.maxlen,
            mutation_type=ValueMutationNew(),
        )

    def sq_inplace_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # Implements PySequence_InPlaceConcat for deque
        # ref: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L572-L584
        # Uses the native extend, which bypasses a subclass's overridden extend.
        DequeVariable.extend(self, tx, [other], {})
        return self

    def _repeat_items(
        self,
        tx: "InstructionTranslatorBase",
        n: int,
    ) -> list[VariableTracker]:
        # deque_repeat: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L777
        # Items of `self * n`, already clamped to maxlen. A bounded deque keeps
        # only the last maxlen items, so repeat just enough copies to fill them
        # instead of materializing the full product -- CPython stays bounded, so
        # deque([1], maxlen=3) * 10**18 must return [1, 1, 1] rather than raise.
        size = len(self.items)
        if size > 1 and n > sys.maxsize // size:
            raise_observed_exception(MemoryError, tx)
        maxlen = self.maxlen.as_python_constant()
        if maxlen is None:
            try:
                return self.items * n
            except (MemoryError, OverflowError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
        if maxlen == 0 or n <= 0 or not self.items:
            return []
        reps = min(n, -(-maxlen // size))
        return (self.items * reps)[-maxlen:]

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # deque_repeat: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L777
        return DequeVariable(
            self._repeat_items(tx, count.as_python_constant()),
            maxlen=self.maxlen,
            mutation_type=ValueMutationNew(),
        )

    def sq_inplace_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # deque_inplace_repeat: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L811
        if not self.is_mutable():
            raise AssertionError(
                f"sq_inplace_repeat_impl reached an immutable {type(self).__name__}; "
                "every construction site should set mutation_type."
            )
        n = count.as_python_constant()
        if not self.items or n == 1:
            return self
        new_items = self._repeat_items(tx, n)
        # The multi-element repeat skips all appends if the deque is full.
        if n > 1 and len(self.items) > 1 and len(new_items) == len(self.items):
            return self
        tx.output.side_effects.mutation(self)
        self.items[:] = new_items
        self.state += 1
        return self

    def debug_repr(self) -> str:
        if self.maxlen.as_python_constant() is None:
            return self.debug_repr_helper("deque([", "])")
        return self.debug_repr_helper(
            "deque([", "], maxlen=" + self.maxlen.debug_repr() + ")"
        )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L1471-L1500
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "[...]")
            items = ", ".join(tracked_repr(tx, item) for item in self.items)
        if self.maxlen.as_python_constant() is None:
            return VariableTracker.build(tx, f"{self.python_type_name()}([{items}])")
        return VariableTracker.build(
            tx,
            f"{self.python_type_name()}([{items}], maxlen={tracked_repr(tx, self.maxlen)})",
        )

    def as_python_constant(self) -> collections.deque[Any]:
        return self.python_type()(
            [x.as_python_constant() for x in self.items],
            maxlen=self.maxlen.as_python_constant(),
        )

    def is_python_constant(self) -> bool:
        if self._checking_python_constant:
            return False
        self._checking_python_constant = True
        try:
            items_const = all(x.is_python_constant() for x in self.items)
        finally:
            self._checking_python_constant = False
        return items_const and self.maxlen.is_python_constant()

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not DequeVariable:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct_values(
            [self.maxlen, *self.items], visiting=visiting
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # To deal with self-referential sets
        codegen.add_push_null(lambda: codegen.load_import_from("collections", "deque"))
        codegen.append_output(create_instruction("BUILD_LIST", arg=0))
        codegen(self.maxlen)
        codegen.extend_output([*codegen.create_call_function_kw(2, ("maxlen",), False)])
        # See ConstDictVariable.reconstruct: only cache a sourceless object, so
        # the store cannot rebind a later codegen of this VT to this throwaway.
        if self.source is None:
            codegen.append_output(create_dup_top())
            codegen.add_cache(self)

        codegen.append_output(create_dup_top())
        codegen.load_method("extend")

        self._reconstructing = True
        try:
            codegen.foreach(self.items)
        finally:
            self._reconstructing = False
        codegen.extend_output(
            [
                create_instruction("BUILD_LIST", arg=len(self.items)),
                *create_call_method(1),
                create_instruction("POP_TOP"),
            ]
        )

    # deque_getset: maxlen is a read-only getset (deque_get_maxlen, no setter).
    # https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c (deque_getset)
    tp_getset = {
        "maxlen": GetSet(lambda s, _: s.maxlen, readonly_setter),
    }

    def _clamp_maxlen(self, side: str) -> None:
        # Trim to maxlen after a growth op: keep the last maxlen items when the
        # growth was on the right (append/extend), the first maxlen when it was
        # on the left (appendleft/extendleft).
        maxlen = self.maxlen.as_python_constant()
        if maxlen is not None and len(self.items) > maxlen:
            # side == "right" and maxlen == 0 must empty; items[-0:] keeps all,
            # so fall through to items[:0] in that case.
            self.items[:] = (
                self.items[-maxlen:]
                if side == "right" and maxlen != 0
                else self.items[:maxlen]
            )

    def append(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        (arg,) = args
        tx.output.side_effects.mutation(self)
        self.items.append(arg)
        self._clamp_maxlen("right")
        self.state += 1
        return ConstantVariable.create(None)

    def extend(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # deque_extend_impl: get the iterator and append each item with the
        # native append, which trims to maxlen and bumps state per item. Unlike
        # list_extend it never asks for a length hint. Extending a deque with
        # itself iterates a snapshot, like CPython's PySequence_List copy.
        # https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L472-L514
        if not self.is_mutable():
            return None
        if self.maxlen.as_python_constant() == 0:
            unpack_and_apply_fn(tx, args[0], lambda _: None)
            return ConstantVariable.create(None)
        if self._extend_from_own_iterator(tx, args[0], left=False):
            return ConstantVariable.create(None)
        unpack_and_apply_fn(
            tx, args[0], lambda item: DequeVariable.append(self, tx, [item], {})
        )
        return ConstantVariable.create(None)

    def appendleft(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not (self.is_mutable() and len(args) > 0):
            return None
        tx.output.side_effects.mutation(self)
        self.items[:] = [args[0], *self.items]
        self._clamp_maxlen("left")
        self.state += 1
        return ConstantVariable.create(None)

    def extendleft(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not (self.is_mutable() and len(args) > 0):
            return None
        if self.maxlen.as_python_constant() == 0:
            unpack_and_apply_fn(tx, args[0], lambda _: None)
        elif not self._extend_from_own_iterator(tx, args[0], left=True):
            unpack_and_apply_fn(
                tx, args[0], lambda item: DequeVariable.appendleft(self, tx, [item], {})
            )
        return ConstantVariable.create(None)

    def _extend_from_own_iterator(
        self,
        tx: "InstructionTranslatorBase",
        iterable: VariableTracker,
        *,
        left: bool,
    ) -> bool:
        iterable = iterable.realize()
        if not isinstance(iterable, BaseDequeIteratorVariable):
            return False
        source_deque = iterable.source_deque
        if source_deque is not self:
            if self.source is not None and source_deque.source is not None:
                # Guard non-aliasing without pinning concrete deque identities.
                install_guard(
                    self.source.make_guard(
                        functools.partial(
                            GuardBuilder.NOT_DUPLICATE_INPUT,
                            source_b=source_deque.source,
                        )
                    )
                )
            return False
        # Each append can invalidate this iterator before the next item is read.
        append = DequeVariable.appendleft if left else DequeVariable.append
        while True:
            try:
                item = iterable.tp_iternext_impl(tx)
            except ObservedUserStopIteration:
                handle_observed_exception(tx)
                return True
            append(self, tx, [item], {})

    def popleft(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        if not self.items:
            raise_observed_exception(IndexError, tx, args=["pop from an empty deque"])
        tx.output.side_effects.mutation(self)
        result, *self.items[:] = self.items
        self.state += 1
        return result

    def insert(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not (self.is_mutable() and len(args) > 0):
            return None
        no_keywords(tx, "deque.insert", kwargs)
        check_positional(tx, "insert", len(args), 2, 2)
        # The index converts before the maxlen check, so a bad index wins.
        idx = pylong_as_ssize_t(tx, _pynumber_index(tx, args[0]))
        maxlen = self.maxlen.as_python_constant()
        if maxlen is not None and len(self.items) == maxlen:
            raise_observed_exception(
                IndexError, tx, args=["deque already at its maximum size"]
            )
        tx.output.side_effects.mutation(self)
        self.items.insert(idx, args[1])
        self.state += 1
        return ConstantVariable.create(None)

    def copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # deque_copy preserves maxlen: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L890
        return DequeVariable(
            list(self.items),
            maxlen=self.maxlen,
            mutation_type=ValueMutationNew(),
        )

    def pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        if not self.items:
            raise_observed_exception(IndexError, tx, args=["pop from an empty deque"])
        tx.output.side_effects.mutation(self)
        result = self.items.pop()
        self.state += 1
        return result

    def clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        if not self.items:
            return ConstantVariable.create(None)
        tx.output.side_effects.mutation(self)
        self.items.clear()
        self.state += 1
        return ConstantVariable.create(None)

    def remove(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # deque_remove deletes through deque_del_item, which bumps state.
        if not self.is_mutable():
            return None
        idx = _seq_index_or_raise(self, tx, args, kwargs, self._remove_not_found_msg)
        tx.output.side_effects.mutation(self)
        del self.items[idx.as_python_constant()]
        self.state += 1
        return ConstantVariable.create(None)

    def deque_reverse(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        self.items.reverse()
        tx.output.side_effects.mutation(self)
        return ConstantVariable.create(None)

    def deque_index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "index", len(args), 1, 3)
        return _seq_index_or_raise(self, tx, args, kwargs, self._index_not_found_msg)

    def deque_count(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return VariableTracker.build(tx, operator.countOf).call_function(
            tx,
            [self, args[0]],
            kwargs,
        )

    def deque_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DequeReverseIteratorVariable(  # noqa: RVT001
            self,
            self.state,
            mutation_type=ValueMutationNew(),
        )

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # deque_init: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L1810
        # Re-init resets maxlen (to None unless given), clears the deque,
        # then extends with the iterable.
        if not self.is_mutable():
            return super().tp_init_impl(tx, args, kwargs)
        iterable = args[0] if len(args) >= 1 else kwargs.pop("iterable", None)
        new_maxlen = (
            args[1]
            if len(args) >= 2
            else kwargs.pop("maxlen", ConstantVariable.create(None))
        )
        if len(args) > 2 or kwargs:
            raise_args_mismatch(tx, "__init__")
        new_maxlen = self.validate_maxlen(tx, new_maxlen)
        tx.output.side_effects.mutation(self)
        self.maxlen = new_maxlen
        if self.items:
            self.state += 1
            self.items.clear()
        if iterable is not None:
            # deque_init extends via the native path, bypassing a subclass's
            # overridden extend.
            DequeVariable.extend(self, tx, [iterable], {})
        return ConstantVariable.create(None)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L1886-L1904
        return DequeIteratorVariable(  # noqa: RVT001
            self,
            self.state,
            mutation_type=ValueMutationNew(),
        )

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Modules/_collectionsmodule.c#L1838-L1860
    tp_methods = {
        # append/extend clamp right; appendleft/extendleft clamp left; the rest
        # don't grow, so need no clamp.
        "index": Method(deque_index),
        "count": Method(deque_count),
        "append": Method(append),
        "extend": Method(extend),
        "appendleft": Method(appendleft),
        "extendleft": Method(extendleft),
        "insert": Method(insert),
        "pop": Method(pop),
        "popleft": Method(popleft),
        "clear": Method(clear),
        "rotate": Method(_rotate),
        "reverse": Method(deque_reverse),
        "remove": Method(remove),
        "copy": Method(copy),
        "__copy__": Method(copy),
        "__reversed__": Method(deque_reversed),
    }


def _rebuild_invalidated_deque_iterator(reverse: bool, remaining: int) -> Any:
    # Recreate the saved counter before invalidating the iterator.
    items = collections.deque(itertools.repeat(None, remaining))
    iterator = reversed(items) if reverse else iter(items)
    if remaining:
        items.clear()
    else:
        items.append(None)
    return iterator


class BaseDequeIteratorVariable(IteratorVariable):
    _reverse = False

    _nonvar_fields = {
        "saved_state",
        "size",
        "remaining",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        source_deque: DequeVariable,
        saved_state: int,
        index: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        # Read through the deque so item replacements and reverse() stay visible.
        self.source_deque = source_deque
        self.saved_state = saved_state
        self.size = len(source_deque.items)
        self.remaining = max(self.size - max(index, 0), 0)

    def _check_mutation(self, tx: "InstructionTranslatorBase") -> None:
        # dequeiter_next checks state before counter; dequereviter_next checks
        # counter before state. Both zero the counter before raising, so
        # __length_hint__ reports 0 afterwards.
        # ref: https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L1936-L1941
        # ref: https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L2085-L2090
        if self._reverse and not self.remaining:
            return
        if self.source_deque.state != self.saved_state:
            tx.output.side_effects.mutation(self)
            self.remaining = 0
            raise_observed_exception(
                RuntimeError, tx, args=["deque mutated during iteration"]
            )

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_mutation(tx)
        if not self.remaining:
            raise_observed_exception(StopIteration, tx)
        tx.output.side_effects.mutation(self)
        index = self.remaining - 1 if self._reverse else self.size - self.remaining
        self.remaining -= 1
        return self.source_deque.items[index]

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        self._check_mutation(tx)
        if not self.remaining:
            return []
        tx.output.side_effects.mutation(self)
        items = self.source_deque.items
        start = self.size - self.remaining
        if self._reverse:
            remaining_items = items[self.remaining - 1 :: -1]
        else:
            remaining_items = items[start : self.size]
        self.remaining = 0
        return remaining_items

    def length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return ConstantVariable.create(self.remaining)

    tp_methods = {"__length_hint__": Method(length_hint)}

    def python_type(self) -> type:
        return deque_rev_iterator if self._reverse else deque_iterator

    def _reconstruct_snapshot(self, codegen: "PyCodegen") -> None:
        items = self.source_deque.items
        if not self.remaining:
            remaining_items: list[VariableTracker] = []
        elif self._reverse:
            remaining_items = items[: self.remaining]
        else:
            start = self.size - self.remaining
            remaining_items = items[start : self.size]

        codegen.add_push_null(
            lambda: codegen.load_import_from(
                "torch._dynamo.utils",
                "deque_rev_iterator" if self._reverse else "deque_iterator",
            )
        )
        codegen.add_push_null(lambda: codegen.load_import_from("collections", "deque"))
        codegen.foreach(remaining_items)
        codegen.append_output(
            create_instruction("BUILD_LIST", arg=len(remaining_items))
        )
        codegen.extend_output(create_call_function(1, False))
        codegen.append_output(codegen.create_load_const(0))
        codegen.extend_output(create_call_function(2, False))

    def reconstruct(self, codegen: "PyCodegen") -> None:
        deque = self.source_deque
        if self._reverse and not self.remaining:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    "torch._dynamo.utils", "deque_rev_iterator"
                )
            )
            codegen.add_push_null(
                lambda: codegen.load_import_from("collections", "deque")
            )
            codegen.extend_output(create_call_function(0, False))
            codegen.append_output(codegen.create_load_const(0))
            codegen.extend_output(create_call_function(2, False))
        elif deque.state != self.saved_state:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    __name__, "_rebuild_invalidated_deque_iterator"
                )
            )
            codegen.append_output(codegen.create_load_const(self._reverse))
            codegen.append_output(codegen.create_load_const(self.remaining))
            codegen.extend_output(create_call_function(2, False))
        elif (
            deque.source is not None
            and codegen.tx.output.side_effects.is_modified(deque)
        ) or deque._reconstructing:
            # Dynamo replays sourced deque mutations after stack reconstruction
            # (which would invalidate a live iterator bound to `deque`), and a
            # deque mid-reconstruct is still an empty placeholder. Fall back to
            # a real deque iterator over the remaining items snapshot.
            self._reconstruct_snapshot(codegen)
        else:
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    "torch._dynamo.utils",
                    "deque_rev_iterator" if self._reverse else "deque_iterator",
                )
            )
            codegen(deque)
            codegen.append_output(
                codegen.create_load_const(len(deque.items) - self.remaining)
            )
            codegen.extend_output(create_call_function(2, False))


class DequeIteratorVariable(BaseDequeIteratorVariable):
    _cpython_type = deque_iterator


class DequeReverseIteratorVariable(BaseDequeIteratorVariable):
    _cpython_type = deque_rev_iterator
    _reverse = True
