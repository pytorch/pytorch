"""
Variable tracking implementations for list-like data structures in Dynamo.

This module provides specialized variable tracking for various collection types:
- Lists and list subclasses (including torch.nn.ModuleList, ParameterList)
- Tuples and named tuples
- Ranges and slices
- Collections.deque
- torch.Size with special proxy handling

The implementations support both mutable and immutable collections, iteration,
and common sequence operations. Each collection type has a dedicated Variable
class that handles its unique behaviors while integrating with Dynamo's
variable tracking system.
"""

import collections
import operator
import sys
from typing import Any, NoReturn, Optional, TYPE_CHECKING

import torch
import torch.fx
from torch._guards import ReconstructionStatus
from torch._subclasses.fake_tensor import maybe_get_fake_constant
from torch.utils._pytree import SequenceKey

from .. import config, graph_break_hints, polyfills, variables
from ..bytecode_transformation import (
    create_build_tuple,
    create_call_function,
    create_call_method,
    create_dup_top,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedException,
    ObservedTypeError,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    Unsupported,
)
from ..utils import (
    _unpack_fast_types,
    check_positional,
    cmp_name_to_op_mapping,
    get_fake_value,
    guard_if_dyn,
    istype,
    iter_contains,
    no_keywords,
    no_positional,
    odict_values,
    raise_args_mismatch,
    range_iterator,
    set_example_value,
    specialize_symnode,
    tracked_repr,
    unpack_and_apply_fn,
    unpack_iterable,
)
from .base import (
    AsPythonConstantNotImplementedError,
    GetSet,
    Member,
    Method,
    MutationType,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .iter import IteratorVariable
from .object_protocol import (
    _pynumber_index,
    generic_getiter,
    generic_richcompare_bool,
    maybe_get_python_type,
    pyindex_check,
    pyiter_next_or_none,
    pylist_check,
    pylong_as_ssize_t,
    pynumber_as_ssize_t,
    pynumber_index,
    pyobject_length_hint,
    pyslice_check,
    python_constant_repr_impl,
    pytuple_check,
    pytuple_checkexact,
    repr_guard,
    type_implements_nb_index,
    vt_is_iterable,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .functions import UserFunctionVariable


def _cpython_has_simple_slice_bug() -> bool:
    # CPython gh-120384 fixed an array-out-of-bounds crash by moving the
    # PySequence_Fast check ahead of the step==1 branch in
    # list_ass_subscript, which as a side effect unified the non-iterable
    # error message for simple and extended slices. Before this landed,
    # simple slices (step is None or 1) raised "can only assign an
    # iterable" instead of "must assign iterable to extended slice".
    # Verified empirically against real CPython builds: the fix shipped in
    # 3.11.15 and 3.12.5 (3.12.0 is the first 3.12 release, so 3.12.0-3.12.4
    # predate it); 3.13+ never had the bug.
    v = sys.version_info
    if v[:2] == (3, 11):
        return v < (3, 11, 15)
    if v[:2] == (3, 12):
        return v < (3, 12, 5)
    return False


# Shared by the sequence VTs, which have no common base class.


def _seq_tree_map_branch(
    self: "BaseListVariable | TupleVariable",
    tx: "InstructionTranslatorBase",
    tree_map_fn: "UserFunctionVariable",
    map_fn: VariableTracker,
    rest: list[VariableTracker],
    tree_map_kwargs: dict[str, VariableTracker],
) -> VariableTracker:
    if not isinstance(self, (ListVariable, TupleVariable)):
        return self._tree_map_fallback(tx, tree_map_fn, map_fn, rest, tree_map_kwargs)

    other_lists: list[BaseListVariable | TupleVariable] = []
    for candidate in rest:
        if (
            not isinstance(candidate, (BaseListVariable, TupleVariable))
            or len(candidate.items) != len(self.items)
            or self.python_type() != candidate.python_type()
        ):
            return self._tree_map_fallback(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs
            )
        other_lists.append(candidate)

    new_items: list[VariableTracker] = []
    for idx, item in enumerate(self.items):
        sibling_leaves = [candidate.items[idx] for candidate in other_lists]
        new_items.append(
            item.call_tree_map(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
            )
        )

    return self.clone(
        items=new_items,
        source=None,
        mutation_type=ValueMutationNew(),
    )


def _seq_tree_map_with_path_branch(
    self: "BaseListVariable | TupleVariable",
    tx: "InstructionTranslatorBase",
    tree_map_fn: "UserFunctionVariable",
    map_fn: VariableTracker,
    rest: list[VariableTracker],
    tree_map_kwargs: dict[str, VariableTracker],
    keypath: tuple[Any, ...],
) -> VariableTracker:
    if not isinstance(self, (ListVariable, TupleVariable)):
        return self._tree_map_with_path_fallback(
            tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
        )

    other_lists: list[BaseListVariable | TupleVariable] = []
    for candidate in rest:
        if (
            not isinstance(candidate, (BaseListVariable, TupleVariable))
            or len(candidate.items) != len(self.items)
            or self.python_type() != candidate.python_type()
        ):
            return self._tree_map_with_path_fallback(
                tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
            )
        other_lists.append(candidate)

    new_items: list[VariableTracker] = []
    for idx, item in enumerate(self.items):
        sibling_leaves = [candidate.items[idx] for candidate in other_lists]
        child_keypath = keypath + (SequenceKey(idx),)
        new_items.append(
            item.call_tree_map_with_path(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
                child_keypath,
            )
        )

    return self.clone(
        items=new_items,
        source=None,
        mutation_type=ValueMutationNew(),
    )


def _seq_richcompare(
    self: "BaseListVariable | TupleVariable | DequeVariable",
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    op: str,
    accepted_type: type,
) -> VariableTracker:
    """Shared list_richcompare / tuplerichcompare core.

    https://github.com/python/cpython/blob/e76aa128fe/Objects/listobject.c#L3352
    https://github.com/python/cpython/blob/e76aa128fe/Objects/tupleobject.c#L821
    CPython operates on the internal C array directly, so we compare
    VT items without going through a polyfill.
    """
    from .object_protocol import generic_richcompare
    from .tensor import SymNodeVariable

    try:
        other_type = other.python_type()
    except NotImplementedError:
        return ConstantVariable.create(NotImplemented)
    if not issubclass(other_type, accepted_type):
        return ConstantVariable.create(NotImplemented)

    left = self.items
    # CPython uses ob_item (the C array) directly, bypassing __iter__.
    right = other.items  # pyrefly: ignore[missing-attribute]

    cmp_op = cmp_name_to_op_mapping[op]

    if cmp_op is operator.eq and len(left) != len(right):
        return ConstantVariable.create(False)
    if cmp_op is operator.ne and len(left) != len(right):
        return ConstantVariable.create(True)

    sym_eq_acc = None
    for a, b in zip(left, right):
        # CPython uses PyObject_RichCompareBool per element, which has
        # an identity shortcut before the full do_richcompare dispatch.
        eq_result = generic_richcompare_bool(tx, a, b, "__eq__")
        if eq_result.is_python_constant():
            if not eq_result.as_python_constant():
                if cmp_op in (operator.eq, operator.ne):
                    return ConstantVariable.create(cmp_op is operator.ne)
                return generic_richcompare(tx, a, b, op)
        elif eq_result.is_symnode_like():
            if cmp_op not in (operator.eq, operator.ne):
                # Ordering requires branching on element equality, which
                # can't be expressed as a single symbolic expression.
                # Specialize: install a guard on the equality result and
                # proceed with the concrete value.
                eq_bool = guard_if_dyn(eq_result)
                if not eq_bool:
                    return generic_richcompare(tx, a, b, op)
                continue
            if sym_eq_acc is None:
                sym_eq_acc = eq_result
            else:
                proxy = tx.output.create_proxy(
                    "call_function",
                    operator.and_,
                    (sym_eq_acc.as_proxy(), eq_result.as_proxy()),
                    {},
                )
                sym_eq_acc = SymNodeVariable.create(tx, proxy, sym_num=None)
        else:
            unimplemented(
                gb_type="list_richcompare_nonconst",
                context=f"element comparison produced {type(eq_result).__name__}",
                explanation="Cannot determine list/tuple comparison at compile time when element comparison produces a non-constant result.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

    if sym_eq_acc is not None:
        if cmp_op is operator.ne:
            proxy = tx.output.create_proxy(
                "call_function",
                operator.not_,
                (sym_eq_acc.as_proxy(),),
                {},
            )
            return SymNodeVariable.create(tx, proxy, sym_num=None)
        return sym_eq_acc

    return ConstantVariable.create(cmp_op(len(left), len(right)))


def _seq_index_or_raise(
    self: "BaseListVariable | TupleVariable | DequeVariable",
    tx: "InstructionTranslatorBase",
    args: list[VariableTracker],
    kwargs: dict[str, VariableTracker],
    not_found_msg: str,
) -> VariableTracker:
    try:
        # Speedup trace times for constant data structures
        items = [item.as_python_constant() for item in self.items]
        const_args = [arg.as_python_constant() for arg in args]
        const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        try:
            return VariableTracker.build(tx, items.index(*const_args, **const_kwargs))
        except ValueError:
            raise_observed_exception(
                ValueError, tx, args=[not_found_msg.format(const_args[0])]
            )
        except TypeError as e:
            # A non-integer start or stop; list, tuple and deque share the message.
            raise_observed_exception(TypeError, tx, args=list(e.args))
    except AsPythonConstantNotImplementedError:
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.index),
            [self] + list(args),
            {**kwargs, "not_found_msg": ConstantVariable.create(not_found_msg)},
        )


class BaseListVariable(VariableTracker):
    # CPython's ValueError text for a failed .index(); each subclass sets its own.
    _index_not_found_msg = "sequence.index(x): x not in sequence"
    # CPython's ValueError text for a failed .remove(); list never reprs the
    # value, deque does before 3.14 (see DequeVariable).
    _remove_not_found_msg = "list.remove(x): x not in list"

    @staticmethod
    def cls_for_instance(obj: object) -> type:
        return BaseListVariable.cls_for(type(obj))

    @staticmethod
    def cls_for(obj: Any) -> type:
        # Exact-type dispatch; subclasses of these types are not supported.
        return {
            iter: ListIteratorVariable,
            list: ListVariable,
            slice: SliceVariable,
            torch.Size: SizeVariable,
            tuple: TupleVariable,
            odict_values: ListVariable,
            torch.nn.ParameterList: ListVariable,
            torch.nn.ModuleList: ListVariable,
            collections.deque: DequeVariable,
        }[obj]

    _nonvar_fields = {
        "_checking_python_constant",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        items: list[VariableTracker],
        **kwargs: Any,
    ) -> None:
        if "_checking_python_constant" in kwargs:
            kwargs.pop("_checking_python_constant")
        super().__init__(**kwargs)
        if not isinstance(items, list):
            raise AssertionError(f"items must be a list, got {type(items).__name__}")
        if not all(isinstance(x, VariableTracker) for x in items):
            raise AssertionError("all items must be VariableTracker instances")
        self.items: list[VariableTracker] = items
        # re-entrancy guard for is_python_constant against self-referential lists.
        self._checking_python_constant = False

    def _as_proxy(self) -> list[Any]:
        return [x.as_proxy() for x in self.items]

    def _new_list(
        self,
        items: list[VariableTracker],
        mutation_type: MutationType | None = None,
    ) -> "BaseListVariable":
        return type(self)(items, mutation_type=mutation_type)

    def debug_repr_helper(self, prefix: str, suffix: str) -> str:
        return prefix + ", ".join(i.debug_repr() for i in self.items) + suffix

    def as_python_constant(self) -> Any:
        return self.python_type()([x.as_python_constant() for x in self.items])

    def is_python_constant(self) -> bool:
        # cyclic list is not a constant; reconstruct handles the cycle.
        if self._checking_python_constant:
            return False
        self._checking_python_constant = True
        try:
            return all(x.is_python_constant() for x in self.items)
        finally:
            self._checking_python_constant = False

    def as_proxy(self) -> Any:
        return self.python_type()(self._as_proxy())

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        if pyindex_check(maybe_get_python_type(arg)):
            index = pynumber_as_ssize_t(tx, arg).as_python_constant()
            try:
                return self.items[index]
            except IndexError:
                raise_observed_exception(
                    IndexError, tx, args=["list index out of range"]
                )
        elif pyslice_check(arg):
            index = arg.as_index_slice(tx)
            if index.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            # Slicing a list gives a new local, not sourced from self.
            mutation_type = ValueMutationNew() if self.mutation_type else None
            return self._new_list(self.items[index], mutation_type=mutation_type)
        else:
            raise_type_error(
                tx,
                f"{self.python_type_name()} indices must be integers or slices, "
                f"not {arg.python_type_name()}",
            )

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(self.items)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for lists and range objects."""
        return VariableTracker.build(tx, len(self.items))

    mp_length_impl = sq_length_impl

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L635-L652

        # TODO(dynamo-team): Replace iter_contains by a proper impl. once we
        # implement PyObject_RichCompare
        return iter_contains(self.items, item, tx)

    call_tree_map_branch = _seq_tree_map_branch
    call_tree_map_with_path_branch = _seq_tree_map_with_path_branch
    _seq_richcompare = _seq_richcompare
    _index_or_raise = _seq_index_or_raise

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # list_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/listobject.c#L3689-L3710
        return self.getitem_const(tx, key)

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # list_item: https://github.com/python/cpython/blob/62a6e898e01/Objects/listobject.c#L335-L351
        # CPython's sq_item takes Py_ssize_t (already int from generic_getitem's
        # nb_index_impl).  Unlike mp_subscript, sq_item never handles slices.
        # No negative index here: PySequence_GetItem adds the length first.
        index = key.as_python_constant()
        if not 0 <= index < len(self.items):
            raise_observed_exception(IndexError, tx, args=["list index out of range"])
        return self.items[index]

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        n = count.as_python_constant()
        try:
            new_items = self.items * n
        except (MemoryError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        # self.items is a list, so we can't go through VariableTracker.build (which would wrap in a list variable)
        mutation_type = (
            ValueMutationNew() if issubclass(self.python_type(), list) else None
        )
        return self._new_list(new_items, mutation_type=mutation_type)

    def list_index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "index", len(args), 1, 3)
        return self._index_or_raise(tx, args, kwargs, self._index_not_found_msg)

    def list_count(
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

    def list_append(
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
        return ConstantVariable.create(None)

    def list_extend(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None

        # CPython has a series of checks to optimize list.extend for different data types
        # ref: https://github.com/python/cpython/blob/0fd4fd4496c557b68477a99c1c231a5870c91daf/Objects/listobject.c#L1389-L1444
        from .dicts import ConstDictVariable
        from .sets import (
            DictKeySetVariable,
            FrozensetVariable,
            OrderedSetVariable,
            SetVariable,
        )
        from .user_defined import UserDefinedObjectVariable

        sz = len(self.items)
        iterable = args[0].realize()
        # CPython extends from a snapshot when the list extends itself.
        if istype(iterable, (ListVariable, TupleVariable)) or iterable is self:
            self.items.extend(iterable.items)
        elif not isinstance(args[0], UserDefinedObjectVariable) and isinstance(
            args[0],
            (
                ConstDictVariable,
                SetVariable,
                FrozensetVariable,
                DictKeySetVariable,
                OrderedSetVariable,
            ),
        ):
            # Like CPython, only exact dicts and sets skip __iter__; user
            # subclasses (UserDefinedDict/SetVariable) take the generic path.
            items = [item.vt for item in args[0].items]
            self.items.extend(items)
        elif isinstance(args[0], ConstantVariable):
            items = unpack_iterable(tx, args[0])
            self.items.extend(items)
        elif istype(iterable, _unpack_fast_types()):
            # Builtin iterables that Dynamo unpacks directly, without the
            # iterator and the length hint, as lazily_unpack does.
            self.items.extend(iterable.unpack_var_sequence(tx))
        else:
            # list_extend_iter_lock_held: get the iterator, ask the iterable for
            # a length hint, then run the iterator using the native append,
            # which bypasses a subclass's overridden append (e.g. immutable_list).
            # This host-side iteration has no resumable frame.
            with config.patch(nested_graph_breaks=False):
                iterator = generic_getiter(tx, iterable)
                pyobject_length_hint(tx, iterable, 8)
                while (item := pyiter_next_or_none(tx, iterator)) is not None:
                    self.list_append(tx, [item], {})

        if len(self.items) > sz:
            tx.output.side_effects.mutation(self)
        return ConstantVariable.create(None)

    def list_insert(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "insert", len(args), 2, 2)
        idx, value = args
        # The Py_ssize_t clinic converter: __index__, then the ssize_t range check.
        const_idx = pylong_as_ssize_t(tx, _pynumber_index(tx, idx))
        tx.output.side_effects.mutation(self)
        self.items.insert(const_idx, value)
        return ConstantVariable.create(None)

    def list_pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "pop", len(args), 0, 1)

        # Clinic converts the index before the body, so a bad index raises ahead
        # of the empty-list check.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/clinic/listobject.c.h#L163-L174
        idx = -1
        if args:
            idx = pylong_as_ssize_t(tx, _pynumber_index(tx, args[0]))

        if len(self.items) == 0:
            raise_observed_exception(IndexError, tx, args=["pop from empty list"])

        if idx < 0:
            idx += len(self.items)
        if not 0 <= idx < len(self.items):
            raise_observed_exception(IndexError, tx, args=["pop index out of range"])

        tx.output.side_effects.mutation(self)
        return self.items.pop(idx)

    def list_clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        tx.output.side_effects.mutation(self)
        self.items.clear()
        return ConstantVariable.create(None)

    def list_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # List copy() doesn't have args and kwargs
        items_lst: list[VariableTracker] = list(self.items)
        return self._new_list(items_lst, mutation_type=ValueMutationNew())

    def list_reverse(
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

    def list_remove(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        # list_remove deletes in place (list_ass_slice) rather than calling the
        # public pop, whose arity differs per type (deque.pop takes no index).
        idx = self._index_or_raise(tx, args, kwargs, self._remove_not_found_msg)
        tx.output.side_effects.mutation(self)
        del self.items[idx.as_python_constant()]
        return ConstantVariable.create(None)

    def list_sort(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        no_positional(tx, "sort", args)
        key_fn_var = kwargs.pop("key", ConstantVariable.create(None))
        reverse = kwargs.pop(
            "reverse", ConstantVariable.create(False)
        ).as_python_constant()
        if len(kwargs) != 0:
            raise_args_mismatch(tx, "sort", "0 kwargs", f"{len(kwargs)} kwargs")

        tx.output.side_effects.mutation(self)
        # CPython's list.sort detaches the list while sorting: reads
        # during the sort observe an empty list, items added during the
        # sort are discarded, and the mutation raises ValueError after
        # the sorted result is installed.
        saved = list(self.items)
        self.items.clear()

        from .builder import SourcelessBuilder

        class _TracedKey:
            # Compares through Dynamo so user-defined __lt__ (e.g. from
            # functools.cmp_to_key) is traced like CPython's timsort,
            # which only ever uses "<".
            def __init__(self, key: VariableTracker) -> None:
                self.key = key

            def __lt__(self, other: "_TracedKey") -> bool:
                result = SourcelessBuilder.create_internal_builtin(
                    operator.lt
                ).call_function(tx, [self.key, other.key], {})
                if not result.is_python_constant():
                    unimplemented(
                        gb_type="sort with non-constant keys",
                        context=str(self.key),
                        explanation=(
                            f"Cannot perform sort whose key comparison is not "
                            f"a compile-time constant. "
                            f"Key type: {self.key.python_type()}. "
                            f"Most notably, we cannot sort with Tensor or SymInt "
                            f"keys, but we can sort ints."
                        ),
                        hints=[
                            "Use something else as the key.",
                            *graph_break_hints.SUPPORTABLE,
                        ],
                    )
                return bool(result.as_python_constant())

        try:
            if key_fn_var.is_constant_none():
                keys = saved
            else:
                keys = [key_fn_var.call_function(tx, [x], {}) for x in saved]

            if all(k.is_python_constant() for k in keys):
                order = sorted(
                    range(len(saved)),
                    key=lambda i: keys[i].as_python_constant(),
                    reverse=reverse,
                )
            else:
                order = sorted(
                    range(len(saved)),
                    key=lambda i: _TracedKey(keys[i]),
                    reverse=reverse,
                )
            new_items = [saved[i] for i in order]
        except Exception as e:
            self.items[:] = saved
            if isinstance(e, (ObservedException, Unsupported)):
                raise
            raise_observed_exception(type(e), tx, args=list(e.args))
        modified_during_sort = bool(self.items)
        self.items[:] = new_items
        if modified_during_sort:
            raise_observed_exception(ValueError, tx, args=["list modified during sort"])
        return ConstantVariable.create(None)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/listobject.c#L3597-L3616
    tp_methods = {
        "index": Method(list_index),
        "count": Method(list_count),
    }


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
        return iter_contains(self.unpack_var_sequence(tx), item, tx)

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


class ListVariable(BaseListVariable):  # noqa: RVT001
    # PyList_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L3776
    _cpython_type = list
    # CPython 3.14 stopped including the repr of the searched value (gh-121288)
    _index_not_found_msg = (
        "list.index(x): x not in list"
        if sys.version_info >= (3, 14)
        else "{!r} is not in list"
    )

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        return self._seq_richcompare(tx, other, op, list)

    def python_type(self) -> type:
        return list

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={len(self.items)})"

    def debug_repr(self) -> str:
        return self.debug_repr_helper("[", "]")

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/listobject.c#L452-L503
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "[...]")
            items = ", ".join(tracked_repr(tx, item) for item in self.items)
        return VariableTracker.build(tx, f"[{items}]")

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # list.__new__(cls); `self` is the ListBuiltinVariable __new__ was
        # found on, `args[0]` is the actual (possibly subclassed) cls.
        # list.__new__ (PyType_GenericNew) ignores extra args *and* kwargs --
        # population happens later via __init__.
        from .builtin import ListBuiltinVariable

        if not args:
            return VariableTracker.tp_new_impl(self, tx, args, kwargs)
        if isinstance(args[0], ListBuiltinVariable):
            return ListVariable([], mutation_type=ValueMutationNew())
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], [], tx=tx
        )

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not ListVariable:
            return super().can_reconstruct(codegen, visiting=visiting)
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Only a sourceless object needs the empty-then-fill placeholder. Once
        # it has a source -- including the TempLocalSource that
        # codegen_save_tempvars assigns after materializing it -- the
        # self-reference loads from that source, and caching a throwaway here
        # would rebind every later codegen of this VT to the throwaway.
        if self._contains_self_reference() and self.source is None:
            # Self-referential list: create empty, cache, then extend
            codegen.extend_output(
                [
                    create_instruction("BUILD_LIST", arg=0),
                    create_dup_top(),
                ]
            )
            codegen.add_cache(self)

            codegen.foreach(self.items)
            codegen.extend_output(
                [
                    create_instruction("BUILD_LIST", arg=len(self.items)),
                    create_instruction("LIST_EXTEND", arg=1),
                ]
            )
        else:
            # Non-self-referential: use simple codegen
            codegen.foreach(self.items)
            codegen.append_output(create_instruction("BUILD_LIST", arg=len(self.items)))

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Include/internal/pycore_list.h#L55-L59
        return ListIteratorVariable(self.items, mutation_type=ValueMutationNew())

    def sq_inplace_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # list_inplace_repeat: https://github.com/python/cpython/blob/v3.13.13/Objects/listobject.c#L1071
        if not self.is_mutable():
            raise AssertionError(
                f"sq_inplace_repeat_impl reached an immutable {type(self).__name__}; "
                "every construction site should set mutation_type."
            )
        n = count.as_python_constant()
        try:
            new_items = self.items * n
        except (MemoryError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        self.items[:] = new_items
        return self

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # list___init___impl: clear the list, then extend with the optional
        # iterable arg.
        # https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L2966-L2986
        no_keywords(tx, "list", kwargs)
        check_positional(tx, "list", len(args), 0, 1)
        tx.output.side_effects.mutation(self)
        self.items.clear()
        if len(args) == 1:
            # list.__init__ uses the internal C-level extend, which bypasses a
            # subclass's overridden extend/append (e.g. fx immutable_list).
            ListVariable.list_extend(self, tx, args, {})
        return ConstantVariable.create(None)

    def sq_ass_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L865-L890 (list_ass_item)
        if not self.is_mutable():
            return super().sq_ass_item_impl(tx, key, value)
        # value=None signals delete (CPython NULL sentinel).
        idx = key.nb_index_impl(tx).as_python_constant()
        if not (0 <= idx < len(self.items)):
            raise_observed_exception(
                IndexError, tx, args=["list assignment index out of range"]
            )
        try:
            if value is None:
                self.items.__delitem__(idx)
            else:
                self.items[idx] = value
        except (IndexError, TypeError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        return ConstantVariable.create(None)

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L3119-L3150 (list_ass_subscript)
        if not self.is_mutable():
            return super().mp_ass_subscript_impl(tx, key, value)
        # value=None signals delete (CPython NULL sentinel).
        if pyindex_check(key.python_type()):
            i = pynumber_as_ssize_t(tx, key, IndexError).as_python_constant()
            if i < 0:
                i += len(self.items)
            # Explicit unbound dispatch
            return ListVariable.sq_ass_item_impl(
                self, tx, VariableTracker.build(tx, i), value
            )
        elif pyslice_check(key):
            # CPython runs PySlice_Unpack first, which raises ValueError on
            # step==0 before the iterable check.
            key_as_const = key.as_python_constant()
            if key_as_const.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            if value is None:
                # delete slice
                try:
                    self.items.__delitem__(key_as_const)
                except ValueError as exc:
                    raise_observed_exception(
                        ValueError,
                        tx,
                        args=list(exc.args),
                    )
                tx.output.side_effects.mutation(self)
            else:
                # assign slice
                # CPython list_ass_subscript runs PySequence_Fast on value
                # before the step==1 branch, so this message applies to all
                # slice forms.
                if not vt_is_iterable(value):
                    msg = "must assign iterable to extended slice"
                    step = key_as_const.step
                    if step in (None, 1) and _cpython_has_simple_slice_bug():
                        msg = "can only assign an iterable"
                    raise_type_error(tx, msg)

                value_unpack = unpack_iterable(tx, value)
                try:
                    self.items[key_as_const] = value_unpack
                except ValueError as exc:
                    raise_observed_exception(
                        ValueError,
                        tx,
                        args=list(exc.args),
                    )
                tx.output.side_effects.mutation(self)
        else:
            raise_type_error(
                tx,
                f"list indices must be integers or slices, not {key.python_type_name()}",
            )
        return ConstantVariable.create(None)

    def sq_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # Implements PySequence_Concat for sequences
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L725-L773 (list_concat)
        if not pylist_check(other):
            raise_type_error(
                tx,
                f"can only concatenate list (not '{other.python_type_name()}') to list",
            )

        items = self.items + unpack_iterable(tx, other)
        return ListVariable(items, mutation_type=ValueMutationNew())

    def sq_inplace_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # Implements PySequence_InPlaceConcat for sequences
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L1464-L1472
        # Uses the native extend, which bypasses a subclass's overridden extend.
        ListVariable.list_extend(self, tx, [other], {})
        return self

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from ..exc import raise_type_error

        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def list_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # list __reversed__: reverse iterator over items.
        return ListReverseIteratorVariable(  # noqa: RVT001
            source_seq=self,
            mutation_type=ValueMutationNew(),
        )

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/listobject.c#L3597-L3616
    tp_methods = {
        "__getitem__": Method.from_slot(BaseListVariable.mp_subscript_impl),
        "append": Method(BaseListVariable.list_append),
        "extend": Method(BaseListVariable.list_extend),
        "insert": Method(BaseListVariable.list_insert),
        "pop": Method(BaseListVariable.list_pop),
        "clear": Method(BaseListVariable.list_clear),
        "copy": Method(BaseListVariable.list_copy),
        "reverse": Method(BaseListVariable.list_reverse),
        "remove": Method(BaseListVariable.list_remove),
        "sort": Method(BaseListVariable.list_sort),
        "__reversed__": Method(list_reversed),
    }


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
        *VariableTracker._nonvar_fields,
    }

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
        count: VariableTracker,
    ) -> list[VariableTracker]:
        # deque_repeat: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L777
        # Items of `self * n`, already clamped to maxlen. A bounded deque keeps
        # only the last maxlen items, so repeat just enough copies to fill them
        # instead of materializing the full product -- CPython stays bounded, so
        # deque([1], maxlen=3) * 10**18 must return [1, 1, 1] rather than raise.
        n = count.as_python_constant()
        maxlen = self.maxlen.as_python_constant()
        if maxlen is None:
            try:
                return self.items * n
            except (MemoryError, OverflowError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
        if maxlen == 0 or n <= 0 or not self.items:
            return []
        reps = min(n, -(-maxlen // len(self.items)))
        return (self.items * reps)[-maxlen:]

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # deque_repeat: https://github.com/python/cpython/blob/v3.13.0/Modules/_collectionsmodule.c#L777
        return DequeVariable(
            self._repeat_items(tx, count),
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
        new_items = self._repeat_items(tx, count)
        tx.output.side_effects.mutation(self)
        self.items[:] = new_items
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

        codegen.foreach(self.items)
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
        # NOTE this is inefficient, but the alternative is to represent
        # self.items as a deque, which is a more intrusive change.
        # Use the native appendleft, bypassing a subclass's overridden appendleft.
        unpack_and_apply_fn(
            tx, args[0], lambda item: DequeVariable.appendleft(self, tx, [item], {})
        )
        self._clamp_maxlen("left")
        return ConstantVariable.create(None)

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
        # deque.__reversed__ returns a _deque_reverse_iterator that snapshots
        # the current state and detects mutation during iteration.
        return DequeReverseIteratorVariable(  # noqa: RVT001
            list(reversed(self.items)),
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
        self.state += 1
        self.maxlen = new_maxlen
        self.items.clear()
        if iterable is not None:
            # deque_init extends via the native path, bypassing a subclass's
            # overridden extend.
            DequeVariable.extend(self, tx, [iterable], {})
        return ConstantVariable.create(None)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L1886-L1904
        return DequeIteratorVariable(  # noqa: RVT001
            list(self.items),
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


class TupleVariable(VariableTracker):  # noqa: RVT001
    # PyTuple_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L846
    _cpython_type = tuple
    # CPython's ValueError text for a failed .index(): tuple (and so namedtuple
    # and torch.Size) ignores the value, while list and deque repr it.
    _index_not_found_msg = "tuple.index(x): x not in tuple"

    _nonvar_fields = {
        "_checking_python_constant",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        items: list[VariableTracker],
        **kwargs: Any,
    ) -> None:
        if "_checking_python_constant" in kwargs:
            kwargs.pop("_checking_python_constant")
        super().__init__(**kwargs)
        if not isinstance(items, list):
            raise AssertionError(f"items must be a list, got {type(items).__name__}")
        if not all(isinstance(x, VariableTracker) for x in items):
            raise AssertionError("all items must be VariableTracker instances")
        self.items: list[VariableTracker] = items
        # re-entrancy guard for is_python_constant: a tuple can hold a list
        # that holds the tuple.
        self._checking_python_constant = False

    def _new_tuple(
        self,
        items: list[VariableTracker],
        mutation_type: MutationType | None = None,
    ) -> "TupleVariable":
        return type(self)(items, mutation_type=mutation_type)

    def debug_repr_helper(self, prefix: str, suffix: str) -> str:
        return prefix + ", ".join(i.debug_repr() for i in self.items) + suffix

    def as_python_constant(self) -> Any:
        return self.python_type()([x.as_python_constant() for x in self.items])

    def is_python_constant(self) -> bool:
        if self._checking_python_constant:
            return False
        self._checking_python_constant = True
        try:
            return all(x.is_python_constant() for x in self.items)
        finally:
            self._checking_python_constant = False

    def _as_proxy(self) -> list[Any]:
        return [x.as_proxy() for x in self.items]

    def as_proxy(self) -> Any:
        return self.python_type()(self._as_proxy())

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        # tuplesubscript: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L783-L826
        # The message names the C type, not a subclass (torch.Size()[5] says
        # "tuple index out of range").
        if pyindex_check(maybe_get_python_type(arg)):
            index = pynumber_as_ssize_t(tx, arg).as_python_constant()
            try:
                return self.items[index]
            except IndexError:
                raise_observed_exception(
                    IndexError, tx, args=["tuple index out of range"]
                )
        elif pyslice_check(arg):
            index = arg.as_index_slice(tx)
            if index.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            # Slicing a tuple gives a new local, not sourced from self.
            mutation_type = ValueMutationNew() if self.mutation_type else None
            return self._new_tuple(self.items[index], mutation_type=mutation_type)
        else:
            raise_type_error(
                tx,
                f"{self.python_type_name()} indices must be integers or slices, "
                f"not {arg.python_type_name()}",
            )

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(self.items)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(tx, len(self.items))

    mp_length_impl = sq_length_impl

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # tuplecontains: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L367-L377
        # TODO(dynamo-team): Replace iter_contains by a proper impl. once we
        # implement PyObject_RichCompare
        return iter_contains(self.items, item, tx)

    call_tree_map_branch = _seq_tree_map_branch
    call_tree_map_with_path_branch = _seq_tree_map_with_path_branch

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        return self.getitem_const(tx, key)

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # tupleitem: https://github.com/python/cpython/blob/62a6e898e01/Objects/tupleobject.c#L421-L430
        # No negative index here: PySequence_GetItem adds the length first.
        index = key.as_python_constant()
        if not 0 <= index < len(self.items):
            raise_observed_exception(IndexError, tx, args=["tuple index out of range"])
        return self.items[index]

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # tuplerepeat: an exact tuple returns itself for n == 1 or when empty.
        n = count.as_python_constant()
        if pytuple_checkexact(self) and (n == 1 or not self.items):
            return self
        try:
            new_items = self.items * n
        except (MemoryError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return self._new_tuple(new_items)

    def tuple_index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "index", len(args), 1, 3)
        return _seq_index_or_raise(self, tx, args, kwargs, self._index_not_found_msg)

    def tuple_count(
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

    # https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L839-L844
    tp_methods = {
        "index": Method(tuple_index),
        "count": Method(tuple_count),
    }

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        return _seq_richcompare(self, tx, other, op, tuple)

    def python_type(self) -> type[tuple]:  # type: ignore[type-arg]
        return tuple

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={len(self.items)})"

    def debug_repr(self) -> str:
        if len(self.items) == 1:
            return self.debug_repr_helper("(", ",)")
        return self.debug_repr_helper("(", ")")

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/tupleobject.c#L226-L282
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "(...)")
            items = ", ".join(tracked_repr(tx, item) for item in self.items)
        if len(self.items) == 1:
            items += ","
        return VariableTracker.build(tx, f"({items})")

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/tupleobject.c#L1101-L1117
        # noqa: RVT001
        return TupleIteratorVariable(self.items, mutation_type=ValueMutationNew())

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # tuple.__new__(cls, iterable=()); `self` is the TupleBuiltinVariable
        # __new__ was found on, `args[0]` is the actual (possibly subclassed)
        # cls.
        if not 1 <= len(args) <= 2:
            return VariableTracker.tp_new_impl(self, tx, args, kwargs)
        # tuple_new rejects keywords only when tuple's own tp_init would run.
        cls = args[0].as_python_constant()
        if cls is tuple or cls.__init__ is tuple.__init__:
            no_keywords(tx, "tuple", kwargs)
        if cls is tuple:
            init_args = unpack_iterable(tx, args[1]) if len(args) == 2 else []
            return TupleVariable(init_args, mutation_type=ValueMutationNew())
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], args[1:], tx=tx
        )

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not TupleVariable:
            return super().can_reconstruct(codegen, visiting=visiting)
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.foreach(self.items)
        codegen.append_output(create_build_tuple(len(self.items)))

    def reconstruct_pycode(self, codegen):
        if len(self.items) == 0:
            return "()"
        else:
            return f"({', '.join([item.reconstruct_pycode(codegen) for item in self.items])},)"

    def sq_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ):
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L441-L486 (tuple_concat)
        if len(self.items) == 0 and pytuple_checkexact(other):
            return other

        if not pytuple_check(other):
            raise_type_error(
                tx,
                f"can only concatenate tuple (not '{other.python_type_name()}') to tuple",
            )

        right = unpack_iterable(tx, other)
        if not right and pytuple_checkexact(self):
            return self

        return TupleVariable(self.items + right, mutation_type=ValueMutationNew())

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # CPython tuplehash: https://github.com/python/cpython/blob/e76aa128fe/Objects/tupleobject.c#L321
        # Collect per-item hashes and feed them through tuplehash.  We wrap
        # each hash in RawHash to bypass int.__hash__'s modular reduction,
        # so tuplehash sees the original hash values — matching CPython exactly.
        from .hashable import RawHash
        from .object_protocol import generic_hash_impl

        is_fake = False
        raw_hashes = []
        for item in self.items:
            h, fake = generic_hash_impl(tx, item)
            is_fake = is_fake or fake
            raw_hashes.append(RawHash(h))
        return hash(tuple(raw_hashes)), is_fake


class ByteArrayVariable(VariableTracker):
    # PyByteArray_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
    _cpython_type = bytearray
    _index_not_found_msg = (
        "bytearray.index(x): x not in bytearray"
        if sys.version_info >= (3, 14)
        else "{!r} is not in bytearray"
    )

    _nonvar_fields = {
        "data",
        *VariableTracker._nonvar_fields,
    }

    def __init__(self, data: bytearray, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        if not isinstance(data, bytearray):
            raise AssertionError(f"data must be a bytearray, got {type(data).__name__}")
        self.data = data

    def python_type(self) -> type[bytearray]:  # type: ignore[type-arg]
        return bytearray

    def as_python_constant(self) -> bytearray:
        return bytearray(self.data)

    def as_proxy(self) -> bytearray:
        return self.data

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={len(self.data)})"

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        if pyindex_check(maybe_get_python_type(key)):
            index = pynumber_as_ssize_t(tx, key).as_python_constant()
            try:
                return ConstantVariable.create(self.data[index])
            except IndexError as e:
                raise_observed_exception(IndexError, tx, args=list(e.args))
        elif pyslice_check(key):
            index = key.as_index_slice(tx)
            if index.step == 0:
                raise_observed_exception(
                    ValueError, tx, args=["slice step cannot be zero"]
                )
            return VariableTracker.build(tx, bytearray(self.data[index]))
        else:
            raise_type_error(
                tx,
                f"bytearray indices must be integers or slices, "
                f"not {key.python_type_name()}",
            )

    def sq_item_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        index = key.as_python_constant()
        try:
            return ConstantVariable.create(self.data[index])
        except IndexError as e:
            raise_observed_exception(IndexError, tx, args=list(e.args))

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # bytearray_ass_subscript: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if self.source is not None:
            unimplemented(
                gb_type="bytearray store to an existing bytearray",
                context=f"bytearray: {self.source.name}",
                explanation="Dynamo leaves writes to bytearrays with a source "
                "to eager to preserve shared buffers and resize errors.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )

        if not self.is_mutable():
            raise AssertionError(f"bytearray store on immutable {type(self).__name__}")
        if pyindex_check(maybe_get_python_type(key)):
            index: Any = pynumber_as_ssize_t(tx, key).as_python_constant()
            if value is not None:
                value = _pynumber_index(tx, value)
        elif pyslice_check(key):
            index = key.as_index_slice(tx)
        else:
            raise_type_error(
                tx,
                f"bytearray indices must be integers or slices, "
                f"not {key.python_type_name()}",
            )
        if value is not None and not value.is_python_constant():
            unimplemented(
                gb_type="bytearray store with non-constant value",
                context=f"value: {value.python_type_name()}",
                explanation="Dynamo only traces bytearray item and slice stores "
                "whose value is known at compile time.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        new_data = bytearray(self.data)
        try:
            if value is None:
                del new_data[index]
            else:
                new_data[index] = value.as_python_constant()
        except (TypeError, ValueError, IndexError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        self.data = new_data
        return ConstantVariable.create(None)

    sq_ass_item_impl = mp_ass_subscript_impl

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(tx, len(self.data))

    mp_length_impl = sq_length_impl

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        if item.is_python_constant():
            search = item.as_python_constant()
            try:
                return ConstantVariable.create(search in self.data)
            except (TypeError, ValueError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
        return super().sq_contains_impl(tx, item)

    def sq_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # bytearray_repeat: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        n = count.as_python_constant()
        try:
            new_data = self.data * n
        except (MemoryError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return VariableTracker.build(tx, new_data)

    def sq_inplace_repeat_impl(
        self,
        tx: "InstructionTranslatorBase",
        count: VariableTracker,
    ) -> VariableTracker:
        # bytearray_irepeat: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if not self.is_mutable():
            raise AssertionError(
                f"sq_inplace_repeat_impl reached an immutable "
                f"{type(self).__name__}; every construction site should set "
                "mutation_type."
            )
        n = count.as_python_constant()
        try:
            new_data = self.data * n
        except (MemoryError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        # New buffer — do not mutate a sourced live object during tracing.
        self.data = new_data
        return self

    def _concat_operand(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> bytearray:
        if isinstance(other, ByteArrayVariable):
            return other.data
        if other.is_python_constant():
            const = other.as_python_constant()
            if isinstance(const, (bytes, bytearray)):
                return bytearray(const)
        raise_type_error(
            tx,
            f"can only concatenate bytearray (not "
            f"'{other.python_type_name()}') to bytearray",
        )

    def sq_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # bytearray_concat: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        return VariableTracker.build(tx, self.data + self._concat_operand(tx, other))

    def sq_inplace_concat_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # bytearray_iconcat: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if not self.is_mutable():
            raise AssertionError(
                f"sq_inplace_concat_impl reached an immutable "
                f"{type(self).__name__}; every construction site should set "
                "mutation_type."
            )
        other_data = self._concat_operand(tx, other)
        tx.output.side_effects.mutation(self)
        # Assign a new buffer so tracing never mutates a sourced live object.
        # Side-effect replay writes the final contents back via old[:] = new.
        self.data = self.data + other_data
        return self

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # noqa: RVT001
        return ByteArrayIteratorVariable(self, 0, mutation_type=ValueMutationNew())

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return VariableTracker.build(tx, repr(self.data))

    def tp_str_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # bytearray_str warns under -b (BytesWarning), then returns the repr.
        return python_constant_repr_impl(self, tx, str)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # bytearray_init: https://github.com/python/cpython/blob/v3.13.3/Objects/bytearrayobject.c#L749-L924
        if not all(a.is_python_constant() for a in [*args, *kwargs.values()]):
            unimplemented(
                gb_type="bytearray.__init__ with non-constant arguments",
                context=f"bytearray.__init__ {self}",
                explanation="Dynamo only models bytearray.__init__ with constant arguments.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        if not self.is_mutable():
            raise AssertionError(
                f"tp_init_impl reached an immutable {type(self).__name__}; "
                "every construction site should set mutation_type."
            )
        # Run the real bytearray_init on a copy: on error it may already have
        # cleared or partially filled the contents, and the copy captures that.
        data = bytearray(self.data)
        tx.output.side_effects.mutation(self)
        self.data = data
        try:
            data.__init__(
                *[a.as_python_constant() for a in args],
                **{k: v.as_python_constant() for k, v in kwargs.items()},
            )
        except (TypeError, ValueError, LookupError, OverflowError, MemoryError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return ConstantVariable.create(None)

    def nb_remainder_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # bytearray_mod: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if reverse:
            return ConstantVariable.create(NotImplemented)
        if other.is_python_constant():
            try:
                result = self.data % other.as_python_constant()
            except (TypeError, ValueError, ZeroDivisionError, OverflowError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
            return VariableTracker.build(tx, bytearray(result))
        return tx.inline_user_function_return(
            VariableTracker.build(tx, polyfills.operator.mod),
            [self, other],
            {},
        )

    def nb_inplace_remainder_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        if not self.is_mutable():
            raise AssertionError(
                f"nb_inplace_remainder_impl reached an immutable "
                f"{type(self).__name__}; every construction site should set "
                "mutation_type."
            )
        if not other.is_python_constant():
            return ConstantVariable.create(NotImplemented)
        try:
            result = self.data % other.as_python_constant()
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        # New buffer — do not mutate a sourced live object during tracing.
        self.data = bytearray(result)
        return self

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        from .object_protocol import python_constant_richcompare_impl

        return python_constant_richcompare_impl(self, tx, other, op)

    def bytearray_index(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "index", len(args), 1, 3)
        try:
            const_args = [arg.as_python_constant() for arg in args]
            const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
            try:
                return VariableTracker.build(
                    tx, self.data.index(*const_args, **const_kwargs)
                )
            except (TypeError, ValueError) as e:
                raise_observed_exception(type(e), tx, args=list(e.args))
        except AsPythonConstantNotImplementedError:
            # Unlike list.index, bytearray.index treats None bounds as omitted.
            bounds = list(args[1:])
            if len(bounds) == 2 and bounds[1].is_constant_none():
                bounds.pop()
            if bounds and bounds[0].is_constant_none():
                bounds[0] = ConstantVariable.create(0)
            not_found_msg = ConstantVariable.create(self._index_not_found_msg)
            return tx.inline_user_function_return(
                VariableTracker.build(tx, polyfills.index),
                [self, args[0], *bounds],
                {**kwargs, "not_found_msg": not_found_msg},
            )

    def bytearray_rindex(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        check_positional(tx, "rindex", len(args), 1, 3)
        try:
            const_args = [arg.as_python_constant() for arg in args]
            const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        except AsPythonConstantNotImplementedError:
            return None

        try:
            return VariableTracker.build(
                tx, self.data.rindex(*const_args, **const_kwargs)
            )
        except (TypeError, ValueError) as e:
            raise_observed_exception(
                type(e),
                tx,
                args=list(e.args),
            )

    def _bytearray_search(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # Shared by bytearray.count/find/rfind/startswith/endswith. These are C
        # method descriptors without a code object; inlining them raises an
        # internal AttributeError instead of a graph break. Decline so dispatch
        # falls through to unimplemented(), the same fallback
        # bytearray_hex/bytearray_decode use below. Keyword arguments are
        # already rejected by MethodFlags before the handler runs, so only the
        # positional count needs checking here.
        check_positional(tx, name, len(args), 1, 3)
        try:
            const_args = [arg.as_python_constant() for arg in args]
        except AsPythonConstantNotImplementedError:
            return None
        try:
            result = getattr(self.data, name)(*const_args)
        except (TypeError, ValueError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return VariableTracker.build(tx, result)

    def bytearray_count(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_search(tx, "count", args, kwargs)

    @staticmethod
    def _is_plain_constant_arg(arg: VariableTracker) -> bool:
        # Not UserDefinedConstantVariable: an int, float or str subclass may
        # define __buffer__, which must not run at trace time.
        arg = arg.realize()
        if isinstance(arg, ByteArrayVariable) or ConstantVariable.is_constant_vt(arg):
            return True
        if istype(arg, (ListVariable, TupleVariable)):
            return all(ByteArrayVariable._is_plain_constant_arg(i) for i in arg.items)
        return False

    def _bytearray_constant_method(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        method: str,
    ) -> VariableTracker | None:
        if not all(map(self._is_plain_constant_arg, [*args, *kwargs.values()])):
            return None
        try:
            const_args = [arg.as_python_constant() for arg in args]
            const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        except AsPythonConstantNotImplementedError:
            return None
        try:
            return VariableTracker.build(
                tx, getattr(self.data, method)(*const_args, **const_kwargs)
            )
        except (MemoryError, OverflowError, TypeError, ValueError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))

    def bytearray_split(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "split")

    def bytearray_rsplit(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "rsplit")

    def bytearray_splitlines(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "splitlines")

    def bytearray_partition(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "partition")

    def bytearray_rpartition(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "rpartition")

    def bytearray_find(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_search(tx, "find", args, kwargs)

    def bytearray_rfind(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_search(tx, "rfind", args, kwargs)

    def bytearray_startswith(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_search(tx, "startswith", args, kwargs)

    def bytearray_endswith(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_search(tx, "endswith", args, kwargs)

    def bytearray_hex(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        try:
            const_args = [arg.as_python_constant() for arg in args]
            const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        except AsPythonConstantNotImplementedError:
            return None
        try:
            result = self.data.hex(*const_args, **const_kwargs)
        except (OverflowError, TypeError, ValueError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return ConstantVariable.create(result)

    def bytearray_decode(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        try:
            const_args = [arg.as_python_constant() for arg in args]
            const_kwargs = {k: v.as_python_constant() for k, v in kwargs.items()}
        except AsPythonConstantNotImplementedError:
            return None
        try:
            result = self.data.decode(*const_args, **const_kwargs)
        except (LookupError, TypeError, UnicodeError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return ConstantVariable.create(result)

    def _bytearray_inplace_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        *args: Any,
    ) -> VariableTracker:
        # Shared by append, remove, clear and reverse. Takes unwrapped Python
        # values, not VariableTrackers.
        new_data = bytearray(self.data)
        try:
            getattr(new_data, name)(*args)
        except ValueError as e:
            raise_observed_exception(ValueError, tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        # New buffer: do not mutate a sourced live object during tracing.
        self.data = new_data
        return ConstantVariable.create(None)

    def _existing_bytearray_method(self, name: str, source_name: str) -> NoReturn:
        unimplemented(
            gb_type="bytearray method on an existing bytearray",
            context=f"bytearray.{name}(): {source_name}",
            explanation="Dynamo leaves reverse() and copy() on bytearrays with a "
            "source to eager: the buffer may be shared with a tensor "
            "(torch.frombuffer), so the bytes seen during tracing can be stale.",
            hints=[*graph_break_hints.SUPPORTABLE],
        )

    def _bytearray_byte_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # Shared by bytearray.append/remove: both take one byte through
        # _PyNumber_Index and raise ValueError for a bad or missing byte.
        if not self.is_mutable():
            return None
        item = _pynumber_index(tx, args[0])
        if not item.is_python_constant():
            return None
        return self._bytearray_inplace_method(tx, name, item.as_python_constant())

    def bytearray_append(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_append_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        return self._bytearray_byte_method(tx, "append", args, kwargs)

    def bytearray_extend(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_extend: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if not self.is_mutable():
            return None
        iterable = args[0]
        # Only literal constants take the fast path: iterator variables are also
        # python constants, but reading one returns a copy and would leave the
        # traced iterator unconsumed.
        if isinstance(iterable, ConstantVariable):
            values = iterable.as_python_constant()
        elif not isinstance(iterable, ByteArrayVariable) and issubclass(
            maybe_get_python_type(iterable), (bytes, bytearray)
        ):
            # CPython reads a buffer before it considers __iter__, so a bytes
            # or bytearray subclass that overrides __iter__ is still extended
            # from its buffer. Raw-buffer access is not modeled here: decline.
            return None
        elif vt_is_iterable(iterable):
            values = []
            iterator = generic_getiter(tx, iterable)
            # CPython asks the argument for a length hint (default 32) once it
            # has the iterator and before it reads any item.
            pyobject_length_hint(tx, iterable, 32)
            # One item at a time, like CPython: a bad byte must leave the rest
            # of the iterator unread, and __index__ may grow the iterable.
            while (item := pyiter_next_or_none(tx, iterator)) is not None:
                item = _pynumber_index(tx, item)
                if not item.is_python_constant():
                    return None
                value = item.as_python_constant()
                if not 0 <= value < 256:
                    raise_observed_exception(
                        ValueError, tx, args=["byte must be in range(0, 256)"]
                    )
                values.append(value)
        else:
            raise_type_error(
                tx, f"can't extend bytearray with {iterable.python_type_name()}"
            )
        new_data = bytearray(self.data)
        try:
            new_data.extend(values)
        except (TypeError, ValueError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        self.data = new_data
        return ConstantVariable.create(None)

    def bytearray_insert(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_insert_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if not self.is_mutable():
            return None
        check_positional(tx, "insert", len(args), 2, 2)
        index = pylong_as_ssize_t(tx, _pynumber_index(tx, args[0]))
        item = _pynumber_index(tx, args[1])
        if not item.is_python_constant():
            return None
        new_data = bytearray(self.data)
        try:
            new_data.insert(index, item.as_python_constant())
        except ValueError as e:
            raise_observed_exception(ValueError, tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        # New buffer: do not mutate a sourced live object during tracing.
        self.data = new_data
        return ConstantVariable.create(None)

    def bytearray_pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_pop_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        if not self.is_mutable():
            return None
        check_positional(tx, "pop", len(args), 0, 1)
        index = -1
        if args:
            index = pylong_as_ssize_t(tx, _pynumber_index(tx, args[0]))
        new_data = bytearray(self.data)
        try:
            result = new_data.pop(index)
        except IndexError as e:
            raise_observed_exception(IndexError, tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        self.data = new_data
        return ConstantVariable.create(result)

    def bytearray_remove(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_remove_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        # An unbound call on a bytearray subclass, bytearray.remove(sub, x),
        # reaches here with a UserDefinedObjectVariable, which has no data:
        # decline so it runs in eager.
        if not isinstance(self, ByteArrayVariable):
            return None
        return self._bytearray_byte_method(tx, "remove", args, kwargs)

    def bytearray_clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_clear_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        # Unbound subclass call: see bytearray_remove.
        if not isinstance(self, ByteArrayVariable) or not self.is_mutable():
            return None
        return self._bytearray_inplace_method(tx, "clear")

    def bytearray_reverse(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_reverse_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        # Unbound subclass call: see bytearray_remove.
        if not isinstance(self, ByteArrayVariable) or not self.is_mutable():
            return None
        # Reversing keeps the size, so it is legal while the buffer is shared
        # (torch.frombuffer, memoryview). Like item stores, leave an existing
        # bytearray to eager so that the graph does not read stale bytes.
        if self.source is not None:
            self._existing_bytearray_method("reverse", self.source.name)
        return self._bytearray_inplace_method(tx, "reverse")

    def bytearray_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # bytearray_copy_impl: https://github.com/python/cpython/blob/v3.13.0/Objects/bytearrayobject.c
        # Unbound subclass call: see bytearray_remove.
        if not isinstance(self, ByteArrayVariable):
            return None
        # A graph op can write an existing bytearray through a shared buffer
        # (torch.frombuffer), so copying its trace-time bytes may return stale
        # data. Leave an existing bytearray to eager, as reverse does.
        if self.source is not None:
            self._existing_bytearray_method("copy", self.source.name)
        # METH_NOARGS: Method.__call__ enforces arity, as for list_copy.
        return VariableTracker.build(tx, bytearray(self.data))

    def bytearray_join(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # stringlib_bytes_join: https://github.com/python/cpython/blob/v3.13.0/Objects/stringlib/join.h
        iterable = args[0].realize()
        if istype(iterable, (ListVariable, TupleVariable)):
            items = iterable.items
        else:
            try:
                iterable = generic_getiter(tx, iterable)
            except ObservedTypeError:
                handle_observed_exception(tx)
                raise_type_error(tx, "can only join an iterable")
            items = unpack_iterable(tx, iterable)

        parts = []
        for item in items:
            item = item.realize()
            if isinstance(item, ByteArrayVariable):
                parts.append(item.data)
            elif ConstantVariable.is_constant_vt(item):
                # Not UserDefinedConstantVariable: a str or int subclass may
                # define __buffer__, which must not run at trace time.
                parts.append(item.as_python_constant())
            else:
                unimplemented(
                    gb_type="bytearray.join() with unsupported item type",
                    context=f"bytearray.join() item: {item}",
                    explanation="Dynamo only supports joining bytes and bytearray "
                    f"items, got {item.python_type_name()}.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )
        try:
            return VariableTracker.build(tx, self.data.join(parts))
        except TypeError as e:
            raise_observed_exception(TypeError, tx, args=list(e.args))

    def _bytearray_case_method(
        self,
        tx: "InstructionTranslatorBase",
        method_name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # upper(), lower(), title(), capitalize() and swapcase() are
        # METH_NOARGS: Method.__call__ enforces arity before this handler
        # runs, so args/kwargs are always empty here (same no-arg pattern as
        # list_copy).
        result = getattr(self.data, method_name)()
        return VariableTracker.build(tx, result)

    def bytearray_upper(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "upper", args, kwargs)

    def bytearray_lower(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "lower", args, kwargs)

    def bytearray_title(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "title", args, kwargs)

    def bytearray_capitalize(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "capitalize", args, kwargs)

    def bytearray_swapcase(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "swapcase", args, kwargs)

    def bytearray_replace(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "replace")

    def bytearray_removeprefix(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "removeprefix")

    def bytearray_removesuffix(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "removesuffix")

    def bytearray_translate(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "translate")

    def bytearray_center(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "center")

    def bytearray_ljust(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "ljust")

    def bytearray_rjust(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "rjust")

    def bytearray_strip(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "strip")

    def bytearray_lstrip(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "lstrip")

    def bytearray_rstrip(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "rstrip")

    def bytearray_reduce(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "__reduce__")

    def bytearray_zfill(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "zfill")

    def bytearray_expandtabs(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_constant_method(tx, args, kwargs, "expandtabs")

    def bytearray_isalnum(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        # The is*() predicates are METH_NOARGS like upper()/lower()/title(),
        # so they share _bytearray_case_method, which calls the real method
        # on the tracked contents and returns the resulting bool.
        return self._bytearray_case_method(tx, "isalnum", args, kwargs)

    def bytearray_isalpha(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "isalpha", args, kwargs)

    def bytearray_isascii(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "isascii", args, kwargs)

    def bytearray_isdigit(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "isdigit", args, kwargs)

    def bytearray_islower(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "islower", args, kwargs)

    def bytearray_isspace(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "isspace", args, kwargs)

    def bytearray_istitle(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "istitle", args, kwargs)

    def bytearray_isupper(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        return self._bytearray_case_method(tx, "isupper", args, kwargs)

    tp_methods = {
        "__reduce__": Method(bytearray_reduce),
        "index": Method(bytearray_index),
        "rindex": Method(bytearray_rindex),
        "count": Method(bytearray_count),
        "split": Method(bytearray_split),
        "rsplit": Method(bytearray_rsplit),
        "find": Method(bytearray_find),
        "rfind": Method(bytearray_rfind),
        "startswith": Method(bytearray_startswith),
        "endswith": Method(bytearray_endswith),
        "splitlines": Method(bytearray_splitlines),
        "partition": Method(bytearray_partition),
        "rpartition": Method(bytearray_rpartition),
        "hex": Method(bytearray_hex),
        "decode": Method(bytearray_decode),
        "append": Method(bytearray_append),
        "extend": Method(bytearray_extend),
        "insert": Method(bytearray_insert),
        "pop": Method(bytearray_pop),
        "remove": Method(bytearray_remove),
        "clear": Method(bytearray_clear),
        "reverse": Method(bytearray_reverse),
        "copy": Method(bytearray_copy),
        "join": Method(bytearray_join),
        "upper": Method(bytearray_upper),
        "lower": Method(bytearray_lower),
        "title": Method(bytearray_title),
        "capitalize": Method(bytearray_capitalize),
        "swapcase": Method(bytearray_swapcase),
        "replace": Method(bytearray_replace),
        "removeprefix": Method(bytearray_removeprefix),
        "removesuffix": Method(bytearray_removesuffix),
        "translate": Method(bytearray_translate),
        "center": Method(bytearray_center),
        "ljust": Method(bytearray_ljust),
        "rjust": Method(bytearray_rjust),
        "strip": Method(bytearray_strip),
        "lstrip": Method(bytearray_lstrip),
        "rstrip": Method(bytearray_rstrip),
        "zfill": Method(bytearray_zfill),
        "expandtabs": Method(bytearray_expandtabs),
        "isalnum": Method(bytearray_isalnum),
        "isalpha": Method(bytearray_isalpha),
        "isascii": Method(bytearray_isascii),
        "isdigit": Method(bytearray_isdigit),
        "islower": Method(bytearray_islower),
        "isspace": Method(bytearray_isspace),
        "istitle": Method(bytearray_istitle),
        "isupper": Method(bytearray_isupper),
    }

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is ByteArrayVariable and type(self.data) is bytearray:
            return ReconstructionStatus.PROVEN
        return ReconstructionStatus.UNKNOWN

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "bytearray"))
        codegen.append_output(codegen.create_load_const(bytes(self.data)))
        codegen.extend_output(create_call_function(1, False))

    def reconstruct_pycode(self, codegen: "PyCodegen") -> str:
        return f"bytearray({bytes(self.data)!r})"

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        raise_type_error(tx, "unhashable type: 'bytearray'")


class SizeVariable(TupleVariable):  # noqa: RVT001
    """torch.Size(...)"""

    _cpython_type = torch.Size

    _nonvar_fields = {
        "proxy",
        *TupleVariable._nonvar_fields,
    }

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # torch.Size items may be TensorVariables wrapping scalar tensors with
        # known constant values. Extract the actual int values so the hash
        # matches eager torch.Size hashing.
        from .tensor import TensorVariable

        int_items: list[int] = []
        for item in self.items:
            if item.is_python_constant():
                int_items.append(item.as_python_constant())
                continue
            if isinstance(item, TensorVariable):
                proxy = getattr(item, "proxy", None)
                node = getattr(proxy, "node", None)
                meta = getattr(node, "meta", None) if node is not None else None
                example_value = (
                    meta.get("example_value") if isinstance(meta, dict) else None
                )
                constant = maybe_get_fake_constant(example_value)
                if isinstance(constant, torch.Tensor) and constant.numel() == 1:
                    int_items.append(int(constant.item()))
                    continue
            # Can't extract a concrete int — fall back to TupleVariable
            return super().tp_hash_impl(tx)
        return hash(torch.Size(int_items)), False

    def __init__(
        self,
        items: list[VariableTracker],
        proxy: torch.fx.Proxy | None = None,
        **kwargs: Any,
    ) -> None:
        self.proxy = proxy
        super().__init__(items, **kwargs)

    def debug_repr(self) -> str:
        return self.debug_repr_helper("torch.Size([", "])")

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        items = ", ".join(tracked_repr(tx, item) for item in self.items)
        return VariableTracker.build(tx, f"torch.Size([{items}])")

    def python_type(self) -> type:
        return torch.Size

    def as_proxy(self) -> Any:
        if self.proxy is not None:
            return self.proxy

        # torch.Size needs special handling.  Normally, we pun a list-like
        # container to directly contain Proxy/Node objects from FX, and FX
        # knows to look inside containers (via map_aggregate).  But torch.Size
        # is weird; although it subclasses from tuple, it doesn't allow
        # members which aren't int-like (rejecting Proxy and Node).  This
        # means we can't use the normal representation trick
        # torch.Size([proxy0, proxy1]).  I looked into seeing if I could
        # relax torch.Size in PyTorch proper, but if torch.Size constructor
        # sees a type that it doesn't recognize, it will try to call
        # __index__() on it, so there is no BC way to actually change this
        # behavior (though it occurs to me that I could have just added a
        # YOLO no checking alternate constructor.)
        #
        # To work around this problem, I represent a torch.Size proxy as
        # a straight up proxy, that would have been constructed by taking
        # the constituent proxies as arguments.  This trick can be generally
        # used for any construct that we need a proxy for but we can't
        # directly represent as an aggregate; I don't see very many examples
        # of this in torchdynamo though!

        # Look for a proxy.  If there are none, do the legacy behavior
        tracer = None
        proxies = self._as_proxy()
        for proxy in proxies:
            if isinstance(proxy, torch.fx.Proxy):
                tracer = proxy.tracer
                break

        if tracer is None:
            return torch.Size(proxies)

        proxy = tracer.create_proxy("call_function", torch.Size, (proxies,), {})
        set_example_value(
            proxy.node,
            torch.Size(
                [
                    p.node.meta["example_value"] if not isinstance(p, int) else p
                    for p in proxies
                ]
            ),
        )
        return proxy

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not SizeVariable:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(lambda: codegen.load_import_from("torch", "Size"))
        codegen.foreach(self.items)
        build_torch_size = [
            create_build_tuple(len(self.items)),
        ] + create_call_function(1, False)
        codegen.extend_output(build_torch_size)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(self.items)

    def numel(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder
        from .tensor import SymNodeVariable

        const_result = 1
        # pyrefly: ignore [implicit-any]
        sym_sizes = []

        for v in self.items:
            if v.is_python_constant():
                const_result *= v.as_python_constant()
            else:
                if not isinstance(v, SymNodeVariable):
                    raise AssertionError(
                        f"expected SymNodeVariable, got {type(v).__name__}"
                    )
                # Delay proxy calls  until we know it will be necessary
                sym_sizes.append(v)

        result = VariableTracker.build(tx, const_result)
        if sym_sizes and const_result == 1:
            # Skip multiplying by 1
            result, *sym_sizes = sym_sizes

        if not sym_sizes or const_result == 0:
            return result

        mul = SourcelessBuilder.create(tx, operator.mul)
        for v in sym_sizes:
            result = mul.call_function(tx, [result, v], {})
        return result

    tp_methods = {
        "numel": Method(numel),
    }

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # tuple_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/tupleobject.c#L877-L930
        try:
            key_type = key.python_type()
        except NotImplementedError:
            key_type = None
        if key_type not in (int, bool, slice):
            if key_type is not None and not type_implements_nb_index(key_type):
                raise_observed_exception(
                    TypeError,
                    tx,
                    args=[
                        f"tuple indices must be integers or slices, not {key.python_type_name()}"
                    ],
                )
            key = pynumber_as_ssize_t(tx, key, IndexError)
        return self.get_item_dyn(tx, key)

    def get_item_dyn(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        from .tensor import SymNodeVariable, TensorVariable

        if isinstance(arg, SymNodeVariable):
            index = arg.sym_num
        elif isinstance(arg, TensorVariable):
            value = get_fake_value(arg.as_proxy().node, tx)
            constant = maybe_get_fake_constant(value)
            if constant is None or constant.numel() != 1:
                unimplemented(
                    gb_type="Indexing torch.Size with non-scalar tensor",
                    context=f"get_item_dyn {self} {arg}",
                    explanation=(
                        "Attempted to index torch.Size with a tensor that is not a scalar constant."
                    ),
                    hints=[*graph_break_hints.USER_ERROR],
                )
            index = constant.item()
        else:
            index = arg.as_python_constant()

        if isinstance(index, slice):
            return SizeVariable(self.items[index])
        else:
            if not isinstance(index, (int, torch.SymInt)):
                raise AssertionError(
                    f"index must be int or SymInt, got {type(index).__name__}"
                )
            try:
                return self.items[index]
            except IndexError:
                msg = "tuple index out of range"
                raise_observed_exception(IndexError, tx, args=[msg])

    def sq_concat_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        """
        Implements torch.Size concatenation via sq_concat protocol.
        torch.Size accepts concatenation with any tuple-like object.
        Ref: torch/csrc/Size.cpp::THPSize_concat
        """
        if not pytuple_check(other):
            raise_type_error(
                tx,
                f"can only concatenate tuple (not '{other.python_type_name()}') to torch.Size",
            )
        # Size nb_add uses sq_concat. We do the opposite here because of the reverse keyword
        return self.nb_add_impl(tx, other)

    def nb_add_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # NOTE: The python interpreter tries, in order:
        #    1. right.nb_add(left, right)  (only if right is a subclass of left)
        #    2. left.nb_add(left, right)
        #    3. right.nb_add(left, right)
        #    4. left.sq_concat(right)
        #  Hence, to support tuple + size -> size, we need to implement nb_add
        if not pytuple_check(other):
            return ConstantVariable.create(NotImplemented)
        self_, other_ = (other, self) if reverse else (self, other)
        a, b = unpack_iterable(tx, self_), unpack_iterable(tx, other_)
        return SizeVariable(list(a) + list(b), mutation_type=ValueMutationNew())


class SliceVariable(VariableTracker):  # noqa: RVT001
    # PySlice_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/sliceobject.c#L689
    _cpython_type = slice

    def __init__(
        self,
        items: list[VariableTracker],
        tx: Optional["InstructionTranslatorBase"] = None,
        **kwargs: Any,
    ) -> None:
        items_to_map = items
        start, stop, step = [variables.ConstantVariable.create(None)] * 3

        if len(items_to_map) == 1:
            (stop,) = items_to_map
        elif len(items_to_map) == 2:
            start, stop = items_to_map
        elif len(items_to_map) == 3:
            start, stop, step = items_to_map
        else:
            raise AssertionError

        # Convert TensorVariable to SymIntVariable by calling .item()
        # This decomposes a[:t] to u=t.item(); a[:u] at the dynamo level
        if start.is_tensor():
            if tx is None:
                raise AssertionError(
                    "tx is required when slice indices are TensorVariables"
                )
            start = start.call_method(tx, "item", [], {})
        if stop.is_tensor():
            if tx is None:
                raise AssertionError(
                    "tx is required when slice indices are TensorVariables"
                )
            stop = stop.call_method(tx, "item", [], {})
        if step.is_tensor():
            if tx is None:
                raise AssertionError(
                    "tx is required when slice indices are TensorVariables"
                )
            step = step.call_method(tx, "item", [], {})

        self.items = (start, stop, step)

        super().__init__(**kwargs)

    def debug_repr(self) -> str:
        return "slice(" + ", ".join(i.debug_repr() for i in self.items) + ")"

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # slice_repr: https://github.com/python/cpython/blob/v3.13.3/Objects/sliceobject.c#L344-L348
        start, stop, step = (tracked_repr(tx, item) for item in self.items)
        return VariableTracker.build(tx, f"slice({start}, {stop}, {step})")

    def as_proxy(self) -> slice:
        return slice(*[x.as_proxy() for x in self.items])

    def python_type(self) -> type:
        return slice

    def as_python_constant(self) -> slice:
        return slice(*[guard_if_dyn(x) for x in self.items])

    def is_python_constant(self) -> bool:
        return all(x.is_python_constant() for x in self.items)

    def get_real_python_backed_value(self) -> object:
        if not self.is_python_constant():
            return NO_SUCH_SUBOBJ
        return self.as_python_constant()

    def as_index_slice(self, tx: "InstructionTranslatorBase") -> slice:
        # PySlice_Unpack -> evaluate_slice_index: each non-None member is
        # coerced through __index__ (nb_index), so user objects with an
        # __index__ method are valid slice bounds.
        # https://github.com/python/cpython/blob/62a6e898e01/Objects/sliceobject.c#L196-L242
        members = []
        for member in self.items:
            if isinstance(member, ConstantVariable) and member.value is None:
                members.append(None)
                continue
            if not pyindex_check(maybe_get_python_type(member)):
                if sys.version_info >= (3, 15):
                    msg = "slice indices must be integers or have an __index__ method"
                else:
                    msg = "slice indices must be integers or None or have an __index__ method"
                raise_type_error(tx, msg)
            members.append(_pynumber_index(tx, member).as_python_constant())
        return slice(*members)

    def is_hashable(self) -> bool:
        # Slices became hashable in Python 3.12 (CPython slicehash).
        return sys.version_info >= (3, 12)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        if sys.version_info < (3, 12):
            raise_type_error(tx, "unhashable type: 'slice'")
        # CPython slicehash: https://github.com/python/cpython/blob/e76aa128fe/Objects/sliceobject.c#L667
        s = self.as_python_constant()
        try:
            h = hash(s)
        except TypeError as e:
            raise_observed_exception(TypeError, tx, args=[str(e)])
        return h, False

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """slice_richcompare: delegates all 6 ops to (start, stop, step) tuple comparison.

        https://github.com/python/cpython/blob/e76aa128fe/Objects/sliceobject.c#L667-L686
        """
        from .object_protocol import generic_richcompare

        if not isinstance(other, SliceVariable):
            return ConstantVariable.create(NotImplemented)
        self_tuple = TupleVariable(list(self.items))
        other_tuple = TupleVariable(list(other.items))
        return generic_richcompare(tx, self_tuple, other_tuple, op)

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not SliceVariable:
            return ReconstructionStatus.UNKNOWN
        return codegen.can_reconstruct_values(self.items, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.foreach(self.items)
        codegen.append_output(create_instruction("BUILD_SLICE", arg=len(self.items)))

    # slice_members: start/stop/step are Py_READONLY _Py_T_OBJECT members.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/sliceobject.c (slice_members)
    tp_members = {
        "start": Member(lambda s, _: s.items[0], readonly_setter),
        "stop": Member(lambda s, _: s.items[1], readonly_setter),
        "step": Member(lambda s, _: s.items[2], readonly_setter),
    }

    def indices(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        length_var = pynumber_index(tx, args[0])
        length = length_var.as_python_constant()
        items: list[int | None] = []
        for item in self.items:
            if item.is_constant_none():
                items.append(None)
            else:
                idx_var = pynumber_index(tx, item)
                items.append(idx_var.as_python_constant())

        try:
            result = slice(*items).indices(length)
        except (ValueError, TypeError) as e:
            raise_observed_exception(type(e), tx, args=list(e.args))
        return VariableTracker.build(tx, result)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/sliceobject.c#L564-L570
    tp_methods = {"indices": Method(indices)}


class BaseListIteratorVariable(IteratorVariable):
    # In CPython list_iterator, tuple_iterator, _deque_iterator, and
    # _deque_reverse_iterator are siblings, not subclasses of one another, so
    # the concrete VTs share this base rather than each other.

    _nonvar_fields = {
        "index",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self, items: list[VariableTracker], index: int = 0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        if not isinstance(items, list):
            raise AssertionError(f"items must be a list, got {type(items).__name__}")
        # Removing this check as it slows things down too much
        # https://github.com/pytorch/pytorch/pull/87533#issuecomment-1287574492

        # assert all(isinstance(x, VariableTracker) for x in items)
        self.items = items
        self.index = index
        self.is_exhausted = False

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(length={len(self.items)}, index={repr(self.index)})"

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/6280bb547840b609feedb78887c6491af75548e8/Objects/listobject.c#L4110-L4133
        if not self.is_mutable():
            raise AssertionError("list iterator must be mutable to iterate")
        old_index = self.index
        if old_index >= len(self.items) or self.is_exhausted:
            self.is_exhausted = True
            raise_observed_exception(StopIteration, tx)

        tx.output.side_effects.mutation(self)
        self.index += 1
        return self.items[old_index]

    def python_type(self) -> type:
        return type(iter([]))

    def as_python_constant(self) -> Any:
        if self.index > 0:
            raise NotImplementedError
        return iter([x.as_python_constant() for x in self.items])

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        if self.is_exhausted or self.index >= len(self.items):
            self.is_exhausted = True
            return []
        if not self.is_mutable():
            raise AssertionError("list iterator must be mutable to iterate")
        tx.output.side_effects.mutation(self)
        self.is_exhausted = True
        res = list(self.items[self.index :])
        self.index = len(self.items)
        return res

    def length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # listiter_len/tupleiter_len: items left, floored at 0; an exhausted
        # iterator permanently reports 0.
        # ref: https://github.com/python/cpython/blob/v3.13.3/Objects/listobject.c#L4100-L4108
        #
        # A forward iterator aliases the source list and so sees its mutations.
        # `list_reversed` copies the items instead, so a shrink of the source
        # below the current index is not reflected here.
        if self.is_exhausted:
            return ConstantVariable.create(0)
        return ConstantVariable.create(max(len(self.items) - self.index, 0))

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # starting in 3.15 GET_ITER creates virtual iterators (see https://github.com/python/cpython/issues/145668), so use builtin iter instead
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "iter"))
        if not self.is_exhausted:
            remaining_items = self.items[self.index :]
        else:
            # pyrefly: ignore [implicit-any]
            remaining_items = []
        codegen.foreach(remaining_items)
        codegen.append_output(create_build_tuple(len(remaining_items)))
        codegen.extend_output(create_call_function(1, False))

    tp_methods = {"__length_hint__": Method(length_hint)}


class ListIteratorVariable(BaseListIteratorVariable):  # noqa: RVT001
    # PyListIter_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L3842
    _cpython_type = type(iter([]))


class TupleIteratorVariable(BaseListIteratorVariable):
    # PyTupleIter_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/tupleobject.c#L1067
    _cpython_type = type(iter(()))

    def python_type(self) -> type:
        return type(iter(()))

    def as_python_constant(self) -> Any:
        if self.index > 0:
            raise NotImplementedError
        return iter(tuple(x.as_python_constant() for x in self.items))


class ByteArrayIteratorVariable(IteratorVariable):
    _cpython_type = type(iter(bytearray()))

    _nonvar_fields = {
        "parent",
        "index",
        "is_exhausted",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        parent: ByteArrayVariable,
        index: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.parent = parent
        self.index = index
        self.is_exhausted = False

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(length={len(self.parent.data)}, "
            f"index={repr(self.index)})"
        )

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if not self.is_mutable():
            raise AssertionError("bytearray iterator must be mutable to iterate")
        if self.is_exhausted:
            raise_observed_exception(StopIteration, tx)
        data = self.parent.data
        if self.index >= len(data):
            self.is_exhausted = True
            raise_observed_exception(StopIteration, tx)

        tx.output.side_effects.mutation(self)
        value = ConstantVariable.create(data[self.index])
        self.index += 1
        return value

    def length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.is_exhausted:
            return ConstantVariable.create(0)
        return ConstantVariable.create(max(len(self.parent.data) - self.index, 0))

    def reduce(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.is_exhausted:
            return VariableTracker.build(tx, (iter, ((),)))
        # Preserve the parent reference so restored iterators see later mutations.
        return TupleVariable(
            [
                VariableTracker.build(tx, iter),
                TupleVariable([self.parent]),
                ConstantVariable.create(self.index),
            ]
        )

    tp_methods = {
        "__length_hint__": Method(length_hint),
        "__reduce__": Method(reduce),
    }

    def python_type(self) -> type:
        return type(iter(bytearray()))

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # Match ListIteratorVariable: rebuild from remaining items so iterator
        # position survives graph breaks (iter(parent) would restart at index 0).
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "iter"))
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "bytearray"))
        data = self.parent.data
        if self.is_exhausted or self.index >= len(data):
            remaining = b""
        else:
            remaining = bytes(data[self.index :])
        codegen(ConstantVariable.create(remaining))
        codegen.extend_output(create_call_function(1, False))  # bytearray(remaining)
        codegen.extend_output(create_call_function(1, False))  # iter(result)


class DequeIteratorVariable(BaseListIteratorVariable):
    _cpython_type = type(iter(collections.deque()))

    _nonvar_fields = {
        "saved_state",
        *BaseListIteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        items: list[VariableTracker],
        source_deque: "DequeVariable",
        saved_state: int,
        index: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(items, index=index, **kwargs)
        self.source_deque = source_deque
        self.saved_state = saved_state

    def _check_mutation(self, tx: "InstructionTranslatorBase") -> None:
        if self.source_deque.state != self.saved_state:
            # dequeiter_next zeroes the counter before raising, so
            # __length_hint__ reports 0 afterwards.
            # ref: https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L1936-L1941
            self.is_exhausted = True
            raise_observed_exception(
                RuntimeError, tx, args=["deque mutated during iteration"]
            )

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_mutation(tx)
        return super().tp_iternext_impl(tx)

    def python_type(self) -> type:
        return type(iter(collections.deque()))


class DequeReverseIteratorVariable(BaseListIteratorVariable):
    # Sibling of DequeIteratorVariable. Mutation snapshot is copied, not
    # inherited, so isinstance(..., DequeIteratorVariable) stays false.
    _cpython_type = type(reversed(collections.deque()))

    _nonvar_fields = {
        "saved_state",
        *BaseListIteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        items: list[VariableTracker],
        source_deque: "DequeVariable",
        saved_state: int,
        index: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(items, index=index, **kwargs)
        self.source_deque = source_deque
        self.saved_state = saved_state

    def _check_mutation(self, tx: "InstructionTranslatorBase") -> None:
        if self.source_deque.state != self.saved_state:
            # dequereviter_next zeroes the counter before raising, so
            # __length_hint__ reports 0 afterwards.
            # ref: https://github.com/python/cpython/blob/v3.13.3/Modules/_collectionsmodule.c#L2085-L2090
            self.is_exhausted = True
            raise_observed_exception(
                RuntimeError, tx, args=["deque mutated during iteration"]
            )

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_mutation(tx)
        return super().tp_iternext_impl(tx)

    def python_type(self) -> type:
        return type(reversed(collections.deque()))


class ListReverseIteratorVariable(IteratorVariable):
    # PyListRevIter_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L3960
    _cpython_type = type(reversed([]))

    _nonvar_fields = {
        "index",
        "it_index",
        "is_exhausted",
        *IteratorVariable._nonvar_fields,
    }

    def __init__(
        self,
        source_seq: VariableTracker,
        it_index: int | None = None,
        index: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if it_index is None:
            it_index = len(source_seq.items) - 1  # type: ignore[attr-defined]
        self.source_seq = source_seq
        self.it_index = it_index
        self.index = index
        self.is_exhausted = False

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(source_seq={self.source_seq!r}, "
            f"it_index={self.it_index!r}, index={self.index!r})"
        )

    def python_type(self) -> type:
        return type(reversed([]))

    def as_python_constant(self) -> Any:
        raise NotImplementedError

    def tp_iternext_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if not self.is_mutable():
            raise AssertionError("list reverse iterator must be mutable to iterate")
        if (
            self.is_exhausted
            or self.it_index < 0
            or self.it_index >= len(self.source_seq.items)  # type: ignore[attr-defined]
        ):
            self.is_exhausted = True
            raise_observed_exception(StopIteration, tx)

        tx.output.side_effects.mutation(self)
        item = self.source_seq.items[self.it_index]  # type: ignore[attr-defined]
        self.it_index -= 1
        self.index += 1
        return item

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        if (
            self.is_exhausted
            or self.it_index < 0
            or self.it_index >= len(self.source_seq.items)  # type: ignore[attr-defined]
        ):
            self.is_exhausted = True
            return []
        if not self.is_mutable():
            raise AssertionError("list reverse iterator must be mutable to iterate")
        tx.output.side_effects.mutation(self)
        self.is_exhausted = True
        remaining = [
            self.source_seq.items[i]  # type: ignore[attr-defined]
            for i in range(self.it_index, -1, -1)
        ]
        self.index += len(remaining)
        self.it_index = -1
        return remaining

    def length_hint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/listobject.c#L3999-L4009
        remaining = self.it_index + 1
        if self.is_exhausted or remaining > len(self.source_seq.items):  # type: ignore[attr-defined]
            remaining = 0
        return ConstantVariable.create(remaining)

    tp_methods = {"__length_hint__": Method(length_hint)}

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.is_exhausted or self.it_index != len(self.source_seq.items) - 1:  # type: ignore[attr-defined]
            codegen.add_push_null(
                lambda: codegen.load_import_from(
                    "torch._dynamo.utils", "list_reverseiterator_setstate"
                )
            )
            codegen.add_push_null(
                lambda: codegen.load_import_from("builtins", "reversed")
            )
            codegen(self.source_seq)
            codegen.extend_output(create_call_function(1, False))
            target_index = -1 if self.is_exhausted else self.it_index
            codegen.append_output(codegen.create_load_const(target_index))
            codegen.extend_output(create_call_function(2, False))
        else:
            codegen.add_push_null(
                lambda: codegen.load_import_from("builtins", "reversed")
            )
            codegen(self.source_seq)
            codegen.extend_output(create_call_function(1, False))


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
