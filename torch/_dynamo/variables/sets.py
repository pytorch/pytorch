"""
Set-related variable tracking classes for PyTorch Dynamo.

This module implements variable tracking for different types of set-like objects:
- Regular Python sets (set)
- Frozen sets (frozenset)
- Ordered sets (torch.utils._ordered_set.OrderedSet)
- Dictionary key sets (dict_keys views used as sets)

These classes are responsible for tracking set operations during graph compilation,
maintaining proper guards for set mutations and element existence checks.

The implementation uses HashableTracker wrappers to preserve element and
aliasing semantics. Exact mutable sets use native set storage. OrderedSet
uses dictionary storage to preserve insertion order.
"""

import functools
import inspect
import itertools
import operator
import types
from collections.abc import Callable, Collection, Iterable, Iterator
from contextlib import contextmanager
from typing import Any, TYPE_CHECKING

import torch
from torch._C._dynamo.guards import (
    clone_set_with_keys,
    set_peek_pop,
    set_storage_layout,
)
from torch.utils._ordered_set import OrderedSet

from .. import variables
from ..bytecode_transformation import (
    create_call_function,
    create_call_method,
    create_instruction,
)
from ..exc import raise_observed_exception, raise_type_error
from ..guards import (
    _identity_set_contains,
    _SCALAR_SET_KEY_TYPE_IDS,
    _set_has_scalar_keys,
    GuardBuilder,
    install_guard,
    strip_local_scope,
)
from ..source import is_constant_source, is_from_local_source, SetPopSource
from ..utils import (
    _item_debug_repr,
    check_positional,
    cmp_name_to_op_mapping,
    get_static_address_type,
    istype,
    lazily_unpack,
    no_keywords,
    raise_args_mismatch,
    set_methods,
    tracked_repr,
    unpack_iterable,
)
from .base import (
    AttributeMutationNew,
    Member,
    Method,
    readonly_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .dicts import DictViewSetSlots
from .hashable import HashableTracker, is_hashable
from .iter import DictKeysIterator, DictViewIterator, SetIterator
from .object_protocol import pyanyset_check, pyset_check, repr_guard


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Source


# [Adding a new supported class within the keys of SetVariable]
# see steps outlined for ConstDictVariable


def set_copy(obj: VariableTracker) -> VariableTracker:
    """Mirrors CPython's internal `set_copy` (Objects/setobject.c).

    Always allocates a fresh set/frozenset from the tracked keys.
    Distinct from the user-visible `.copy()` method, which preserves identity
    for exact frozenset (`frozenset_copy`).  Use this for binary-op scratch
    storage so mutations don't bleed into the input.
    """
    if type(obj) is SetVariable:
        return SetVariable._from_native_items(obj.set_items)
    return obj._new_set(obj.items)  # type: ignore[missing-attribute]


def replay_set_methods(target, methods, operands, private):
    # A copy taken after a mutation starts from the caller's original table.
    # An ordinary copy here could already have a different iteration order.
    if private and methods[0][0] != "copy":
        target = clone_set_with_keys(target, None)
    for name, indices in methods:
        if name == "copy":
            target = target.copy()
        else:
            args = (target if i < 0 else operands[i] for i in indices)
            getattr(target, name)(*args)
    return target


def _builtin_set_key(key):
    return isinstance(key, ConstantVariable) and type(key.value) in (
        int,
        bool,
        float,
        complex,
        str,
        bytes,
        type(None),
    )


def _guardable_scalar(key):
    # Value guards on NaNs don't distinguish shared and distinct objects.
    return _builtin_set_key(key) and key.value == key.value


def _record_set_operation(method):
    @functools.wraps(method)
    def wrapped(self, tx, args, kwargs):
        if type(self) is not SetVariable or self._replay_methods is None:
            return method(self, tx, args, kwargs)
        if method.__name__ == "update" and len(args) > 1 and not kwargs:
            # Preserve earlier operands if a later one raises a caught error.
            for arg in args:
                self.update(tx, [arg], {})
            return ConstantVariable.create(None)
        if len(args) == 1 and not kwargs:
            arg = args[0].realize()
            if method.__name__ == "add" and _guardable_scalar(arg):
                with self._defer_scalar_layout([self]):
                    return record(self, tx, args, kwargs)
            if method.__name__ in ("update", "symmetric_difference_update") and (
                arg is self
                or (
                    type(arg) is SetVariable
                    and not tx.output.side_effects.is_modified(arg)
                )
            ):
                with self._defer_scalar_layout([self] if arg is self else [self, arg]):
                    return record(self, tx, args, kwargs)
        return record(self, tx, args, kwargs)

    def record(self, tx, args, kwargs):
        history = self._replay_methods
        operands = []
        for item in args:
            if isinstance(item.source, SetPopSource) and item.python_type() is int:
                # Keep the original runtime integer for the replayed operation.
                # It may have been generalized to a symbolic graph input.
                operands.append(item)
                continue
            item = item.realize()
            if item is self:
                operands.append(None)
            elif _builtin_set_key(item):
                operands.append(item)
            elif (
                type(item) is SetVariable
                and item.source
                and not tx.output.side_effects.is_modified(item)
                and all(_builtin_set_key(k.vt) for k in item.items)
            ):
                operands.append(item)
            elif type(item) in (variables.ListVariable, variables.TupleVariable):
                if all(_builtin_set_key(k) for k in item.items):
                    # Freeze the sequence now. A later mutation may change a list.
                    operands.append(variables.TupleVariable(list(item.items)))
                elif method.__name__ == "update" and len(args) == 1:
                    # A later key can fail to hash. Record each successful
                    # insertion so a caught error preserves the table order.
                    for value in item.items:
                        self.add(tx, [value], {})
                    return ConstantVariable.create(None)
                else:
                    history = None
                    break
            else:
                history = None
                break
        if history is not None and any(v is not None for v in operands):
            # Running user comparisons a second time would duplicate their effects.
            if not all(_builtin_set_key(k.vt) for k in self.items):
                history = None
        previous_size = (
            len(self.items) if method.__name__ in ("add", "discard") else None
        )
        result = method(self, tx, args, kwargs)
        if history is not None:
            self._replay_methods = history
            if previous_size is None or len(self.items) != previous_size:
                self._replay_methods += ((method.__name__, tuple(operands)),)
        return result

    return wrapped


@contextmanager
def _copy_unique_keys(keys: Collection[HashableTracker]) -> Iterator[None]:
    # Only used while inserting cached hashes into an empty table. No
    # tracing or user callback can run until the keys are restored.
    for key in keys:
        key.copying_unique_keys = True
    try:
        yield
    finally:
        for key in keys:
            key.copying_unique_keys = False


def _needs_set_key_fields(item: VariableTracker) -> bool:
    if type(item) is not variables.UserDefinedObjectVariable or not isinstance(
        item.mutation_type, AttributeMutationNew
    ):
        return False
    cls = item.python_type()
    return (
        inspect.getattr_static(cls, "__hash__") is not object.__hash__
        or inspect.getattr_static(cls, "__eq__") is not object.__eq__
    )


def _check_set_key_reconstruction(item: VariableTracker) -> None:
    if _needs_set_key_fields(item):
        # BUILD_SET on partially initialized keys may merge distinct members
        # before normal attribute mutation replay can run.
        raise NotImplementedError("cannot reconstruct set key fields")


class _SetSlot:
    """A distinct placeholder with the stored hash, without retaining a user key."""

    __slots__ = ("stored_hash",)

    def __init__(self, stored_hash: int) -> None:
        self.stored_hash = stored_hash

    def __hash__(self) -> int:
        return self.stored_hash


def _rebuild_set_with_runtime_hashes(
    keys: tuple[Any, ...],
    hashes: tuple[int | None, ...],
    copy_sizes: tuple[int, ...],
) -> set[Any]:
    # Tensor hashes depend on the actual runtime objects. Build the slots with
    # those hashes, keeping the saved hashes of keys that read pending writes.
    members = {
        _SetSlot(hash(key) if saved is None else saved): key
        for key, saved in zip(keys, hashes, strict=True)
    }
    # A copy can resize the table. Copying after a later insertion can
    # change iteration and pop order, even for the same final members.
    pending = iter(members)
    slots: set[_SetSlot] = set()
    for size in copy_sizes:
        slots.update(itertools.islice(pending, size - len(slots)))
        slots = slots.copy()
    slots.update(pending)
    return clone_set_with_keys(
        slots,
        tuple(members[slot] for slot in slots),
        tuple(slot.stored_hash for slot in slots),
    )


def _visit_set_key(
    item: VariableTracker, check: Callable[[VariableTracker], None]
) -> None:
    # Insertion and reconstruction must check the same nested callbacks.
    if isinstance(item, (variables.TupleVariable, FrozensetVariable)):
        VariableTracker.visit(check, item)
    else:
        check(item)


def _needs_set_layout(codegen: "PyCodegen", keys: Collection[HashableTracker]) -> bool:
    effects = codegen.tx.output.side_effects
    if not effects.mutated_sources:
        return any(k.set_insertion_hash is not None for k in keys)
    preserve = False
    changed_key = False

    def check(item: VariableTracker) -> None:
        nonlocal preserve, changed_key
        if not isinstance(item, variables.UserDefinedObjectVariable):
            return
        # Rebuilding a table can repeat a traced comparison and its effects.
        eq = inspect.getattr_static(item.python_type(), "__eq__")
        if (
            isinstance(eq, types.FunctionType)
            and eq.__code__ in codegen.tx.output.traced_code
        ):
            preserve = True
        # Codegen assigns a temporary source to new objects too. Their
        # insertion-time fields are restored by _reconstruct_key.
        if (
            key.set_insertion_hash is None
            and item in effects.store_attr_mutations
            and not isinstance(item.mutation_type, AttributeMutationNew)
        ):
            changed_key = True

    for key in keys:
        if key.set_insertion_hash is not None:
            preserve = True
        _visit_set_key(key.vt, check)
    if preserve and changed_key:
        raise NotImplementedError("cannot reuse the traced set key hashes")
    return preserve


def _set_key(item: VariableTracker) -> HashableTracker:
    """Remember new members' fields before hashing or comparing them."""
    # Hashing would realize these keys anyway. Inspect the realized type
    # before taking the fast path so add() keeps the same state as BUILD_SET.
    item = item.unwrap()
    if isinstance(item, variables.LazyVariableTracker):
        if item.is_hashable_lazy():
            return HashableTracker(item)
        item = item.realize()
    if type(item) not in (
        variables.UserDefinedObjectVariable,
        variables.TupleVariable,
        FrozensetVariable,
    ):
        return HashableTracker(item)
    from ..symbolic_convert import InstructionTranslator

    tx = InstructionTranslator.current_tx()
    fields = _set_key_fields(tx, item) if _needs_set_key_fields(item) else None
    key = HashableTracker(item)
    key.set_key_fields = fields
    if tx.output.side_effects.mutated_sources and not key._hash_is_identity:
        # tp_hash_impl already specialized Python hash results. Replaying the
        # callback before pending writes can read stale state, even indirectly.
        def save_hash(member: VariableTracker) -> None:
            if not isinstance(member, variables.UserDefinedObjectVariable):
                return
            callback = inspect.getattr_static(member.python_type(), "__hash__")
            if (
                isinstance(callback, types.FunctionType)
                and callback.__code__ in tx.output.traced_code
            ):
                key.set_insertion_hash = hash(key)

        _visit_set_key(item, save_hash)
    return key


def _set_key_fields(
    tx: "InstructionTranslatorBase", item: VariableTracker
) -> dict[str, VariableTracker] | None:
    cache = tx.output.set_key_field_snapshots
    visiting: set[VariableTracker] = set()

    def snapshot(value: VariableTracker) -> VariableTracker | None:
        if isinstance(value, ConstantVariable):
            return value
        if (
            not istype(value, (variables.ListVariable, variables.TupleVariable))
            or value.source is not None
            or value in visiting
        ):
            return None
        visiting.add(value)
        children = []
        for element in value.items:
            child = snapshot(element)
            if child is None:
                return None
            children.append(child)
        visiting.remove(value)
        contents = tuple(children)
        if value in cache:
            previous, saved = cache[value]
            # Two versions of one container cannot both be installed as its
            # insertion-time contents while preserving object identity.
            return saved if contents == previous else None
        saved = (
            variables.ListVariable(children, mutation_type=ValueMutationNew())
            if isinstance(value, variables.ListVariable)
            else variables.TupleVariable(children)
        )
        cache[value] = (contents, saved)
        return saved

    fields = tx.output.side_effects.store_attr_mutations.get(item, {})
    saved_fields = {}
    cls = item.python_type()
    plain_setattr = inspect.getattr_static(cls, "__setattr__") is object.__setattr__
    for name, value in fields.items():
        descriptor = inspect.getattr_static(cls, name, None)
        if not plain_setattr or (
            inspect.isdatadescriptor(descriptor)
            and not isinstance(descriptor, types.MemberDescriptorType)
        ):
            break
        field = snapshot(value)
        if field is None:
            break
        saved_fields[name] = field

    return saved_fields if len(saved_fields) == len(fields) else None


class BaseSetVariable(VariableTracker):
    """Shared logic for the set-family VTs (set, frozenset, dict_keys, OrderedSet).

    In CPython these are siblings, not a subclass chain: frozenset is not a
    subclass of set, and neither is dict_keys (see #192874). This base holds
    every operation that is valid on an immutable set-like collection.
    SetVariable (mutable Python ``set``) adds the mutating operations on top.
    FrozensetVariable, DictKeySetVariable and OrderedSetVariable inherit only
    this base, so a traced frozenset, dict_keys or OrderedSet is not matched by
    isinstance checks against SetVariable.

    Only ``isdisjoint`` is registered in ``tp_methods`` here: that is the whole
    named surface of ``collections.abc.Set``, and of ``dict_keys``. The other
    read-only methods (``union``, ``copy``, ...) are implemented here but
    registered by SetVariable, FrozensetVariable and OrderedSetVariable, the
    same way CPython's ``set_methods`` and ``frozenset_methods`` tables share
    one implementation.
    """

    CONTAINS_GUARD = GuardBuilder.SET_CONTAINS
    NOT_CONTAINS_GUARD = GuardBuilder.SET_NOT_CONTAINS
    iterator_cls: type[DictViewIterator] = SetIterator

    _nonvar_fields = {
        # Replay uses the original identities to identify changes. Traversing
        # this snapshot would make removed elements appear reachable.
        "original_items",
        # A copy owns its live keys. Its origin may now hold unrelated keys.
        "_copy_source",
        "_insertion_order",
        "_copy_sizes",
        "_input_set",
        "_replay_methods",
        "_input_layout",
        *VariableTracker._nonvar_fields,
    }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        # set_repr: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L763-L822
        name = self.python_type_name()
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, f"{name}(...)")
            if not self.items:
                return VariableTracker.build(tx, f"{name}()")
            # Formatting a member can mutate its set. Take a snapshot in
            # the live iteration order before invoking user repr methods.
            snapshot = (
                list(self.items) if isinstance(self.items, set) else self.set_items
            )
            items = ", ".join(tracked_repr(tx, item.vt) for item in snapshot)
        if self.python_type() is set:
            return VariableTracker.build(tx, f"{{{items}}}")
        return VariableTracker.build(tx, f"{name}({{{items}}})")

    def __init__(
        self,
        items: Iterable[VariableTracker | HashableTracker] = (),
        _input_keys: tuple[VariableTracker, ...] | None = None,
        _input_set: set[Any] | None = None,
        _copy_source: "Source | SetVariable | None" = None,
        **kwargs: Any,
    ) -> None:
        # .clone() passes these arguments in kwargs but they're recreated below
        if "original_items" in kwargs:
            kwargs.pop("original_items")
        if "should_reconstruct_all" in kwargs:
            kwargs.pop("should_reconstruct_all")

        kwargs.pop("_replay_methods", None)
        kwargs.pop("_pending_pop_items", None)
        kwargs.pop("_pending_update_items", None)
        kwargs.pop("_input_layout", None)
        kwargs.pop("_insertion_order", None)
        kwargs.pop("_copy_sizes", None)
        super().__init__(**kwargs)
        self.should_reconstruct_all = (
            not is_from_local_source(self.source) if self.source else True
        )
        # Wrapping an existing set or copying it does not hash or compare
        # the stored keys. Realize aliases now, defer building a lookup table.
        self._copy_source = _copy_source
        self._insertion_order: list[HashableTracker] | None = None
        self._copy_sizes: tuple[int, ...] = ()
        self._pending_pop_items: set[HashableTracker] | None = None
        self._pending_update_items: set[HashableTracker] | None = None
        self._input_layout: (
            tuple[int, int, tuple[tuple[int, int], ...], tuple[int, ...], int] | None
        ) = None
        self._replay_methods: (
            tuple[tuple[str, tuple[VariableTracker | None, ...]], ...] | None
        ) = () if _input_set is not None else None
        self._input_set = _input_set
        self._input_keys = _input_keys
        if _input_keys is not None:
            return
        if _input_set is not None:
            keys = []
            for item, key in zip(items, _input_set, strict=True):
                if isinstance(item, HashableTracker):
                    item = item.vt
                elif id(type(key)) not in _SCALAR_SET_KEY_TYPE_IDS:
                    item = item.realize()
                keys.append(item)
            self._input_keys = tuple(keys)
            return

        # Items can be either VariableTrackers or HashableTrackers (from set ops).
        # For VariableTrackers, realize them to ensure aliasing guards are installed
        # when the same object appears multiple times.
        hashable_items: list[HashableTracker] = []
        for item in items:
            if isinstance(item, HashableTracker):
                # Already a HashableTracker from a set operation
                hashable_items.append(item)
            else:
                # VariableTracker - realize to install guards, then wrap
                vt = item.realize()
                hashable_items.append(
                    _set_key(vt) if type(self) is SetVariable else HashableTracker(vt)
                )
        if type(self) is SetVariable:
            self.items = set(hashable_items)
            self.original_items: Collection[HashableTracker] = ()
            # For local BUILD_SET, retain insertion order separately from
            # the table. A tensor's hash depends on its runtime identity.
            if len(hashable_items) != len(self.items):
                live = {id(k): k for k in self.items}
                hashable_items = [
                    k for k in hashable_items if live.pop(id(k), None) is not None
                ]
            self._insertion_order = hashable_items
        else:
            self.items = dict.fromkeys(hashable_items, self._default_value())
            self.original_items = dict.fromkeys(hashable_items, self._default_value())

    def _guard_pop_position(self) -> None:
        if self.source and self._input_layout is not None:
            # A mutation can uncover a slot before the first original member.
            pure_pop = self._replay_methods is not None and all(
                name == "pop" for name, _ in self._replay_methods
            )
            _, finger, _, _, pop_slot = self._input_layout
            expected = ("pop", pop_slot) if pure_pop else ("finger", finger)
            install_guard(
                self.make_guard(
                    functools.partial(
                        GuardBuilder.SET_STORAGE_LAYOUT, expected=expected
                    )
                )
            )

    @staticmethod
    @contextmanager
    def _defer_scalar_layout(inputs):
        # Replaying an update uses the caller's actual table. Its size depends
        # only on the guarded scalar keys, even if there are holes.
        for var in inputs:
            if var._pending_update_items is None and not (
                var.source
                and var._input_keys is not None
                and all(_guardable_scalar(k.realize()) for k in var._input_keys)
            ):
                yield
                return
        for var in inputs:
            if var._pending_update_items is None:
                var._pending_update_items = var._materialize_input()
        try:
            for var in inputs:
                var.items = var._pending_update_items
            yield
        finally:
            for var in inputs:
                var.__dict__.pop("items", None)

    @functools.cached_property
    def items(self) -> dict[HashableTracker, VariableTracker] | set[HashableTracker]:
        if self._pending_pop_items is not None:
            self._guard_pop_position()
            items, self._pending_pop_items = self._pending_pop_items, None
        elif self._pending_update_items is not None:
            items, self._pending_update_items = self._pending_update_items, None
            # A later observation of the table also depends on the original
            # layout of each operand, even if that operand has since changed.
            for _, operands in self._replay_methods or ():
                for operand in operands:
                    if type(operand) is SetVariable:
                        operand._guard_input_layout()
        else:
            items = self._materialize_input()
        self._guard_input_layout()
        return items

    def _guard_input_layout(self) -> None:
        source = self.source or self._copy_source
        if (
            self._input_layout is None
            or source is None
            or isinstance(source, SetVariable)
        ):
            raise AssertionError("Missing input set layout")
        mask, _, entries, dummies, _ = self._input_layout
        install_guard(
            source.make_guard(
                functools.partial(
                    GuardBuilder.SET_STORAGE_LAYOUT, expected=(mask, entries, dummies)
                )
            )
        )

    def _materialize_input(self) -> set[HashableTracker]:
        if self._input_keys is None or self._input_set is None:
            raise AssertionError("Missing input set")
        self._input_layout = set_storage_layout(self._input_set)
        _, _, entries, _, _ = self._input_layout
        # A hash miss still depends on whether a tensor in a tuple aliases
        # another input. Realize those keys before checking membership.
        for key in self._input_keys:
            if type(key) is variables.TupleVariable:
                variables.LazyVariableTracker.realize_all(key)
        self.original_items = tuple(
            HashableTracker(key, stored_hash=stored_hash)
            for key, (_, stored_hash) in zip(self._input_keys, entries, strict=True)
        )
        result = clone_set_with_keys(self._input_set, self.original_items)
        self._input_keys = None
        self._input_set = None
        return result if self.source is not None else result.copy()

    @property
    def set_items(self) -> set["HashableTracker"]:
        if isinstance(self.items, set):
            return self.items.copy()
        with _copy_unique_keys(self.items):
            return set(self.items)

    def _items_as_dict(self) -> dict["HashableTracker", VariableTracker]:
        if isinstance(self.items, set):
            return dict.fromkeys(self.items, self._default_value())
        return self.items

    def _add_key(self, key: "HashableTracker") -> None:
        if isinstance(self.items, set):
            size = len(self.items)
            self.items.add(key)
            if self._insertion_order is not None and len(self.items) != size:
                self._insertion_order.append(key)
        else:
            self.items.setdefault(key, self._default_value())
        self._replay_methods = None

    def _update_keys(
        self, keys: dict["HashableTracker", VariableTracker] | set["HashableTracker"]
    ) -> None:
        items = self.items
        self._replay_methods = None
        if isinstance(items, set):
            self._insertion_order = None
            items.update(keys)
        elif isinstance(keys, dict):
            items.update(keys)
        else:
            for key in keys:
                items.setdefault(key, self._default_value())

    def _discard_key(self, key: "HashableTracker") -> None:
        if isinstance(self.items, set):
            size = len(self.items)
            self.items.discard(key)
            if len(self.items) != size:
                self._insertion_order = None
        else:
            self.items.pop(key, None)
        self._replay_methods = None

    def _remove_key(self, key: "HashableTracker") -> None:
        if isinstance(self.items, set):
            self.items.remove(key)
            self._insertion_order = None
        else:
            self.items.pop(key)
        self._replay_methods = None

    @staticmethod
    def _default_value() -> VariableTracker:
        # Variable to fill in the keys of the dictionary
        return ConstantVariable.create(None)

    def as_proxy(self) -> Any:
        return {k.vt.as_proxy() for k in self.set_items}

    def is_python_constant(self) -> bool:
        # Avoid the base implementation, which probes as_python_constant() and
        # thus rebuilds a real set, re-hashing the elements (wrong for elements
        # with a side-effecting __hash__).  Check element constness directly.
        if self._input_keys is not None:
            return all(v.is_python_constant() for v in self._input_keys)
        return all(k.vt.is_python_constant() for k in self.items)

    def _input_scalar_contains(self, key: VariableTracker) -> bool | None:
        # Exact scalar keys cannot invoke custom equality. Their table layout
        # is immaterial, so the membership guard can use the original set.
        if (
            self._input_set is not None
            and self._input_keys is not None
            and key.source is None
            and isinstance(key, ConstantVariable)
            and ConstantVariable.is_base_literal(key.value)
            and _set_has_scalar_keys(self._input_set)
        ):
            return key.value in self._input_set
        return None

    def __contains__(self, vt: VariableTracker) -> bool:
        if not isinstance(vt, VariableTracker):
            raise AssertionError(f"Expected VariableTracker, got {type(vt)}")
        # Use is_hashable as a side-effect-free pre-check.  We can't catch
        # ObservedTypeError from HashableTracker because it modifies
        # tx.exn_vt_stack as a side effect.
        if not is_hashable(vt):
            return False
        if self.source and self._input_set is not None and self._input_keys is not None:
            contains = self._input_scalar_contains(vt)
            if contains is not None:
                return contains
            if vt.source and type(vt.realize()) is variables.UserDefinedObjectVariable:
                contains = _identity_set_contains(self._input_set, vt.value)
                if contains is not None:
                    install_guard(
                        self.make_guard(
                            functools.partial(
                                GuardBuilder.IDENTITY_SET_CONTAINS,
                                key=vt.source,
                                expected=contains,
                            )
                        )
                    )
                    return contains
        key = HashableTracker(vt)
        return key in self.items

    def has_new_items(self) -> bool:
        return self.should_clear_before_replay() or len(self.items) != len(
            self.original_items
        )

    def _has_new_cached_keys(self) -> bool:
        # Merging into a nonempty set repeats equality on collisions.
        original = {id(key) for key in self.original_items}
        return any(
            key.set_insertion_hash is not None and id(key) not in original
            for key in self.items
        )

    def should_clear_before_replay(self) -> bool:
        if type(self) is SetVariable:
            if self._has_new_cached_keys():
                return True
            # Only the identities of the surviving entries matter. A set can
            # reorder its table even when an operation only appends a new key.
            live = {id(key) for key in self.items}
            return any(id(key) not in live for key in self.original_items)
        # The mutation replay calls update() on the original set, which can only
        # append elements, so any other change (a removal, or a reorder for
        # OrderedSet) needs a clear() first. Compare by identity because
        # HashableTracker.__eq__ can run a user-defined __eq__.
        return (
            self.should_reconstruct_all
            or len(self.items) < len(self.original_items)
            or any(a is not b for a, b in zip(self.items, self.original_items))
        )

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return [x.vt for x in self.items]

    def clone(self, **kwargs: Any) -> VariableTracker:
        if isinstance(
            kwargs.get("mutation_type"), (ValueMutationNew, AttributeMutationNew)
        ):
            kwargs["source"] = None
        return super().clone(**kwargs)

    def install_set_contains_guard(
        self, tx: "InstructionTranslatorBase", args: list[VariableTracker]
    ) -> bool | None:
        if not self.source or tx.output.side_effects.is_modified(self):
            return None

        key = args[0]
        if key.source is not None or not key.is_python_constant():
            return None

        if type(self) is SetVariable:
            contains = self._input_scalar_contains(key)
            if contains is None:
                return None
            install_guard(self.make_guard(GuardBuilder.SET_SCALAR_KEYS))
        else:
            contains = key in self
        guard_fn = (
            type(self).CONTAINS_GUARD if contains else type(self).NOT_CONTAINS_GUARD
        )
        install_guard(
            self.make_guard(functools.partial(guard_fn, key=key.as_python_constant()))
        )
        return contains if type(self) is SetVariable else None

    def _fast_set_method(
        self,
        tx: "InstructionTranslatorBase",
        fn: Any,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        try:
            res = fn(
                *[x.as_python_constant() for x in [self, *args]],
                **{k: v.as_python_constant() for k, v in kwargs.items()},
            )
        except Exception as exc:
            raise_observed_exception(type(exc), tx, args=list(exc.args))
        return VariableTracker.build(tx, res)

    def _iter_operand_keys(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, method: str
    ) -> Iterable[HashableTracker]:
        # Lazily yield HashableTracker keys for a set-operation operand, one
        # element at a time so callers that short-circuit observe
        # the same generator side effects as CPython. A set or dict operand's
        # keys are reused directly (no re-hashing), mirroring CPython's
        # set_update_internal fast path for set/frozenset/dict operands.
        # HashableTracker raises ObservedTypeError for an unhashable element,
        # matching CPython's hash-at-insert behavior.
        from .dicts import ConstDictVariable

        if isinstance(other, ConstDictVariable):
            name = strip_local_scope(other.source.name) if other.source else "dict"
            other.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`{name}` supplied dictionary keys to `set.{method}()`. "
                    "The order of the keys can affect which comparisons run. "
                    "Keep the key set and order stable."
                ),
            )
            return other.items
        if isinstance(other, BaseSetVariable):
            if not pyanyset_check(other):
                return iter(other.items)
            return other.items if isinstance(other.items, set) else other.set_items

        return (_set_key(item) for item in lazily_unpack(tx, other))

    def _operand_keys(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> list[HashableTracker]:
        # Eager variant: unpack_iterable takes the fast unpack_var_sequence
        # path for builtin iterables instead of the per-element iterator
        # protocol.
        from .dicts import ConstDictVariable

        if isinstance(other, ConstDictVariable):
            name = strip_local_scope(other.source.name) if other.source else "dict"
            other.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`{name}` supplied dictionary keys as a set-operation operand "
                    "during tracing. Reloading the old elements cannot discover a "
                    "new key, so the operand must be rebuilt when the key set "
                    "changes. The order check is conservative for a mathematical "
                    "set result. Keep the key set and order stable."
                ),
            )
        if isinstance(other, (BaseSetVariable, ConstDictVariable)):
            return list(other.items)
        return [_set_key(x) for x in unpack_iterable(tx, other)]

    def _new_set(self, items: "Iterable[HashableTracker]") -> "BaseSetVariable":
        # Build a fresh set of the same concrete type (set / frozenset /
        # OrderedSet). list() preserves insertion order, which matters for
        # OrderedSet.
        return type(self)(list(items), mutation_type=ValueMutationNew())

    def _lookup_key(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        if not is_hashable(item):
            # Mirror CPython's set_contains: if hashing fails with TypeError due to
            # an unhashable set, coerce the key to frozenset and retry.
            # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L2151-L2159
            if not pyset_check(item):
                raise_type_error(tx, f"unhashable type: '{item.python_type_name()}'")
            # CPython NOTE:
            # Note that 'key' could be a set() or frozenset() object.  Unlike most
            # container types, set allows membership testing with a set key, even
            # though it is not hashable.
            item = FrozensetVariable(item.items)  # type: ignore[missing-attribute]
        return item

    @staticmethod
    def _can_guard_key(tx: "InstructionTranslatorBase", key: VariableTracker) -> bool:
        key = key.realize()
        if type(key) is variables.TupleVariable:
            return all(BaseSetVariable._can_guard_key(tx, v) for v in key.items)
        if type(key) is variables.TensorVariable:
            node = key.graph_input_node(tx)
            if node is None:
                return False
            value = tx.output.example_value_from_input_node(node)
            if (
                type(value) is not torch.Tensor
                and type(value) is not torch.nn.Parameter
            ):
                return False
            if node.op == "get_attr":
                if key.source is None or get_static_address_type(value) != "guarded":
                    return False
                tx.output.tensor_key_sources.add(key.source)
                return True
            arg = node.meta.get("grapharg")
            return arg is not None and arg.source is not None
        if isinstance(key, variables.SymNodeVariable):
            return key.python_type() is int
        return _guardable_scalar(key)

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        item = self._lookup_key(tx, item)
        contains = self.install_set_contains_guard(tx, [item])
        # Tuple membership depends on input aliases and values. Guarding the
        # table as well would specialize on every fresh tensor's hash.
        if (
            contains is None
            and self.source
            and self._input_keys is not None
            and type(item.realize()) is variables.TupleVariable
            and self._can_guard_key(tx, item)
            and all(self._can_guard_key(tx, k) for k in self._input_keys)
        ):
            contains = HashableTracker(item) in {
                HashableTracker(k) for k in self._input_keys
            }
        if contains is None:
            contains = item in self
        return VariableTracker.build(tx, contains)

    def _try_fast_set_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "VariableTracker | None":
        from ..utils import check_constant_args
        from .dicts import ConstDictVariable

        # Materializing an iterator can consume past the first match.
        if any(isinstance(arg, variables.IteratorVariable) for arg in args):
            return None

        # Constant, exact-builtin fast path: materialize and call the real
        # method. Set/dict operands take the slow VT path below so their keys
        # are not re-hashed (CPython's do-not-rehash-dict-keys fast path);
        # OrderedSet is excluded because its methods are pure Python, so there
        # is no C fast path to mirror.
        if (
            not any(isinstance(a, (BaseSetVariable, ConstDictVariable)) for a in args)
            and check_constant_args(args, kwargs)
            and self.python_type() in (set, frozenset)
        ):
            py_type = self.python_type()
            return self._fast_set_method(tx, getattr(py_type, name), args, kwargs)
        return None

    def isdisjoint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        fast = self._try_fast_set_method(tx, "isdisjoint", args, kwargs)
        if fast is not None:
            return fast
        for key in self._iter_operand_keys(tx, args[0], "isdisjoint"):
            if key in self.items:
                return ConstantVariable.create(False)
        return ConstantVariable.create(True)

    def _native_intersection(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
    ) -> set[HashableTracker]:
        items = self.items if isinstance(self.items, set) else self.set_items
        if not args:
            return items.copy()
        for other in args:
            items = items.intersection(
                self._iter_operand_keys(tx, other, "intersection")
            )
        return items

    def intersection(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is SetVariable and (
            not args or (len(args) == 1 and args[0].realize() is self)
        ):
            return self.copy(tx, [], {})
        if isinstance(self.items, set) or (
            args and pyanyset_check(self) and all(pyanyset_check(arg) for arg in args)
        ):
            items = self._native_intersection(tx, args)
            if type(self) is SetVariable:
                return SetVariable._from_native_items(items)
            return self._new_set(items)

        fast = self._try_fast_set_method(tx, "intersection", args, kwargs)
        if fast is not None:
            return fast
        out_items = dict(self.items)
        for other in args:
            other_keys = set(self._operand_keys(tx, other))
            out_items = {k: v for k, v in out_items.items() if k in other_keys}
        return self._new_set(out_items)

    def union(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is SetVariable and (
            not args or (len(args) == 1 and args[0].realize() is self)
        ):
            return self.copy(tx, [], {})
        if isinstance(self.items, set):
            result_items = self.items.copy()
            for other in args:
                if other is self:
                    continue
                result_items.update(self._iter_operand_keys(tx, other, "union"))
            return SetVariable._from_native_items(result_items)

        fast = self._try_fast_set_method(tx, "union", args, kwargs)
        if fast is not None:
            return fast
        out_items = self._items_as_dict().copy()
        for other in args:
            for key in self._operand_keys(tx, other):
                out_items.setdefault(key, BaseSetVariable._default_value())
        return self._new_set(out_items)

    def difference(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Non-set empty sequences only copy the input and consume no keys.
        if type(self) is SetVariable and all(
            istype(
                seq := arg.realize(), (variables.ListVariable, variables.TupleVariable)
            )
            and not seq.items
            for arg in args
        ):
            return self.copy(tx, [], {})
        if isinstance(self.items, set):
            operands = (self._iter_operand_keys(tx, arg, "difference") for arg in args)
            return SetVariable._from_native_items(self.items.difference(*operands))

        fast = self._try_fast_set_method(tx, "difference", args, kwargs)
        if fast is not None:
            return fast
        out_items = self.items.copy()
        for other in args:
            for key in self._operand_keys(tx, other):
                out_items.pop(key, None)
        return self._new_set(out_items)

    def symmetric_difference(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(self.items, set):
            other = self._iter_operand_keys(tx, args[0], "symmetric_difference")
            return SetVariable._from_native_items(
                self.items.symmetric_difference(other)
            )
        operand = args[0].realize()
        if type(self) is FrozensetVariable and type(operand) is SetVariable:
            # CPython starts with the right operand's copy. Iterate the
            # frozen keys in place, as rebuilding them can change their order.
            result = operand.set_items
            result.symmetric_difference_update(self.items)
            return self._new_set(result)

        fast = self._try_fast_set_method(tx, "symmetric_difference", args, kwargs)
        if fast is not None:
            return fast
        other = dict.fromkeys(
            self._operand_keys(tx, args[0]), BaseSetVariable._default_value()
        )
        out_items = {k: v for k, v in self._items_as_dict().items() if k not in other}
        out_items.update({k: v for k, v in other.items() if k not in self.items})
        return self._new_set(out_items)

    def _ordering_test(self, tx, args, op):
        from .builder import SourcelessBuilder

        other = args[0].realize()
        if not istype(other, SetVariable):
            other = SourcelessBuilder.create(tx, set).call_function(tx, [other], {})
        return SourcelessBuilder.create(tx, op).call_function(tx, [self, other], {})

    def issubset(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._ordering_test(tx, args, operator.le)

    def issuperset(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self._ordering_test(tx, args, operator.ge)

    def copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self._input_keys is not None:
            result = SetVariable(
                mutation_type=ValueMutationNew(),
                _input_keys=self._input_keys,
                _input_set=self._input_set,
                _copy_source=self._copy_source or self.source,
            )
        else:
            result = set_copy(self)
        if type(self) is SetVariable and isinstance(result, SetVariable):
            result._copy_source = self._copy_source or self.source or self
            if self._insertion_order is not None:
                result._insertion_order = self._insertion_order.copy()
                result._copy_sizes = (*self._copy_sizes, len(self.items))
            if self._input_keys is None:
                result.original_items = self.original_items
            if self._replay_methods is not None:
                result._replay_methods = (*self._replay_methods, ("copy", ()))
        return result

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        raise RuntimeError("Illegal to getitem on a set")

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.source and not is_constant_source(self.source):
            tx.output.guard_on_key_order.add(self.source)
        return self.iterator_cls.create(self.items)

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1318-L1338
        self_, other_ = (other, self) if reverse else (self, other)

        if not pyanyset_check(self_) or not pyanyset_check(other_):
            return ConstantVariable.create(NotImplemented)

        result = set_copy(self_)
        if self_ is other_:
            return result
        result._update_keys(other_.items)  # type: ignore[missing-attribute]
        return result

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L1801-L1812
        self_, other_ = (other, self) if reverse else (self, other)

        if not pyanyset_check(self_) or not pyanyset_check(other_):
            return ConstantVariable.create(NotImplemented)

        if isinstance(self_.items, set):
            return BaseSetVariable.difference(self_, tx, [other_], {})
        result = set_copy(self_)
        for k in list(other_.items):  # type: ignore[missing-attribute]
            result._discard_key(k)  # type: ignore[missing-attribute]
        return result

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1506-L1518 (set_and)
        self_, other_ = (other, self) if reverse else (self, other)

        if not pyanyset_check(self_) or not pyanyset_check(other_):
            return ConstantVariable.create(NotImplemented)

        # set.__and__ uses the internal helper, bypassing a subclass override.
        return BaseSetVariable.intersection(self_, tx, [other_], {})

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1984-L1990 (set_xor)
        self_, other_ = (other, self) if reverse else (self, other)

        if not pyanyset_check(self_) or not pyanyset_check(other_):
            return ConstantVariable.create(NotImplemented)

        # set.__xor__ uses the internal helper, bypassing a subclass override.
        return BaseSetVariable.symmetric_difference(self_, tx, [other_], {})

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self._pending_pop_items is not None:
            return VariableTracker.build(tx, len(self._pending_pop_items))
        if self._pending_update_items is not None:
            return VariableTracker.build(tx, len(self._pending_update_items))
        items = self._input_keys if self._input_keys is not None else self.items
        return VariableTracker.build(tx, len(items))

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """set_richcompare: subset/superset comparisons for all 6 ops.

        https://github.com/python/cpython/blob/e76aa128fe/Objects/setobject.c#L2097
        CPython uses PyAnySet_Check: only accepts set/frozenset (not dict views).
        """
        if not isinstance(other, BaseSetVariable):
            try:
                other_type = other.python_type()
            except NotImplementedError:
                return ConstantVariable.create(NotImplemented)
            if not issubclass(other_type, (set, frozenset)):
                return ConstantVariable.create(NotImplemented)

        return self._richcompare_items(
            tx,
            self.set_items,
            other.set_items,  # type: ignore[attr-defined]
            op,
        )

    def _richcompare_items(
        self,
        tx: "InstructionTranslatorBase",
        self_items: set["HashableTracker"],
        other_items: set["HashableTracker"],
        op: str,
    ) -> VariableTracker:
        # Accessing the item sets directly is correct: CPython's set_richcompare
        # operates on the internal C struct (PySet_GET_SIZE, set_next,
        # set_contains_entry) -- it never calls __len__ or __contains__.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/setobject.c#L2093-L2130
        if op == "__eq__":
            # len check + issubset: same length and subset implies equality.
            if len(self_items) != len(other_items):
                return ConstantVariable.create(False)
            return VariableTracker.build(tx, self_items <= other_items)
        elif op == "__ne__":
            if len(self_items) != len(other_items):
                return ConstantVariable.create(True)
            return VariableTracker.build(tx, not (self_items <= other_items))
        else:
            return VariableTracker.build(
                tx,
                cmp_name_to_op_mapping[op](self_items, other_items),
            )

    tp_methods = {
        "isdisjoint": Method(isdisjoint),
    }


class SetVariable(BaseSetVariable):  # noqa: RVT001
    """Represents a Python set during symbolic execution."""

    # PySet_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L2436
    _cpython_type = set

    def reduce_ex(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if type(self) is not SetVariable or not isinstance(args[0], ConstantVariable):
            return None
        # Let CPython validate the protocol. Use the tracked members in the
        # reduction so deepcopy can handle symbolic integers and shared keys.
        try:
            constructor, _, state = set().__reduce_ex__(args[0].value)
        except (TypeError, OverflowError) as exc:
            raise_observed_exception(type(exc), tx, args=list(exc.args))
        members = variables.ListVariable(
            self.unpack_var_sequence(tx), mutation_type=ValueMutationNew()
        )
        return variables.TupleVariable(
            [
                VariableTracker.build(tx, constructor),
                variables.TupleVariable([members]),
                VariableTracker.build(tx, state),
            ]
        )

    @classmethod
    def _from_native_items(cls, items: set[HashableTracker]) -> "SetVariable":
        # Take ownership of a fresh set without reinserting its stored keys.
        result = cls((), mutation_type=ValueMutationNew())
        result.items = items
        result._insertion_order = None
        return result

    def debug_repr(self) -> str:
        if self._input_keys is not None:
            return "{" + ", ".join(map(_item_debug_repr, self._input_keys)) + "}"
        if not self.items:
            return "set()"
        else:
            items: list[str] = []
            for v in self.items:
                vt = v.vt if isinstance(v, HashableTracker) else v
                val_str = _item_debug_repr(vt)
                items.append(val_str)
            return "{" + ", ".join(items) + "}"

    def python_type(self) -> type:
        return set

    def as_python_constant(self) -> Any:
        # Inspecting a closure (e.g. a torch.cond branch) can probe for a
        # constant even when its body only reads len(s). Convert the guarded
        # input keys directly, without specializing on the table layout.
        if self.source and self._input_keys is not None:
            if self._input_set is not None and _set_has_scalar_keys(self._input_set):
                return {k.as_python_constant() for k in self._input_keys}
            if not self.is_python_constant():
                return super().as_python_constant()
        return {k.vt.as_python_constant() for k in self.set_items}

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # set.__new__(cls, iterable=()); `self` is the SetBuiltinVariable
        # __new__ was found on, `args[0]` is the actual (possibly subclassed)
        # cls. set.__new__ (tp_new) ignores extra args *and* kwargs --
        # population happens later via __init__, called separately after
        # __new__ returns.
        if not args:
            return VariableTracker.tp_new_impl(self, tx, args, kwargs)
        if args[0].as_python_constant() is set:
            return SetVariable([], mutation_type=ValueMutationNew())
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], [], tx=tx
        )

    def _inplace_removals(self) -> tuple[list[HashableTracker], int | None] | None:
        if self._input_layout is None or not self.source:
            return None
        mask, finger, entries, dummies, _ = self._input_layout
        items = self.items
        if not isinstance(items, set):
            return None
        final_mask, final_finger, live_entries, final_dummies, _ = set_storage_layout(
            items
        )
        if mask != final_mask:
            return None
        original = {
            slot: key
            for (slot, _), key in zip(entries, self.original_items, strict=True)
        }
        for (slot, stored_hash), key in zip(live_entries, items, strict=True):
            old = original.pop(slot, None)
            if old is None or old.vt is not key.vt or hash(old) != stored_hash:
                return None
        if set(final_dummies) != set(dummies).union(original):
            return None
        return list(original.values()), final_finger if finger != final_finger else None

    def guard_distinct_inputs(self, side_effects) -> None:
        # A mutation visible through a second input can change even len(s).
        # An alias present at trace time already has a DUPLICATE_INPUT guard.
        for other in side_effects.id_to_variable.values():
            if type(other) is SetVariable and other is not self and other.source:
                install_guard(
                    self.make_guard(
                        functools.partial(
                            GuardBuilder.DISTINCT_SET_INPUTS, other=other.source
                        )
                    )
                )

    def _set_replay_call(
        self,
        cg: "PyCodegen",
        origin: "Source",
        *,
        private: bool,
        replayed_later: Collection[VariableTracker] = (),
    ):
        if self._replay_methods is None:
            raise AssertionError("set operations are unavailable for replay")

        def load_operand(arg: VariableTracker) -> None:
            # Private copies are built before replay. For deferred calls, only
            # snapshot an operand if its mutation could run before this read.
            if (
                not private
                and type(arg) is SetVariable
                and arg not in replayed_later
                and cg.tx.output.side_effects.is_modified(arg)
            ):
                cg.add_push_null(
                    lambda: cg.load_import_from(
                        "torch._C._dynamo.guards", "clone_set_with_keys"
                    )
                )
                cg(arg.source)
                cg.append_output(cg.create_load_const(None))
                cg.extend_output(create_call_function(2, False))
            else:
                cg(arg)

        # A private replay returns the modified copy, not the method result.
        if not private and len(self._replay_methods) == 1:
            method, args = self._replay_methods[0]
            cg(origin)
            cg.load_method(method)
            for arg in args:
                if arg is None:
                    cg(origin)
                else:
                    load_operand(arg)
            return create_call_method(len(args))

        methods: list[tuple[str, tuple[int, ...]]] = []
        operands: list[VariableTracker] = []
        for method, args in self._replay_methods:
            indices = []
            for arg in args:
                if arg is None:
                    indices.append(-1)  # An operation on the set itself.
                else:
                    indices.append(len(operands))
                    operands.append(arg)
            methods.append((method, tuple(indices)))
        cg.add_push_null(lambda: cg.load_import_from(__name__, "replay_set_methods"))
        cg(origin)
        cg.append_output(cg.create_load_const(tuple(methods)))
        for arg in operands:
            load_operand(arg)
        cg.append_output(create_instruction("BUILD_TUPLE", arg=len(operands)))
        cg.append_output(cg.create_load_const(private))
        return create_call_function(4, False)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        origin = self._copy_source or (
            self.source if type(self) is SetVariable else None
        )
        if (
            origin is not None
            and self._input_keys is None
            and self._has_new_cached_keys()
        ):
            origin = None
        if isinstance(origin, SetVariable):
            if {id(k) for k in self.items} == {id(k) for k in origin.items}:
                codegen(origin)
                codegen.load_method("copy")
                codegen.extend_output(create_call_method(0))
                return
        elif origin is not None:
            if self._copy_source is not None and self._replay_methods:
                if self._replay_methods == (("copy", ()),):
                    codegen(origin)
                    codegen.load_method("copy")
                    codegen.extend_output(create_call_method(0))
                else:
                    codegen.extend_output(
                        self._set_replay_call(codegen, origin, private=True)
                    )
                return
            removed: list[HashableTracker] = []
            added: list[HashableTracker] = []
            if self._input_keys is None:
                original = {id(k) for k in self.original_items}
                live = {id(k) for k in self.items}
                removed = [k for k in self.original_items if id(k) not in live]
                added = [k for k in self.items if id(k) not in original]
            if removed:
                # Reuse original members' cached hashes without invoking user code.
                codegen.add_push_null(
                    lambda: codegen.load_import_from(
                        "torch._C._dynamo.guards", "remove_set_members"
                    )
                )
                codegen(origin)
                codegen.load_method("copy")
                codegen.extend_output(create_call_method(0))
                codegen.foreach(k.vt for k in removed)
                codegen.append_output(
                    create_instruction("BUILD_TUPLE", arg=len(removed))
                )
                codegen.extend_output(create_call_function(2, False))
            elif self._copy_source is not None:
                codegen(origin)
                codegen.load_method("copy")
                codegen.extend_output(create_call_method(0))
            else:
                codegen.append_output(create_instruction("BUILD_SET", arg=0))
            if _needs_set_layout(codegen, added):
                raise NotImplementedError("set addition needs pending key state")
            for key in added:
                self._reconstruct_key(codegen, key)
                codegen.append_output(create_instruction("SET_ADD", arg=1))
            return

        items = self.items if isinstance(self.items, set) else self.set_items
        preserve = _needs_set_layout(codegen, items)
        dynamic = any(k._hash_is_identity for k in items)
        keys: Collection[HashableTracker] = items
        copy_sizes: tuple[int, ...] = ()
        if (
            dynamic
            and self._insertion_order is not None
            and len(items) == len(self._insertion_order)
            and {id(k) for k in items} == {id(k) for k in self._insertion_order}
        ):
            keys = self._insertion_order
            copy_sizes = self._copy_sizes
            preserve = preserve or bool(copy_sizes)
        slots = ()
        if not dynamic and type(self) is SetVariable:
            # Rebuilding in iteration order can swap colliding keys or lose
            # the pop cursor even when iteration still looks identical.
            slots = tuple(_SetSlot(hash(key)) for key in items)
            if not preserve:
                rebuilt = set(slots)
                preserve = tuple(rebuilt) != slots or set_storage_layout(
                    rebuilt
                ) != set_storage_layout(items)
        if preserve:
            if type(self) is not SetVariable:
                raise NotImplementedError("cannot clone a non-builtin set")
            if dynamic:
                codegen.add_push_null(
                    lambda: codegen.load_import_from(
                        __name__, "_rebuild_set_with_runtime_hashes"
                    )
                )
                nargs = 1
            else:
                template = clone_set_with_keys(items, slots)
                name = codegen.tx.output.install_global("__set_layout", template)
                codegen.add_push_null(
                    lambda: codegen.load_import_from(
                        "torch._C._dynamo.guards", "clone_set_with_keys"
                    )
                )
                codegen.append_output(codegen.create_load_global(name, add=True))
                nargs = 2
            for key in keys:
                self._reconstruct_key(codegen, key)
            codegen.append_output(create_instruction("BUILD_TUPLE", arg=len(keys)))
            if dynamic or any(k.set_insertion_hash is not None for k in items):
                hashes = tuple(k.set_insertion_hash for k in keys)
                codegen.append_output(codegen.create_load_const(hashes))
                nargs += 1
            if dynamic:
                codegen.append_output(codegen.create_load_const(copy_sizes))
                nargs += 1
            codegen.extend_output(create_call_function(nargs, False))
        else:
            for key in keys:
                self._reconstruct_key(codegen, key)
            codegen.append_output(create_instruction("BUILD_SET", arg=len(keys)))

    @staticmethod
    def _reconstruct_key(codegen: "PyCodegen", key: HashableTracker) -> None:
        # BUILD_SET precedes mutation replay. Initialize ordinary fields at
        # their insertion values without calling a custom setter twice.
        if key.set_key_fields is not None:
            for name, value in key.set_key_fields.items():
                codegen(value)
                codegen(key.vt)
                codegen.store_attr(name)
        elif isinstance(key.vt, (variables.TupleVariable, FrozensetVariable)):
            VariableTracker.visit(_check_set_key_reconstruction, key.vt)
        else:
            _check_set_key_reconstruction(key.vt)
        codegen(key.vt)

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from ..exc import raise_type_error

        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    @_record_set_operation
    def add(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        self._add_key(_set_key(args[0]))
        return ConstantVariable.create(None)

    def pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        discard_result: bool = False,
    ) -> VariableTracker:
        sourced_result = None
        if (
            not discard_result
            and self.source
            and self._input_set
            and self._replay_methods == ()
        ):
            value = set_peek_pop(self._input_set)
            if type(value) in (int, tuple):
                # Read the selected key from the caller before replay. A tuple
                # can contain a different tensor on every invocation.
                sourced_result = VariableTracker.build(
                    tx, value, source=SetPopSource(self.source)
                )
        defer_layout = (
            (discard_result or sourced_result is not None)
            and self._replay_methods is not None
            and self.source is not None
        )
        if defer_layout and self._pending_pop_items is not None:
            items = self._pending_pop_items
        elif defer_layout and self._input_set:
            items = self._materialize_input()
        else:
            items = self.items
        if isinstance(items, set):
            if not items:
                raise_observed_exception(KeyError, tx, args=["pop from an empty set"])
            if defer_layout:
                # Replay uses the actual cursor. Observing the survivors still
                # needs the trace-time identity of the removed member.
                self._pending_pop_items = items
                self.__dict__.pop("items", None)
            else:
                self._guard_pop_position()
            tx.output.side_effects.mutation(self)
            if self._replay_methods is not None:
                self._replay_methods += (("pop", ()),)
            self._insertion_order = None
            popped = items.pop().vt
            return sourced_result if sourced_result is not None else popped

        try:
            key = self.set_items.pop()
        except KeyError as e:
            raise_observed_exception(KeyError, tx, args=list(e.args))
        tx.output.side_effects.mutation(self)
        # Reuse the selected key's cached hash for deletion.
        items.pop(key)
        return key.vt

    @_record_set_operation
    def intersection_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        items = self.items
        if isinstance(items, set):
            tx.output.side_effects.mutation(self)
            if not args or (len(args) == 1 and args[0].realize() is self):
                items.intersection_update()
            else:
                self._replay_methods = None
                self._insertion_order = None
                items.intersection_update(
                    *(
                        self._iter_operand_keys(tx, arg, "intersection_update")
                        for arg in args
                    )
                )
            return ConstantVariable.create(None)
        # Filtering the original keys would keep the wrong object when
        # intersection selects an equal member from the other operand.
        if pyset_check(self):
            kept = self._native_intersection(tx, args)
        else:
            kept = dict(self.items)
            for other in args:
                other_keys = set(self._operand_keys(tx, other))
                kept = {k: v for k, v in kept.items() if k in other_keys}
        tx.output.side_effects.mutation(self)
        self.items.clear()
        if isinstance(self.items, dict) and isinstance(kept, set):
            # Rebuild the replay mapping without comparing unique keys again.
            with _copy_unique_keys(kept):
                self._update_keys(kept)
        else:
            self._update_keys(kept)
        return ConstantVariable.create(None)

    @_record_set_operation
    def difference_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        if isinstance(self.items, set):
            self._replay_methods = None
            self._insertion_order = None
            self.items.difference_update(
                *(self._iter_operand_keys(tx, arg, "difference_update") for arg in args)
            )
            return ConstantVariable.create(None)
        for other in args:
            for key in self._operand_keys(tx, other):
                self._discard_key(key)
        return ConstantVariable.create(None)

    @_record_set_operation
    def symmetric_difference_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if isinstance(self.items, set):
            tx.output.side_effects.mutation(self)
            self._replay_methods = None
            self._insertion_order = None
            self.items.symmetric_difference_update(
                self._iter_operand_keys(tx, args[0], "symmetric_difference_update")
            )
            return ConstantVariable.create(None)
        other = dict.fromkeys(
            self._operand_keys(tx, args[0]), BaseSetVariable._default_value()
        )
        new_items = {k: v for k, v in self._items_as_dict().items() if k not in other}
        new_items.update({k: v for k, v in other.items() if k not in self.items})
        tx.output.side_effects.mutation(self)
        self.items.clear()
        self._update_keys(new_items)
        return ConstantVariable.create(None)

    @_record_set_operation
    def update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        tx.output.side_effects.mutation(self)
        if isinstance(self.items, set):
            for arg in args:
                keys = self._iter_operand_keys(tx, arg, "update")
                if not isinstance(keys, (set, dict)):
                    # General iterables insert one member at a time. Keep
                    # the native bulk path for sets and dictionaries.
                    for key in keys:
                        self._add_key(key)
                else:
                    self._replay_methods = None
                    self._insertion_order = None
                    self.items.update(keys)
            return ConstantVariable.create(None)
        for other in args:
            for key in self._operand_keys(tx, other):
                self._add_key(key)
        return ConstantVariable.create(None)

    @_record_set_operation
    def remove(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        key = HashableTracker(self._lookup_key(tx, args[0]))
        try:
            self._remove_key(key)
        except KeyError:
            raise_observed_exception(KeyError, tx, args=[args[0]])
        tx.output.side_effects.mutation(self)
        return ConstantVariable.create(None)

    @_record_set_operation
    def discard(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        key = HashableTracker(self._lookup_key(tx, args[0]))
        before = len(self.items)
        self._discard_key(key)
        if len(self.items) != before:
            tx.output.side_effects.mutation(self)
        return ConstantVariable.create(None)

    def clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        tx.output.side_effects.mutation(self)
        self.items.clear()
        if type(self) is SetVariable and not self.source and self._input_set is None:
            self._insertion_order = []
            self._copy_sizes = ()
            if isinstance(self._copy_source, SetVariable):
                self._copy_source = None
        if self._replay_methods is not None:
            self._replay_methods += (("clear", ()),)
        return ConstantVariable.create(None)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builtin import SetBuiltinVariable

        if type(self) is SetVariable:
            no_keywords(tx, "set", kwargs)
            check_positional(tx, "set", len(args), 0, 1)
            self.clear(tx, [], {})
            if args:
                self.update(tx, args, {})
            return ConstantVariable.create(None)
        temp_set_vt = SetBuiltinVariable().call_function(tx, args, kwargs)  # noqa: RVT001
        tx.output.side_effects.mutation(self)
        self.items.clear()
        self._update_keys(temp_set_vt.items)  # type: ignore[attr-defined]
        return ConstantVariable.create(None)

    def nb_inplace_or_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1340-L1350
        if not pyanyset_check(other):
            return ConstantVariable.create(NotImplemented)

        if type(self) is SetVariable:
            SetVariable.update(self, tx, [other], {})
            return self
        tx.output.side_effects.mutation(self)
        self._update_keys(other.items)  # type: ignore[missing-attribute]
        return self

    def nb_inplace_subtract_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L1814-L1828
        if not pyanyset_check(other):
            return ConstantVariable.create(NotImplemented)

        if type(self) is SetVariable:
            SetVariable.difference_update(self, tx, [other], {})
            return self
        tx.output.side_effects.mutation(self)
        for k in list(other.items):  # type: ignore[missing-attribute]
            self._discard_key(k)
        return self

    def nb_inplace_and_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1520-L1536 (set_iand)
        if not pyanyset_check(other):
            return ConstantVariable.create(NotImplemented)

        # set.__iand__ uses the internal helper, bypassing a subclass override.
        SetVariable.intersection_update(self, tx, [other], {})
        return self

    def nb_inplace_xor_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1992-L2004 (set_ixor)
        if not pyanyset_check(other):
            return ConstantVariable.create(NotImplemented)

        # set.__ixor__ uses the internal helper, bypassing a subclass override.
        SetVariable.symmetric_difference_update(self, tx, [other], {})
        return self

    tp_methods = {
        "__contains__": Method.from_slot(BaseSetVariable.sq_contains_impl),
        "__reduce_ex__": Method(reduce_ex),
        "intersection": Method(BaseSetVariable.intersection),
        "union": Method(BaseSetVariable.union),
        "difference": Method(BaseSetVariable.difference),
        "symmetric_difference": Method(BaseSetVariable.symmetric_difference),
        "issubset": Method(BaseSetVariable.issubset),
        "issuperset": Method(BaseSetVariable.issuperset),
        "copy": Method(BaseSetVariable.copy),
        "add": Method(add),
        "pop": Method(pop),
        "intersection_update": Method(intersection_update),
        "difference_update": Method(difference_update),
        "symmetric_difference_update": Method(symmetric_difference_update),
        "update": Method(update),
        "remove": Method(remove),
        "discard": Method(discard),
        "clear": Method(clear),
    }


class OrderedSetClassVariable(VariableTracker):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def as_python_constant(self) -> type[OrderedSet[Any]]:
        return OrderedSet

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name == "__new__":
            if len(args) != 2 or kwargs:
                raise_args_mismatch(
                    tx,
                    name,
                    "OrderedSet.__new__ only accepts one arg",
                    f"{len(args)} args and {len(kwargs)} kwargs",
                )

            return variables.OrderedSetVariable([], mutation_type=ValueMutationNew())

        # OrderedSet has methods set lacks (_from_dict, __reversed__, ...) and
        # the receiver may be missing altogether (OrderedSet.union()); neither
        # is ours to handle, so fall through instead of raising internally.
        resolved_fn = getattr(set, name, None)
        if (
            resolved_fn in set_methods
            and args
            and isinstance(args[0], variables.OrderedSetVariable)
        ):
            return args[0].call_method(tx, name, args[1:], kwargs)

        fn = getattr(OrderedSet, name, None)
        if isinstance(fn, types.FunctionType):
            # Any other receiver (a plain set, a frozenset, a subclass instance,
            # or none at all): run OrderedSet's own Python method, which is what
            # CPython does, so the result or the exception is the eager one.
            from .builder import SourcelessBuilder

            return SourcelessBuilder.create(tx, fn).call_function(tx, args, kwargs)

        return super().call_method(tx, name, args, kwargs)

    def call_function(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "OrderedSetVariable":
        # tp_new + tp_init: the argument handling lives in tp_init_impl so the
        # constructor and an explicit __init__ call cannot drift apart.
        var = variables.OrderedSetVariable([], mutation_type=ValueMutationNew())
        var.tp_init_impl(tx, args, kwargs)
        return var


class OrderedSetVariable(BaseSetVariable):  # noqa: RVT001
    """``torch.utils._ordered_set.OrderedSet``, an insertion-ordered set.

    OrderedSet is a pure-Python ``collections.abc.MutableSet``, not a subclass
    of ``set`` (see #192874), so this is a sibling of SetVariable under
    BaseSetVariable rather than a subclass of it. Its named-method surface is
    the same as ``set``'s, mutators included, so the ``set`` implementations
    are registered in ``tp_methods`` below. What OrderedSet does differently
    is overridden here: insertion order is observable (iteration, ``repr``,
    ``pop`` and reconstruction all follow it), and the in-place operators are
    ``MutableSet``'s, which accept any iterable and mutate in place.
    """

    _cpython_type = OrderedSet
    # OrderedSet.__iter__ returns iter(self._dict).
    iterator_cls = DictKeysIterator

    def method_flags_type(self) -> type:
        # OrderedSet is pure-Python (no C ml_flags); its named methods mirror
        # set's arities, so derive MethodFlags from set to enforce them.
        return set

    def _get_internal_dict(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # OrderedSet is backed by a dict (self._dict). Expose it so inlined
        # OrderedSet methods (e.g. __contains__ -> `elem in self._dict`) trace
        # natively instead of graph-breaking on an unmodeled attribute.
        from .dicts import ConstDictVariable

        return ConstDictVariable(
            self._items_as_dict(), mutation_type=ValueMutationNew()
        )  # type: ignore[bad-argument-type]

    tp_members = {"_dict": Member(_get_internal_dict, readonly_setter)}

    # A passed-in OrderedSet is guarded through its ``_dict`` (DICT_KEYS_MATCH
    # and key order on ``AttrSource(source, "_dict")``, installed by the
    # builder), which already pins membership and iteration order. The per-key
    # SET_CONTAINS guard and the key-order registration BaseSetVariable adds
    # for the object's own source are both wrong here: SET_CONTAINS evaluates
    # ``set.__contains__`` on an OrderedSet, and the guard manager expects a
    # dict at a key-order source.
    def install_set_contains_guard(
        self, tx: "InstructionTranslatorBase", args: list[VariableTracker]
    ) -> None:
        pass

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.iterator_cls.create(self.items)

    def debug_repr(self) -> str:
        if not self.items:
            return "OrderedSet([])"
        else:
            items: list[str] = []
            for k in self.items:
                key_str = _item_debug_repr(k.vt)
                items.append(key_str)
            return "OrderedSet([" + ", ".join(items) + "])"

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        # self.items is insertion-ordered; set_items is a set and would not be.
        items = ", ".join(tracked_repr(tx, item.vt) for item in self.items)
        return VariableTracker.build(tx, f"{self.python_type_name()}([{items}])")

    def as_python_constant(self) -> OrderedSet[Any]:
        return OrderedSet([k.vt.as_python_constant() for k in self.items])

    def python_type(self) -> type[OrderedSet[Any]]:
        return OrderedSet

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.load_import_from("torch.utils._ordered_set", "OrderedSet")
        )
        codegen.foreach([x.vt for x in self.items])
        codegen.append_output(create_instruction("BUILD_LIST", arg=len(self.items)))
        codegen.extend_output(create_call_function(1, False))

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # OrderedSet.__contains__ is ``elem in self._dict``: an unhashable key
        # raises TypeError. set_contains's coerce-a-set-key-to-frozenset
        # special case is set's, not OrderedSet's. remove and discard go
        # through here first, so they raise the same way.
        if not is_hashable(item):
            raise_type_error(tx, f"unhashable type: '{item.python_type_name()}'")
        return VariableTracker.build(tx, item in self)

    def reversed_(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # OrderedSet.__reversed__ is reversed(self._dict): reverse insertion
        # order. Key order of a passed-in OrderedSet is already guarded.
        keys: list[VariableTracker] = [k.vt for k in reversed(list(self.items))]
        return variables.ListIteratorVariable(keys, mutation_type=ValueMutationNew())

    def pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # OrderedSet.pop is dict.popitem: the most recently inserted element,
        # not the arbitrary one set.pop returns.
        if not self.items:
            raise_observed_exception(KeyError, tx, args=["pop from an empty set"])
        tx.output.side_effects.mutation(self)
        key, _ = self._items_as_dict().popitem()
        return key.vt

    # ``reverse`` is deliberately ignored by the |, & and ^ slots: in
    # collections.abc.Set ``__ror__``, ``__rand__`` and ``__rxor__`` are the
    # forward methods, so ``some_set | ordered_set`` runs ``ordered_set.__or__``
    # and the OrderedSet's elements come first either way. Only ``-`` has a
    # distinct ``__rsub__``, handled below.
    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # OrderedSet does not inherit from Python set, so BaseSetVariable.nb_or_impl
        # won't work due to the PyAnySet_Check
        return super().call_method(tx, "union", [other], {})

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Set.__and__ (and __rand__, the same function) yields in the order of
        # the *other* operand: ``self._from_iterable(v for v in other if v in
        # self)``. OrderedSet.__and__ first swaps the operands when the other
        # is an OrderedSet longer than self, so that case comes out in self's
        # order. intersection() differs: it copies self and discards, so it
        # keeps self's order.
        other_keys = self._operand_keys(tx, other)
        if isinstance(other, OrderedSetVariable) and len(self.items) < len(other_keys):
            keys: list[HashableTracker] = [k for k in self.items if k in other.items]
        else:
            keys = [k for k in other_keys if k in self.items]
        return OrderedSetVariable(keys, mutation_type=ValueMutationNew())

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # OrderedSet does not inherit from Python set, so BaseSetVariable.nb_xor_impl
        # won't work due to the PyAnySet_Check
        return super().call_method(tx, "symmetric_difference", [other], {})

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        if reverse:
            # Set.__rsub__: ``self._from_iterable(v for v in other if v not in
            # self)``. The left operand can be any iterable, and the result is
            # an OrderedSet, not the left operand's type.
            keys = [k for k in self._operand_keys(tx, other) if k not in self.items]
            return OrderedSetVariable(keys, mutation_type=ValueMutationNew())
        return self.call_method(tx, "difference", [other], {})

    # The in-place slots are MutableSet's, not set's: they accept any iterable
    # and mutate in place. set's slots return NotImplemented for a non-set
    # operand, which would fall back to the binary operator and rebind the
    # name to a new object.
    def nb_inplace_or_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        self.call_method(tx, "update", [other], {})
        return self

    def nb_inplace_and_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        self.call_method(tx, "intersection_update", [other], {})
        return self

    def nb_inplace_xor_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        self.call_method(tx, "symmetric_difference_update", [other], {})
        return self

    def nb_inplace_subtract_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        self.call_method(tx, "difference_update", [other], {})
        return self

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not args and set(kwargs) == {"iterable"}:
            # OrderedSet(iterable=...): the parameter's name in __init__.
            args = [kwargs["iterable"]]
        elif len(args) > 1 or kwargs:
            raise_args_mismatch(
                tx,
                "OrderedSet",
                "OrderedSet only accepts one arg",
                f"{len(args)} args and {len(kwargs)} kwargs",
            )

        # OrderedSet(iterable=None): the documented empty constructor.
        items = (
            []
            if len(args) == 0 or args[0].is_constant_none()
            else unpack_iterable(tx, args[0])
        )
        # Build first, mutate second: eager __init__ hashes every element via
        # dict.fromkeys before touching _dict, so a TypeError leaves the set
        # unchanged. Clearing first would empty it on the caught-exception path.
        new_items = {}
        for item in items:
            # pyrefly: ignore [bad-argument-type]
            new_items[HashableTracker(item.realize())] = (
                BaseSetVariable._default_value()
            )
        tx.output.side_effects.mutation(self)
        self.items.clear()
        self.items.update(new_items)
        return ConstantVariable.create(None)

    tp_methods = {
        "intersection": Method(BaseSetVariable.intersection),
        "union": Method(BaseSetVariable.union),
        "difference": Method(BaseSetVariable.difference),
        "symmetric_difference": Method(BaseSetVariable.symmetric_difference),
        "issubset": Method(BaseSetVariable.issubset),
        "issuperset": Method(BaseSetVariable.issuperset),
        "copy": Method(BaseSetVariable.copy),
        "add": Method(SetVariable.add),
        "pop": Method(pop),
        "intersection_update": Method(SetVariable.intersection_update),
        "difference_update": Method(SetVariable.difference_update),
        "symmetric_difference_update": Method(SetVariable.symmetric_difference_update),
        "update": Method(SetVariable.update),
        "remove": Method(SetVariable.remove),
        "discard": Method(SetVariable.discard),
        "clear": Method(SetVariable.clear),
        "__reversed__": Method(reversed_),
    }


class FrozensetVariable(BaseSetVariable):  # noqa: RVT001
    # PyFrozenSet_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L2526
    _cpython_type = frozenset

    def debug_repr(self) -> str:
        if not self.items:
            return "frozenset()"
        else:
            items: list[str] = []
            for k in self.items:
                key_str = _item_debug_repr(k.vt)
                items.append(key_str)
            return "frozenset({" + ", ".join(items) + "})"

    def python_type(self) -> type:
        return frozenset

    def as_python_constant(self) -> Any:
        return frozenset({k.vt.as_python_constant() for k in self.set_items})

    def tp_new_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # frozenset.__new__(cls, iterable=()); `self` is the
        # FrozenSetBuiltinVariable __new__ was found on, `args[0]` is the
        # actual (possibly subclassed) cls. frozenset is immutable:
        # frozenset.__new__ (tp_new) populates contents directly from the
        # iterable, since frozenset.__init__ is a no-op, and (unlike set)
        # rejects kwargs.
        if not args:
            return VariableTracker.tp_new_impl(self, tx, args, kwargs)
        # frozenset_new: https://github.com/python/cpython/blob/v3.13.3/Objects/setobject.c
        cls = args[0].as_python_constant()
        if cls is frozenset or cls.__init__ is frozenset.__init__:
            no_keywords(tx, "frozenset", kwargs)
        check_positional(tx, cls.__name__, len(args) - 1, 0, 1)
        if cls is frozenset:
            init_args = unpack_iterable(tx, args[1]) if len(args) > 1 else []
            return FrozensetVariable(init_args, mutation_type=ValueMutationNew())
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], args[1:], tx=tx
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_global("frozenset"),
                ]
            )
        )
        codegen.foreach([x.vt for x in self.set_items])
        codegen.extend_output(
            [
                create_instruction("BUILD_LIST", arg=len(self.set_items)),
                *create_call_function(1, False),
            ]
        )

    def copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is FrozensetVariable:
            return self
        return BaseSetVariable.copy(self, tx, args, kwargs)

    def difference(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        r = BaseSetVariable.difference(self, tx, args, kwargs)
        return FrozensetVariable(r.items)  # type: ignore[attr-defined]

    def intersection(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        r = BaseSetVariable.intersection(self, tx, args, kwargs)
        return FrozensetVariable(r.items)  # type: ignore[attr-defined]

    def symmetric_difference(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        r = BaseSetVariable.symmetric_difference(self, tx, args, kwargs)
        return FrozensetVariable(r.items)  # type: ignore[attr-defined]

    tp_methods = {
        "__contains__": Method.from_slot(BaseSetVariable.sq_contains_impl),
        "copy": Method(copy),
        "difference": Method(difference),
        "intersection": Method(intersection),
        "symmetric_difference": Method(symmetric_difference),
        "union": Method(BaseSetVariable.union),
        "issubset": Method(BaseSetVariable.issubset),
        "issuperset": Method(BaseSetVariable.issuperset),
    }

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # frozenset is immutable. Calling __init__ again shouldn't have any effect.
        return ConstantVariable.create(None)

    def is_hashable(self) -> bool:
        return True

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # frozenset is hashable, unlike set (SetVariable.tp_hash_impl raises TypeError).
        # CPython frozenset_hash: https://github.com/python/cpython/blob/e76aa128fe/Objects/setobject.c#L769
        from .hashable import RawHash
        from .object_protocol import generic_hash_impl

        if self.is_python_constant():
            return hash(self.as_python_constant()), False
        is_fake = False
        raw_hashes = []
        for item in self.set_items:
            h, fake = generic_hash_impl(tx, item.vt)
            is_fake = is_fake or fake
            raw_hashes.append(RawHash(h))
        return hash(frozenset(raw_hashes)), is_fake


class DictKeySetVariable(DictViewSetSlots, BaseSetVariable):
    """A ``dict_keys`` view passed into the compiled region.

    ``dict_keys`` is a ``collections.abc.Set``, not a ``set``: it has no named
    set method other than ``isdisjoint``, and its number slots (``dictviews_or``
    and friends) accept any iterable rather than requiring another set.
    ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4667-L4790
    """

    iterator_cls = DictKeysIterator

    def debug_repr(self) -> str:
        if not self.items:
            return "dict_keys([])"
        else:
            items: list[str] = []
            for k in self.items:
                key_str = _item_debug_repr(k.vt)
                items.append(key_str)
            return "dict_keys([" + ", ".join(items) + "])"

    def install_set_contains_guard(
        self, tx: "InstructionTranslatorBase", args: list[VariableTracker]
    ) -> None:
        # Already EQUALS_MATCH guarded
        pass

    @property
    def set_items(self) -> Any:
        return self.items

    def python_type(self) -> type:
        from ..utils import dict_keys

        return dict_keys

    def as_python_constant(self) -> Any:
        return dict.fromkeys(
            {k.vt.as_python_constant() for k in self.set_items}, None
        ).keys()

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> "VariableTracker":
        # dictview_repr in Objects/dictobject.c: the type name around a list repr.
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "...")
            items = ", ".join(tracked_repr(tx, k.vt) for k in self.items)
        return VariableTracker.build(tx, f"dict_keys([{items}])")
