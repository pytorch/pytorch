"""
Set-related variable tracking classes for PyTorch Dynamo.

This module implements variable tracking for different types of set-like objects:
- Regular Python sets (set)
- Frozen sets (frozenset)
- Ordered sets (torch.utils._ordered_set.OrderedSet)
- Dictionary key sets (dict_keys views used as sets)

These classes are responsible for tracking set operations during graph compilation,
maintaining proper guards for set mutations and element existence checks.

The implementation uses a special HashableTracker wrapper to handle set elements
while preserving proper aliasing semantics. Sets are modeled internally as
dictionaries with None values.
"""

import functools
import operator
import types
from collections.abc import Iterable, Iterator
from typing import Any, cast, TYPE_CHECKING

import torch
from torch._C._dynamo.guards import dict_version
from torch.utils._ordered_set import OrderedSet

from .. import variables
from ..bytecode_transformation import create_call_function, create_instruction
from ..exc import (
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    unimplemented_identity,
)
from ..guards import (
    _replay_set_mutations,
    _safe_set_replay_key,
    _set_copy_order,
    _set_layout_matches,
    GuardBuilder,
    install_guard,
    strip_local_scope,
)
from ..source import (
    ConstDictKeySource,
    is_constant_source,
    is_from_local_source,
    NonSerializableSetGetItemSource,
    TypeSource,
)
from ..utils import (
    _item_debug_repr,
    check_constant_args,
    check_positional,
    cmp_name_to_op_mapping,
    get_type_mro_no_user_code,
    istype,
    lazily_unpack,
    no_keywords,
    raise_args_mismatch,
    set_methods,
    tracked_repr,
    unpack_iterable,
)
from .base import Member, Method, readonly_setter, ValueMutationNew, VariableTracker
from .constant import ConstantVariable
from .hashable import (
    _guard_key_equalities,
    guard_key_collisions,
    HashableTracker,
    invalidate_key_summary,
    is_hashable,
    ordered_key_iteration,
    store_item,
)
from .object_protocol import (
    generic_getiter,
    mro_attr_source,
    mro_lookup,
    pyanydict_checkexact,
    pyanyset_check,
    pyfrozendict_checkexact,
    pyset_check,
    repr_guard,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._guards import Source


# [Adding a new supported class within the keys of SetVariable]
# see steps outlined for ConstDictVariable


def iter_ordered_dict_set_keys(
    tx: "InstructionTranslatorBase", mapping: VariableTracker
) -> "Iterator[HashableTracker]":
    # CPython only reuses stored hashes for exact dicts. An OrderedDict
    # iterator hashes each key to find its node, then the set hashes it again.
    for key in lazily_unpack(tx, generic_getiter(tx, mapping)):
        yield HashableTracker(key)


def set_copy(obj: "BaseSetVariable") -> "BaseSetVariable":
    """Mirrors CPython's internal `set_copy` (Objects/setobject.c).

    Always allocates a fresh set/frozenset with a shallow-copied items dict.
    Distinct from the user-visible `.copy()` method, which preserves identity
    for exact frozenset (`frozenset_copy`).  Use this for binary-op scratch
    storage so mutations don't bleed into the input.
    """
    if isinstance(obj, FrozensetVariable) and obj.copy_source:
        # A second bulk copy retains its already compact slots without comparing keys.
        with ordered_key_iteration("identity"):
            return obj._new_set(obj.items)
    return obj._copy_set()


def _atomic_set_member(kind: type) -> bool:
    return any(kind is t for t in (int, str, bytes, bool, float, complex, type(None)))


def _contains_builtin_method(value: object) -> bool:
    from .builder import bound_builtin_method_descriptor

    pending = [value]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        kind = type(value)
        if issubclass(kind, (tuple, frozenset)):
            if id(value) in seen:
                continue
            seen.add(id(value))
            if issubclass(kind, tuple):
                pending.extend(tuple.__iter__(cast(tuple[object, ...], value)))
            else:
                pending.extend(frozenset.__iter__(cast(frozenset[object], value)))
        elif bound_builtin_method_descriptor(value) is not None:
            return True
    return False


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

    # Sequential insertion order recreates a local set table until its entries change.
    sequential_version: int | None = None

    CONTAINS_GUARD = GuardBuilder.SET_CONTAINS
    NOT_CONTAINS_GUARD = GuardBuilder.SET_NOT_CONTAINS

    _nonvar_fields = {
        # Same reason as ConstDictVariable.original_items: a construction-time
        # snapshot read only for still-live keys, so traversing it would make
        # removed elements look reachable.  Here the mismatch is even wider --
        # reconstruct emits set_items and never consults original_items at all.
        "original_items",
        "seed_mapping",
        "insertion_history",
        "bytecode_frozenset",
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
            # CPython snapshots the keys before calling any element's __repr__.
            keys = (
                tuple(self._iteration_items(tx))
                if self.copy_source
                or self.dict_seed_size
                or isinstance(self, FrozensetVariable)
                and self.union_operands
                or type(self) is FrozensetVariable
                and self.source
                else self.set_items
            )
            items = ", ".join(tracked_repr(tx, item.vt) for item in keys)
        if self.python_type() is set:
            return VariableTracker.build(tx, f"{{{items}}}")
        return VariableTracker.build(tx, f"{name}({{{items}}})")

    def __init__(
        self,
        items: Iterable[VariableTracker | HashableTracker],
        *,
        bytecode_frozenset: frozenset[Any] | None = None,
        dict_seed_size: int = 0,
        seed_mapping: "variables.ConstDictVariable | variables.FrozenDictVariable | None" = None,
        copy_source: "Source | None" = None,
        **kwargs: Any,
    ) -> None:
        # .clone() passes these arguments in kwargs but they're recreated below
        kwargs.pop("insertion_history", None)
        kwargs.pop("pop_offsets", None)
        if "original_items" in kwargs:
            kwargs.pop("original_items")
        if "should_reconstruct_all" in kwargs:
            kwargs.pop("should_reconstruct_all")

        super().__init__(**kwargs)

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
                # pyrefly: ignore [bad-argument-type]
                hashable_items.append(HashableTracker(item.realize()))
        # Internal representation as dict allows for simple integration with
        # OrderedSet, notably polyfills. Using set moves complexity to OrderedSet
        if hashable_items:
            guard_key_collisions(hashable_items)
        self.items = dict.fromkeys(hashable_items, BaseSetVariable._default_value())
        self.should_reconstruct_all = (
            not is_from_local_source(self.source) if self.source else True
        )
        self.bytecode_frozenset = bytecode_frozenset
        self.seed_mapping = seed_mapping
        self.dict_seed_size = dict_seed_size
        self.copy_source = copy_source
        self.insertion_history: list[HashableTracker] | None = []
        self.pop_offsets: tuple[int, ...] = ()
        self.original_items = dict.fromkeys(
            hashable_items, BaseSetVariable._default_value()
        )

    @property
    def set_items(self) -> set["HashableTracker"]:
        return set(self.items.keys())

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
        return all(k.vt.is_python_constant() for k in self.set_items)

    def _hashable_key(self, value: VariableTracker) -> HashableTracker:
        key = HashableTracker(value)
        guard_key_collisions(self.items, (key,))
        return key

    def _insert_key(self, key: HashableTracker) -> None:
        previous_size = len(self.items)
        store_item(self.items, key, BaseSetVariable._default_value())
        if self.insertion_history is not None and len(self.items) > previous_size:
            if previous_size + len(self.pop_offsets) == len(self.original_items) + len(
                self.insertion_history
            ):
                self.insertion_history.append(key)
            else:
                # A removal before an insertion can change the probe sequence.
                self.insertion_history = None

    def _clear_items(self) -> None:
        if self.pop_offsets:
            # Replacing the table discards the holes left by the recorded pops.
            self.insertion_history = None
        self.items.clear()
        invalidate_key_summary(self.items)

    def _update_items(self, items: dict[HashableTracker, VariableTracker]) -> None:
        if items:
            self.insertion_history = None
        if guard_key_collisions(self.items, items) is None:
            self.items.update(items)
        else:
            for key in items:
                self._insert_key(key)

    def __contains__(self, vt: VariableTracker) -> bool:
        if not isinstance(vt, VariableTracker):
            raise AssertionError(f"Expected VariableTracker, got {type(vt)}")
        # Use is_hashable as a side-effect-free pre-check.  We can't catch
        # ObservedTypeError from HashableTracker because it modifies
        # tx.exn_vt_stack as a side effect.
        if not is_hashable(vt):
            return False
        key = self._hashable_key(vt)
        return self._contains_key(key)

    def has_new_items(self) -> bool:
        return self.should_reconstruct_all or any(
            # pyrefly: ignore [bad-argument-type]
            self.is_new_item(self.original_items.get(key.vt), value)
            for key, value in self.items.items()
        )

    def is_new_item(
        self, value: VariableTracker | None, other: VariableTracker
    ) -> bool:
        if value and value.is_realized() and other.is_realized():
            return id(value.realize()) != id(other.realize())
        return id(value) != id(other)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return [x.vt for x in self._iteration_items(tx)]

    def clone(self, **kwargs: Any) -> VariableTracker:
        from torch._dynamo.variables.base import AttributeMutationNew, ValueMutationNew

        if isinstance(
            kwargs.get("mutation_type"), (ValueMutationNew, AttributeMutationNew)
        ):
            kwargs["source"] = None
        return super().clone(**kwargs)

    def install_set_contains_guard(
        self, tx: "InstructionTranslatorBase", key: HashableTracker, contains: bool
    ) -> None:
        if not self.source or key.has_builtin_method:
            return

        if tx.output.side_effects.is_modified(self):
            return

        if key.vt.source is None and key.vt.is_python_constant():
            guard_fn = (
                type(self).CONTAINS_GUARD if contains else type(self).NOT_CONTAINS_GUARD
            )
            install_guard(
                self.make_guard(
                    functools.partial(
                        guard_fn,
                        key=key.vt.as_python_constant(),
                    )
                )
            )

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
        result = VariableTracker.build(tx, res)
        if isinstance(result, BaseSetVariable):
            result.insertion_history = None
        return result

    def _copy_insertions(self) -> tuple[object, ...] | None:
        if self.insertion_history is None:
            return None
        values = []
        for key in self.insertion_history:
            if not ConstantVariable.is_constant_vt(key.vt):
                return None
            values.append(key.vt.value)
        return tuple(values)

    def _reconstruct_mutations(
        self, codegen: "PyCodegen", insertions: tuple[HashableTracker, ...]
    ) -> None:
        start = 0
        for index, stop in enumerate((*self.pop_offsets, len(insertions))):
            if stop > start:
                codegen.foreach([key.vt for key in insertions[start:stop]])
                codegen.append_output(
                    create_instruction("BUILD_TUPLE", arg=stop - start)
                )
                codegen.append_output(create_instruction("SET_UPDATE", arg=1))
            if index < len(self.pop_offsets):
                codegen.dup_top()
                codegen.load_method("pop")
                codegen.call_method(0)
                codegen.pop_top()
            start = stop

    def _reconstruct_dict_seed(self, codegen: "PyCodegen") -> bool:
        if self.insertion_history is None:
            return False
        if not self.dict_seed_size and self.seed_mapping is None:
            return False
        known = (*self.original_items, *self.insertion_history)
        if len(known) < self.dict_seed_size or len(known) != len(self.items) + len(
            self.pop_offsets
        ):
            return False
        insertions = known[self.dict_seed_size :]
        rebuild_seed = self.seed_mapping is None or self.seed_mapping.source is None
        if (insertions or self.pop_offsets and rebuild_seed) and not all(
            ConstantVariable.is_constant_vt(key.vt)
            and _safe_set_replay_key(key.vt.value)
            for key in known
        ):
            # A removed local key may no longer be reconstructible. Re-emitting an
            # addition could also repeat user hash or equality callbacks.
            return False
        ctor = "frozenset" if isinstance(self, FrozensetVariable) else "set"
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", ctor))
        if self.seed_mapping is not None and self.seed_mapping.source:
            # A bulk conversion reuses the stored hashes and pre-sizes the table.
            codegen(self.seed_mapping.source)
        else:
            if isinstance(self.seed_mapping, variables.FrozenDictVariable):
                self.seed_mapping.check_reconstruction()
            for key in known[: self.dict_seed_size]:
                codegen(key.vt)
                codegen.append_output(codegen.create_load_const(None))
            codegen.append_output(
                create_instruction("BUILD_MAP", arg=self.dict_seed_size)
            )
        codegen.extend_output(create_call_function(1, False))
        self._reconstruct_mutations(codegen, insertions)
        return True

    def _reconstruct_copy(self, codegen: "PyCodegen") -> bool:
        if self.copy_source is None:
            return False
        insertions = self._copy_insertions()
        if insertions is None or len(self.items) + len(self.pop_offsets) != len(
            self.original_items
        ) + len(insertions):
            return False
        if (
            insertions
            and _set_copy_order(
                codegen.tx.output.resolve_source_value(self.copy_source),
                insertions,
                self.pop_offsets,
            )
            is None
        ):
            return False
        # The source can contain holes that a sequence of insertions cannot reproduce.
        frozen = isinstance(self, FrozensetVariable)
        if frozen:
            codegen.add_push_null(
                lambda: codegen.load_import_from("builtins", "frozenset")
            )
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "set"))
        codegen(self.copy_source)
        codegen.extend_output(create_call_function(1, False))
        self._reconstruct_mutations(codegen, tuple(self.insertion_history or ()))
        if frozen:
            codegen.extend_output(create_call_function(1, False))
        return True

    def materialize_keys(self) -> dict[HashableTracker, VariableTracker]:
        return self.items

    def record_set_copy(
        self, tx: "InstructionTranslatorBase", operand: "BaseSetVariable"
    ) -> None:
        # A bulk copy can retain slots or compact the table. Its input iteration
        # order alone is insufficient to distinguish the two layouts.
        if (
            operand.copy_source
            and operand.insertion_history is not None
            and len(operand.original_items) + len(operand.insertion_history)
            == len(operand.items) + len(operand.pop_offsets)
            and (
                isinstance(self, FrozensetVariable)
                or not (operand.insertion_history or operand.pop_offsets)
            )
        ):
            # A frozenset copy compacts the table after replaying the mutable operand's history.
            self.copy_source = operand.copy_source
            self.original_items = operand.original_items.copy()
            self.insertion_history = operand.insertion_history.copy()
            self.pop_offsets = operand.pop_offsets
        elif operand.source and (
            isinstance(operand, FrozensetVariable)
            or not tx.output.side_effects.is_modified(operand)
        ):
            self.copy_source = operand.source
            self.insertion_history = []
        else:
            self.insertion_history = None

    def _iteration_items(
        self, tx: "InstructionTranslatorBase"
    ) -> dict[HashableTracker, VariableTracker]:
        if self.copy_source is not None or self.dict_seed_size:
            keys = list(self.fromkeys_keys(tx))
            if any(a is not b for a, b in zip(keys, self.items)):
                # SetIterator observes mutations through this same backing dictionary.
                with ordered_key_iteration("identity"):
                    self.items.clear()
                    self.items.update(dict.fromkeys(keys, self._default_value()))
        elif self.source and type(self) is FrozensetVariable:
            self.install_set_order_guard(tx)
        return self.items

    def fromkeys_keys(
        self, tx: "InstructionTranslatorBase", *, pop_order: bool = False
    ) -> Iterable[HashableTracker]:
        if isinstance(self, FrozensetVariable) and self.union_operands:
            return self.items
        self.install_set_order_guard(tx)
        if len(self.items) <= 1 or (
            type(self) is FrozensetVariable and self.bytecode_frozenset is not None
        ):
            return self.items
        if self.copy_source and (added_keys := self._copy_insertions()) is not None:
            # After the last insertion, filtering removed slots preserves both orders.
            # Reuse the same guard for any number of consecutive pops.
            freeze = isinstance(self, FrozensetVariable) and bool(
                added_keys or self.pop_offsets
            )
            pop_offsets = (
                self.pop_offsets
                if freeze
                else tuple(
                    offset for offset in self.pop_offsets if offset < len(added_keys)
                )
            )
            pop_order = pop_order and bool(pop_offsets)
            order = _set_copy_order(
                tx.output.resolve_source_value(self.copy_source),
                added_keys,
                pop_offsets,
                pop_order,
                freeze,
            )
            if order is not None:
                install_guard(
                    self.copy_source.make_guard(
                        functools.partial(
                            GuardBuilder.SET_COPY_ORDER,
                            insertions=added_keys,
                            pop_offsets=pop_offsets,
                            pop_order=pop_order,
                            freeze=freeze,
                            order=order,
                        )
                    )
                )
                known = (*self.original_items, *(self.insertion_history or ()))
                with ordered_key_iteration("identity"):
                    return [known[i] for i in order if known[i] in self.items]
        if self.source and self.insertion_history == []:
            # Removing individual keys preserves the relative order of surviving input slots.
            with ordered_key_iteration("identity"):
                if all(key in self.original_items for key in self.items):
                    return self.items
        if self.bytecode_frozenset is not None and self.insertion_history is not None:
            # SET_UPDATE copies a folded literal using CPython's bulk sizing.
            literal = self.bytecode_frozenset
            replay = set(literal)
            by_id = {id(raw): key for raw, key in zip(literal, self.insertion_history)}
            for key in self.insertion_history[len(literal) :]:
                if not ConstantVariable.is_constant_vt(key.vt):
                    break
                if not _safe_set_replay_key(key.vt.value):
                    break
                raw = key.vt.value
                replay.add(raw)
                by_id[id(raw)] = key
            else:
                with ordered_key_iteration("identity"):
                    return dict.fromkeys(
                        by_id[id(raw)] for raw in replay if by_id[id(raw)] in self.items
                    )
        elif self.copy_source is None and self.insertion_history is not None:
            known = [*self.original_items, *self.insertion_history]
            with ordered_key_iteration("identity"):
                present = set(iter(self.items))
                if (
                    len(present) <= len(known)
                    and present.issubset(known)
                    and not any(key._hash_is_identity for key in known)
                ):
                    # An input can have holes or a larger table after earlier removals.
                    # Verify both its slot layout and the positions of colliding keys.
                    insertions = self.insertion_history
                    if self.dict_seed_size:
                        # CPython pre-sizes an empty set before inserting dictionary keys.
                        shadow = set(dict.fromkeys(known[: self.dict_seed_size]))
                        insertions = known[self.dict_seed_size :]
                    else:
                        shadow = set(iter(self.original_items))
                    if self.source:
                        hashes = tuple(hash(key) for key in self.original_items)
                        source = tx.output.resolve_source_value(self.source)
                        if not _set_layout_matches(source, hashes) or not all(
                            a is b for a, b in zip(shadow, self.original_items)
                        ):
                            shadow = None
                        else:
                            install_guard(
                                self.make_guard(
                                    functools.partial(
                                        GuardBuilder.SET_LAYOUT, hashes=hashes
                                    )
                                )
                            )
                    if shadow is not None:
                        _replay_set_mutations(
                            shadow, tuple(insertions), self.pop_offsets
                        )
                        for key in known:
                            if key not in present:
                                shadow.discard(key)
                        if pop_order:
                            return [shadow.pop() for _ in range(len(shadow))]
                        return shadow
        unimplemented(
            gb_type="Set insertion order after untracked mutations",
            context=self.python_type_name(),
            explanation="Dynamo cannot reproduce the iteration order of this set after mutation.",
            hints=["Iterate over the set before modifying it."],
            skip_frame=True,
            preserve_skip_frame_after_inline=True,
            apply_to_code=False,
        )

    def _iter_operand_keys(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> "Iterator[HashableTracker]":
        # Lazily yield HashableTracker keys for a set-operation operand, one
        # element at a time so callers that short-circuit (isdisjoint) observe
        # the same generator side effects as CPython. A set or dict operand's
        # keys are reused directly (no re-hashing), mirroring CPython's
        # set_update_internal fast path for set/frozenset/dict operands.
        # HashableTracker raises ObservedTypeError for an unhashable element,
        # matching CPython's hash-at-insert behavior.
        from .dicts import ConstDictVariable, OrderedDictVariable

        if isinstance(other, OrderedDictVariable):
            for key in iter_ordered_dict_set_keys(tx, other):
                guard_key_collisions(self.items, (key,))
                yield key
            return

        if isinstance(other, ConstDictVariable):
            name = strip_local_scope(other.source.name) if other.source else "dict"
            other.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`{name}` supplied dictionary keys to `set.isdisjoint()`; "
                    "to match python, dynamo must trace until the first key match. "
                    "To match potential generator side effects, the key order replay "
                    "must exactly match. Keep the key set and order stable."
                ),
            )
        if isinstance(other, (BaseSetVariable, ConstDictVariable)):
            storage = other.materialize_keys()
            guard_key_collisions(self.items, storage)
            yield from storage
            return

        for item in lazily_unpack(tx, other):
            yield self._hashable_key(item)

    def _operand_keys(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> list[HashableTracker]:
        # Eager variant: unpack_iterable takes the fast unpack_var_sequence
        # path for builtin iterables instead of the per-element iterator
        # protocol.
        from .dicts import ConstDictVariable, OrderedDictVariable

        if isinstance(other, OrderedDictVariable):
            return list(self._iter_operand_keys(tx, other))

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
        if isinstance(
            other, (BaseSetVariable, ConstDictVariable)
        ) or pyfrozendict_checkexact(other):
            keys = list(other.materialize_keys())
        else:
            keys = [HashableTracker(x) for x in unpack_iterable(tx, other)]
        guard_key_collisions(self.items, keys)
        return keys

    def _new_set(self, items: "Iterable[HashableTracker]") -> "BaseSetVariable":
        # Build a fresh set of the same concrete type (set / frozenset /
        # OrderedSet). list() preserves insertion order, which matters for
        # OrderedSet.
        result = type(self)(list(items), mutation_type=ValueMutationNew())
        result.insertion_history = None
        return result

    def _copy_set(self) -> "BaseSetVariable":
        return self._new_set(self.items)

    def _contains_key(self, key: HashableTracker) -> bool:
        return key in self.items

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L2131-L2149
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
        key = self._hashable_key(item)
        contains = self._contains_key(key)
        self.install_set_contains_guard(tx, key, contains)
        return VariableTracker.build(tx, contains)

    def _try_fast_set_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "VariableTracker | None":
        py_type = self.python_type()
        if (
            (py_type is not set and py_type is not frozenset)
            or any(key.has_builtin_method for key in self.items)
            or not self.is_python_constant()
        ):
            return None
        seen: set[int] = set()
        pending = [*args, *kwargs.values()]
        while pending:
            value = pending.pop()
            if isinstance(value, variables.LazyVariableTracker):
                if not value.is_realized() and (
                    value.source is None
                    or _contains_builtin_method(value.original_value())
                ):
                    return None
                value = value.realize()
            if isinstance(
                value,
                (
                    variables.ConstDictVariable,
                    BaseSetVariable,
                    variables.BoundBuiltinMethodVariable,
                ),
            ):
                return None
            if isinstance(value, variables.BaseListVariable) and id(value) not in seen:
                seen.add(id(value))
                pending.extend(value.items)
        if check_constant_args(args, kwargs):
            return self._fast_set_method(tx, getattr(py_type, name), args, kwargs)
        return None

    def isdisjoint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Materializing the operand would guard the suffix after the first match.
        for key in self._iter_operand_keys(tx, args[0]):
            if key in self.items:
                return ConstantVariable.create(False)
        return ConstantVariable.create(True)

    def intersection(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .dicts import OrderedDictVariable

        if not args and pyanyset_check(self):
            return BaseSetVariable.copy(self, tx, [], {})
        fast = self._try_fast_set_method(tx, "intersection", args, kwargs)
        if fast is not None:
            return fast
        out_items = dict(self.items)
        value = self._default_value()
        for other in args:
            if isinstance(other, OrderedDictVariable) and pyanyset_check(self):
                matched: dict[HashableTracker, VariableTracker] = {}
                for key in self._iter_operand_keys(tx, other):
                    if key in out_items:
                        store_item(matched, key, value)
                        if len(matched) >= len(out_items):
                            break
                out_items = matched
                continue
            other_keys = self._operand_keys(tx, other)
            # CPython uses the smaller set (ties: other); OrderedSet keeps self order.
            if not pyanyset_check(self) or (
                pyanyset_check(other) and len(other_keys) > len(out_items)
            ):
                other_keys, out_items = (
                    list(out_items),
                    dict.fromkeys(other_keys, value),
                )
            out_items = dict.fromkeys((k for k in other_keys if k in out_items), value)
        return self._new_set(out_items)

    def union(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .dicts import OrderedDictVariable

        fast = self._try_fast_set_method(tx, "union", args, kwargs)
        if fast is not None:
            return fast
        if isinstance(self, FrozensetVariable) and self._tracks_frozen_table():
            no_keywords(tx, "frozenset.union", kwargs)
            if not args:
                return BaseSetVariable.copy(self, tx, [], {})
            return self._merge_frozen(tx, args)
        if not args and not kwargs and pyanyset_check(self):
            return BaseSetVariable.copy(self, tx, args, kwargs)
        out_items = dict(self.items)
        for other in args:
            keys = (
                self._iter_operand_keys(tx, other)
                if isinstance(other, OrderedDictVariable)
                else self._operand_keys(tx, other)
            )
            for key in keys:
                store_item(out_items, key, BaseSetVariable._default_value())
        # Insertion already ran each equality comparison required by the union.
        with ordered_key_iteration("identity"):
            return self._new_set(out_items)

    def difference(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # CPython copies self before removing a generic iterable or small operand.
        starts_with_copy = pyanyset_check(self) and (
            not args
            or not (pyanyset_check(args[0]) or pyanydict_checkexact(args[0]))
            or (len(self.items) >> 2) > len(args[0].items)
        )
        if not starts_with_copy:
            fast = self._try_fast_set_method(tx, "difference", args, kwargs)
            if fast is not None:
                return fast
        out_items = dict(self.items)
        for other in args:
            for key in self._operand_keys(tx, other):
                out_items.pop(key, None)
        if starts_with_copy and len(out_items) == len(self.items):
            return BaseSetVariable.copy(self, tx, [], {})
        return self._new_set(out_items)

    def symmetric_difference(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        fast = self._try_fast_set_method(tx, "symmetric_difference", args, kwargs)
        if fast is not None:
            return fast
        other = dict.fromkeys(
            self._operand_keys(tx, args[0]), BaseSetVariable._default_value()
        )
        out_items = {k: v for k, v in self.items.items() if k not in other}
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
        if isinstance(self, FrozensetVariable) and self.union_operands:
            return self._merge_frozen(tx, [])
        result = set_copy(self)
        if pyanyset_check(self):
            result.record_set_copy(tx, self)
        return result

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        raise RuntimeError("Illegal to getitem on a set")

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import SetIterator

        if self.source and not is_constant_source(self.source):
            tx.output.guard_on_key_order.add(self.source)
        return SetIterator.create(self._iteration_items(tx), owner=self)

    def install_set_order_guard(self, tx: "InstructionTranslatorBase") -> None:
        from .dicts import _contains_nan, _get_literal_key

        order_source = self.copy_source or self.source
        if not order_source or is_constant_source(order_source):
            return
        if any(
            guard.inner_create_fn() is GuardBuilder.SET_LITERAL_ORDER
            for guard in tx.output.guards.get_guards_for_source(order_source)
        ):
            return
        value = tx.output.resolve_source_value(order_source)
        if (type(value) is set or type(value) is frozenset) and all(
            type(item) is int or type(item) is str for item in value
        ):
            install_guard(
                order_source.make_guard(
                    functools.partial(
                        GuardBuilder.SET_LITERAL_ORDER,
                        expected=tuple(value),
                        frozen=type(value) is frozenset,
                    )
                )
            )
            return
        # Literal sets guard membership as a whole. Reading their iteration order
        # also needs positional guards, including before any traced mutations.
        for index, key in enumerate(self.original_items):
            source = NonSerializableSetGetItemSource(order_source, index)
            if _contains_nan(_get_literal_key(key.vt)):
                # CONSTANT_MATCH accepts any NaN; iteration observes its identity.
                install_guard(source.make_guard(GuardBuilder.ID_MATCH))
            elif key.vt.source == source and type(key.vt) in (
                variables.TupleVariable,
                FrozensetVariable,
            ):
                # Tuple equality accepts 1, True and 1.0 interchangeably. Guard the
                # typed leaves when iteration exposes this member of a literal frozenset.
                pending: list[VariableTracker] = [key.vt]
                while pending:
                    item = pending.pop()
                    if type(item) is variables.TupleVariable:
                        install_guard(item.make_guard(GuardBuilder.TYPE_MATCH))
                        install_guard(item.make_guard(GuardBuilder.SEQUENCE_LENGTH))
                        pending.extend(item.items)
                    else:
                        install_guard(item.make_guard(GuardBuilder.CONSTANT_MATCH))
            elif key.vt.source is None:
                value = key.vt.as_python_constant()
                if ConstantVariable.is_literal(value):
                    install_guard(source.make_guard(GuardBuilder.CONSTANT_MATCH))
                else:
                    VariableTracker.build(tx, value, source, realize=True)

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

        if self_ is other_ or not other_.items:  # type: ignore[missing-attribute]
            return BaseSetVariable.copy(self_, tx, [], {})
        if isinstance(self_, FrozensetVariable) and self_._tracks_frozen_table():
            return self_._merge_frozen(tx, [other_])
        result = set_copy(self_)
        result._update_items(other_.items)  # type: ignore[missing-attribute]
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

        result = set_copy(self_)
        guard_key_collisions(result.items, other_.items)
        for k in list(other_.items.keys()):  # type: ignore[missing-attribute]
            result.items.pop(k, None)  # type: ignore[missing-attribute]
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
        return VariableTracker.build(tx, len(self.items))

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
        guard_key_collisions(self_items, other_items)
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

    def debug_repr(self) -> str:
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

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self._reconstruct_copy(codegen) or self._reconstruct_dict_seed(codegen):
            return
        keys = (
            self.items
            if self.sequential_version is not None
            and self.sequential_version == dict_version(self.items)
            else self.set_items
        )
        codegen.foreach([key.vt for key in keys])
        codegen.append_output(create_instruction("BUILD_SET", arg=len(keys)))

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from ..exc import raise_type_error

        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def add(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Convert add to __setitem__ with None value
        tx.output.side_effects.mutation(self)
        self._insert_key(HashableTracker(args[0]))
        return ConstantVariable.create(None)

    def pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not self.items:
            raise_observed_exception(KeyError, tx, args=["pop from an empty set"])
        if self.copy_source is not None or self.dict_seed_size:
            key = next(iter(self.fromkeys_keys(tx, pop_order=bool(self.pop_offsets))))
            if self.insertion_history is not None and len(self.items) + len(
                self.pop_offsets
            ) == len(self.original_items) + len(self.insertion_history):
                seed_insertions = 0 if self.copy_source else self.dict_seed_size
                self.pop_offsets += (len(self.insertion_history) - seed_insertions,)
        else:
            key = self.set_items.pop()
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        with ordered_key_iteration("identity"):
            self.items.pop(key)
        invalidate_key_summary(self.items)
        return key.vt

    def intersection_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        kept = dict(self.items)
        for other in args:
            other_keys = set(self._operand_keys(tx, other))
            kept = {k: v for k, v in kept.items() if k in other_keys}
        tx.output.side_effects.mutation(self)
        self.should_reconstruct_all = True
        self._clear_items()
        self._update_items(kept)
        return ConstantVariable.create(None)

    def difference_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not args:
            return ConstantVariable.create(None)
        tx.output.side_effects.mutation(self)
        self.insertion_history = None
        self.should_reconstruct_all = True
        for other in args:
            for key in self._operand_keys(tx, other):
                self.items.pop(key, None)
                invalidate_key_summary(self.items)
        return ConstantVariable.create(None)

    def symmetric_difference_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        other = dict.fromkeys(
            self._operand_keys(tx, args[0]), BaseSetVariable._default_value()
        )
        new_items = {k: v for k, v in self.items.items() if k not in other}
        new_items.update({k: v for k, v in other.items() if k not in self.items})
        tx.output.side_effects.mutation(self)
        self.should_reconstruct_all = True
        self._clear_items()
        self._update_items(new_items)
        return ConstantVariable.create(None)

    def update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        tx.output.side_effects.mutation(self)
        for other in args:
            if isinstance(
                other, variables.ConstDictVariable
            ) and not pyanydict_checkexact(other):
                # CPython inserts keys from a dict subclass one at a time through its iterator.
                for item in lazily_unpack(tx, other, allow_fast_path=False):
                    self._insert_key(self._hashable_key(item))
                continue
            if pyanyset_check(other) or pyanydict_checkexact(other):
                if (
                    type(other) is FrozensetVariable
                    and other.bytecode_frozenset is not None
                    and self.source is None
                    and not self.original_items
                    and self.insertion_history == []
                ):
                    self.bytecode_frozenset = other.bytecode_frozenset
                elif (
                    pyanydict_checkexact(other)
                    and self.source is None
                    and not self.original_items
                    and self.insertion_history == []
                ):
                    self.dict_seed_size = len(other.items)
                    if pyfrozendict_checkexact(
                        other
                    ) or not tx.output.side_effects.is_modified(other):
                        self.seed_mapping = other
                elif other is not self and other.items:
                    self.insertion_history = None
            for key in self._operand_keys(tx, other):
                self._insert_key(key)
            if (
                self.insertion_history is not None
                and len(self.insertion_history) < self.dict_seed_size
            ):
                # Equality changed since the dictionary was constructed.
                self.insertion_history = None
        return ConstantVariable.create(None)

    def remove(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # Explicit unbound dispatch
        if not BaseSetVariable.sq_contains_impl(self, tx, args[0]).as_python_constant():
            raise_observed_exception(KeyError, tx, args=[args[0]])
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        # sq_contains validated/normalized args[0]; a set key was coerced to
        # a frozenset, so pop that same normalized key.
        key = args[0] if is_hashable(args[0]) else FrozensetVariable(args[0].items)  # type: ignore[missing-attribute]
        self.items.pop(HashableTracker(key))
        invalidate_key_summary(self.items)
        return ConstantVariable.create(None)

    def discard(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if BaseSetVariable.sq_contains_impl(self, tx, args[0]).as_python_constant():
            self.should_reconstruct_all = True
            tx.output.side_effects.mutation(self)
            # sq_contains validated/normalized args[0]; a set key was coerced
            # to a frozenset, so pop that same normalized key.
            key = (
                args[0] if is_hashable(args[0]) else FrozensetVariable(args[0].items)  # type: ignore[missing-attribute]
            )
            self.items.pop(HashableTracker(key))
            invalidate_key_summary(self.items)
        return ConstantVariable.create(None)

    def clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        self._clear_items()
        return ConstantVariable.create(None)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builtin import SetBuiltinVariable

        temp_set_vt = SetBuiltinVariable().call_function(tx, args, kwargs)  # noqa: RVT001
        tx.output.side_effects.mutation(self)
        self._clear_items()
        self._update_items(temp_set_vt.items)  # type: ignore[missing-attribute]
        return ConstantVariable.create(None)

    def nb_inplace_or_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/setobject.c#L1340-L1350
        if not pyanyset_check(other):
            return ConstantVariable.create(NotImplemented)

        tx.output.side_effects.mutation(self)
        self._update_items(other.items)
        return self

    def nb_inplace_subtract_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/setobject.c#L1814-L1828
        if not pyanyset_check(other):
            return ConstantVariable.create(NotImplemented)

        tx.output.side_effects.mutation(self)
        # Removal-only, so has_new_items() alone would miss it and the
        # mutation replay would be skipped (difference_update sets this too).
        self.insertion_history = None
        self.should_reconstruct_all = True
        guard_key_collisions(self.items, other.items)
        for k in list(other.items.keys()):  # type: ignore[missing-attribute]
            self.items.pop(k, None)
            invalidate_key_summary(self.items)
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

    def method_flags_type(self) -> type:
        # OrderedSet is pure-Python (no C ml_flags); its named methods mirror
        # set's arities, so derive MethodFlags from set to enforce them.
        return set

    def _get_internal_dict(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # OrderedSet is backed by a dict (self._dict). Expose it so inlined
        # OrderedSet methods (e.g. __contains__ -> `elem in self._dict`) trace
        # natively instead of graph-breaking on an unmodeled attribute.
        from .dicts import ConstDictVariable

        return ConstDictVariable(self.items, mutation_type=ValueMutationNew())  # type: ignore[bad-argument-type]

    tp_members = {"_dict": Member(_get_internal_dict, readonly_setter)}

    # A passed-in OrderedSet is guarded through its ``_dict`` (DICT_KEYS_MATCH
    # and key order on ``AttrSource(source, "_dict")``, installed by the
    # builder), which already pins membership and iteration order. The per-key
    # SET_CONTAINS guard and the key-order registration BaseSetVariable adds
    # for the object's own source are both wrong here: SET_CONTAINS evaluates
    # ``set.__contains__`` on an OrderedSet, and the guard manager expects a
    # dict at a key-order source.
    def install_set_contains_guard(
        self, tx: "InstructionTranslatorBase", key: HashableTracker, contains: bool
    ) -> None:
        pass

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictKeysIterator

        return DictKeysIterator.create(self.items, owner=self)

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
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        key, _ = self.items.popitem()
        invalidate_key_summary(self.items)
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
        new_items: dict[HashableTracker, VariableTracker] = {}
        for item in items:
            # pyrefly: ignore [bad-argument-type]
            key = HashableTracker(item.realize())
            store_item(new_items, key, BaseSetVariable._default_value())
        tx.output.side_effects.mutation(self)
        self.should_reconstruct_all = True
        self.items = new_items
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
    input_members: list[VariableTracker] | None = None

    union_table: frozenset[object] | None = None
    union_operands: tuple[VariableTracker, ...] | None = None

    union_traced_comparisons: bool = False
    union_compared_members: tuple[VariableTracker, ...] = ()

    @staticmethod
    def _check_union_member_mutations(
        tx: "InstructionTranslatorBase", members: Iterable[VariableTracker]
    ) -> None:
        side_effects = tx.output.side_effects
        if not side_effects.store_attr_mutations:
            return
        for member in members:
            if side_effects.has_pending_mutation_of_attr(member, "__class__") or any(
                isinstance(obj, variables.UserDefinedClassVariable)
                and any(name in attrs for name in ("__eq__", "__hash__", "__bases__"))
                and any(
                    obj.value is base
                    for base in get_type_mro_no_user_code(member.python_type())
                )
                for obj, attrs in side_effects.store_attr_mutations.items()
            ):
                unimplemented_identity(
                    "frozenset union member equality changed during tracing"
                )

    def _tracks_frozen_table(self) -> bool:
        if self.input_members is not None or self.union_operands is not None:
            return True
        if (
            self.copy_source is None
            or self.insertion_history != []
            or len(self.original_items) != len(self.items)
        ):
            return False
        from ..symbolic_convert import InstructionTranslator

        return issubclass(
            type(
                InstructionTranslator.current_tx().output.resolve_source_value(
                    self.copy_source
                )
            ),
            frozenset,
        )

    def _concrete_table(self, tx: "InstructionTranslatorBase") -> frozenset[object]:
        if self.union_table is not None:
            return self.union_table
        source = self.copy_source or self.source
        if source is None:
            if self.items:
                unimplemented_identity("frozenset union needs a sourced operand table")
            return frozenset()
        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
        value = cast(frozenset[object], tx.output.resolve_source_value(source))
        if self.copy_source:
            self._iteration_items(tx)
            return frozenset.__or__(value, frozenset())
        return value

    def _contains_key(self, key: HashableTracker) -> bool:
        if self.union_table is None and (
            not self.copy_source or not self._tracks_frozen_table()
        ):
            return super()._contains_key(key)
        from ..symbolic_convert import InstructionTranslator

        return self._table_contains(
            self._concrete_table(InstructionTranslator.current_tx()), key
        )

    def _table_contains(self, table: frozenset[object], key: HashableTracker) -> bool:
        keys = tuple(self.items)
        if not keys:
            return False
        if (
            key.vt.source
            and key._literal_value is None
            and not isinstance(key.vt, variables.TensorVariable)
        ):
            # A graph traced on a miss must not bypass the identity shortcut on a later hit.
            install_guard(key.vt.make_guard(GuardBuilder.ID_MATCH))
        lookup_hash = hash(key)
        if key._hash_is_identity:
            vt = key.vt
            if (
                isinstance(vt, variables.UserDefinedObjectVariable)
                and vt.source
                and mro_lookup(type(vt.value), "__hash__") is object.__hash__
            ):
                install_guard(vt.make_guard(GuardBuilder.ID_MATCH))
            else:
                unimplemented_identity(
                    "frozenset membership depends on the runtime probe hash"
                )
        indices = torch._C._dynamo.guards.frozenset_probe_indices(table, lookup_hash)
        return any(keys[i] == key for i in indices)

    @staticmethod
    def _union_member_value(
        tx: "InstructionTranslatorBase",
        vt: VariableTracker,
        deferred_members: list[VariableTracker],
    ) -> object:
        if ConstantVariable.is_constant_vt(vt) and _atomic_set_member(type(vt.value)):
            return vt.guard_as_python_constant()
        if isinstance(vt, variables.UserDefinedObjectVariable) and vt.source:
            kind = type(vt.value)
            source = TypeSource(vt.source)
            if (
                mro_lookup(kind, "__hash__") is object.__hash__
                and mro_lookup(kind, "__eq__") is object.__eq__
            ):
                slot = mro_attr_source(tx, kind, source, "__hash__")
                if slot is not None:
                    install_guard(vt.make_guard(GuardBuilder.ID_MATCH))
                    install_guard(slot.make_guard(GuardBuilder.FUNCTION_MATCH))
                    _guard_key_equalities(tx, [(source, kind)])
                    deferred_members.append(vt)
                    return vt.value
        unimplemented_identity("frozenset union needs stored hashes for this operand")

    def _merge_frozen(
        self, tx: "InstructionTranslatorBase", others: list[VariableTracker]
    ) -> "FrozensetVariable":
        table = self._concrete_table(tx)
        native: list[Iterable[object]] = []
        operands: list[VariableTracker] = [self]
        known = {
            (id(obj), key._hash): (type(obj), key)
            for obj, key in zip(frozenset.__iter__(table), self.items, strict=True)
        }
        hashes = {key._hash for key in self.items}
        common: set[int] = set()
        deferred_members: list[VariableTracker] = []
        traced = self.union_traced_comparisons
        for other in others:
            if other is self:
                continue
            if isinstance(other, FrozensetVariable) and (
                other.source or other._tracks_frozen_table()
            ):
                rhs = other._concrete_table(tx)
                incoming = list(other.items)
                members = list(frozenset.__iter__(rhs))
                native.append(rhs)
                operands.append(other)
            else:
                incoming = self._operand_keys(tx, other)
                if not incoming:
                    continue
                members = [
                    self._union_member_value(tx, key.vt.realize(), deferred_members)
                    for key in incoming
                ]
                if pyanyset_check(other):
                    if other.source and not tx.output.side_effects.is_modified(other):
                        value = tx.output.resolve_source_value(other.source)
                        if not isinstance(value, set):
                            unimplemented_identity(
                                "frozenset union needs the original set operand layout"
                            )
                        for index, obj in enumerate(set.__iter__(value)):
                            install_guard(
                                NonSerializableSetGetItemSource(
                                    other.source, index
                                ).make_guard(
                                    GuardBuilder.CONSTANT_MATCH
                                    if _atomic_set_member(type(obj))
                                    else GuardBuilder.ID_MATCH
                                )
                            )
                        if not hashes:
                            install_guard(
                                other.make_guard(
                                    functools.partial(
                                        GuardBuilder.SET_COPY_ORDER,
                                        insertions=(),
                                        pop_offsets=(),
                                        pop_order=False,
                                        freeze=False,
                                        order=_set_copy_order(value, ()),
                                    )
                                )
                            )
                        raw = value
                        operands.append(other)
                    else:
                        if len(incoming) > 1 and not (
                            isinstance(other, (SetVariable, FrozensetVariable))
                            and (
                                other.sequential_version == dict_version(other.items)
                                or (
                                    len(other.original_items) == len(incoming)
                                    and all(
                                        a is b
                                        for a, b in zip(other.original_items, incoming)
                                    )
                                    and len({key._hash & 7 for key in incoming})
                                    == len(incoming)
                                )
                            )
                        ):
                            unimplemented_identity(
                                "frozenset union needs the original set operand layout"
                            )
                        raw = set(members)
                        # Reconstruct the same insertion order even if the local operand changes.
                        snapshot = SetVariable(incoming)
                        snapshot.sequential_version = dict_version(snapshot.items)
                        operands.append(snapshot)
                    native.append(raw)
                else:
                    if pyanydict_checkexact(other):
                        native.append(dict.fromkeys(members))
                        operands.append(
                            variables.ConstDictVariable(
                                dict.fromkeys(incoming, self._default_value())
                            )
                        )
                    else:
                        native.append(tuple(members))
                        operands.append(
                            variables.TupleVariable([key.vt for key in incoming])
                        )
            if not members:
                continue
            added = {key._hash for key in incoming}
            intra_callbacks = (
                hashes
                and len(added) < len(incoming)
                and hashes.isdisjoint(added)
                and isinstance(other, FrozensetVariable)
                and any(
                    not _atomic_set_member(type(obj))
                    and mro_lookup(type(obj), "__eq__") is not object.__eq__
                    for obj in members
                )
            )
            if intra_callbacks:
                # Both bulk paths presize a nonempty target and insert in source order.
                # Use traced keys for comparisons between entries of this operand.
                with ordered_key_iteration("identity"):
                    native[-1] = dict.fromkeys(incoming)
                members = list(incoming)
                hashes.update(added)
                traced = True
            elif hashes:
                # set_merge checks incoming members against earlier entries from the same operand.
                for key in incoming:
                    if key._hash in hashes:
                        common.add(key._hash)
                    hashes.add(key._hash)
            else:
                # A bulk update into an empty table uses CPython's clean insertion path.
                hashes.update(key._hash for key in incoming)
            for obj, key in zip(members, incoming, strict=True):
                known.setdefault((id(obj), key._hash), (type(obj), key))
        if not native and not self.union_operands:
            return cast(FrozensetVariable, BaseSetVariable.copy(self, tx, [], {}))
        compared = deferred_members
        for kind, key in known.values():
            if key._hash not in common or _atomic_set_member(kind):
                continue
            if mro_lookup(kind, "__eq__") is not object.__eq__ or not key.vt.source:
                unimplemented_identity(
                    "frozenset union with callback-sensitive member comparisons"
                )
            compared.append(key.vt.realize())
            _guard_key_equalities(tx, [(TypeSource(key.vt.source), kind)])
        self._check_union_member_mutations(tx, compared)
        # Merge once: copying the intermediate result can compact the table between operands.
        merged = frozenset.union(table, *native)
        with ordered_key_iteration("identity"):
            stored = torch._C._dynamo.guards.frozenset_member_hashes(merged)
            result = FrozensetVariable(
                [known[id(obj), h][1] for obj, h in zip(merged, stored, strict=True)],
                mutation_type=ValueMutationNew(),
            )
        result.union_table, result.union_operands = merged, tuple(operands)
        result.union_compared_members = tuple(compared)
        result.union_traced_comparisons = traced
        return result

    def is_python_constant(self) -> bool:
        return (
            not self.union_operands
            and self.copy_source is None
            and self.seed_mapping is None
            and not self.dict_seed_size
            and super().is_python_constant()
        )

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
        if cls is frozenset:
            return args[0].call_function(tx, args[1:], kwargs)
        if cls.__init__ is frozenset.__init__:
            no_keywords(tx, "frozenset", kwargs)
        check_positional(tx, cls.__name__, len(args) - 1, 0, 1)
        return tx.output.side_effects.track_new_user_defined_object(
            self, args[0], args[1:], tx=tx
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.union_operands:
            if self.union_traced_comparisons:
                unimplemented_identity(
                    "reconstructing this frozenset union would repeat member comparisons"
                )
            side_effects = codegen.tx.output.side_effects
            if any(
                side_effects.is_modified(arg) and isinstance(arg, SetVariable)
                for arg in self.union_operands
            ):
                unimplemented_identity(
                    "frozenset union operand changed before reconstruction"
                )
            self._check_union_member_mutations(codegen.tx, self.union_compared_members)

            def load_union() -> None:
                codegen.load_import_from("builtins", "frozenset")
                codegen.load_attr("union")

            codegen.add_push_null(load_union)
            codegen.foreach(self.union_operands)
            codegen.extend_output(create_call_function(len(self.union_operands), False))
            return
        if self._reconstruct_copy(codegen) or self._reconstruct_dict_seed(codegen):
            return
        codegen.add_push_null(lambda: codegen.load_import_from("builtins", "frozenset"))
        codegen.foreach([x.vt for x in self.set_items])
        codegen.append_output(create_instruction("BUILD_LIST", arg=len(self.set_items)))
        codegen.extend_output(create_call_function(1, False))

    def copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is FrozensetVariable:
            return self
        return BaseSetVariable.copy(self, tx, args, kwargs)

    tp_methods = {
        "__contains__": Method.from_slot(BaseSetVariable.sq_contains_impl),
        "copy": Method(copy),
        "difference": Method(BaseSetVariable.difference),
        "intersection": Method(BaseSetVariable.intersection),
        "symmetric_difference": Method(BaseSetVariable.symmetric_difference),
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

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.input_members is not None:
            from .iter import SetIterator

            if self.source and not is_constant_source(self.source):
                tx.output.guard_on_key_order.add(self.source)
            return SetIterator.from_stored_members(self.input_members, self)
        return super().tp_iter_impl(tx)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        if self.input_members is not None:
            return self.input_members.copy()
        return super().unpack_var_sequence(tx)

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if self.input_members is not None:
            return VariableTracker.build(tx, len(self.input_members))
        return super().sq_length_impl(tx)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # frozenset is hashable, unlike set (SetVariable.tp_hash_impl raises TypeError).
        # CPython frozenset_hash: https://github.com/python/cpython/blob/e76aa128fe/Objects/setobject.c#L769
        from .hashable import RawHash
        from .object_protocol import generic_hash_impl

        if isinstance(self, variables.UserDefinedFrozensetVariable) and isinstance(
            self.source, ConstDictKeySource
        ):
            if self.cls_source is not None:
                slot = mro_attr_source(
                    tx, self.python_type(), self.cls_source, "__hash__"
                )
                if slot is not None:
                    install_guard(slot.make_guard(GuardBuilder.FUNCTION_MATCH))
            install_guard(self.make_guard(GuardBuilder.ID_MATCH))
            return frozenset.__hash__(cast(frozenset[Any], self.value)), False
        if self.is_python_constant() and not any(
            key.has_builtin_method or key._hash_is_identity for key in self.items
        ):
            return hash(self.as_python_constant()), False
        is_fake = False
        raw_hashes = []
        for item in self.set_items:
            h, fake = generic_hash_impl(tx, item.vt)
            is_fake = is_fake or fake
            raw_hashes.append(RawHash(h))
        return hash(frozenset(raw_hashes)), is_fake


class DictKeySetVariable(BaseSetVariable):
    """A ``dict_keys`` view passed into the compiled region.

    ``dict_keys`` is a ``collections.abc.Set``, not a ``set``: it has no named
    set method other than ``isdisjoint``, and its number slots (``dictviews_or``
    and friends) accept any iterable rather than requiring another set.
    ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4667-L4790
    """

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
        self, tx: "InstructionTranslatorBase", key: HashableTracker, contains: bool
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

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def _dictview_binop(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        name: str,
        reverse: bool,
    ) -> VariableTracker:
        # dictviews_or/_and/_sub/_xor build a set from the left operand and
        # update it with the right, so either side may be any iterable and the
        # result is always a plain set.
        left, right = (other, self) if reverse else (self, other)
        return self._as_set_variable(tx, left).call_method(tx, name, [right], {})

    @staticmethod
    def _as_set_variable(
        tx: "InstructionTranslatorBase", vt: VariableTracker
    ) -> "SetVariable":
        from .dicts import ConstDictVariable

        if isinstance(vt, ConstDictVariable):
            vt.install_dict_order_guard(tx)
        if isinstance(vt, (BaseSetVariable, ConstDictVariable)):
            items: list[Any] = list(vt.materialize_keys())
        else:
            items = unpack_iterable(tx, vt)
        return SetVariable(items, mutation_type=ValueMutationNew())

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._dictview_binop(tx, other, "union", reverse)

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._dictview_binop(tx, other, "intersection", reverse)

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._dictview_binop(tx, other, "difference", reverse)

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._dictview_binop(tx, other, "symmetric_difference", reverse)

    def tp_richcompare_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        """dictview_richcompare, for the operands this VT can read directly.

        Anything else returns NotImplemented so the reflected operation runs,
        which is what already handles a `DictKeysVariable` on the right.
        https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4623
        """
        if not isinstance(other, BaseSetVariable):
            return ConstantVariable.create(NotImplemented)

        return self._richcompare_items(
            tx, set(self.items.keys()), set(other.items.keys()), op
        )
