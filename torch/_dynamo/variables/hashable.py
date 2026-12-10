"""
Hashability utilities for PyTorch Dynamo variable tracking.

This module provides the HashableTracker wrapper class and associated utilities
for making VariableTracker instances usable as dictionary keys and set elements
during symbolic execution. Used by both ConstDictVariable and SetVariable.
"""

import functools
import inspect
import sys
import types
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import cast, Literal, TYPE_CHECKING

import torch
from torch._guards import TracingContext
from torch._subclasses.fake_tensor import maybe_get_fake_constant

from .. import graph_break_hints, variables
from ..exc import raise_observed_exception, unimplemented
from ..guards import (
    _method_identity_guards_filtered,
    GuardBuilder,
    install_builtin_method_guard,
    install_guard,
)
from ..source import (
    AttrSource,
    CallFunctionNoArgsSource,
    ConstDictKeySource,
    GetItemSource,
    is_from_optimizer_source,
    is_from_skip_guard_source,
    NonSerializableSetGetItemSource,
    Source,
    TypeSource,
)
from ..utils import get_type_mro_no_user_code, guard_if_dyn, specialize_symnode
from .base import VariableTracker


if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase


_KeyStorage = dict["HashableTracker", VariableTracker]

# Identity comparisons avoid metaclass callbacks; heap equality can change.
_SAFE_KEY_TYPES = (object, type, int, float, complex, str, bytes, bool, type(None)) + (
    tuple,
    frozenset,
    types.FunctionType,
    types.MethodType,
    types.BuiltinMethodType,
)
_SAFE_KEY_EQUALITIES = (
    *(inspect.getattr_static(kind, "__eq__", None) for kind in _SAFE_KEY_TYPES),
    torch.Tensor.__eq__,
    torch.device.__eq__,
    torch.Size.__eq__,  # THPSize uses PyTuple_Type.tp_richcompare.
)


_ordered_key_iteration: ContextVar[Literal["identity", "trace"] | None] = ContextVar(
    "ordered_key_iteration", default=None
)


@contextmanager
def ordered_key_iteration(mode: Literal["identity", "trace"] | None) -> Iterator[None]:
    token = _ordered_key_iteration.set(mode)
    try:
        yield
    finally:
        _ordered_key_iteration.reset(token)


def raise_unhashable(
    arg: VariableTracker, tx: "InstructionTranslatorBase | None" = None
) -> None:
    if tx is None:
        from torch._dynamo.symbolic_convert import InstructionTranslator

        tx = InstructionTranslator.current_tx()

    try:
        arg_type = arg.python_type()
    except Exception:
        arg_type = None

    # Safety check: if we know the real Python type and it IS hashable,
    # our is_hashable() disagrees with CPython. Graph-break rather than
    # raising a wrong TypeError.
    if arg_type is not None and arg_type.__hash__ is not None:
        from .. import graph_break_hints
        from ..exc import unimplemented

        unimplemented(
            gb_type="Hashability mismatch",
            context=f"raise_unhashable {arg}",
            explanation=f"Dynamo thinks {arg_type.__name__} is unhashable, "
            f"but its __hash__ is not None. This likely indicates a missing "
            f"or incorrect is_hashable() override.",
            hints=[*graph_break_hints.DYNAMO_BUG],
        )

    type_name = arg_type.__name__ if arg_type is not None else type(arg).__name__
    raise_observed_exception(
        TypeError,
        tx,
        args=[
            f"unhashable type: '{type_name}'",
        ],
    )


def is_hashable(x: VariableTracker) -> bool:
    # LazyVT optimization: check hashability without realizing the VT to avoid
    # accidentally inserting guards.
    if (
        isinstance(x, variables.LazyVariableTracker)
        and not x.is_realized()
        and x.is_hashable_lazy()
    ):
        return True

    return x.is_hashable()


# Note [Builtin method key summaries]
# Check before lookup/merge; insertions update and removals invalidate summaries.
# Sizes include DeletedVariable slots. equality_sources finalizes flags before add reads them.
# One trace owns the storage/receiver relations; summaries must not outlive it.
class BuiltinMethodKeyTracker:
    def __init__(self) -> None:
        self.receivers: dict[Source, object] = {}
        self.parents: dict[Source, Source] = {}
        self.summaries: dict[int, tuple[_KeyStorage, KeySummary]] = {}
        self.guarded_equalities: dict[int, tuple[type, Source]] = {}
        self.has_method_keys = False

    def clear(self) -> None:
        self.receivers.clear()
        self.parents.clear()
        self.summaries.clear()
        self.guarded_equalities.clear()
        self.has_method_keys = False

    def representative(self, source: Source) -> Source:
        path = []
        parent = self.parents.setdefault(source, source)
        while parent != source:
            path.append(source)
            source, parent = parent, self.parents[parent]
        for item in path:
            self.parents[item] = source
        return source

    def connect(self, first: Source, second: Source) -> None:
        self.parents[self.representative(second)] = self.representative(first)

    def install_alias_guard(self) -> None:
        from ..guards import _receiver_alias_pattern

        groups: dict[Source, list[Source]] = {}
        for source in self.parents:
            groups.setdefault(self.representative(source), []).append(source)
        for group in groups.values():
            if len(group) < 2:
                continue
            source = next(
                (item for item in group if not is_from_skip_guard_source(item)), None
            )
            if source is None:
                continue
            sources = tuple(group)
            values = tuple(self.receivers[item] for item in sources)
            install_guard(
                source.make_guard(
                    functools.partial(
                        GuardBuilder.BUILTIN_METHOD_RECEIVER_ALIAS,
                        sources=sources,
                        aliases=_receiver_alias_pattern(values),
                    )
                )
            )

    def track(self, tx: "InstructionTranslatorBase", *, unguarded: bool = True) -> None:
        self.has_method_keys |= unguarded
        tracer = tx.output.current_tracer
        while tracer is not None:
            tracer.has_builtin_method_identity = True
            tracer = tracer.parent

    def add_receiver(
        self, tx: "InstructionTranslatorBase", source: Source | None
    ) -> object:
        self.track(tx)
        if source is None:
            return None
        if source not in self.receivers:
            self.receivers[source] = tx.output.resolve_source_value(source)
        return self.receivers[source]

    def cached_summary(self, keys: Iterable["HashableTracker"]) -> "KeySummary | None":
        cached = self.summaries.get(id(keys))
        if cached is not None and cached[1].size == len(cached[0]):
            return cached[1]
        return None

    def summary(self, keys: Iterable["HashableTracker"]) -> "KeySummary":
        if isinstance(keys, dict):
            if (cached := self.cached_summary(keys)) is not None:
                return cached
            summary = KeySummary(
                self,
                (
                    key
                    for key, value in keys.items()
                    if type(value) is not variables.DeletedVariable
                ),
            )
            summary.size = len(keys)  # removals invalidate even same-size changes
            self.summaries[id(keys)] = (keys, summary)  # keep storage alive
            return summary
        return KeySummary(self, keys)


class KeySummary:
    def __init__(
        self, tracker: BuiltinMethodKeyTracker, keys: Iterable["HashableTracker"]
    ) -> None:
        self.tracker = tracker
        self.receivers: dict[Source | None, None] = {}
        self.input_methods: set[Source] = set()
        self.equality_sources: dict[Source, type] = {}
        self.equality_types: dict[int, type] = {}
        self.has_methods = False
        self.custom = False
        self.fixed_types: set[int] = set()
        self.metaclass = False
        self.connected = False
        self.pinned = False
        self.pinned_types: set[int] = set()
        self.size = 0
        self.first: Source | None = None
        for key in keys:
            self.add(key)

    def add(
        self, key: "HashableTracker", tx: "InstructionTranslatorBase | None" = None
    ) -> None:
        for source in key.method_receivers:
            self.receivers[source] = None
        self.input_methods.update(key.input_methods)
        for source, kind in key.equality_sources:
            self.equality_types[id(kind)] = kind
            if id(kind) not in self.tracker.guarded_equalities:
                self.equality_sources[source] = kind
        self.has_methods |= key.has_builtin_method and not key.method_keys_guarded
        self.custom |= key.has_custom_equality
        for kind in key.fixed_receiver_types:
            self.fixed_types.add(id(kind))
        self.metaclass |= key.has_custom_metaclass_equality
        if self.connected and tx is not None:
            self.connect(tx, key.method_receivers)
            if self.pinned or self.pinned_types:
                self.pin_receivers(tx, key.method_receivers)

    def pin_receivers(
        self, tx: "InstructionTranslatorBase", sources: Iterable[Source | None]
    ) -> None:
        for source in sources:
            if source is not None and (
                self.pinned
                or id(type(self.tracker.add_receiver(tx, source))) in self.pinned_types
            ):
                install_builtin_method_guard(tx, source)

    def connect(
        self,
        tx: "InstructionTranslatorBase",
        sources: Iterable[Source | None] | None = None,
    ) -> None:
        if TracingContext.get().guards_context.skip_install:
            self.connected = self.pinned = False
            self.pinned_types.clear()
            return
        self.connected = True
        for method in self.input_methods:
            install_builtin_method_guard(tx, method)
        self.input_methods.clear()
        for source in self.receivers if sources is None else sources:
            if source is None:
                continue
            self.tracker.add_receiver(tx, source)
            if self.first is None:
                self.first = source
            self.tracker.connect(self.first, source)


def _guard_key_equalities(
    tx: "InstructionTranslatorBase", sources: Iterable[tuple[Source, type]]
) -> None:
    if not sources:
        return
    from .object_protocol import mro_attr_source

    _check_pending_key_equalities(tx, (kind for _, kind in sources))
    # Share the MRO equality guard per class, but check pending mutations on every use.
    guarded = tx.output.builtin_method_keys.guarded_equalities
    for source, kind in sources:
        entry = id(kind)
        if entry in guarded:
            continue
        attribute = mro_attr_source(tx, kind, source, "__eq__")
        if attribute is not None:
            install_guard(attribute.make_guard(GuardBuilder.FUNCTION_MATCH))
        if (
            not TracingContext.get().guards_context.skip_install
            and not is_from_skip_guard_source(source)
        ):
            guarded[entry] = (kind, source)


def _check_pending_key_equalities(
    tx: "InstructionTranslatorBase", kinds: Iterable[type]
) -> None:
    if not tx.output.side_effects.store_attr_mutations:
        return
    mutations = [
        obj.value
        for obj, attrs in tx.output.side_effects.store_attr_mutations.items()
        if "__eq__" in attrs and isinstance(obj, variables.UserDefinedClassVariable)
    ]
    if mutations and any(
        base is mutated
        for kind in kinds
        for base in get_type_mro_no_user_code(kind)
        for mutated in mutations
    ):
        unimplemented(
            gb_type="Builtin method keys with mutated equality",
            context="hashable key comparison",
            explanation="Dynamo cannot compare builtin method keys after their peer's class equality changes inside the compiled function.",
            hints=["Move the class equality change outside the compiled function."],
        )


def guard_key_collisions(
    *collections: Iterable["HashableTracker"],
) -> KeySummary | None:
    """Guard comparisons at the containers that can actually meet."""
    from ..symbolic_convert import InstructionTranslator

    try:
        tx = InstructionTranslator.current_tx()
    except AttributeError:
        return None
    tracker = tx.output.builtin_method_keys
    if not tracker.has_method_keys:
        return None
    probe = collections[1] if len(collections) == 2 else ()
    probe_equalities = None
    if type(probe) is tuple and len(probe) == 1 and not probe[0].has_builtin_method:
        cached = tracker.cached_summary(collections[0])
        if cached is not None and not cached.has_methods:
            return cached
        equalities = probe[0].equality_sources
        if not probe[0].has_custom_equality:
            probe_equalities = equalities
    summary_inputs = collections[:1] if probe_equalities is not None else collections
    summaries = [tracker.summary(keys) for keys in summary_inputs]
    result = summaries[0] if isinstance(collections[0], dict) else None
    if not any(summary.has_methods for summary in summaries):
        return result
    for summary in summaries:
        _check_pending_key_equalities(tx, summary.equality_types.values())
        _guard_key_equalities(tx, summary.equality_sources.items())
        if not TracingContext.get().guards_context.skip_install:
            summary.equality_sources.clear()
    if probe_equalities is not None:
        _guard_key_equalities(tx, probe_equalities)
        if not summaries[0].custom and not summaries[0].fixed_types:
            return result
    participants = [summary for summary in summaries if summary.receivers]
    custom = any(summary.custom for summary in summaries)
    fixed_types = set().union(*(summary.fixed_types for summary in summaries))
    # A fixed receiver can only alias sourced receivers with the same actual type.
    pin_receivers = custom or bool(fixed_types)
    if custom:
        if any(summary.metaclass for summary in summaries):
            unimplemented(
                gb_type="Builtin method keys with custom metaclass equality",
                context="builtin method key hashing",
                explanation="Dynamo cannot trace custom metaclass equality against builtin method keys.",
                hints=[
                    "Avoid mixing class keys with custom equality and builtin method keys.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        if any(
            summary.has_methods and None in summary.receivers for summary in summaries
        ):
            unimplemented(
                gb_type="Builtin method keys with custom equality and local receivers",
                context="builtin method key hashing",
                explanation="Custom key equality can observe hash collisions with builtin methods, "
                "but a locally created receiver cannot be identity-guarded.",
                hints=[
                    "Avoid mixing keys with custom equality and methods of locally created containers.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
    if TracingContext.get().guards_context.skip_install:
        return result
    if pin_receivers or len(collections) == 1 or len(participants) > 1:
        first = None
        for summary in participants:
            if not summary.connected:
                summary.connect(tx)
            if summary.first is not None:
                if first is None:
                    first = summary.first
                tracker.connect(first, summary.first)
            if (custom and not summary.pinned) or not fixed_types.issubset(
                summary.pinned_types
            ):
                summary.pinned |= custom
                summary.pinned_types.update(fixed_types)
                summary.pin_receivers(tx, summary.receivers)
    return result


def store_item(
    items: _KeyStorage, key: "HashableTracker", value: VariableTracker
) -> None:
    summary = guard_key_collisions(items, (key,))
    size = len(items)
    items[key] = value
    if summary is not None and len(items) != size:
        from ..symbolic_convert import InstructionTranslator

        summary.add(key, InstructionTranslator.current_tx())
        summary.size = len(items)


def invalidate_key_summary(items: _KeyStorage) -> None:
    from ..symbolic_convert import InstructionTranslator

    tx = InstructionTranslator.current_tx()
    tx.output.builtin_method_keys.summaries.pop(id(items), None)


class RawHash:
    """Wraps a pre-computed hash value to bypass int.__hash__'s modular reduction.

    When building a tuple/frozenset of per-item hashes, using bare ints would
    apply long_hash (mod sys.hash_info.modulus), corrupting the values.
    Wrapping in RawHash makes tuplehash/frozenset_hash see the original hash.
    """

    __slots__ = ("h",)

    def __init__(self, h: int) -> None:
        self.h = h

    def __hash__(self) -> int:
        return self.h


def _pure_tuple_key_hash(value: object, memo: dict[int, int]) -> int | None:
    if type(value) is int or type(value) is str:
        return hash(value)
    if type(value) is not tuple:
        return None
    if (cached := memo.get(id(value))) is not None:
        return cached
    children = []
    for child in value:
        child_hash = _pure_tuple_key_hash(child, memo)
        if child_hash is None:
            return None
        children.append(RawHash(child_hash))
    result = memo[id(value)] = hash(tuple(children))
    return result


class HashableTracker:
    """
    Class that wraps a VariableTracker and makes it hashable.
    Note that it's fine to put VTs into dictionaries and sets, but doing so
    does not take into account aliasing.
    """

    vt: VariableTracker
    input_methods: tuple[Source, ...] = ()
    has_builtin_method: bool = False
    method_keys_guarded: bool = False
    method_receivers: tuple[Source | None, ...] = ()
    has_custom_equality: bool = False
    fixed_receiver_types: tuple[type, ...] = ()
    has_custom_metaclass_equality: bool = False
    _literal_value: int | str | tuple[object, ...] | None = None

    _MISSING = object()

    @classmethod
    def from_stored_hash(
        cls, vt: VariableTracker, stored_hash: int
    ) -> "HashableTracker":
        key = cls.__new__(cls)
        key.vt = vt
        key._hash, key._hash_is_identity = stored_hash, False
        return key

    @classmethod
    def lazy_int_key(cls, vt: VariableTracker) -> "HashableTracker":
        if (
            not isinstance(vt, variables.LazyVariableTracker)
            or vt.is_realized()
            or vt.peek_type() is not int
        ):
            raise AssertionError("expected an unrealized exact-int key")
        # Hook dispatch hashes IDs without observing them as Python integers.
        key = cls.__new__(cls)
        key.vt = vt
        key._key_types = ()
        key._hash, key._hash_is_identity = hash(vt.peek_value()), False
        return key

    def __init__(
        self,
        vt: VariableTracker,
        *,
        _pure_tuples: dict[int, tuple[object, "HashableTracker"]] | None = None,
        _inside_cached_key: bool = False,
        _literal_key: tuple[tuple[object, ...], int] | None = None,
    ) -> None:
        if _literal_key is not None:
            self.vt = vt
            self._literal_value, self._hash = _literal_key
            self._hash_is_identity = False
            self._key_types = ()
            return

        # We specialize SymNodes
        vt = specialize_symnode(vt)

        # Fast path for unrealized LazyVariableTrackers: check and hash without
        # realizing, to avoid inserting guards.  If the fast-path check fails,
        # fall through to realize the VT and try the full is_hashable check.
        from .builder import bound_builtin_method_descriptor

        if (
            isinstance(vt, variables.LazyVariableTracker)
            and not vt.is_realized()
            and vt.is_hashable_lazy()
            and (
                isinstance(vt.source, ConstDictKeySource)
                or (
                    vt.source is not None
                    and type(vt.original_value()) is types.BuiltinMethodType
                    and bound_builtin_method_descriptor(vt.original_value()) is not None
                    and TracingContext.get().guards_context.skip_install
                )
            )
        ):
            value, source = vt.original_value(), cast(Source, vt.source)
            self.method_keys_guarded = not isinstance(source, ConstDictKeySource)
            # Lazy hashability accepts only functions/classes and flat exact tuples.
            entries = (
                [(item, GetItemSource(source, i)) for i, item in enumerate(value)]
                if type(value) is tuple
                else [(value, source)]
            )
            input_methods: list[Source] = []
            key_types: list[tuple[type, TypeSource]] = []
            for item, item_source in entries:
                if type(item) is not types.BuiltinMethodType:
                    key_types.append((type(item), TypeSource(item_source)))
                elif (
                    self.method_keys_guarded
                    or bound_builtin_method_descriptor(item) is not None
                ):
                    input_methods.append(item_source)
            self._key_types = key_types
            if input_methods:
                from ..symbolic_convert import InstructionTranslator

                try:
                    tx = InstructionTranslator.current_tx()
                except AttributeError:
                    tx = None
                if tx is not None:
                    tracker = tx.output.builtin_method_keys
                    if self.method_keys_guarded:
                        tracker.track(tx, unguarded=False)
                    else:
                        tracker.has_method_keys = True
                self.input_methods = (
                    () if self.method_keys_guarded else tuple(input_methods)
                )
                self.has_builtin_method = True
                self.method_receivers = tuple(
                    AttrSource(source, "__self__") for source in input_methods
                )
            self.vt = vt
            self._hash = hash(value)
            self._hash_is_identity = False
            return

        if isinstance(vt, variables.LazyVariableTracker):
            vt = specialize_symnode(vt.realize())
        self.vt = vt
        if variables.ConstantVariable.is_constant_vt(vt) and (
            type(vt.value) is int or type(vt.value) is str
        ):
            self._key_types = ()
            self._literal_value = vt.value
            self._hash, self._hash_is_identity = hash(vt.value), False
            return

        # Compute hash via the tp_hash slot (generic_hash_impl).
        # For unhashable types, tp_hash_impl raises ObservedTypeError.
        from ..symbolic_convert import InstructionTranslator
        from .object_protocol import generic_hash_impl, mro_attr_source

        tx = InstructionTranslator.current_tx()
        if type(vt) is variables.CallMethodVariable:
            vt = vt.as_bound_builtin_method(tx) or vt
        # is_fake marks an identity-based hash (e.g. id(fake_tensor)); such VTs
        # have no python-constant value, so their key equality is identity.
        if isinstance(vt, variables.BoundBuiltinMethodVariable):
            self._hash, self._hash_is_identity = vt.key_hash_impl(tx)
            self._key_types = ()
            self.has_builtin_method = True
            self.method_keys_guarded = (
                vt.value is not None and not self._hash_is_identity
            )
            self.method_receivers = (vt.obj.source,)
            if vt.obj.source is None and not vt._has_fresh_receiver():
                self.method_receivers = ()
                self.fixed_receiver_types = (vt.obj.python_type(),)
            self.vt = vt
            return
        try:
            kind = vt.python_type()
        except NotImplementedError:
            kind = None
        if not _inside_cached_key and isinstance(
            vt, variables.UserDefinedTupleVariable
        ):
            if (pending := vt.hash_pending_slot(tx)) is not None:
                self.has_custom_equality = True
                self._hash, self._hash_is_identity = pending
                return
        tuple_storage = isinstance(vt, variables.TupleVariable) and (
            kind is tuple
            or kind is not torch.Size
            and inspect.getattr_static(kind, "__eq__") is tuple.__eq__
            and inspect.getattr_static(kind, "__hash__") is tuple.__hash__
            and (
                vt.source is None
                or inspect.getattr_static(kind, "__getitem__") is tuple.__getitem__
            )
        )
        if (
            tuple_storage
            and isinstance(vt, variables.UserDefinedTupleVariable)
            and vt.cls_source is not None
        ):
            source = mro_attr_source(tx, vt.python_type(), vt.cls_source, "__hash__")
            if source is not None:
                install_guard(source.make_guard(GuardBuilder.FUNCTION_MATCH))
        if tuple_storage or (
            isinstance(vt, variables.FrozensetVariable)
            and vt.python_type() is frozenset
        ):
            if tuple_storage:
                tup = cast(variables.TupleVariable, vt)
                stored_hash = None
                if (
                    sys.version_info >= (3, 14)
                    and tup.source
                    and not _inside_cached_key
                ):
                    stored_hash = self._sourced_tuple_hash(tx, tup, tup.source)
                items = tup.cached_key_items
                if items is None:
                    if tup.cached_hash is not None:
                        tup.check_hash_cache()
                    if _pure_tuples is None or stored_hash is not None:
                        _pure_tuples = {}
                    cached = _inside_cached_key or stored_hash is not None
                    items = [
                        self._tuple_child(item, _pure_tuples, cached)
                        for item in tup.items
                    ]
                    if (
                        sys.version_info >= (3, 14)
                        and tup.source is None
                        and not _inside_cached_key
                        and type(tup) is variables.TupleVariable
                    ):
                        tup.cached_key_items = items
                if kind is tuple and all(
                    item._literal_value is not None for item in items
                ):
                    self._literal_value = tuple(item._literal_value for item in items)
                self._hash = (
                    stored_hash
                    if stored_hash is not None
                    else hash(tuple(RawHash(item._hash) for item in items))
                )
                if _inside_cached_key or stored_hash is not None:
                    # A shared subtree carries the same comparison guards through each alias.
                    items = list({id(item): item for item in items}.values())
            else:
                items = list(cast(variables.FrozensetVariable, vt).items)
                self._hash = hash(frozenset(RawHash(item._hash) for item in items))
            self._hash_is_identity = any(item._hash_is_identity for item in items)
            self.input_methods = tuple(
                source for item in items for source in item.input_methods
            )
            self.has_builtin_method = any(item.has_builtin_method for item in items)
            self.method_keys_guarded = all(
                item.method_keys_guarded or not item.has_builtin_method
                for item in items
            )
            self.method_receivers = tuple(
                source for item in items for source in item.method_receivers
            )
            self.equality_sources += tuple(
                entry for item in items for entry in item.equality_sources
            )
            self.has_custom_equality |= any(item.has_custom_equality for item in items)
            self.fixed_receiver_types = tuple(
                kind for item in items for kind in item.fixed_receiver_types
            )
            self.has_custom_metaclass_equality = any(
                item.has_custom_metaclass_equality for item in items
            )
            return

        if (
            kind is not None
            and issubclass(kind, (tuple, frozenset))
            and not any(kind is builtin for builtin in (tuple, frozenset, torch.Size))
        ):
            self.has_custom_equality = True
        if _inside_cached_key:
            # Only equality and method-receiver metadata are needed under a cached hash.
            self._hash, self._hash_is_identity = 0, False
        else:
            self._hash, self._hash_is_identity = generic_hash_impl(tx, vt)

    def is_guarded_literal_tuple(self) -> bool:
        # A lazy dictionary key can carry a literal hash before its children are guarded.
        return (
            self._literal_value is not None and type(self.vt) is variables.TupleVariable
        )

    @staticmethod
    def _sourced_tuple_hash(
        tx: "InstructionTranslatorBase", tup: "variables.TupleVariable", source: Source
    ) -> int | None:
        from .object_protocol import has_unsafe_hash

        value = tup.original_tuple
        if (
            type(tup) is variables.TupleVariable
            and (
                isinstance(source, ConstDictKeySource)
                or isinstance(source, NonSerializableSetGetItemSource)
                and source.from_set_storage
            )
            and value is not None
            and has_unsafe_hash(value)
            and not _method_identity_guards_filtered(tx)
        ):
            # Dict or set insertion cached this hash. Pickle can rebuild the tuple
            # after its children's hashes change, so only use this guard in-process.
            getter = CallFunctionNoArgsSource(AttrSource(source, "__hash__"))
            install_guard(getter.make_guard(GuardBuilder.EQUALS_MATCH))
            return hash(value)
        # Each nested exact tuple checks its own children. Expanding lazy tuple
        # subtrees here would defeat sharing before the key tracker sees them.
        tup.check_hash_cache(
            [
                item
                for item in tup.items
                if not (
                    isinstance(item, variables.LazyVariableTracker)
                    and not item.is_realized()
                    and item.peek_type() is tuple
                )
            ]
        )
        return None

    @staticmethod
    def _tuple_child(
        item: VariableTracker,
        memo: dict[int, tuple[object, "HashableTracker"]],
        inside_cached_key: bool,
    ) -> "HashableTracker":
        from ..guards import make_dupe_guard

        token: object = item
        if isinstance(item, variables.LazyVariableTracker):
            if not item.is_realized() and item.peek_type() is tuple:
                token = item.peek_value()
            else:
                token = item.unwrap()
        if cached := memo.get(id(token)):
            _, key = cached
            if key.vt is item or key.vt.source == item.source:
                return key
            # Distinct input paths must still point to the same immutable tuple.
            sources = (item.source, key.vt.source)
            if all(
                src
                and not is_from_skip_guard_source(src)
                and not is_from_optimizer_source(src)
                for src in sources
            ):
                source = cast(Source, item.source)
                if guard := make_dupe_guard(source, key.vt.source):
                    install_guard(source.make_guard(guard))
                    return key
        key = HashableTracker(
            item, _pure_tuples=memo, _inside_cached_key=inside_cached_key
        )
        if key.is_guarded_literal_tuple() or (
            inside_cached_key and type(key.vt) is variables.TupleVariable
        ):
            memo[id(token)] = (token, key)
        return key

    @functools.cached_property
    def _key_types(self) -> Iterable[tuple[type | None, Source | None]]:
        from ..symbolic_convert import InstructionTranslator

        vt = self.vt
        try:
            kind = vt.python_type()
            tracker = InstructionTranslator.current_tx().output.builtin_method_keys
            if guarded := tracker.guarded_equalities.get(id(kind)):
                return (guarded,)
            if (
                isinstance(vt, variables.UserDefinedObjectVariable)
                and vt.source is None
            ):
                source = vt.cls_source
            else:
                source = TypeSource(vt.source) if vt.source else None
            return ((kind, source),)
        except NotImplementedError:
            return ((None, None),)

    @functools.cached_property
    def equality_sources(self) -> tuple[tuple[Source, type], ...]:
        # Computing dependencies also finalizes this key's custom-equality flags.
        from .object_protocol import type_is_immutable

        sources = []
        for kind, source in self._key_types:
            if any(kind is safe_type for safe_type in _SAFE_KEY_TYPES):
                continue
            from ..symbolic_convert import InstructionTranslator

            tracker = InstructionTranslator.current_tx().output.builtin_method_keys
            guarded = tracker.guarded_equalities.get(id(kind))
            # Reuse only classifications protected by completed equality guards.
            if guarded is not None and source is not None:
                sources.append((guarded[1], guarded[0]))
                continue
            equality = (
                None if kind is None else inspect.getattr_static(kind, "__eq__", None)
            )
            if any(equality is safe for safe in _SAFE_KEY_EQUALITIES):
                mutable = kind is not None and not type_is_immutable(kind)
                if source is not None and mutable:
                    sources.append((source, kind))
                continue
            self.has_custom_equality = True
            self.has_custom_metaclass_equality |= kind is not None and issubclass(
                kind, type
            )
        return tuple(sources)

    @classmethod
    def _maybe_constant_torch_size(cls, vt: VariableTracker) -> object:
        from .lists import SizeVariable
        from .tensor import TensorVariable

        if (
            isinstance(vt, variables.LazyVariableTracker)
            and not vt.is_realized()
            and isinstance(vt.original_value(), torch.Size)
        ):
            return vt.original_value()

        if not isinstance(vt, SizeVariable):
            return cls._MISSING

        items = []
        for item in vt.items:
            if item.is_python_constant():
                items.append(item.as_python_constant())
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
                    items.append(constant.item())
                    continue

            return cls._MISSING

        return torch.Size(items)

    def __hash__(self) -> int:
        if _ordered_key_iteration.get() != "trace":
            return self._hash
        key = self.vt.unwrap()
        if (
            variables.ConstantVariable.is_constant_vt(key)
            or type(key) is variables.FrozensetVariable
        ):
            return self._hash
        if isinstance(key, variables.LazyVariableTracker):
            kind = key.peek_type()
            if kind is int or kind is frozenset:
                # Keep hook IDs lazy. An exact frozenset already hashed its members.
                return self._hash
        # odictiter hashes the key again to find its node. Calls made by
        # user callbacks have their own dictionary lookup semantics.
        with ordered_key_iteration(None):
            if isinstance(key, variables.FrozenDataClassVariable):
                from ..symbolic_convert import InstructionTranslator

                # Trace the actual hash, including a user-supplied or exec-generated implementation.
                return variables.UserDefinedObjectVariable.tp_hash_impl(
                    key, InstructionTranslator.current_tx()
                )[0]
            # CPython 3.14+ caches the tuple's first successful hash.
            if sys.version_info >= (3, 14) and isinstance(key, variables.TupleVariable):
                if (
                    inspect.getattr_static(key.python_type(), "__hash__")
                    is tuple.__hash__
                ):
                    return self._hash
            return HashableTracker(key)._hash

    @staticmethod
    def iter_keys_by_identity(
        mapping: Iterable["HashableTracker"],
    ) -> Iterator["HashableTracker"]:
        # OrderedDict iteration compares known stored keys by identity, without callbacks.
        iterator = iter(mapping)
        while True:
            with ordered_key_iteration("identity"):
                try:
                    key = next(iterator)
                except StopIteration:
                    return
            yield key

    def __eq__(self, other: object) -> bool:
        """
        Checks equality between two HashableTracker instances.

        Mirrors CPython's PyObject_RichCompareBool: routes the comparison
        through generic_richcompare_bool so any user-defined __eq__ runs.

        Args:
            other: Another HashableTracker instance to compare with

        Returns:
            True if the underlying variable trackers are Python-equal, False otherwise
        """
        mode = _ordered_key_iteration.get()
        if mode == "identity":
            return self is other
        if mode == "trace":
            with ordered_key_iteration(None):
                return self.__eq__(other)
        if not isinstance(other, HashableTracker):
            return False
        if self.vt is other.vt:
            return True

        # Comparing exact int/str/tuple keys does not observe a stored tuple's position.
        if self._literal_value is not None and other._literal_value is not None:
            return self._literal_value == other._literal_value

        self_constant = self._maybe_constant_torch_size(self.vt)
        other_constant = self._maybe_constant_torch_size(other.vt)
        if self_constant is not self._MISSING and other_constant is not self._MISSING:
            return self_constant == other_constant

        # Tensor keys hash by identity (Tensor.__hash__ is id(self)), so CPython
        # only ever compares identical tensors during a dict/set lookup; a
        # tensor's elementwise __eq__ is never consulted for membership. Mirror
        # that with an identity comparison instead of running __eq__, which would
        # otherwise emit a stray elementwise-eq node into the FX graph and
        # corrupt the surrounding trace.
        from .tensor import TensorVariable

        if isinstance(self.vt, TensorVariable) or isinstance(other.vt, TensorVariable):
            return (
                self._hash_is_identity
                and other._hash_is_identity
                and self._hash == other._hash
            )

        # All other keys: mirror PyObject_RichCompareBool and run the
        # comparison through generic_richcompare_bool so any user-defined __eq__
        # runs and its result (or any exception it raises) is observed by the
        # traced program.
        from ..symbolic_convert import InstructionTranslator
        from .object_protocol import generic_richcompare_bool

        tx = InstructionTranslator.current_tx()

        from .descriptors import BoundBuiltinMethodVariable

        if self.has_builtin_method or other.has_builtin_method:
            _guard_key_equalities(tx, (*self.equality_sources, *other.equality_sources))
        if isinstance(self.vt, BoundBuiltinMethodVariable) and isinstance(
            other.vt, BoundBuiltinMethodVariable
        ):
            # Method equality handles receiver identity without materializing it.
            result = self.vt.tp_richcompare_impl(tx, other.vt, "__eq__")
        else:
            result = generic_richcompare_bool(tx, self.vt, other.vt, op="__eq__")
        if result.is_python_constant():
            return bool(result.as_python_constant())

        if result.is_symnode_like():
            return bool(guard_if_dyn(result))

        # Comparison did not resolve to a constant (e.g. keys whose __eq__ could
        # not be determined). Fall back to identity-based hash equality, which
        # mirrors CPython treating such keys as equal only when identical.
        return (
            self._hash_is_identity
            and other._hash_is_identity
            and self._hash == other._hash
        )
