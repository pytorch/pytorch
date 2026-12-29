"""
How VariableBuilder wraps sourced containers: namedtuples, dicts, sets,
frozensets of torch functions and ops, instances of user-defined subclasses of
dict, tuple, list, deque, set and frozenset, other frozensets, and dict key
views. `VariableBuilder._wrap` decides which function to call.
"""

import collections
import gc
import types
from collections.abc import Callable
from typing import Any, TypeVar

import torch
from torch._dynamo.utils import get_display_name_no_user_code
from torch.utils._ordered_set import OrderedSet

from .. import graph_break_hints
from ..exc import unimplemented
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    ConstDictKeySource,
    DictGetItemSource,
    DictSubclassGetItemSource,
    GetItemSource,
    is_constant_source,
    ListGetItemSource,
    MappingProxyMappingSource,
    NonSerializableSetGetItemSource,
    Source,
)
from ..utils import (
    enumerate_items_with_dict_position,
    InvalidOrderedDict,
    istype,
    iter_mro_static_attrs,
    namedtuple_fields,
    set_base_iter,
)
from ._builder_sourceless import SourcelessBuilder
from .base import ValueAndAttributeMutationExisting, VariableTracker
from .builder import VariableBuilder
from .constant import ConstantVariable
from .dicts import ConstDictVariable, DictKeysVariable, OrderedDictVariable
from .lazy import LazyVariableTracker
from .sets import FrozensetVariable, OrderedSetVariable, SetVariable
from .user_defined import (
    DefaultDictVariable,
    UserDefinedDefaultDictVariable,
    UserDefinedDequeVariable,
    UserDefinedDictVariable,
    UserDefinedFrozensetVariable,
    UserDefinedListVariable,
    UserDefinedOrderedDictVariable,
    UserDefinedSetVariable,
    UserDefinedTupleVariable,
)


T = TypeVar("T")


def _dict_input_snapshot(value: dict[Any, Any]) -> list[tuple[int, Any, Any]]:
    try:
        return list(enumerate_items_with_dict_position(value))
    except InvalidOrderedDict:
        unimplemented(
            gb_type="OrderedDict storage differs from linked keys",
            context="OrderedDict input snapshot",
            explanation="Raw dict writes can leave storage entries without matching OrderedDict links; Dynamo cannot track their iteration order.",
            hints=[
                "Use OrderedDict methods instead of raw dict writes such as dict.__setitem__(mapping, key, value).",
                *graph_break_hints.FUNDAMENTAL,
            ],
            skip_frame=True,
            apply_to_code=False,
        )


def _safe_ordered_dict_key(key: object) -> bool:
    kind = type(key)
    if type(key) is tuple or type(key) is frozenset or type(key) is torch.Size:
        return all(_safe_ordered_dict_key(item) for item in key)
    if any(
        kind is t
        for t in (
            str,
            int,
            bool,
            bytes,
            float,
            complex,
            type(None),
            type,
            types.BuiltinMethodType,
            torch.dtype,
            torch.device,
        )
    ):
        return True
    return kind is torch.Tensor or (
        type(kind) is type
        and next(iter_mro_static_attrs(kind, "__hash__"), None) is object.__hash__
        and next(iter_mro_static_attrs(kind, "__eq__"), None) is object.__eq__
    )


def _dict_items_and_order(
    value: dict[Any, Any], source: Source
) -> tuple[list[tuple[int, Any, Any]], bool]:
    snapshot = _dict_input_snapshot(value)
    value_type: type[Any] = type(value)
    if not issubclass(value_type, collections.OrderedDict):
        return snapshot, False
    reordered = any(i != position for i, (position, _, _) in enumerate(snapshot))
    if not all(_safe_ordered_dict_key(key) for _, key, _ in snapshot):
        if reordered:
            # Rebuilding storage can change the order and number of key callbacks.
            # Leave the entire frame eager before any keys are wrapped or hashed.
            unimplemented(
                gb_type="Reordered OrderedDict input with callback-sensitive keys",
                context="OrderedDict input snapshot",
                explanation="Dynamo cannot restore an OrderedDict's storage order without potentially invoking user key hashing or equality.",
                hints=["Construct the OrderedDict inside the compiled function."],
                skip_frame=True,
                apply_to_code=False,
            )
        if not is_constant_source(source):
            install_guard(
                source.make_guard(GuardBuilder.ORDERED_DICT_ORDER_MATCH),
                recompile_hint=(
                    f"Dynamo captured the iteration order of "
                    f"`{strip_local_scope(source.name)}`. Changing "
                    "that order with `move_to_end()` or by adding/removing keys would "
                    "make the compiled graph read values in a different sequence."
                ),
            )
    return snapshot, reordered


def _build_dict_items(
    snapshot: list[tuple[int, Any, Any]],
    build_key_value: Callable[[int, object, object], tuple[T, VariableTracker]],
    *,
    reordered: bool,
) -> dict[T, VariableTracker]:
    if not reordered:
        return dict(build_key_value(i, key, item) for i, key, item in snapshot)
    entries = [
        (position, *build_key_value(position, key, item))
        for position, key, item in snapshot
    ]
    # Preserve both dict storage order and OrderedDict iteration order.
    items = collections.OrderedDict(
        (key, item) for _, key, item in sorted(entries, key=lambda entry: entry[0])
    )
    for _, key, _ in entries:
        items.move_to_end(key)
    return items


def wrap_namedtuple(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo unrolled {strip_local_scope(builder.source.name)!r} as the exact "
            "namedtuple "
            f"type/layout. Passing a different "
            "namedtuple class or a different-length sequence forces a "
            "recompile."
        ),
    )
    output: list[VariableTracker] = [
        LazyVariableTracker.create(
            getattr(value, name),
            source=AttrSource(builder.source, name),
            tx=builder.tx,
        )
        for name in namedtuple_fields(type(value))
    ]

    result = UserDefinedTupleVariable.get_vt_cls(type(value))(
        value,
        source=builder.source,
        items=output,
    )
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_dict(builder: VariableBuilder, value: dict[Any, Any]) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for "
            f"`{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different mapping type would change lookup and mutation behavior."
        ),
    )
    snapshot, reordered = _dict_items_and_order(value, builder.get_source())
    all_const = all(ConstantVariable.is_literal(k) for _, k, _ in snapshot)

    # For all_const, we don't have to guard on anything yet. We guard on
    # keys lazily by adding a dict_getitem entry for each accessed key.
    # For cases where we need to guard on all keys, we lazily put guards
    # during the dict call_method (check dicts.py)
    if not all_const:
        # Guard on the key order
        # This is not ideal, i.e., there is no need to guard on the key
        # order. But we guard on the key order because of the complexity
        #
        # 1) For non-constant objects, we can't save the key in the
        # guard context because it can be memory heavy. We can add
        # weakrefs but this complicates the accesses.
        #
        # 2) For non-constant objects, we also have to guard on the keys
        # (like TENSOR_MATCH on tensor). We might also have guards on
        # the attributes of the keys (like tensor.grad). To make this
        # work in tree structure is complicated.
        #
        # So, instead we guard on the key order. While guarding on key
        # order, we just save the indices and use it to access keys and
        # values. Indices are cheap to save.
        builder.tx.output.guard_on_key_order.add(builder.source)

    # We need all the keys to be hashable. We do this within the
    # HashableTracker class in hashable.py
    def build_key_value(
        i: int, k: object, v: object
    ) -> tuple[VariableTracker, VariableTracker]:
        base = builder.get_source()
        if all_const:
            key = ConstantVariable.create(k)
            source_key = k
        else:
            source_key = ConstDictKeySource(base, i)
            key = LazyVariableTracker.create(k, source_key, tx=builder.tx)
        source_value = DictGetItemSource(base, source_key)
        res_value = LazyVariableTracker.create(v, source_value, tx=builder.tx)

        return key, res_value

    result = _build_dict_items(snapshot, build_key_value, reordered=reordered)

    if istype(value, collections.defaultdict):
        factory_source = AttrSource(builder.source, "default_factory")
        result = DefaultDictVariable(
            result,  # type: ignore[arg-type]
            default_factory=VariableBuilder(builder.tx, factory_source)(
                value.default_factory
            ),
            source=builder.source,
        )
        return builder.tx.output.side_effects.track_object_existing(
            value, result, mutation_type_cls=ValueAndAttributeMutationExisting
        )
    elif istype(value, collections.OrderedDict):
        result = OrderedDictVariable(
            result,  # type: ignore[arg-type]
            source=builder.source,
        )
    else:
        # A lazy VT for a globals dict realized after a delete in the
        # trace hands out a stale model.
        builder.tx.output.check_deleted_global_access(value, None)
        result = ConstDictVariable(
            result,  # type: ignore[arg-type]
            source=builder.source,
        )

    return builder.tx.output.side_effects.track_mutable(value, result)


def wrap_set(
    builder: VariableBuilder, value: set[Any] | OrderedSet[Any]
) -> VariableTracker:
    if any(isinstance(x, torch.Tensor) for x in value):
        unimplemented(
            gb_type="Attempted to wrap a set with tensors",
            context="Python set containing torch.Tensor elements",
            explanation=(
                "Dynamo cannot trace sets of tensors. To get a stable ordering, "
                "Dynamo needs to convert the set into a list and the order might not be "
                "stable if the set contains tensors."
            ),
            hints=[
                "Use a dictionary where the keys are tensors.",
                *graph_break_hints.SUPPORTABLE,
            ],
        )

    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo treats `{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. "
            "Passing a different set type would change how items are ordered "
            "and looked up."
        ),
    )
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo captured `{strip_local_scope(builder.source.name)}` with its item layout. A "
            "different number of items would map positions to different values."
        ),
    )
    set_var_cls = SetVariable

    if istype(value, OrderedSet):
        # Guard on the internal dict of OrderedSet
        internal_dict_source = AttrSource(builder.source, "_dict")
        install_guard(
            internal_dict_source.make_guard(GuardBuilder.DICT_KEYS_MATCH),
            recompile_hint=(
                f"Dynamo captured the internal key order of "
                f"`{strip_local_scope(builder.source.name)}`. "
                "Adding, removing, or reordering keys would change which items "
                "the compiled code sees."
            ),
        )
        builder.tx.output.guard_on_key_order.add(internal_dict_source)
        set_var_cls = OrderedSetVariable

    # The list gives a ordering for the set items. The ordering is based
    # on the Python hash and it is not related to object ordering inside
    # the set object. The order being incorrect at runtime will lead to
    # a recompilation.
    L = list(value) if istype(value, OrderedSet) else list(set_base_iter(value))
    items = [
        LazyVariableTracker.create(
            v,
            source=NonSerializableSetGetItemSource(builder.source, i),
            tx=builder.tx,
        )
        for i, v in enumerate(L)
    ]
    result = set_var_cls(items, source=builder.source)
    # Value mutation, like the literal-set path through wrap_literal:
    # track_object_existing would give AttributeMutationExisting, which
    # SideEffects.mutation never flags, so add/discard/|= on a
    # passed-in set or OrderedSet would silently not reach the caller.
    return builder.tx.output.side_effects.track_mutable(value, result)


def wrap_frozenset_of_torch_objects(
    builder: VariableBuilder, value: frozenset[Any]
) -> VariableTracker:
    # For the limited cases of frozenset here, we know the items won't
    # change across runs, so we can safely create sourceless VTs for
    # them and guard on the frozenset contents via EQUALS_MATCH.
    # TODO support source for sets and remove the special logics here.
    items = [SourcelessBuilder.create(builder.tx, v) for v in value]
    builder.install_guards(
        GuardBuilder.EQUALS_MATCH,
        recompile_hint=(
            f"Dynamo captured the exact contents of the frozenset "
            f"`{strip_local_scope(builder.source.name)}` used by the traced operation. Replacing it "
            "with a different frozenset would change which builtins or ops "
            "the compiled graph uses."
        ),
    )
    return FrozensetVariable(items, source=builder.source)


def wrap_dict_subclass(builder: VariableBuilder, value: Any) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different mapping type would change lookup and mutation behavior."
        ),
    )
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo snapshotted the full mapping layout of "
            f"{strip_local_scope(builder.source.name)!r} with its key set. Adding or removing "
            "a key changes that snapshot and forces a recompile, even when "
            "this call only uses unrelated attributes."
        ),
    )

    # Guard on the key order
    builder.tx.output.guard_on_key_order.add(builder.source)

    # We need all the keys to be hashable. We do this within the
    # HashableTracker class in hashable.py
    def build_key_value(
        i: int, k: object, v: object
    ) -> tuple[VariableTracker, VariableTracker]:
        base = builder.get_source()
        source_key = ConstDictKeySource(base, i)
        key = LazyVariableTracker.create(k, source_key, tx=builder.tx)

        source_value = DictSubclassGetItemSource(base, source_key)
        res_value = LazyVariableTracker.create(v, source_value, tx=builder.tx)

        return key, res_value

    snapshot, reordered = _dict_items_and_order(value, builder.get_source())
    kv_items = _build_dict_items(snapshot, build_key_value, reordered=reordered)

    if issubclass(type(value), collections.defaultdict):
        factory_source = AttrSource(builder.source, "default_factory")
        result = UserDefinedDefaultDictVariable(
            value,
            default_factory=VariableBuilder(builder.tx, factory_source)(
                value.default_factory
            ),
            items=kv_items,
            source=builder.source,
        )
    else:
        udf_cls = (
            UserDefinedOrderedDictVariable
            if issubclass(type(value), collections.OrderedDict)
            else UserDefinedDictVariable
        )
        result = udf_cls(value, items=kv_items, source=builder.source)
    return builder.tx.output.side_effects.track_object_existing(
        value, result, mutation_type_cls=ValueAndAttributeMutationExisting
    )


def wrap_tuple_subclass(
    builder: VariableBuilder, value: tuple[Any, ...]
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for "
            f"`{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different sequence type would change how items are indexed."
        ),
    )
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo unrolled {strip_local_scope(builder.source.name)!r} positionally and captured "
            f"its positional layout. For tensor indexing, this length "
            "is part of the result shape; otherwise the full-layout guard "
            "may be overconservative. Changing the length forces a recompile."
        ),
    )

    # NB - Be careful in not triggering user code. Guards also work on
    # the underlying tuple data structure.
    output = [
        LazyVariableTracker.create(
            tuple.__getitem__(value, i),
            source=GetItemSource(builder.get_source(), i),
            tx=builder.tx,
        )
        for i in range(tuple.__len__(value))
    ]

    result = UserDefinedTupleVariable(
        value,
        items=output,  # type: ignore[arg-type]
        source=builder.source,
    )
    return builder.tx.output.side_effects.track_object_existing(value, result)


def wrap_list_subclass(builder: VariableBuilder, value: list[Any]) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for "
            f"`{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different sequence type would change how items are indexed."
        ),
    )
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo unrolled {strip_local_scope(builder.source.name)!r} positionally and captured "
            f"its positional layout. For tensor indexing, this length "
            "is part of the result shape; otherwise the full-layout guard "
            "may be overconservative. Changing the length forces a recompile."
        ),
    )

    # NB - Be careful in not triggering user code. Guards also work on
    # the underlying list data structure.
    output = [
        LazyVariableTracker.create(
            list.__getitem__(value, i),
            source=ListGetItemSource(builder.get_source(), i),
            tx=builder.tx,
        )
        for i in range(list.__len__(value))
    ]
    result = UserDefinedListVariable(
        value,
        items=output,  # type: ignore[arg-type]
        source=builder.source,
    )
    return builder.tx.output.side_effects.track_object_existing(
        value, result, mutation_type_cls=ValueAndAttributeMutationExisting
    )


def wrap_deque_subclass(
    builder: VariableBuilder, value: collections.deque[Any]
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for "
            f"`{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different sequence type would change how items are indexed."
        ),
    )
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo unrolled {strip_local_scope(builder.source.name)!r} positionally and captured "
            f"its positional layout. Changing the length forces a "
            "recompile, even when the compiled code uses only part of the "
            "deque."
        ),
    )
    # maxlen is baked into the DequeVariable as a constant, so guard on
    # it to recompile if a same-typed deque with a different maxlen
    # appears.
    install_guard(
        AttrSource(builder.source, "maxlen").make_guard(GuardBuilder.EQUALS_MATCH),
        recompile_hint=(
            f"Dynamo baked the maximum length of "
            f"`{strip_local_scope(builder.source.name)}` into the "
            "compiled graph. A deque with a different `maxlen` would drop or "
            "admit different elements."
        ),
    )

    output = [
        LazyVariableTracker.create(
            collections.deque.__getitem__(value, i),
            source=GetItemSource(builder.get_source(), i),
            tx=builder.tx,
        )
        for i in range(collections.deque.__len__(value))
    ]
    result = UserDefinedDequeVariable(
        value,
        items=output,  # type: ignore[arg-type]
        maxlen=ConstantVariable.create(value.maxlen),
        source=builder.source,
    )
    return builder.tx.output.side_effects.track_object_existing(
        value, result, mutation_type_cls=ValueAndAttributeMutationExisting
    )


# Instances of subclasses of set and frozenset, and exact frozensets that the
# earlier branches of VariableBuilder._wrap don't take.
def wrap_set_subclass_or_frozenset(
    builder: VariableBuilder, value: set[Any] | frozenset[Any]
) -> VariableTracker:
    builder.install_guards(
        GuardBuilder.TYPE_MATCH,
        recompile_hint=(
            f"Dynamo compiled this call for "
            f"`{strip_local_scope(builder.source.name)}` as a "
            f"`{get_display_name_no_user_code(value)}`. Passing "
            "a different set type would change how items are ordered and looked up."
        ),
    )
    builder.install_guards(
        GuardBuilder.SEQUENCE_LENGTH,
        recompile_hint=(
            f"Dynamo snapshotted {strip_local_scope(builder.source.name)!r} as a set. "
            "Adding or removing any item changes that snapshot and "
            "forces a recompile, even when the compiled code uses only part "
            "of the set."
        ),
    )

    L = list(set_base_iter(value))
    output = [
        LazyVariableTracker.create(
            list.__getitem__(L, i),
            source=NonSerializableSetGetItemSource(builder.get_source(), i),
            tx=builder.tx,
        )
        for i in range(list.__len__(L))
    ]
    if isinstance(value, set):
        result = UserDefinedSetVariable(value, items=output, source=builder.source)
    else:
        if not isinstance(value, frozenset):
            raise AssertionError(f"Expected frozenset, got {type(value)}")
        result = UserDefinedFrozensetVariable(
            value, items=output, source=builder.source
        )
    return builder.tx.output.side_effects.track_object_existing(
        value, result, mutation_type_cls=ValueAndAttributeMutationExisting
    )


def wrap_dict_keys(builder: VariableBuilder, value: Any) -> VariableTracker:
    if all(ConstantVariable.is_literal(k) for k in value):
        # Model the view over its owning dict (the view's only gc
        # referent) so mutations of the dict are visible through it.
        dict_source = MappingProxyMappingSource(builder.source)
        owner = gc.get_referents(value)[0]
        dict_vt = VariableBuilder(builder.tx, dict_source)(owner)
        if not isinstance(dict_vt, ConstDictVariable):
            raise AssertionError(f"Expected a dict, got {dict_vt}")
        # Same key guards as ConstDictVariable.dict_keys installs.
        install_guard(
            dict_source.make_guard(GuardBuilder.DICT_KEYS_MATCH),
            recompile_hint=(
                f"Dynamo captured the exact keys and their order in "
                f"`{strip_local_scope(builder.source.name)}`. Adding, removing, or "
                "reordering keys "
                "would change which values the compiled code reads."
            ),
        )
        builder.tx.output.guard_on_key_order.add(dict_source)
        return DictKeysVariable(dict_vt, source=builder.source)
    else:
        unimplemented(
            gb_type="non-const keys in dict_keys",
            context=f"non-const keys: {[k for k in value if not ConstantVariable.is_literal(k)]}",
            explanation="Dynamo expects dict_keys keys to be constants.",
            hints=[
                "Ensure your dict_keys keys are constants (e.g. int, float, strings)",
            ],
        )
