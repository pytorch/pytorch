"""
Dictionary-related variable tracking classes for PyTorch Dynamo.

This module implements variable tracking for different types of dictionary-like objects:
- Regular Python dictionaries (dict)
- Ordered dictionaries (collections.OrderedDict)
- Default dictionaries (collections.defaultdict)
- Dictionary views (keys and values)

These classes are responsible for tracking dictionary operations during graph compilation,
maintaining proper guards for dictionary mutations and key existence checks. They handle
dictionary creation, modification, key/value access, and view operations while ensuring
correct behavior in the compiled code through appropriate guard installation.

The implementation uses a special HashableTracker wrapper to handle
dictionary keys while preserving proper aliasing semantics. Set-related classes live
in sets.py.
"""

import collections
import enum
import functools
import gc
import inspect
import itertools
import sys
import types
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any, cast, NoReturn, TYPE_CHECKING, TypeGuard, TypeVar, Union

import torch
from torch._C._dynamo import get_type_tp_name
from torch._guards import Guard, TracingContext
from torch.utils._pytree import MappingKey

from .. import config, graph_break_hints, polyfills, variables
from ..bytecode_transformation import (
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
    TorchDynamoException,
    unimplemented,
    UnspecializeRestartAnalysis,
    Unsupported,
    UserError,
)
from ..guards import (
    _ordered_dict_unique_enum_key,
    GuardBuilder,
    install_guard,
    strip_local_scope,
)
from ..source import (
    AttrSource,
    ConstantSource,
    ConstDictKeySource,
    DictGetItemSource,
    get_item_source_base,
    GlobalSource,
    is_constant_source,
    is_from_local_source,
    OptimizerSource,
    SkipGuardSource,
    Source,
    TypeDictSource,
)
from ..utils import (
    _item_debug_repr,
    check_positional,
    cmp_name_to_op_mapping,
    dict_items,
    dict_keys,
    dict_values,
    frozendict_proxy_memo,
    get_fake_value,
    istype,
    iter_mro_static_dicts,
    lazily_unpack,
    odict_items,
    odict_keys,
    odict_values,
    set_example_value,
    specialize_symnode,
    tracked_repr,
)
from .base import (
    _check_method_arity,
    _compute_slotdefs,
    _flags_from_ml_flags,
    AttributeMutationExisting,
    AttributeMutationNew,
    AttrMutationKind,
    GetSet,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    unmodeled_setter,
    ValueMutationExisting,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable, IntConstantVariable
from .hashable import (
    guard_key_collisions,
    HashableTracker,
    invalidate_key_summary,
    is_hashable,
    ordered_key_iteration,
    store_item,
)
from .object_protocol import (
    _is_method_type,
    binary_op,
    check_hash_inputs,
    generic_getattr,
    generic_getitem,
    generic_getiter,
    generic_hasattr_str,
    generic_is_true,
    generic_richcompare_bool,
    generic_setitem,
    generic_str,
    guarded_type_name,
    mro_attr_source,
    mro_lookup,
    pyanydict_check,
    pyanydict_checkexact,
    pydict_check,
    pydict_checkexact,
    pyfrozendict_check,
    pyfrozendict_checkexact,
    pyodict_checkexact,
    pysequence_contains,
    repr_guard,
    type_is_immutable,
    vt_identity_compare,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.side_effects import SideEffects
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .functions import UserFunctionVariable


_ATOMIC_DICT_TYPES = (str, int, bool, bytes, type(None))

# [Adding a new supported class within the keys of ConstDictVariable]
# - Implement tp_hash_impl(self, tx) on the VariableTracker subclass (or rely on the
#   base class default which uses get_real_python_backed_value())
# - Implement tp_richcompare_impl() for key equality


def _get_literal_key(key: VariableTracker) -> Any:
    # Inspect lazy keys without realizing classes or other nonliteral objects.
    if isinstance(key, variables.LazyVariableTracker) and not key.is_realized():
        value = key.original_value()
    elif key.is_python_constant():
        value = key.as_python_constant()
    else:
        return NO_SUCH_SUBOBJ
    return value if ConstantVariable.is_literal(value) else NO_SUCH_SUBOBJ


def _contains_nan(value: Any, seen: set[int] | None = None) -> bool:
    if type(value) in (tuple, frozenset):
        if seen is None:
            seen = set()
        if id(value) in seen:
            return False
        seen.add(id(value))
        return any(_contains_nan(item, seen) for item in value)
    return type(value) in (float, complex) and value != value


def _guard_nan_key(key: VariableTracker, *, site_orig: str | None = None) -> None:
    # CONSTANT_MATCH accepts distinct NaNs, but dictionary lookups depend
    # on their identity, including NaNs nested inside tuple keys.
    if key.source and _contains_nan(_get_literal_key(key)):
        # A NaN inside a stored tuple key is guarded through its dictionary position.
        if isinstance(source := get_item_source_base(key.source), ConstDictKeySource):
            from ..symbolic_convert import InstructionTranslator

            InstructionTranslator.current_tx().output.guard_on_key_order.add(
                source.base
            )
        install_guard(
            key.make_guard(GuardBuilder.ID_MATCH),
            recompile_hint=(
                f"`{site_orig or key.source.name}` requires a recompile: "
                "the NaN-containing key changed identity. Distinct NaN instances can "
                "hash differently because CPython uses object identity."
            ),
        )


def _resolve_last_flag(tx: "InstructionTranslatorBase", flag: VariableTracker) -> bool:
    # CPython resolves `last` with PyObject_IsTrue; generic_is_true mirrors that
    # (constants, nb_bool, __len__, truthy). A SymBool flag is guarded and
    # specialized. Truthiness that cannot be resolved at trace time graph
    # breaks loudly instead of silently defaulting to True.
    result = generic_is_true(tx, flag)
    if isinstance(result, variables.SymNodeVariable):
        try:
            return bool(result.evaluate_expr())
        except UserError:
            pass
    elif result.is_python_constant():
        return result.as_python_constant()
    unimplemented(
        gb_type="OrderedDict move_to_end/popitem with non-constant last",
        context="OrderedDict.move_to_end/popitem",
        explanation=(
            "Dynamo cannot determine the truthiness of the `last` argument "
            "at trace time. CPython resolves `last` with PyObject_IsTrue and "
            "the truthiness decides which end of the OrderedDict to operate "
            f"on. Flag type: {flag.python_type_name()}."
        ),
        hints=[
            "Pass a compile-time constant for the `last` argument.",
            *graph_break_hints.SUPPORTABLE,
        ],
    )


def _key_has_user_hash_or_eq(
    tx: "InstructionTranslatorBase", key: VariableTracker
) -> bool:
    key = key.realize()
    eq_fn = mro_lookup(key.python_type(), "__eq__")
    if eq_fn is not None and not isinstance(
        eq_fn, (types.WrapperDescriptorType, types.MethodDescriptorType)
    ):
        return True
    hash_fn = mro_lookup(key.python_type(), "__hash__")
    # Inherited hashes consume builtin storage, not overridden iteration.
    if hash_fn is tuple.__hash__:
        items = variables.TupleVariable.unpack_var_sequence(
            cast(variables.TupleVariable, key), tx
        )
        return any(_key_has_user_hash_or_eq(tx, item) for item in items)
    if hash_fn is frozenset.__hash__:
        items = variables.FrozensetVariable.unpack_var_sequence(
            cast(variables.FrozensetVariable, key), tx
        )
        return any(_key_has_user_hash_or_eq(tx, item) for item in items)
    return not (
        hash_fn is None
        or isinstance(hash_fn, types.WrapperDescriptorType)
        or hash_fn is torch.Tensor.__hash__
    )


def _is_atomic_dict_value(
    value: VariableTracker, kinds: tuple[type, ...] = _ATOMIC_DICT_TYPES
) -> bool:
    # Type identity avoids user metaclass hash and equality callbacks.
    value = value.unwrap()
    if isinstance(value, variables.LazyVariableTracker):
        value_type = value.peek_type()
    elif ConstantVariable.is_constant_vt(value):
        value_type = type(value.value)
    else:
        return False
    return any(value_type is kind for kind in kinds)


def _new_tree_map_defaultdict(
    tx: "InstructionTranslatorBase", tree: "ConstDictVariable"
) -> "variables.DefaultDictVariable | None":
    if type(tree) is not variables.DefaultDictVariable:
        return None
    factory = tx.output.tree_map_factories[-1].get(tree, tree.default_factory)
    functions = (variables.TypeVariable, variables.functions.BaseUserFunctionVariable)
    valid = factory.is_constant_none() or isinstance(factory, functions)
    if not valid or any(not _is_atomic_dict_value(k.vt) for k in tree.items):
        # Run all leaf callbacks before unflattening can raise or call a key's hash.
        tx.speculation_log.use_generic_tree_map = True
        raise UnspecializeRestartAnalysis(restart_reason="defaultdict pytree unflatten")
    source = AttrSource(tx.import_source("collections"), "defaultdict")
    cls = VariableTracker.build(tx, collections.defaultdict, source)
    mapped = tx.output.side_effects.track_new_user_defined_object(
        VariableTracker.build(tx, dict), cls, [], tx=tx
    )
    if not isinstance(mapped, variables.DefaultDictVariable):
        raise AssertionError(type(mapped))
    mapped._set_default_factory(tx, factory)
    return mapped


def _unpack_dict_update_arg(
    tx: "InstructionTranslatorBase",
    item: VariableTracker,
    mapping: VariableTracker | None = None,
) -> list[VariableTracker]:
    item = item.realize()
    if istype(item, (variables.ListVariable, variables.TupleVariable)):
        return item.items if mapping is not None else list(item.items)  # live keys
    try:
        iterator = generic_getiter(tx, item)
    except ObservedException:
        error = tx.exn_vt_stack.get_raised_exception()
        if not issubclass(error.python_type(), TypeError):
            raise
        handle_observed_exception(tx)
        if mapping is None:
            raise_type_error(tx, "object is not iterable")
        if sys.version_info >= (3, 15):
            msg = f"{mapping.python_qualified_name()}.keys() must return an iterable, not {item.python_qualified_name()}"
        else:
            names = (get_type_tp_name(v.python_type()) for v in (mapping, item))
            errors = "ignore" if sys.version_info >= (3, 14) else "replace"
            owner, result = (s.encode()[:200].decode(errors=errors) for s in names)
            msg = f"{owner}.keys() returned a non-iterable (type {result})"
        raise_type_error(tx, msg)
    # PySequence_Fast and PyMapping_Keys both materialize this iterator as a list.
    return list(lazily_unpack(tx, iterator, with_length_hint=True))


def _unpack_dict_update_pair(
    tx: "InstructionTranslatorBase", item: VariableTracker, index: int
) -> list[VariableTracker]:
    try:
        return _unpack_dict_update_arg(tx, item)
    except ObservedException:
        error = tx.exn_vt_stack.get_raised_exception()
        if not issubclass(error.python_type(), TypeError):
            raise
        handle_observed_exception(tx)
        context = f"dictionary update sequence element #{index} to a sequence"
        if sys.version_info < (3, 14):
            raise_type_error(tx, f"cannot convert {context}")
        # CPython 3.14+ preserves the iterator error and appends its context as a note.
        try:
            notes = generic_getattr(tx, error, "__notes__", variables.DeletedVariable())
            if isinstance(notes, variables.DeletedVariable):
                notes = variables.ListVariable([], mutation_type=ValueMutationNew())
                error.call_method(
                    tx, "__setattr__", [ConstantVariable.create("__notes__"), notes], {}
                )
            if not isinstance(notes, variables.ListVariable):
                raise_type_error(tx, "Cannot add note: __notes__ is not a list")
            variables.ListVariable.list_append(
                notes, tx, [ConstantVariable.create(f"Cannot convert {context}")], {}
            )
        except ObservedException:
            tx.exn_vt_stack.get_raised_exception().set_context(error)
            raise
        tx.do_raise(error, None)


_T = TypeVar("_T")


def _iter_detecting_mutation(iterator: Iterator[_T]) -> Iterator[_T]:
    while True:
        try:
            item = next(iterator)
        except StopIteration:
            return
        except TorchDynamoException:
            # User-exception sentinels and graph breaks also inherit RuntimeError;
            # propagate them before handling iterator mutation errors.
            raise
        except RuntimeError as error:
            unimplemented(
                gb_type="Dictionary mutated during iteration",
                context=str(error),
                explanation="Dynamo cannot trace dictionary iteration that changes its keys.",
                hints=["Avoid changing dictionary keys during iteration."],
            )
        # Keep user code outside the handler so its exceptions propagate.
        yield item


def _is_set_or_dictview(obj: VariableTracker) -> bool:
    """PyAnySet_Check(other) || PyDictViewSet_Check(other)"""
    try:
        t = obj.python_type()
    except NotImplementedError:
        return False
    return issubclass(t, (set, frozenset, dict_keys, dict_items))


class ConstDictVariable(VariableTracker):  # noqa: RVT001
    # PyDict_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4825
    _cpython_type = dict

    CONTAINS_GUARD = GuardBuilder.DICT_CONTAINS
    NOT_CONTAINS_GUARD = GuardBuilder.DICT_NOT_CONTAINS

    _nonvar_fields = {
        "_checking_python_constant",
        # Reachability has to match what codegen emits, and codegen only
        # ever emits self.items (removals set should_reconstruct_all rather
        # than being recorded here). This is a construction-time snapshot,
        # read only for keys that are still in self.items, so traversing it
        # would make removed elements look reachable.
        "original_items",
        *VariableTracker._nonvar_fields,
    }

    @staticmethod
    def is_view_descriptor(desc: object) -> TypeGuard[types.MethodDescriptorType]:
        if not isinstance(desc, types.MethodDescriptorType):
            return False
        owner = desc.__objclass__
        family = owner is dict or owner is collections.OrderedDict
        return family and desc.__name__ in ("keys", "items", "values", "__reversed__")

    def __init__(
        self,
        items: dict[VariableTracker, VariableTracker]
        | dict[HashableTracker, VariableTracker],
        *,
        key_deletions: int = 0,
        storage_edits: Iterable[
            tuple[str, VariableTracker | None, VariableTracker | None]
        ]
        | None = None,
        has_reordered_keys: bool = False,
        split_copy: tuple[Source | None, bool] | None = None,
        **kwargs: Any,
    ) -> None:
        # .clone() pass these arguments in kwargs but they're recreated a few
        # lines below
        if "original_items" in kwargs:
            kwargs.pop("original_items")
        if "should_reconstruct_all" in kwargs:
            kwargs.pop("should_reconstruct_all")
        if "_checking_python_constant" in kwargs:
            kwargs.pop("_checking_python_constant")

        super().__init__(**kwargs)

        Hashable = HashableTracker

        # Keys will just be HashableTrackers when cloning, in any other case they'll be VariableTrackers
        if not all(
            isinstance(x, (VariableTracker, Hashable))
            and isinstance(v, VariableTracker)
            for x, v in items.items()
        ):
            raise AssertionError(
                "All keys must be VariableTracker or HashableTracker "
                "and all values must be VariableTracker"
            )

        pending: list[HashableTracker] | None = [] if self.source is None else None

        def make_hashable(
            key: Union[VariableTracker, "HashableTracker"],
        ) -> "HashableTracker":
            wrapped = key if isinstance(key, Hashable) else Hashable(key)
            if pending is not None:
                pending.append(wrapped)
            return wrapped

        items_cls = cast(type, self._cpython_type)
        storage_cls = dict if items_cls is collections.defaultdict else items_cls
        self.items: dict[HashableTracker, VariableTracker]
        try:
            if (
                self.source
                and storage_cls is collections.OrderedDict
                and type(items) is dict
            ):
                # Input keys already occupy distinct slots. Copying them must not run equality.
                pairs = [(make_hashable(key), value) for key, value in items.items()]
                with ordered_key_iteration("identity"):
                    self.items = collections.OrderedDict(pairs)
            elif storage_cls is collections.OrderedDict and isinstance(
                items, collections.OrderedDict
            ):
                # Preserve storage and linked order without hashing twice.
                storage = cast(
                    dict[VariableTracker | HashableTracker, VariableTracker], items
                )
                keys: dict[int, HashableTracker] = {}
                self.items = collections.OrderedDict()
                for key, value in dict.items(storage):
                    keys[id(key)] = wrapped = make_hashable(key)
                    self.items[wrapped] = value
                for key in items:
                    self.items.move_to_end(keys[id(key)])
            else:
                self.items = storage_cls(
                    {make_hashable(x): v for x, v in items.items()}
                )
        finally:
            # An equality exception can be caught before the new dictionary exists.
            if pending:
                guard_key_collisions(pending)
        # need to reconstruct everything if the dictionary is an intermediate value
        # or if a pop/delitem was executed
        self.should_reconstruct_all = (
            not is_from_local_source(self.source) if self.source else True
        )
        self.original_items = {key.vt: value for key, value in dict.items(self.items)}
        # Reinserting deleted keys still invalidates existing OrderedDict iterators.
        self.key_deletions = key_deletions
        self.storage_edits = (
            list(storage_edits or ())
            if self.source
            and (
                type(self) is ConstDictVariable or isinstance(self, OrderedDictVariable)
            )
            else None
        )
        self.has_reordered_keys = has_reordered_keys
        # A nonempty exact dict.copy() retains its source's shared key table.
        self.split_copy = split_copy
        # Re-entrancy guard for is_python_constant against self-referential
        # dicts. Both forms re-enter this same instance's is_python_constant, so
        # a per-instance flag suffices.
        self._checking_python_constant = False

    @property
    def storage_items(self) -> dict[HashableTracker, VariableTracker]:
        return self.items

    def materialize_keys(self) -> dict[HashableTracker, VariableTracker]:
        """Specialize deferred keys and return storage for a detached container."""
        return self.items

    def as_proxy(self) -> dict[Any, Any]:
        return {k.vt.as_proxy(): v.as_proxy() for k, v in self.items.items()}

    def debug_repr(self) -> str:
        items: list[str] = []
        for k, v in self.items.items():
            key_str = _item_debug_repr(k.vt)
            val_str = _item_debug_repr(v)
            items.append(f"{key_str}: {val_str}")
        return "{" + ", ".join(items) + "}"

    def is_python_constant(self) -> bool:
        # Avoid the base implementation, which probes as_python_constant() and
        # thus rebuilds a real dict, re-hashing the keys (wrong for keys with a
        # side-effecting __hash__).  Check element constness directly instead.
        # Re-entrancy guard: a self-referential dict would otherwise recurse
        # forever. A cyclic dict is not a flat python constant; return False so
        # reconstruct handles the cycle.
        if self._checking_python_constant:
            return False
        self._checking_python_constant = True
        try:
            return all(
                k.vt.is_python_constant() and v.is_python_constant()
                for k, v in self.items.items()
            )
        finally:
            self._checking_python_constant = False

    def as_python_constant(self) -> dict[Any, Any]:
        # Keys may still be lazy, and an empty input is constant: guard before materializing.
        self.install_dict_keys_match_guard(
            recompile_hint=(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized the "
                "dictionary as a Python constant; a new key could otherwise be "
                "omitted from the constant or reconstructed dictionary."
            )
        )
        return {
            k.vt.as_python_constant(): v.as_python_constant()
            for k, v in self.items.items()
        }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L3033-L3110
        name = strip_local_scope(self.source.name) if self.source else "dict"
        ConstDictVariable.install_dict_order_guard(
            self,
            tx,
            recompile_hint=(
                f"`repr({name})` was evaluated during tracing; its text includes "
                "insertion order. Reordering the same entries changes the required "
                "string even when each named value still matches. If possible, "
                "format those keys explicitly instead of calling repr(d)."
            ),
        )
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "{...}")
            storage = (
                self.items.items()
                if isinstance(self.items, SideEffectsProxyDict)
                else dict.items(self.items)
            )
            items = [
                f"{tracked_repr(tx, cast(HashableTracker, key).vt)}: {tracked_repr(tx, value)}"
                for key, value in storage
            ]
        return VariableTracker.build(tx, "{" + ", ".join(items) + "}")

    def keys_as_python_constant(self) -> dict[Any, VariableTracker]:
        self.install_dict_keys_match_guard(
            recompile_hint=(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. Dynamo materialized "
                "this dictionary's keys to select the entries handled by "
                "compiled code; a new key would be missed."
            )
        )
        return {k.vt.as_python_constant(): v for k, v in self.items.items()}

    def python_type(self) -> type:
        return dict

    def _hashable_key(
        self: "ConstDictVariable | FrozenDictVariable", key: VariableTracker
    ) -> HashableTracker:
        hashed = HashableTracker(key)
        guard_key_collisions(self.items, (hashed,))
        return hashed

    def _store_item(self, key: HashableTracker, value: VariableTracker) -> None:
        previous_size = len(self.items) if self.storage_edits is not None else 0
        store_item(self.items, key, value)
        if self.storage_edits is not None:
            if type(self) is ConstDictVariable:
                self.storage_edits.append(("set", key.vt, value))
            elif len(self.items) != previous_size:
                self.storage_edits.append(("insert", key.vt, None))

    def _update_items(self, items: dict[HashableTracker, VariableTracker]) -> None:
        if type(self) is ConstDictVariable and items is self.items:
            return
        if guard_key_collisions(self.items, items) is None:
            previous_size = len(self.items)
            self.items.update(items)
            if self.storage_edits is not None:
                if type(self) is ConstDictVariable:
                    self.storage_edits.extend(
                        ("set", key.vt, value) for key, value in items.items()
                    )
                elif added := len(self.items) - previous_size:
                    last_keys = itertools.islice(reversed(dict.keys(self.items)), added)
                    self.storage_edits.extend(
                        ("insert", key.vt, None) for key in reversed(list(last_keys))
                    )
        else:
            for key, value in items.items():
                self._store_item(key, value)

    def __contains__(self, vt: VariableTracker) -> bool:
        if not isinstance(vt, VariableTracker):
            raise AssertionError(f"Expected VariableTracker, got {type(vt)}")
        # Use is_hashable as a side-effect-free pre-check.  We can't catch
        # ObservedTypeError from HashableTracker because it modifies
        # tx.exn_vt_stack as a side effect.
        if not is_hashable(vt):
            return False
        key = self._hashable_key(vt)
        return key in self.items and not isinstance(
            self.items[key], variables.DeletedVariable
        )

    def call_tree_map_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "UserFunctionVariable",
        map_fn: VariableTracker,
        rest: list[VariableTracker],
        tree_map_kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`tree_map(..., {name})` visited entries in insertion order while "
                "tracing. Reordering the same entries can change the callback "
                "sequence or order-dependent effects even when each named value "
                "still matches. The guard is conservative even for an "
                "order-independent callback; if possible, write the operations "
                'for those keys explicitly, such as `fn(d["a"])` instead of '
                "iterating the dictionary."
            ),
        )
        other_dicts: list[ConstDictVariable] = []
        for candidate in rest:
            candidate = candidate.realize()
            if not isinstance(candidate, ConstDictVariable) or len(
                candidate.items
            ) != len(self.items):
                return self._tree_map_fallback(
                    tx, tree_map_fn, map_fn, rest, tree_map_kwargs
                )
            guard_key_collisions(self.items, candidate.items)
            other_dicts.append(candidate)

        mapped = _new_tree_map_defaultdict(tx, self)
        new_items_hashed = mapped.items if mapped is not None else type(self.items)()
        for key_tracker, value in self.items.items():
            sibling_leaves: list[VariableTracker] = []
            for candidate in other_dicts:
                try:
                    sibling_leaves.append(candidate.items[key_tracker])
                except KeyError:
                    return self._tree_map_fallback(
                        tx, tree_map_fn, map_fn, rest, tree_map_kwargs
                    )
            new_items_hashed[key_tracker] = value.call_tree_map(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
            )

        if mapped is not None:
            return mapped
        updated_original_items = {
            key_tracker.vt: new_items_hashed[key_tracker]
            for key_tracker in new_items_hashed
        }

        return self.clone(
            items=new_items_hashed,
            original_items=updated_original_items,
            split_copy=None,
            should_reconstruct_all=True,
            source=None,
            mutation_type=ValueMutationNew(),
        )

    def call_tree_map_with_path_branch(
        self,
        tx: "InstructionTranslatorBase",
        tree_map_fn: "UserFunctionVariable",
        map_fn: VariableTracker,
        rest: list[VariableTracker],
        tree_map_kwargs: dict[str, VariableTracker],
        keypath: tuple[Any, ...],
    ) -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`tree_map_with_path(..., {name})` built key paths and visited "
                "entries in insertion order while tracing. Changed keys or order "
                "require a new path and callback sequence. The guard is conservative "
                "even for path- and order-independent callbacks; if possible, write "
                'the operations for those keys explicitly, such as `fn(d["a"])` '
                "instead of iterating the dictionary."
            ),
        )
        other_dicts: list[ConstDictVariable] = []
        for candidate in rest:
            candidate = candidate.realize()
            if not isinstance(candidate, ConstDictVariable) or len(
                candidate.items
            ) != len(self.items):
                return self._tree_map_with_path_fallback(
                    tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
                )
            guard_key_collisions(self.items, candidate.items)
            other_dicts.append(candidate)

        mapped = _new_tree_map_defaultdict(tx, self)
        new_items_hashed = mapped.items if mapped is not None else type(self.items)()
        for key_tracker, value in self.items.items():
            sibling_leaves: list[VariableTracker] = []
            for candidate in other_dicts:
                try:
                    sibling_leaves.append(candidate.items[key_tracker])
                except KeyError:
                    return self._tree_map_with_path_fallback(
                        tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
                    )
            key_const = specialize_symnode(key_tracker.vt).as_python_constant()
            child_keypath = keypath + (MappingKey(key_const),)
            new_items_hashed[key_tracker] = value.call_tree_map_with_path(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
                child_keypath,
            )

        if mapped is not None:
            return mapped
        updated_original_items = {
            key_tracker.vt: new_items_hashed[key_tracker]
            for key_tracker in new_items_hashed
        }

        return self.clone(
            items=new_items_hashed,
            original_items=updated_original_items,
            split_copy=None,
            should_reconstruct_all=True,
            source=None,
            mutation_type=ValueMutationNew(),
        )

    def len(self) -> int:
        return sum(
            not isinstance(x, variables.DeletedVariable) for x in self.items.values()
        )

    def has_new_items(self) -> bool:
        return self.should_reconstruct_all or any(
            self.is_new_item(self.original_items.get(key.vt), value)
            for key, value in self.items.items()
        )

    def is_new_item(
        self, value: VariableTracker | None, other: VariableTracker
    ) -> bool:
        # compare the id of the realized values if both values are not lazy VTs
        if value and value.is_realized() and other.is_realized():
            return id(value.realize()) != id(other.realize())
        return id(value) != id(other)

    def reconstruct_kvs_into_new_dict(self, codegen: "PyCodegen") -> None:
        # Build a dictionary that contains the keys and values.
        num_args = 0
        guard_order = self.should_reconstruct_all
        storage = self.items
        entries = dict.items(storage) if isinstance(storage, dict) else storage.items()
        for key, value in entries:
            item = self.original_items.get(key.vt)
            if self.is_new_item(item, value) or self.should_reconstruct_all:
                key_var = key.vt
                src = key_var.source
                index = isinstance(src, ConstDictKeySource) and src.base == self.source
                if (
                    index
                    and not self.should_reconstruct_all
                    and (literal := _get_literal_key(key_var)) is not NO_SUCH_SUBOBJ
                    and not _contains_nan(literal)
                ):
                    # Updating an existing literal key retains its identity and order.
                    key_var = key_var.clone(source=None)
                elif index:
                    guard_order = True
                codegen(key_var)
                codegen(value)
                num_args += 1
        if guard_order and isinstance(
            self.mutation_type, (ValueMutationExisting, AttributeMutationExisting)
        ):
            # Positional sources index the raw dict storage, regardless of linked order.
            ConstDictVariable.install_dict_order_guard(self, codegen.tx)
        codegen.append_output(create_instruction("BUILD_MAP", arg=num_args))

    def _copy_source_for_reconstruction(
        self, tx: "InstructionTranslatorBase"
    ) -> Source | None:
        if self.split_copy is None:
            return None
        source, modified = self.split_copy
        if source is not None:
            if is_constant_source(source):
                source = source.clone(OrderedDictVariable._namespace_guard_source)
            mapping = tx.output.resolve_source_value(source)
            if (
                not modified
                and type(mapping) is dict
                and all(type(_get_literal_key(key.vt)) is str for key in self.items)
            ):
                # Let CPython copy the actual table, including shared slots and holes.
                # Exact string keys cannot repeat user hash or equality callbacks.
                install_guard(source.make_guard(GuardBuilder.TYPE_MATCH))
                return source
            shared = torch._C._dynamo.dict_split_keys(mapping)
            if shared is None:
                install_guard(
                    source.make_guard(
                        functools.partial(GuardBuilder.DICT_SPLIT_KEYS, expected=None)
                    )
                )
                return None
        # A deferred write can detach a split dictionary before it is copied.
        unimplemented(
            gb_type="Reconstructing a modified split dictionary copy",
            context="escaping shallow dictionary copy",
            explanation="Dynamo cannot reconstruct the shared keys after these dictionary writes.",
            hints=["Copy the dictionary outside the compiled region."],
            cache_eager=True,
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if (source := self._copy_source_for_reconstruction(codegen.tx)) is not None:
            codegen(source)
            codegen.load_method("copy")
            codegen.call_method(0)
            return
        if self._contains_self_reference() and self.source is None:
            codegen.extend_output(
                [
                    create_instruction("BUILD_MAP", arg=0),
                    create_dup_top(),
                ]
            )
            codegen.add_cache(self)
            self.reconstruct_kvs_into_new_dict(codegen)
            codegen.append_output(create_instruction("DICT_UPDATE", arg=1))
        else:
            # Non-self-referential: use simple codegen
            self.reconstruct_kvs_into_new_dict(codegen)

    def reconstruct_pycode(self, codegen) -> str:
        if (source := self._copy_source_for_reconstruction(codegen.tx)) is not None:
            return f"{source.reconstruct_pycode(codegen)}.copy()"
        if self._contains_self_reference():
            raise NotImplementedError
        return f"{{{', '.join(f'{k.vt.reconstruct_pycode(codegen)}: {v.reconstruct_pycode(codegen)}' for k, v in self.items.items())}}}"

    def getitem_const_raise_exception_if_absent(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        key = self._lookup_key(
            tx,
            arg,
            site_orig=(
                f"{self.source.name if self.source else 'dict'}["
                f"{arg.source.name if arg.source else 'key'}]"
            ),
        )
        value = self.items.get(key)
        # The deletion marker is explicit; `isinstance` would realize lazy values.
        if value is None or type(value) is variables.DeletedVariable:
            self.install_dict_contains_guard(
                tx,
                key,
                key_present=False,
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}[key]` traced KeyError "
                    "for an absent key; a newly present key must return its value instead."
                ),
            )
            raise_observed_exception(KeyError, tx, args=[arg])
        return value

    def getitem_const(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        key = self._hashable_key(arg)
        if key not in self.items:
            msg = f"Dictionary key {arg.value} not found during tracing"  # type: ignore[attr-defined]
            unimplemented(
                gb_type="key not found in dict",
                context=f"Key {arg.value}",  # type: ignore[attr-defined]
                explanation=msg,
                hints=[
                    "Check if the key exists in the dictionary before accessing it.",
                    *graph_break_hints.USER_ERROR,
                ],
            )
        return self.items[key]

    def maybe_getitem_const(self, arg: VariableTracker) -> VariableTracker | None:
        key = self._hashable_key(arg)
        if key not in self.items:
            return None
        return self.items[key]

    def realize_key_vt(self, key: HashableTracker) -> None:
        # Symbolic equality already realizes stored keys. The identity shortcut
        # can leave a matched key lazy; find it without repeating user comparisons.
        original_value = key.vt.get_real_python_backed_value()
        if original_value is NO_SUCH_SUBOBJ:
            return
        for original_key in self.original_items:
            if (
                isinstance(original_key, variables.LazyVariableTracker)
                and not original_key.is_realized()
                and original_key.original_value() is original_value
            ):
                original_key.realize()
                break

    def install_dict_keys_match_guard(
        self, *, recompile_hint: str | None = None
    ) -> None:
        if self.source and not is_constant_source(self.source):
            if recompile_hint is None:
                recompile_hint = (
                    "This guard was installed by internal Dynamo tracing. "
                    "Please see the user stack trace to find the traced user "
                    "call resulting in this guard installation. Dynamo recorded "
                    "the dictionary's complete key set rather than rediscovering "
                    "keys on each call; a new key could otherwise be omitted "
                    "from a result or mutation replay."
                )
            install_guard(
                self.make_guard(GuardBuilder.DICT_KEYS_MATCH),
                recompile_hint=recompile_hint,
            )

    def install_dict_order_guard(
        self, tx: "InstructionTranslatorBase", *, recompile_hint: str | None = None
    ) -> None:
        if self.source and not is_constant_source(self.source):
            self.install_dict_keys_match_guard(recompile_hint=recompile_hint)
            tx.output.guard_on_key_order.add(self.source)

    def check_base_dict_mutation(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        bound: bool = False,
    ) -> None:
        if (
            name == "__setitem__"
            and istype(
                self, (OrderedDictVariable, variables.UserDefinedOrderedDictVariable)
            )
            and len(args) == 2
            and not kwargs
            and _is_atomic_dict_value(args[0])
            and _is_atomic_dict_value(args[1])
            and all(_is_atomic_dict_value(k.vt) for k in self.items)
            and (old := self.items.get(self._hashable_key(args[0]))) is not None
            and _is_atomic_dict_value(old)
        ):
            # Replacement adds no link. Guard both values against finalizers during
            # deferred writeback, and reject malformed inputs with unlinked keys.
            for value in (old, args[1]):
                if value.source and not is_constant_source(value.source):
                    install_guard(value.source.make_guard(GuardBuilder.TYPE_MATCH))
            self.install_dict_order_guard(tx)
            if self.source and config.replay_side_effects:
                tx.output.side_effects.track_raw_ordered_write(tx, self)
            return
        if issubclass(self.python_type(), collections.OrderedDict):
            if name in ("clear", "pop", "popitem", "setdefault", "update"):
                owner = self.python_type() if bound else dict
                flags = _flags_from_ml_flags(dict, name)
                _check_method_arity(self, tx, name, flags, args, kwargs, owner=owner)
                if name == "update":
                    check_positional(tx, name, len(args), 0, 1)
                elif name in ("pop", "setdefault"):
                    check_positional(tx, name, len(args), 1, 2)
            elif name == "__init__":
                check_positional(tx, "dict", len(args), 0, 1)
                if not (args or kwargs):
                    return
            elif name in ("__ior__", "__delitem__", "__setitem__"):
                if kwargs or len(args) != (2 if name == "__setitem__" else 1):
                    # Even a prebound raw slot must raise its own argument error first.
                    _compute_slotdefs(dict)[name](self, tx, args, kwargs)
            else:
                return
            unimplemented(
                gb_type="dict storage mutation on OrderedDict",
                context=f"dict.{name}",
                explanation="Base dict writes bypass OrderedDict's linked storage.",
                hints=[
                    "Use OrderedDict methods to preserve its linked storage.",
                    *graph_break_hints.SUPPORTABLE,
                ],
                cache_eager=True,
            )

    def install_dict_contains_guard(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        *,
        key_present: bool | None = None,
        recompile_hint: str | None = None,
    ) -> None:
        # Key guarding - These are the cases to consider
        # 1) The dict has been mutated. In this case, we would have already
        # inserted a DICT_KEYS_MATCH guard, so we can skip.
        #
        # 2) The key is a literal or a sourceless constant. Guard membership.
        #
        # 3) The key is nonliteral and has a source.
        #   3a) key_present=True. Hashing and comparison already realize and
        #   guard the nonconstant keys used by a successful lookup.
        #   3b) key_present=False. There is no easy way to selectively apply this
        #   DICT_NOT_CONTAINS guard because our guard are represented via trees.
        #   Be conservative and add DICT_KEYS_MATCH guard.

        if not self.source or is_constant_source(self.source):
            return

        if self.source in tx.output.side_effects.mutated_dict_sources:
            return

        # Reuse a previous lookup result to avoid repeating key comparisons.
        # None means the caller has not looked up the key yet.
        arg = key.vt
        if key_present is None:
            value = self.items.get(key)
            key_present = (
                value is not None and type(value) is not variables.DeletedVariable
            )
        # A builtin method cannot be materialized without copying its receiver.
        # Successful comparisons guard the matched key; misses need all input keys.
        if key.has_builtin_method:
            if key_present:
                self.realize_key_vt(key)
            else:
                self.install_dict_keys_match_guard()
            return
        if _get_literal_key(arg) is not NO_SUCH_SUBOBJ or (
            arg.source is None and arg.is_python_constant()
        ):
            guard_fn = (
                type(self).CONTAINS_GUARD
                if key_present
                else type(self).NOT_CONTAINS_GUARD
            )
            install_guard(
                self.make_guard(
                    functools.partial(
                        guard_fn,
                        key=arg.as_python_constant(),
                    )
                ),
                recompile_hint=recompile_hint,
            )
        elif arg.source:
            if key_present:
                self.realize_key_vt(key)
            else:
                prefix = f"{recompile_hint} " if recompile_hint else ""
                self.install_dict_keys_match_guard(
                    recompile_hint=(
                        f"{prefix}Dynamo checks the complete key set when "
                        "the key is not present and its runtime source's value may "
                        "differ from the current trace time value; "
                        "therefore unrelated key changes can also trigger recompilation. "
                        "This overguarding may be addressable in dynamo."
                    )
                )

    def _lookup_key(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        *,
        site_orig: str | None = None,
        for_insertion: bool = False,
        container_name: str | None = None,
    ) -> HashableTracker:
        _guard_nan_key(key, site_orig=site_orig)
        try:
            return HashableTracker(key) if for_insertion else self._hashable_key(key)
        except ObservedTypeError:
            if sys.version_info < (3, 14):
                raise
            error = tx.exn_vt_stack.get_raised_exception()
            message = generic_str(tx, error).as_python_constant()
            handle_observed_exception(tx)
            if container_name is None:
                container_name = "frozendict" if pyfrozendict_check(self) else "dict"
            raise_type_error(
                tx,
                f"cannot use '{key.python_qualified_name()}' "
                f"as a {container_name} key ({message})",
            )

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # dict_subscript: https://github.com/python/cpython/blob/62a6e898e01/Objects/dictobject.c#L3673-L3706
        # Unhashable key check happens inside HashableTracker (tp_hash_impl → TypeError).
        if not hasattr(self.python_type(), "__missing__"):
            return self.getitem_const_raise_exception_if_absent(tx, key)
        hashed = self._lookup_key(tx, key)
        value = self.items.get(hashed)
        if value is None or istype(value, variables.DeletedVariable):
            self.install_dict_contains_guard(tx, hashed, key_present=False)
            return self.call_method(tx, "__missing__", [key], {})
        return value

    def sq_contains_impl(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        item: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L4657-L4668
        key = self._lookup_key(
            tx,
            item,
            site_orig=(
                f"{item.source.name if item.source else 'key'} in "
                f"{self.source.name if self.source else 'dict'}"
            ),
        )
        value = self.items.get(key)
        contains = value is not None and type(value) is not variables.DeletedVariable
        if isinstance(self, ConstDictVariable):
            self.install_dict_contains_guard(tx, key, key_present=contains)
        return VariableTracker.build(tx, contains)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictIterator

        name = strip_local_scope(self.source.name) if self.source else "dict"
        ConstDictVariable.install_dict_order_guard(
            self,
            tx,
            recompile_hint=(
                f"`{name}` was iterated during tracing, so Dynamo can emit a fixed "
                "sequence of per-key work. Reordering the same entries can change "
                "that sequence even when each named value still matches. If "
                "possible, write the operations for those keys explicitly, such as "
                '`fn(d["a"])` instead of iterating the dictionary.'
            ),
        )
        return DictIterator.create(self.storage_items, owner=self)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.dict_update_common(tx, args, kwargs, method_name="dict")

    # NB - Both key and value are LazyVariableTrackers in the beginning. So,
    # we have to insert guards when a dict method is accessed. For this to be
    # simple, we are conservative and overguard. We skip the guard only for
    # get/__getitem__ because the key guard will be inserted by the
    # corresponding value VT. For __contains__, we add a DICT_CONTAINS guard.
    # But for all the other methods, we insert the DICT_KEYS_MATCH guard to be
    # conservative.

    def call_method_descriptor(
        self,
        tx: "InstructionTranslatorBase",
        descriptor: types.MethodDescriptorType,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        bound: bool = False,
    ) -> VariableTracker | None:
        # A dict-family descriptor selects its declaring type, even on an OrderedDict.
        name, owner = descriptor.__name__, descriptor.__objclass__
        if descriptor is dict.update and not (args or kwargs):
            return ConstantVariable.create(None)
        if owner is dict:
            self.check_base_dict_mutation(tx, name, args, kwargs, bound=bound)
        if not self.is_view_descriptor(descriptor) and not (
            name in ("copy", "popitem")
            and (owner is dict or owner is collections.OrderedDict)
        ):
            return None
        cls = ConstDictVariable if owner is dict else OrderedDictVariable
        from .descriptors import _check_descriptor_obj_type

        _check_descriptor_obj_type(tx, descriptor, self)
        flags = _flags_from_ml_flags(owner, name)
        receiver = self.python_type() if bound else owner
        _check_method_arity(self, tx, name, flags, args, kwargs, owner=receiver)
        handler = cls.tp_methods[name].handler
        return cast(VariableTracker, handler(self, tx, args, kwargs))

    def dict_items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is not ConstDictVariable:
            name = strip_local_scope(self.source.name) if self.source else "dict"
            ConstDictVariable.install_dict_order_guard(
                self,
                tx,
                recompile_hint=(
                    f"`{name}.items()` created a view during tracing, and a consumer "
                    "can be unrolled in insertion order. Reordering the same entries "
                    "can change order-dependent results even though every named value "
                    "still matches. This check is installed when the view is created, "
                    "even for an unused or order-independent consumer; if possible, "
                    "write the operations for those keys explicitly, such as "
                    '`fn(d["a"])` instead of iterating the dictionary. dynamic=True '
                    "does not make dictionary order dynamic."
                ),
            )
        return DictItemsVariable.create(self)

    def dict_keys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is not ConstDictVariable:
            name = strip_local_scope(self.source.name) if self.source else "dict"
            ConstDictVariable.install_dict_order_guard(
                self,
                tx,
                recompile_hint=(
                    f"`{name}.keys()` created a view during tracing, and a consumer "
                    "can become a fixed sequence of per-key operations. Reordering "
                    "the same keys can change that sequence while named-value checks "
                    "still pass. The check is installed when the view is created, even "
                    "for an unused or order-independent consumer; if possible, write "
                    'the operations for those keys explicitly, such as `fn(d["a"])` '
                    "instead of iterating the dictionary. dynamic=True does not make "
                    "dictionary order dynamic."
                ),
            )
        return DictKeysVariable.create(self)

    def dict_values(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if type(self) is not ConstDictVariable:
            name = strip_local_scope(self.source.name) if self.source else "dict"
            ConstDictVariable.install_dict_order_guard(
                self,
                tx,
                recompile_hint=(
                    f"`{name}.values()` created a view during tracing, and a consumer "
                    "can be unrolled in insertion order. Reordering the same entries "
                    "can change order-dependent results even though each value still "
                    "matches under its original key. The check is installed when the "
                    "view is created, even for an unused or order-independent "
                    "consumer; if possible, write the operations for those keys "
                    'explicitly, such as `fn(d["a"])` instead of iterating the '
                    "dictionary. dynamic=True does not make dictionary order dynamic."
                ),
            )
        return DictValuesVariable.create(self)

    def _new_dict(
        self, items: dict[HashableTracker, VariableTracker]
    ) -> "ConstDictVariable":
        # items is already hashed (e.g. self.items.copy()), same as the
        # "cloning" case ConstDictVariable.__init__ documents/supports.
        return type(self)(items, mutation_type=ValueMutationNew())

    def _guard_copy_order(self, tx: "InstructionTranslatorBase") -> None:
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`{self.source.name if self.source else 'dict'}.copy()` requires "
                "the key-set check to exactly match as the dict is captured at "
                "trace time."
            ),
        )

    def dict_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self._guard_copy_order(tx)
        result = ConstDictVariable({}, mutation_type=ValueMutationNew())
        if self.items:
            # `PyDict_Copy` falls back to `PyDict_Merge` when `tp_iter` differs.
            result.dict_merge(tx, self)
            if self.split_copy is not None:
                result.split_copy = self.split_copy
            elif type(self) is ConstDictVariable and self.source:
                result.split_copy = (
                    self.source,
                    tx.output.side_effects.is_modified(self),
                )
        return result

    def dict_get(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "get", len(args), 1, 2)
        key = self._lookup_key(
            tx,
            args[0],
            site_orig=(
                f"{self.source.name if self.source else 'dict'}.get("
                f"{args[0].source.name if args[0].source else 'key'}"
                f"{', default' if len(args) == 2 else ''})"
            ),
        )
        value = self.items.get(key)
        if value is not None and type(value) is not variables.DeletedVariable:
            return value
        if isinstance(self, ConstDictVariable):
            self.install_dict_contains_guard(
                tx,
                key,
                key_present=False,
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}.get("
                    f"key{', default' if len(args) == 2 else ''})` traced "
                    f"{'the default' if len(args) == 2 else 'None'} for an absent key; "
                    "a newly present key must return its value instead."
                ),
            )
        return args[1] if len(args) == 2 else ConstantVariable.create(None)

    def _ordered_deletion_key(self, key: HashableTracker) -> VariableTracker | None:
        if type(self) is not OrderedDictVariable or self.source is None:
            return None
        if not _is_atomic_dict_value(key.vt):
            return None
        # Replaying a collision with a custom key could repeat its traced equality.
        key_hash = hash(key)
        for stored in dict.__iter__(self.items):
            if hash(stored) == key_hash and not _is_atomic_dict_value(stored.vt):
                return None
        return key.vt

    def dict_pop(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "pop", len(args), 1, 2)
        if not self.items and not isinstance(self, OrderedDictVariable):
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}.pop("
                    f"key{', default' if len(args) == 2 else ''})` traced "
                    f"{'the default' if len(args) == 2 else 'KeyError'} for an "
                    "empty plain dictionary without hashing the key. This "
                    "overguarding may be addressable in Dynamo."
                )
            )
            if len(args) == 1:
                raise_observed_exception(KeyError, tx, args=[args[0]])
            return args[1]
        # OrderedDict.pop uses PyObject_Hash, including for an empty mapping.
        site_orig = (
            f"{self.source.name if self.source else 'dict'}.pop("
            f"{args[0].source.name if args[0].source else 'key'}"
            f"{', default' if len(args) == 2 else ''})"
        )
        if isinstance(self, OrderedDictVariable):
            _guard_nan_key(args[0], site_orig=site_orig)
            key = self._hashable_key(args[0])
        else:
            key = self._lookup_key(tx, args[0], site_orig=site_orig)
        # A __dict__ deletion marker is already absent; do not record another
        # attribute mutation (which may be forbidden inside a HOP).
        ordered_deletion = self._ordered_deletion_key(key)
        is_proxy = isinstance(self.items, SideEffectsProxyDict)
        if is_proxy:
            value = self.items.get(key)
        else:
            try:
                # Authorize before the single lookup removes a tracked entry.
                if (
                    self
                    not in tx.output.side_effects.ignore_mutation_on_these_variables
                ):
                    tx.output.side_effects.check_allowed_side_effect(self)
            except Unsupported:
                # A missing key is a read, even when mutation is forbidden.
                value = self.items.get(key)
                if value is not None:
                    raise
            else:
                value = self.items.pop(key, None)
                invalidate_key_summary(self.items)
        if value is None or type(value) is variables.DeletedVariable:
            # missing item, return the default value. Install no DICT_CONTAINS guard.
            self.install_dict_contains_guard(
                tx,
                key,
                key_present=False,
                recompile_hint=(
                    f"`{self.source.name if self.source else 'dict'}.pop("
                    f"key{', default' if len(args) == 2 else ''})` traced "
                    f"{'the default' if len(args) == 2 else 'KeyError'} "
                    "without removing an entry; encountering this key in the dict "
                    "requires a recompile to remove the entry and return its value."
                ),
            )
            if len(args) == 1:
                # if default is not given, raise KeyError
                raise_observed_exception(KeyError, tx, args=[args[0]])
            return args[1]
        self.should_reconstruct_all = True
        self.key_deletions += 1
        tx.output.side_effects.mutation(self, ordered_deletion=ordered_deletion)
        if self.storage_edits is not None:
            self.storage_edits.append(("delete", key.vt, None))
        if is_proxy:
            del self.items[key]
            invalidate_key_summary(self.items)
        return value

    def dict_popitem(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        # dict.popitem() takes no args (arity enforced by MethodFlags NOARGS).
        # OrderedDict.popitem(last=) is handled by OrderedDictVariable.call_method.
        if not self.items:
            raise_observed_exception(
                KeyError,
                tx,
                args=[
                    "popitem(): dictionary is empty",
                ],
            )
        if isinstance(self, OrderedDictVariable):
            unimplemented(
                gb_type="dict.popitem on OrderedDict",
                context=self.python_type().__name__,
                explanation="dict.popitem removes storage without updating OrderedDict links.",
                hints=["Use OrderedDict.popitem to keep its linked order consistent."],
                skip_frame=True,
            )
        k, v = self.items.popitem()
        if self.storage_edits is not None:
            self.storage_edits.append(("popitem", None, None))
        invalidate_key_summary(self.items)
        self.should_reconstruct_all = True
        self.key_deletions += 1
        tx.output.side_effects.mutation(self)
        return variables.TupleVariable([k.vt, v])

    def dict_clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.should_reconstruct_all = True
        self.key_deletions += bool(self.items)
        tx.output.side_effects.mutation(self)
        if self.storage_edits is not None:
            self.storage_edits.append(("clear", None, None))
        self.items.clear()
        invalidate_key_summary(self.items)
        return ConstantVariable.create(None)

    def dict_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        container_name: str | None = None,
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        return self.dict_update_common(tx, args, kwargs, container_name=container_name)

    def dict_update_common(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        method_name: str = "update",
        fast_merge_verified: bool = False,
        container_name: str | None = None,
    ) -> VariableTracker:
        check_positional(tx, method_name, len(args), 0, 1)
        if not (args or kwargs):
            return ConstantVariable.create(None)
        name = strip_local_scope(self.source.name) if self.source else "dict"
        if self.should_reconstruct_all:
            self.install_dict_order_guard(
                tx,
                recompile_hint=(
                    f"`{name}.update()` replays a destination already marked for "
                    "full reconstruction. Dynamo clears and rebuilds it from traced "
                    "entries, so both the key set and order must match; otherwise "
                    "unrelated keys can be dropped or the rebuilt order can be "
                    "stale. Keeping the same keys in the same order avoids this "
                    "failure."
                ),
            )
        else:
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`{name}.update()` recorded its starting key set because a "
                    "dictionary replay can rebuild the destination. Without it, an "
                    "unrelated key added after tracing could be dropped. The "
                    "complete-key-set check is conservative when this update only "
                    "needs to replay changed entries. Keeping the same key set "
                    "avoids this failure."
                )
            )
        tx.output.side_effects.mutation(self)
        if args:
            other = args[0]
            seqs = (variables.ListVariable, variables.TupleVariable)
            if fast_merge_verified and isinstance(other, ConstDictVariable):
                self._update_from_dict_storage(tx, other)
            elif not fast_merge_verified and (
                pyanydict_checkexact(other)
                or pyodict_checkexact(other)
                or (
                    not istype(other.realize(), seqs)
                    and generic_hasattr_str(tx, other, "keys")
                )
            ):
                self.dict_merge(tx, other, container_name=container_name)
            else:
                # Mutable iterables must retain live iteration across key hashes.
                pairs = lazily_unpack(
                    tx,
                    other,
                    allow_fast_path=fast_merge_verified or self._can_fast_merge(other),
                )
                for idx, item in enumerate(pairs):
                    pair = _unpack_dict_update_pair(tx, item, idx)
                    if len(pair) != 2:
                        raise_observed_exception(
                            ValueError,
                            tx,
                            args=[
                                "dictionary update sequence element "
                                f"#{idx} has length {len(pair)}; 2 is required"
                            ],
                        )
                    key = self._lookup_key(tx, pair[0], container_name=container_name)
                    self._store_item(key, pair[1])
        if kwargs:
            items = {VariableTracker.build(tx, k): v for k, v in kwargs.items()}
            self.dict_merge(tx, ConstDictVariable(items))
        return ConstantVariable.create(None)

    def _can_fast_update(
        self, tx: "InstructionTranslatorBase", src: VariableTracker
    ) -> bool:
        # A storage copy bypasses an OrderedDict source's instance keys() override.
        return self._can_fast_merge(src) and (
            not pyodict_checkexact(src) or src.lookup_instance_dict(tx, "keys") is None
        )

    def _can_fast_merge(self, other: VariableTracker) -> bool:
        other = other.realize()
        seqs = (variables.ListVariable, variables.TupleVariable)
        exact = pydict_checkexact(self) or pyodict_checkexact(self)
        # Dict's pair consumer is valid for mutable inner pairs; OrderedDict's differs.
        tuple_source = type(other) is variables.TupleVariable
        if pydict_checkexact(self) and tuple_source:
            return True
        if exact and istype(other, seqs) and (not self.items or tuple_source):
            for pair in other.items:
                pair = pair.realize()
                if self.items and type(pair) is not variables.TupleVariable:
                    return False
                if not istype(pair, seqs) or len(pair.items) != 2:
                    return False
                if not _is_atomic_dict_value(pair.items[0]):
                    return False
            return True
        # Exact containers can rehash keys; this shortcut requires scalar keys.
        return (
            exact
            and isinstance(other, ConstDictVariable)
            and (pydict_checkexact(other) or pyodict_checkexact(other))
            and all(_is_atomic_dict_value(key.vt) for key in other.items)
        )

    def _update_from_dict_storage(
        self, tx: "InstructionTranslatorBase", other: "ConstDictVariable"
    ) -> None:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        other_name = strip_local_scope(other.source.name) if other.source else "dict"
        other.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`{other_name}` was the incoming mapping for "
                f"`{name}.update()`; Dynamo enumerated its keys while "
                "tracing to generate the concrete merge writes. A newly "
                "added incoming key would otherwise be omitted. Keeping "
                "the same incoming keys in the same order avoids this "
                "failure."
            ),
        )
        self._update_items(other.materialize_keys())

    def dict_merge(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        *,
        container_name: str | None = None,
    ) -> None:
        if isinstance(other, (ConstDictVariable, FrozenDictVariable)):
            obj_type = other.python_type()
            slot = "__iter__"
            source = getattr(other, "cls_source", None)
            if source is not None:
                source = mro_attr_source(tx, obj_type, source, slot, raw_metadata=True)
            effects = tx.output.side_effects
            iterator = NO_SUCH_SUBOBJ
            for cls, namespace in iter_mro_static_dicts(obj_type):
                tracked = effects.id_to_variable.get(id(cls))
                if tracked is not None and effects.has_pending_mutation_of_attr(
                    tracked, slot
                ):
                    written = effects.load_attr(tracked, slot, deleted_ok=True)
                    if (
                        written.get_real_python_backed_value() is not dict.__iter__
                        or mro_lookup(obj_type, slot) is not dict.__iter__
                    ):
                        unimplemented(
                            gb_type="Dictionary merge after iteration slot mutation",
                            context=f"dict_merge: {other}",
                            explanation="Dynamo cannot merge a dictionary after changing its type's __iter__.",
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                if slot in namespace:
                    iterator = namespace[slot]
                    if source and not type_is_immutable(cls):
                        install_guard(source.make_guard(GuardBuilder.ID_MATCH))
                    break
            # Incompatible descriptor owners install a generic iteration slot.
            if (
                (pydict_check(other) and iterator is dict.__iter__)
                or (
                    pyfrozendict_check(other) and iterator is torch._frozendict.__iter__
                )
                or self._can_fast_update(tx, other)
            ):
                if isinstance(other, ConstDictVariable):
                    self._update_from_dict_storage(tx, other)
                else:
                    self._update_items(other.materialize_keys())
                return
        keys = generic_getattr(tx, other, "keys").call_function(tx, [], {})
        for key in _unpack_dict_update_arg(tx, keys, other):
            value = generic_getitem(tx, other, key)
            hashed = self._lookup_key(tx, key, container_name=container_name)
            self._store_item(hashed, value)

    def dict_setdefault(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "setdefault", len(args), 1, 2)
        if (
            isinstance(self, OrderedDictVariable)
            and self.python_type() is not collections.OrderedDict
        ):
            # `OrderedDict_setdefault_impl` dispatches every operation for subclasses.
            contains = pysequence_contains(tx, self, args[0])
            if generic_is_true(tx, contains).as_python_constant():
                return generic_getitem(tx, self, args[0])
            value = args[1] if len(args) == 2 else ConstantVariable.create(None)
            generic_setitem(tx, self, args[0], value)
            return value
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_keys_match_guard(
            recompile_hint=(
                f"`{name}.setdefault()` specialized on whether the requested key "
                "was present, then recorded the corresponding return value and "
                "dictionary writeback. The complete-key-set check also protects "
                "unrelated entries, so an unrelated key change can recompile even "
                "when the requested key did not change. Keeping the same key set "
                "avoids this failure."
            )
        )
        key = self._lookup_key(
            tx,
            args[0],
            site_orig=(
                f"{self.source.name if self.source else 'dict'}.setdefault("
                f"{args[0].source.name if args[0].source else 'key'}"
                f"{', default' if len(args) == 2 else ''})"
            ),
        )
        value = self.items.get(key)
        if value is not None and type(value) is not variables.DeletedVariable:
            return value
        else:
            if len(args) == 1:
                x = ConstantVariable.create(None)
            else:
                x = args[1]
            tx.output.side_effects.mutation(self)
            if isinstance(self, OrderedDictVariable):
                # OrderedDict.setdefault looks up, then hashes again to insert.
                key = self._hashable_key(args[0])
            self._store_item(key, x)
            return x

    def dict_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        is_ordered: bool = False,
    ) -> VariableTracker:
        # dict.__reversed__: reverse insertion-order key iterator.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c (dict___reversed___impl)
        name = strip_local_scope(self.source.name) if self.source else "dict"
        keys = DictKeysVariable.create(self)
        keys.is_ordered = is_ordered
        return keys.dict_view_reversed(
            tx,
            args,
            kwargs,
            recompile_hint=(
                f"`reversed({name})` materialized the reverse key sequence during "
                "tracing, and its consumer can become a fixed reverse sequence of "
                "operations. Reordering the same entries changes that sequence "
                "even when every named value still matches. If possible, write the "
                'operations for those keys explicitly, such as `fn(d["a"])` '
                "instead of reversing the dictionary."
            ),
        )

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L5252-L5273
    tp_methods = {
        "__contains__": Method.from_slot(sq_contains_impl),
        "__getitem__": Method.from_slot(mp_subscript_impl),
        "items": Method(dict_items),
        "keys": Method(dict_keys),
        "values": Method(dict_values),
        "copy": Method(dict_copy),
        "clear": Method(dict_clear),
        "get": Method(dict_get),
        "pop": Method(dict_pop),
        "popitem": Method(dict_popitem),
        "update": Method(dict_update),
        "setdefault": Method(dict_setdefault),
        "__reversed__": Method(dict_reversed),
    }

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"Unpacking `{name}` assigned traced key positions to outputs or "
                "targets. The same keys in a new order produce different "
                "positions and can select different work, even though each named "
                "value still matches. If possible, assign those keys explicitly, "
                'such as `a = d["a"]` instead of unpacking the dictionary.'
            ),
        )
        return [x.vt for x in self.items]

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # Union dispatch can distinguish empty dict and OrderedDict hook registries.
        for operand in (self, other):
            if isinstance(operand, NNModuleHooksDictVariable):
                operand._guard_type()
        if pyfrozendict_check(other):
            return FrozenDictVariable.nb_or_impl(
                other, tx, self, not reverse, allow_identity_shortcut=False
            )
        # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L4643-L4658
        self_, other_ = (other, self) if reverse else (self, other)
        if pydict_check(self_) and pydict_check(other_):
            # dict.__or__ copies and merges via internal helpers, bypassing a
            # subclass's overridden copy/update.
            new = cast(
                ConstDictVariable, ConstDictVariable.dict_copy(self_, tx, [], {})
            )
            ConstDictVariable.dict_update(new, tx, [other_], {})
            return new
        return ConstantVariable.create(NotImplemented)

    def nb_inplace_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L4660-L4667
        # dict.__ior__ merges via the internal helper, bypassing a subclass's
        # overridden update.
        ConstDictVariable.dict_update(self, tx, [other], {})
        return self

    def mp_ass_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        value: VariableTracker | None,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c (dict_ass_sub)
        if not self.is_mutable():
            return super().mp_ass_subscript_impl(tx, key, value)

        # value=None signals delete (CPython NULL sentinel).
        name = strip_local_scope(self.source.name) if self.source else "dict"
        if value is None:
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`del {name}[key]` requires the complete starting key set "
                    "because Dynamo replays deletion by clearing and rebuilding "
                    "the dictionary from traced survivors. Without it, an "
                    "unrelated key added after tracing could be dropped or a "
                    "traced survivor removed at runtime could reappear. Keeping "
                    "the same key set avoids this failure."
                )
            )
        else:
            self.install_dict_keys_match_guard(
                recompile_hint=(
                    f"`{name}[key] = value` uses a complete key-set guard due to "
                    "dynamo side effect replay tracking. This guard ensures the "
                    "resulting dict has the correct key order. The write itself "
                    "may be replayable with narrower key-presence checks, so Dynamo may be able to support "
                    "assignment-specific guards in the future. Keeping the same "
                    "key set avoids this failure."
                )
            )
        site_orig = (
            f"{self.source.name if self.source else 'dict'}["
            f"{key.source.name if key.source else 'key'}]"
        )
        site_orig = f"del {site_orig}" if value is None else f"{site_orig} = value"
        if isinstance(self, OrderedDictVariable):
            _guard_nan_key(key, site_orig=site_orig)
            hkey = (
                HashableTracker(key) if value is not None else self._hashable_key(key)
            )
        else:
            hkey = self._lookup_key(
                tx, key, site_orig=site_orig, for_insertion=value is not None
            )
        effects = tx.output.side_effects
        ordered_deletion = self._ordered_deletion_key(hkey) if value is None else None
        if ordered_deletion is None:
            effects.mutation(self)
        elif self not in effects.ignore_mutation_on_these_variables:
            effects.check_allowed_side_effect(self)
        if value is None:
            if isinstance(self.items, SideEffectsProxyDict) and hkey not in self.items:
                raise_observed_exception(KeyError, tx, args=[key])
            try:
                del self.items[hkey]
                invalidate_key_summary(self.items)
            except KeyError:
                raise_observed_exception(KeyError, tx, args=[key])
            if ordered_deletion is not None:
                effects.mutation(self, ordered_deletion=ordered_deletion)
            if self.storage_edits is not None:
                self.storage_edits.append(("delete", key, None))
            self.should_reconstruct_all = True
            self.key_deletions += 1
        else:
            self._store_item(hkey, value)
        return ConstantVariable.create(None)

    def item_count(self) -> int:
        return len(self.items)

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Mapping length for dict objects."""
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_keys_match_guard(
            recompile_hint=(
                f"`len({name})` was replaced with the entry count seen while "
                "tracing. Dynamo checks the complete key set to keep that count "
                "valid, so replacing one key with another can recompile even when "
                "the length is unchanged. Keeping the same key set avoids this "
                "failure."
            )
        )
        return VariableTracker.build(tx, self.item_count())

    def clone(self, **kwargs: Any) -> VariableTracker:
        self.install_dict_keys_match_guard(
            recompile_hint=(
                "This guard was installed by internal Dynamo tracing. Please "
                "see the user stack trace to find the traced user call "
                "resulting in this guard installation. An internal dict clone "
                "uses traced keys to build the cloned dict in a compiled call; "
                "new keys would be missed without this guard."
            )
        )
        return super().clone(**kwargs)

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def _comparison_items(
        self,
        tx: "InstructionTranslatorBase",
        other: "ConstDictVariable | FrozenDictVariable",
    ) -> Iterator[tuple[HashableTracker, VariableTracker]]:
        items = (
            dict.items(self.items)
            if isinstance(self.items, dict)
            else self.items.items()
        )
        source = self.split_copy[0] if self.split_copy is not None else self.source
        local_items = (
            self.items
            if self.source is None and isinstance(self.items, SideEffectsProxyDict)
            else None
        )
        if (
            (source is None and local_items is None and self.split_copy is None)
            # namespace_new always allocates an ordinary dictionary with PyDict_New.
            or (
                local_items is not None
                and isinstance(local_items.item, variables.SimpleNamespaceVariable)
            )
            or self.python_type() is not dict
            or len(self.items) < 2
            or not all(_is_atomic_dict_value(key.vt, (str,)) for key in self.items)
        ):
            yield from _iter_detecting_mutation(iter(items))
            return

        # Exact scalar comparisons have neither callbacks nor ordering-dependent errors.
        # Guard even an unreached value: a different layout can visit it first.
        operands = [
            operand
            for mapping in (self, other)
            for key, value in (
                dict.items(mapping.items)
                if isinstance(mapping.items, dict)
                else mapping.items.items()
            )
            for operand in (key.vt, value)
        ]
        if all(
            _is_atomic_dict_value(v, (*_ATOMIC_DICT_TYPES, float, complex))
            for v in operands
        ):
            for operand in operands:
                if operand.source and not is_constant_source(operand.source):
                    install_guard(operand.source.make_guard(GuardBuilder.TYPE_MATCH))
            yield from _iter_detecting_mutation(iter(items))
            return

        if local_items is not None:
            # A fresh instance can share slots allocated by earlier instances of its class.
            target = local_items.item
            if (
                type(target) is variables.UserDefinedObjectVariable
                and not tx.output.side_effects.has_pending_mutation_of_attr(
                    target, "__dict__", AttrMutationKind.GENERIC_SETATTR
                )
                and not local_items.item_dict
            ):
                source = target.cls_source
        shared = NotImplemented
        if source is not None:
            if is_constant_source(source):
                source = source.clone(OrderedDictVariable._namespace_guard_source)
            shared = torch._C._dynamo.dict_split_keys(
                tx.output.resolve_source_value(source)
            )
        if source is None or shared is NotImplemented:
            if source is None:
                context = "local instance dictionary with unknown shared key order"
            else:
                context = "split dictionary comparison on an unsupported Python version"
            unimplemented(
                gb_type="Unsupported split dictionary comparison layout",
                context=context,
                explanation="Dynamo cannot access this dictionary's stored keys and values.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        install_guard(
            source.make_guard(
                functools.partial(GuardBuilder.DICT_SPLIT_KEYS, expected=shared)
            )
        )
        if shared is None:
            yield from _iter_detecting_mutation(iter(items))
            return

        # A write can detach an instance dictionary from its shared table. The live
        # input snapshot describes the layout only until the first deferred mutation.
        effects = tx.output.side_effects
        target = (
            self.items.item if isinstance(self.items, SideEffectsProxyDict) else self
        )
        keys = {_get_literal_key(key.vt): key for key in self.items}

        def check_layout() -> None:
            modified = (
                self.split_copy[1]
                if self.split_copy is not None
                else effects.is_modified(target)
            )
            if local_items is not None:
                # Writes to existing shared slots keep their positions. A new name can
                # detach the dictionary; a callback can also change its active keys.
                modified = (
                    tx.output.side_effects.has_pending_mutation_of_attr(
                        local_items.item, "__dict__", AttrMutationKind.GENERIC_SETATTR
                    )
                    or not local_items.side_effects_table().keys() <= shared_names
                    or keys.keys() != {_get_literal_key(key.vt) for key in self.items}
                )
            elif self.split_copy is not None:
                modified = (
                    modified
                    or self.key_deletions
                    or len(self.items) != len(shared)
                    or keys.keys() != shared_names
                )
            if modified:
                unimplemented(
                    gb_type="Split dictionary mutation during comparison",
                    context="split dictionary comparison after a deferred mutation",
                    explanation="Dynamo cannot trace dictionary iteration that changes its keys.",
                    hints=["Avoid changing dictionary keys during iteration."],
                    skip_frame=True,
                )

        shared_names = (
            set(shared)
            if local_items is not None or self.split_copy is not None
            else set()
        )
        check_layout()
        for name in shared:
            if local_items is not None and name not in keys:
                continue
            key = keys[name]
            yield key, self.items[key]
            check_layout()

    def tp_richcompare_impl(
        self: "ConstDictVariable | FrozenDictVariable",
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        op: str,
    ) -> VariableTracker:
        # CPython shares dict_richcompare between dict and frozendict.
        try:
            if op not in ("__eq__", "__ne__") or not pyanydict_check(other):
                return ConstantVariable.create(NotImplemented)
        except NotImplementedError:
            # Internal trackers such as ComptimeVariable may not expose a Python type.
            return ConstantVariable.create(NotImplemented)
        if self is other and (
            isinstance(self, NNModuleHooksDictVariable)
            and all(_is_atomic_dict_value(key.vt) for key in dict.__iter__(self.items))
        ):
            # Hook IDs can vary without changing an exact integer's self-comparison.
            return ConstantVariable.create(op == "__eq__")
        if not isinstance(other, (ConstDictVariable, FrozenDictVariable)):
            unimplemented(
                gb_type="Unsupported dictionary storage",
                context=str(type(other)),
                explanation="Dynamo cannot access this dictionary's stored keys and values.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        for mapping in (self, other):
            if isinstance(mapping, ConstDictVariable):
                mapping.install_dict_keys_match_guard()
        if len(self.items) != len(other.items):
            return ConstantVariable.create(op == "__ne__")
        if isinstance(self, ConstDictVariable) and self.source:
            # Value comparisons can have order-dependent side effects.
            tx.output.guard_on_key_order.add(self.source)
        guard_key_collisions(self.items, other.items)
        for key, value in self._comparison_items(tx, other):
            # Native equality reuses each key's insertion-time hash.
            other_value = other.items.get(key)
            if other_value is None or isinstance(
                other_value, variables.DeletedVariable
            ):
                if isinstance(other, ConstDictVariable):
                    # Keep the missing-key hint without repeating key comparisons.
                    other.install_dict_contains_guard(tx, key, key_present=False)
                return ConstantVariable.create(op == "__ne__")
            equal = generic_richcompare_bool(
                tx, value.realize(), other_value.realize(), "__eq__"
            )
            if not specialize_symnode(generic_is_true(tx, equal)).as_python_constant():
                return ConstantVariable.create(op == "__ne__")
        return ConstantVariable.create(op == "__eq__")

    def tp_getattro_impl(self, tx: "InstructionTranslatorBase", name: str):
        if type(self) is OrderedDictVariable:  # its instance dict can shadow methods
            return super().tp_getattro_impl(tx, name)
        # DictGuardManager does not support getattr_manager for plain dicts,
        # so AttrSource chains through a dict source break guard creation.
        # Return CallMethodVariable directly for methods, bypassing the
        # MRO walk in object_generic_getattr that would create that chain.
        type_attr = mro_lookup(self.python_type(), name)
        if type_attr is not NO_SUCH_SUBOBJ and _is_method_type(type_attr):
            return variables.CallMethodVariable(self, name)
        return super().tp_getattro_impl(tx, name)


class OrderedDictVariable(ConstDictVariable):  # noqa: RVT001
    _cpython_type = collections.OrderedDict
    storage_only_items: (
        collections.OrderedDict[HashableTracker, VariableTracker] | None
    ) = None
    lookup_snapshot: tuple[tuple[int, ...], tuple[int, int, bytes]] | None = None

    @functools.cached_property
    def items(  # pyrefly: ignore[bad-override]
        self,
    ) -> collections.OrderedDict[HashableTracker, VariableTracker]:
        # A lookup can observe hash collisions even when iteration sees the same entries.
        if (
            self.lookup_snapshot is not None
            and self.source
            and self.storage_only_items is not None
        ):
            source = self.source.clone(self._namespace_guard_source)
            install_guard(
                source.make_guard(
                    functools.partial(
                        GuardBuilder.ORDERED_DICT_STORED_HASHES,
                        expected=self.lookup_snapshot,
                    )
                )
            )
            return self.storage_only_items
        unimplemented(
            gb_type="Unsupported OrderedDict lookup layout",
            context="OrderedDict input snapshot",
            explanation="Dynamo cannot replay the input OrderedDict's key comparisons using its reconstructed lookup table.",
            hints=["Construct the OrderedDict inside the compiled function."],
            skip_frame=True,
            apply_to_code=False,
        )

    @property
    def storage_items(self) -> dict[HashableTracker, VariableTracker]:
        # Base dict iterators walk live entries without probing the hash table.
        if self.storage_only_items is not None:
            return self.storage_only_items
        return self.items

    def getitem_const_raise_exception_if_absent(
        self, tx: "InstructionTranslatorBase", arg: VariableTracker
    ) -> VariableTracker:
        if (
            self.storage_only_items is not None
            and self.source
            and "items" not in self.__dict__
            and not tx.output.side_effects.store_attr_mutations
            and isinstance(arg, variables.UserDefinedObjectVariable)
            and isinstance(arg.value, enum.Enum)
            and inspect.getattr_static(type(arg.value), "__hash__")
            is enum.Enum.__hash__
            and inspect.getattr_static(type(arg.value), "__getattribute__")
            is object.__getattribute__
        ):
            mapping = tx.output.resolve_source_value(self.source)
            for i, (resident, entry) in enumerate(
                zip(
                    dict.keys(mapping), dict.items(self.storage_only_items), strict=True
                )
            ):
                if resident is arg.value and _ordered_dict_unique_enum_key(
                    mapping, (i, arg.value)
                ):
                    # The unique stored hash leads directly to the identity shortcut, irrespective
                    # of dummy slots. Trace the query hash to guard its method and name.
                    key, value = entry
                    query = HashableTracker(arg)
                    if query._hash == key._hash:
                        source = self.source.clone(self._namespace_guard_source)
                        install_guard(
                            source.make_guard(
                                functools.partial(
                                    GuardBuilder.ORDERED_DICT_UNIQUE_ENUM_KEY,
                                    expected=(i, arg.value),
                                )
                            )
                        )
                        return value
        return super().getitem_const_raise_exception_if_absent(tx, arg)

    def item_count(self) -> int:
        return len(self.storage_items)

    def clone(self, **kwargs: Any) -> VariableTracker:
        # Cloning passes the materialized entries to the new tracker's constructor.
        kwargs.setdefault("items", self.items)
        return super().clone(**kwargs)

    @staticmethod
    def _namespace_guard_source(source: Source) -> Source:
        # Captured globals and optimizer internals still have mutable namespaces.
        if isinstance(source, ConstantSource):
            return GlobalSource(source.source_name)
        if isinstance(source, (OptimizerSource, SkipGuardSource)):
            return source.base
        return source

    def _instance_dict(
        self, tx: "InstructionTranslatorBase", *, lookup: bool = False
    ) -> "ConstDictVariable | None":
        if not self.source:
            return self.get_dict_vt(tx)
        if type(self) is not OrderedDictVariable:
            return None
        source: Source = AttrSource(self.source, "__dict__")
        if is_constant_source(source):
            source = source.clone(self._namespace_guard_source)
        value = tx.output.resolve_source_value(source)
        tx.output.ordered_dict_namespaces[source] = value, self
        tracked = tx.output.side_effects.id_to_variable
        if lookup and id(value) not in tracked and not dict.__len__(value):
            # Builtin attribute lookup reads raw dict storage even for a dict subclass.
            install_guard(source.make_guard(GuardBuilder.SEQUENCE_LENGTH))
            return None
        return VariableTracker.build(tx, value, source, realize=True)

    @classmethod
    def guard_namespace_mutations(cls, tx: "InstructionTranslatorBase") -> None:
        # A separate input can mutate the namespace before or after its lookup.
        effects = tx.output.side_effects
        existing = (ValueMutationExisting, AttributeMutationExisting)
        aliases = tx.output.dict_alias_sources
        inputs = {
            obj_id: dict.fromkeys((var.source, *aliases.get(var, ())))
            for obj_id, var in effects.id_to_variable.items()
            if isinstance(var, ConstDictVariable)
            and var.source is not None
            and isinstance(var.mutation_type, existing)
        }
        modified = {
            obj_id: sources
            for obj_id, sources in inputs.items()
            if effects.is_modified(effects.id_to_variable[obj_id])
        }
        for source, (value, _) in tx.output.ordered_dict_namespaces.items():
            inputs.setdefault(id(value), {})[source] = None
        guard_source = functools.cache(lambda s: s.clone(cls._namespace_guard_source))
        for source, (value, owner) in tx.output.ordered_dict_namespaces.items():
            written = id(value) in modified or owner in effects.store_attr_mutations
            for obj_id, sources in (inputs if written else modified).items():
                for other in sources:
                    if source == other:
                        continue
                    if obj_id == id(value):
                        # Subclass attribute writes use a separate instance-state tracker.
                        if type(owner) is not cls:
                            cls.unsupported_instance_state(
                                "namespace aliasing",
                                "a second input aliases the subclass's __dict__",
                                hint="Move the write to the shared instance dictionary outside the compiled region.",
                            )
                        check = GuardBuilder.DUPLICATE_INPUT
                    else:
                        check = GuardBuilder.NOT_DUPLICATE_INPUT
                    guard = functools.partial(check, source_b=guard_source(other))
                    install_guard(guard_source(source).make_guard(guard))

    tp_getset = {"__dict__": GetSet(_instance_dict, unmodeled_setter)}

    def lookup_instance_dict(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker | None:
        namespace = self._instance_dict(tx, lookup=True)
        if namespace is None:
            return None
        if not namespace.items:
            namespace.install_dict_keys_match_guard()
            return None
        missing = variables.DeletedVariable()
        value = namespace.dict_get(tx, [ConstantVariable.create(name), missing], {})
        return None if value is missing else value

    def install_dict_order_guard(
        self, tx: "InstructionTranslatorBase", *, recompile_hint: str | None = None
    ) -> None:
        super().install_dict_order_guard(tx, recompile_hint=recompile_hint)
        # Raw dict writes can leave orphaned links even when storage is empty.
        if (
            self.source
            and not is_constant_source(self.source)
            and issubclass(self.python_type(), collections.OrderedDict)
        ):
            if recompile_hint is None:
                name = strip_local_scope(self.source.name)
                recompile_hint = (
                    f"`{name}`'s OrderedDict traversal was traced as a fixed "
                    "sequence; an earlier move_to_end() can change linked order "
                    "without changing the base key set."
                )
            install_guard(
                self.make_guard(GuardBuilder.ORDERED_DICT_ORDER_MATCH),
                recompile_hint=recompile_hint,
            )

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return list(lazily_unpack(tx, self.tp_iter_impl(tx)))

    def tp_init_impl(
        self: ConstDictVariable,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) > 1:
            # CPython corrected the plural in 3.13.8 (gh-138517).
            suffix = "s" if sys.version_info < (3, 13, 8) else ""
            raise_type_error(
                tx, f"expected at most 1 argument{suffix}, got {len(args)}"
            )
        return OrderedDictVariable.odict_update(self, tx, args, kwargs)

    def odict_update(
        self: VariableTracker,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) > 1:
            raise_type_error(
                tx, f"update() takes at most 1 positional argument ({len(args)} given)"
            )
        if not (args or kwargs):
            return ConstantVariable.create(None)
        # String subclasses can observe interleaved hashing and insertion.
        fast_keywords = all(type(key) is str for key in kwargs)
        exact_mutable = pyodict_checkexact(self) and fast_keywords and self.is_mutable()
        if exact_mutable and (not args or self._can_fast_update(tx, args[0])):
            return self.dict_update_common(
                tx, args, kwargs, fast_merge_verified=bool(args)
            )
        update = VariableTracker.build(tx, polyfills.odict_update)
        if exact_mutable and args:
            source = args[0].realize()
            seqs = (variables.ListVariable, variables.TupleVariable)
            generators = (variables.ZipVariable, variables.LocalGeneratorObjectVariable)
            if istype(source, (*seqs, *generators)):
                # A destination key's equality callback can mutate a later pair.
                for pair in lazily_unpack(tx, source, allow_fast_path=False):
                    pair = pair.realize()
                    if istype(pair, seqs) and len(pair.items) == 2:
                        generic_setitem(tx, self, *pair.items)
                    else:
                        tx.inline_user_function_return(
                            update, [self, variables.TupleVariable([pair])], {}
                        )
                if kwargs:
                    OrderedDictVariable.odict_update(self, tx, [], kwargs)
                return ConstantVariable.create(None)
        return tx.inline_user_function_return(update, [self, *args], kwargs)

    def nb_inplace_or_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> VariableTracker:
        self.odict_update(tx, [other], {})
        return self

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictIterator

        self.install_dict_order_guard(tx)
        return DictIterator.create(self.items, ordered=True, owner=self)

    # OrderedDict-exclusive C methods, declared like CPython's odict tp_methods.
    # move_to_end is odict-only; popitem honors last= (vs dict's LIFO popitem).
    # https://github.com/python/cpython/blob/v3.13.0/Objects/odictobject.c

    def python_type(self) -> type:
        return collections.OrderedDict

    def reduce_ex(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        from .iter import OrderedDictIterator

        if type(self) is not OrderedDictVariable:
            return None

        if self.source and not is_constant_source(self.source):
            instance_dict = AttrSource(self.source, "__dict__")
            effects = tx.output.side_effects
            # A pending write to another input dict could alias self.__dict__
            # on a cache hit, even if the inputs did not alias during tracing.
            has_state = tx.output.resolve_source_value(instance_dict) or any(
                var is not self
                and isinstance(var, ConstDictVariable)
                and var.source is not None
                and effects.is_modified(var)
                for var in effects.id_to_variable.values()
            )
            if not has_state:
                name = strip_local_scope(self.source.name)
                install_guard(
                    instance_dict.make_guard(GuardBuilder.SEQUENCE_LENGTH),
                    recompile_hint=(
                        f"`{name}.__dict__` was empty when `{name}.__reduce_ex__()` "
                        "was traced. The empty-instance-state guard prevents a "
                        "reconstructed OrderedDict from silently omitting an attribute "
                        "added later."
                    ),
                )
                self.install_dict_order_guard(
                    tx,
                    recompile_hint=(
                        f"`{name}.__reduce_ex__()` recorded the OrderedDict iterator "
                        "and reconstruction sequence in traced entry order. Reordering "
                        "the same entries must reconstruct the new sequence rather "
                        "than reuse the old constant result. Keeping traversal order "
                        "stable avoids this failure."
                    ),
                )
        else:
            ns = self._instance_dict(tx) if self.source else None
            has_state = tx.output.side_effects.has_pending_mutation(self) or (
                ns is not None and bool(ns.items)
            )
        if has_state:
            unimplemented(
                gb_type="Copying an OrderedDict with instance attributes",
                context="OrderedDict.__reduce_ex__",
                explanation="The OrderedDict has instance attributes, or a pending write could "
                "affect them. Dynamo cannot preserve those attributes during reduction.",
                hints=[
                    "Reduce or copy the OrderedDict outside the compiled region.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )

        # Only the live iterator needs the entries, which can include symbolic values.
        reduced = collections.OrderedDict().__reduce_ex__(args[0].as_python_constant())
        return variables.TupleVariable(
            [VariableTracker.build(tx, item) for item in reduced[:-1]]
            + [OrderedDictIterator.create(self.items)]
        )

    @staticmethod
    def unsupported_instance_state(
        operation: str, detail: str, *, hint: str | None = None
    ) -> NoReturn:
        view = operation in ("keys", "items", "values", "__reversed__")
        unimplemented(
            gb_type="Unsupported OrderedDict instance state",
            context=operation,
            explanation=f"Dynamo cannot preserve the instance namespace for {operation} ({detail}).",
            hints=[
                hint or "Run this OrderedDict operation outside the compiled region."
            ]
            + (
                [
                    f"For builtin view or reverse iteration behavior, call `OrderedDict.{operation}(mapping)`."
                ]
                if view
                else []
            )
            + [*graph_break_hints.SUPPORTABLE],
        )

    @staticmethod
    def check_replay_keys(
        tx: "InstructionTranslatorBase", keys: Iterable[VariableTracker]
    ) -> None:
        if any(
            not _is_atomic_dict_value(key) and _key_has_user_hash_or_eq(tx, key)
            for key in keys
        ):
            unimplemented(
                gb_type="OrderedDict mutation with user-defined hash or equality",
                context="OrderedDict mutation replay",
                explanation="Dynamo cannot replay these OrderedDict edits without repeating user hash or equality callbacks.",
                hints=["Construct the OrderedDict inside the compiled function."],
                skip_frame=True,
            )

    def move_to_end(
        self: "OrderedDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if kwargs or len(args) not in (1, 2):
            # Let the native parser check the call before hashing the key or converting last.
            try:
                collections.OrderedDict.fromkeys((True,)).move_to_end(
                    *[True] * len(args), **dict.fromkeys(kwargs, True)
                )
            except TypeError as exc:
                raise_type_error(tx, str(exc))
        key_arg = args[0] if args else kwargs["key"]
        self.install_dict_keys_match_guard()
        # The endpoint identity shortcut also depends on the input's key order.
        # Hook IDs cannot be exempted: a changed ID can turn a no-op into KeyError.
        if self.source:
            tx.output.guard_on_key_order.add(self.source)
            install_guard(self.make_guard(GuardBuilder.ORDERED_DICT_KEYS_MATCH))
        last_arg = kwargs.get(
            "last", args[1] if len(args) == 2 else ConstantVariable.create(True)
        )
        last = _resolve_last_flag(tx, last_arg)
        if self.source:
            # Include keys inserted before the move or by last.__bool__.
            self.check_replay_keys(
                tx,
                (
                    *self.original_items,
                    *(key.vt for key in dict.__iter__(self.items)),
                    key_arg,
                ),
            )

        if not self.items:
            raise_observed_exception(KeyError, tx, args=[key_arg])

        _guard_nan_key(key_arg)
        endpoint = next(
            HashableTracker.iter_keys_by_identity(
                reversed(self.items) if last else self.items
            )
        )
        same_key = vt_identity_compare(key_arg, endpoint.vt)
        if same_key is not None and same_key.as_python_constant():
            return ConstantVariable.create(None)
        key = HashableTracker(key_arg)
        guard_key_collisions(self.items, (key,))
        if key not in self.items:
            raise_observed_exception(KeyError, tx, args=[key_arg])
        tx.output.side_effects.mutation(self)
        self.items.move_to_end(key, last=last)
        # Later moves can restore the order without restoring valid iterators.
        self.has_reordered_keys = self.has_reordered_keys or endpoint is not next(
            HashableTracker.iter_keys_by_identity(
                reversed(self.items) if last else self.items
            )
        )
        self.should_reconstruct_all = True
        return ConstantVariable.create(None)

    def popitem(
        self: "OrderedDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if len(args) + len(kwargs) > 1 or (kwargs and "last" not in kwargs):
            # Run the native argument parser without inspecting any symbolic values.
            try:
                collections.OrderedDict().popitem(
                    *[True] * len(args), **dict.fromkeys(kwargs, True)
                )
            except TypeError as exc:
                raise_type_error(tx, str(exc))
        last_arg = args[0] if args else kwargs.get("last")
        last = last_arg is None or _resolve_last_flag(tx, last_arg)
        self.install_dict_order_guard(tx)
        if not self.items:
            raise_observed_exception(KeyError, tx, args=["dictionary is empty"])

        k, v = self.items.popitem(last=last)
        if self.storage_edits is not None:
            self.storage_edits.append(("delete", k.vt, None))
        invalidate_key_summary(self.items)
        self.should_reconstruct_all = True
        self.key_deletions += 1
        tx.output.side_effects.mutation(self)
        return variables.TupleVariable([k.vt, v])

    def dict_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self._guard_copy_order(tx)
        if not pyodict_checkexact(self):
            # odict_copy calls the subclass constructor, then its get/setitem hooks.
            cls = VariableTracker.build(tx, type).call_function(tx, [self], {})
            result = cls.call_function(tx, [], {})
            # CPython's _odict_FOREACH walks nodes without comparing keys.
            for key in _iter_detecting_mutation(
                HashableTracker.iter_keys_by_identity(self.items)
            ):
                value = generic_getitem(tx, self, key.vt)
                generic_setitem(tx, result, key.vt, value)
            return result
        if self._can_fast_merge(self):
            return self._new_dict(self.items.copy())
        result = self._new_dict({})
        # Exact odict_copy hashes lookups, but inserts using the stored hashes.
        for key in _iter_detecting_mutation(
            HashableTracker.iter_keys_by_identity(self.items)
        ):
            result.items[key] = generic_getitem(tx, self, key.vt)
        return result

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/odictobject.c#L1378-L1403
    tp_methods = {
        "__reduce_ex__": Method(reduce_ex),
        "copy": Method(dict_copy),
        "update": Method(odict_update),
        "move_to_end": Method(move_to_end),
        "popitem": Method(popitem),
        "keys": Method(lambda s, tx, *_: DictKeysVariable.ordered(s, tx)),
        "values": Method(lambda s, tx, *_: DictValuesVariable.ordered(s, tx)),
        "items": Method(lambda s, tx, *_: DictItemsVariable.ordered(s, tx)),
        "__reversed__": Method(
            functools.partial(ConstDictVariable.dict_reversed, is_ordered=True)
        ),
    }

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        result = ConstDictVariable.tp_richcompare_impl(self, tx, other, op)
        if (
            op not in ("__eq__", "__ne__")
            or self is other
            or not isinstance(other, OrderedDictVariable)
        ):
            return result
        # Distinct hook dictionaries need key guards even when dict equality
        # fails: replacing their IDs can make them equal on the next call.
        for mapping in (self, other):
            if mapping.source:
                install_guard(mapping.make_guard(GuardBuilder.ORDERED_DICT_KEYS_MATCH))
        if result.as_python_constant() == (op == "__ne__"):
            return result
        # CPython's odict_richcompare checks key order only after dict equality.
        # Lagging iterators detect mutations even after the last pair or a false
        # comparison. Identity-only iteration avoids tracing internal key lookups.
        mutation_checks = tuple(
            _iter_detecting_mutation(
                HashableTracker.iter_keys_by_identity(iter(mapping.items))
            )
            for mapping in (self, other)
        )
        pairs = zip(
            HashableTracker.iter_keys_by_identity(self.items),
            HashableTracker.iter_keys_by_identity(other.items),
        )
        for left, right in _iter_detecting_mutation(pairs):
            equal = generic_richcompare_bool(tx, left.vt, right.vt, "__eq__")
            is_equal = specialize_symnode(
                generic_is_true(tx, equal)
            ).as_python_constant()
            for iterator in mutation_checks:
                next(iterator)
            if not is_equal:
                return ConstantVariable.create(op == "__ne__")
        # Value comparisons can change either size before key comparison starts.
        return ConstantVariable.create(
            (len(self.items) == len(other.items)) == (op == "__eq__")
        )

    def as_python_constant(self) -> "collections.OrderedDict[Any, Any]":
        return collections.OrderedDict(super().as_python_constant())

    @staticmethod
    def _ordered_dict_repr(items: list[tuple[str, str]]) -> str:
        if not items:
            return "OrderedDict()"
        if sys.version_info >= (3, 12):
            return (
                "OrderedDict({"
                + ", ".join(f"{key}: {value}" for key, value in items)
                + "})"
            )
        return (
            "OrderedDict(["
            + ", ".join(f"({key}, {value})" for key, value in items)
            + "])"
        )

    def debug_repr(self) -> str:
        items = [(k.vt.debug_repr(), v.debug_repr()) for k, v in self.items.items()]
        return self._ordered_dict_repr(items)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # Python < 3.12 uses the historical list-of-pairs form, while 3.12+
        # uses dict-style formatting.
        # https://github.com/python/cpython/blob/v3.13.3/Objects/odictobject.c#L1385-L1418
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`repr({name})` was evaluated during tracing using OrderedDict "
                "linked traversal order. An earlier move_to_end() can change that "
                "order without changing the base key set, so reusing the old string "
                "would be incorrect. If possible, format those keys explicitly "
                "instead of calling repr(d)."
            ),
        )
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "...")
            items = [
                (tracked_repr(tx, key.vt), tracked_repr(tx, value))
                for key, value in self.items.items()
            ]
        return VariableTracker.build(tx, self._ordered_dict_repr(items))

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # OrderedDict.__or__/__ror__ preserve the OrderedDict type, unlike
        # dict.__or__ which returns a plain dict for a subclass operand.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/odictobject.c#L896-L923
        if not pyanydict_check(other):
            return ConstantVariable.create(NotImplemented)
        # odict_or calls the subclass constructor, then bypasses copy/update overrides.
        left, right = (other, self) if reverse else (self, other)
        owner = (
            left if issubclass(left.python_type(), collections.OrderedDict) else self
        )
        if owner.python_type() is collections.OrderedDict:
            new = OrderedDictVariable({}, mutation_type=ValueMutationNew())
            OrderedDictVariable.tp_init_impl(new, tx, [left], {})
        else:
            cls = VariableTracker.build(tx, type).call_function(tx, [owner], {})
            new = cls.call_function(tx, [left], {})
        OrderedDictVariable.odict_update(new, tx, [right], {})
        return new

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # emit `OrderedDict(constructed_dict)`
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(collections),
                    codegen.create_load_attr("OrderedDict"),
                ]
            )
        )
        cleared_iterators = codegen.tx.output.cleared_ordered_dict_iterators.get(
            self, ()
        )
        if self.source is None and (
            cleared_iterators or self._contains_self_reference()
        ):
            codegen.extend_output(
                [
                    *create_call_function(0, False),
                    create_dup_top(),
                ]
            )
            codegen.add_cache(self)

            # A failed linked-node lookup leaves a null cursor attached to this owner.
            # Reversing its view before filling it produces that state without rehashing keys.
            for it in cleared_iterators:
                codegen(it.view)
                codegen.load_method("__reversed__")
                codegen.call_method(0)
                codegen.add_cache(it)

            codegen.append_output(create_dup_top())
            codegen.load_method("update")
            self.reconstruct_kvs_into_new_dict(codegen)
            codegen.extend_output(
                [
                    *create_call_method(1),
                    create_instruction("POP_TOP"),
                ]
            )
        else:
            self.reconstruct_kvs_into_new_dict(codegen)
            codegen.extend_output(create_call_function(1, False))

        # Rebuild raw storage first, then restore the independently mutable linked order.
        if self.should_reconstruct_all and any(
            a is not b for a, b in zip(dict.keys(self.items), self.items)
        ):
            for key in self.items:
                codegen.append_output(create_dup_top())
                codegen.load_method("move_to_end")
                codegen(key.vt)
                codegen.call_method(1)
                codegen.pop_top()

    def reconstruct_pycode(self, codegen) -> str:
        raise NotImplementedError


def _rebuild_namedtuple(
    cls: type[tuple[Any, ...]], items: list[Any]
) -> tuple[Any, ...]:
    # Reconstruct the tuple storage without replaying a user constructor.
    return tuple.__new__(cls, items)


def _ordered_dict_with_link_order(
    order: tuple[int, ...], items: tuple[tuple[Any, Any], ...]
) -> collections.OrderedDict[Any, Any]:
    mapping = collections.OrderedDict(items)
    for position in order:
        mapping.move_to_end(items[position][0])
    return mapping


class FrozenDictVariable(VariableTracker):
    # `frozendict` is not a `dict`; keep it separate from mutable dict fast paths.
    if torch._has_frozendict:
        _cpython_type = torch._frozendict

    def __init__(
        self,
        items: dict[VariableTracker, VariableTracker]
        | dict[HashableTracker, VariableTracker]
        | None = None,
        *,
        raw_storage: ConstDictVariable | None = None,
        cached_hash: tuple[int, bool] | None = None,
        reconstruction_unsafe: bool | None = None,
        key_guards: tuple[Guard, ...] = (),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.key_guards = key_guards
        self.raw_storage = (
            raw_storage if raw_storage is not None else ConstDictVariable(items or {})
        )
        self.cached_hash = cached_hash
        self.reconstruction_unsafe = (
            check_hash_inputs(self._keys_to_check_for_hash())
            if reconstruction_unsafe is None
            else reconstruction_unsafe
        )

    def _keys_to_check_for_hash(self) -> list[VariableTracker]:
        # HashableTracker already inspected and guarded every leaf of these literal tuples.
        return [key.vt for key in self.items if not key.is_guarded_literal_tuple()]

    @staticmethod
    def create(storage: ConstDictVariable) -> "FrozenDictVariable":
        return FrozenDictVariable(raw_storage=storage)

    def check_reconstruction(self) -> None:
        if self.reconstruction_unsafe:
            # Reconstructing at a graph break reruns user hashes; fall back for the whole frame.
            unimplemented(
                gb_type="Reconstructing frozendict with user-defined hashes",
                context=self.python_type_name(),
                explanation="Reconstruction cannot preserve stored key hashes or a cached container hash involving user-defined hash functions.",
                hints=["Keep this frozendict inside the compiled region."],
                skip_frame=True,
            )

    @property
    def storage(self) -> ConstDictVariable:
        if self.key_guards:
            install_guard(*self.key_guards)
            if not TracingContext.get().guards_context.skip_install:
                self.key_guards = ()
        return self.raw_storage

    @property
    def items(self) -> dict[HashableTracker, VariableTracker]:
        return self.storage.items

    def materialize_keys(self) -> dict[HashableTracker, VariableTracker]:
        return self.storage.materialize_keys()

    def python_type(self) -> type:
        return cast(type, self._cpython_type)

    def is_python_constant(self) -> bool:
        return self.storage.is_python_constant()

    def as_python_constant(self) -> Any:
        return self.python_type()(self.storage.as_python_constant())

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # CPython's `frozendict_repr` wraps `anydict_repr_impl`, including cycles.
        content = ""
        if self.items:
            with repr_guard(self) as recursive:
                if recursive:
                    content = "{...}"
                else:
                    items = [
                        ": ".join((tracked_repr(tx, key.vt), tracked_repr(tx, value)))
                        for key, value in self.items.items()
                    ]
                    content = "{" + ", ".join(items) + "}"

        name = guarded_type_name(
            tx, self.python_type(), getattr(self, "cls_source", None)
        )
        return VariableTracker.build(tx, f"{name}({content})")

    def as_proxy(self) -> Any:
        if type(self) is not FrozenDictVariable:
            return super().as_proxy()
        memo = frozendict_proxy_memo.get()
        if memo is None:
            memo = {}
            frozendict_proxy_memo.set(memo)
        return self.proxy_container(self, {} if memo is False else memo)

    @staticmethod
    def unsupported_proxy_mapping() -> NoReturn:
        unimplemented(
            gb_type="Nested dictionary subclass in frozendict graph argument",
            context="frozendict proxy reconstruction",
            explanation="Rebuilding this mapping from its items would discard subclass state or replay key callbacks.",
            hints=["Call the function with this mapping outside the compiled region."],
            skip_frame=True,
        )

    @staticmethod
    def proxy_container(
        var: VariableTracker,
        memo: dict[int, tuple[VariableTracker, Source | None, torch.fx.Proxy | None]],
        existing: Any = NO_SUCH_SUBOBJ,
        *,
        sibling: bool = False,
    ) -> Any:
        from ..symbolic_convert import InstructionTranslator

        source = var.source
        var = var.realize() if existing is NO_SUCH_SUBOBJ else var.unwrap()
        if not istype(
            var,
            (
                FrozenDictVariable,
                ConstDictVariable,
                OrderedDictVariable,
                variables.DefaultDictVariable,
                variables.SliceVariable,
                variables.RangeVariable,
                variables.ListVariable,
                variables.TupleVariable,
                variables.NamedTupleVariable,
                variables.StructSequenceVariable,
                variables.SizeVariable,
            ),
        ) and not (
            type(var) is variables.UserDefinedDefaultDictVariable
            and var.python_type() is collections.defaultdict
        ):
            if isinstance(var, ConstDictVariable):
                FrozenDictVariable.unsupported_proxy_mapping()
            return var.as_proxy() if existing is NO_SUCH_SUBOBJ else existing

        if isinstance(var, variables.NamedTupleVariable) and type.__dict__[
            "__dictoffset__"
        ].__get__(var.tuple_cls):
            if existing is not NO_SUCH_SUBOBJ or sibling:
                return var.as_proxy() if existing is NO_SUCH_SUBOBJ else existing
            unimplemented(
                gb_type="Namedtuple with instance storage in frozendict graph argument",
                context=var.python_type_name(),
                explanation="Rebuilding this namedtuple from its fields would discard its instance dictionary.",
                hints=[
                    "Pass a namedtuple without an instance dictionary or call the function eagerly."
                ],
                skip_frame=True,
            )

        # Separate trackers can wrap the same immutable input at different sources.
        token: object = var
        if isinstance(var, variables.TupleVariable):
            token = var.identity_token()
        elif isinstance(var, (variables.RangeVariable, variables.SliceVariable)):
            if var.original_value is not None:
                token = var.original_value
        if (
            token is not var
            and (type(token) is not tuple or token)
            and (not source or is_constant_source(source))
        ):
            tx = InstructionTranslator.current_tx()
            source = GlobalSource(tx.output.install_global_by_id("frozen_arg", token))
        key_id = id(token)
        if key_id in memo:
            _, owner_source, proxy = memo[key_id]
            if proxy is None:
                unimplemented(
                    gb_type="Cyclic frozendict graph argument",
                    context="frozendict proxy reconstruction",
                    explanation="FX cannot represent a container that contains itself in an argument.",
                    hints=[
                        "Call the function with this cyclic argument outside the compiled region."
                    ],
                    skip_frame=True,
                )
            if (
                source
                and owner_source
                and source != owner_source
                and not is_constant_source(source)
                and not is_constant_source(owner_source)
            ):
                check = functools.partial(
                    GuardBuilder.DUPLICATE_INPUT, source_b=owner_source
                )
                install_guard(source.make_guard(check))
            return proxy
        if source and not is_constant_source(source):
            for other, other_source, _ in memo.values():
                if (
                    type(other) is type(var)
                    and other_source
                    and not is_constant_source(other_source)
                ):
                    check = functools.partial(
                        GuardBuilder.NOT_DUPLICATE_INPUT, source_b=other_source
                    )
                    install_guard(source.make_guard(check))

        convert = FrozenDictVariable.proxy_container
        if sibling:
            convert = functools.partial(convert, sibling=True)
        if existing is not NO_SUCH_SUBOBJ and not isinstance(
            var,
            (
                OrderedDictVariable,
                variables.DefaultDictVariable,
                variables.NamedTupleVariable,
                variables.StructSequenceVariable,
                variables.SizeVariable,
                variables.SliceVariable,
                variables.RangeVariable,
            ),
        ):
            # Keep unrelated arguments inline and reuse their already converted leaves.
            if isinstance(var, ConstDictVariable):
                var.install_dict_order_guard(InstructionTranslator.current_tx())
                return {
                    convert(key.vt, memo, k): convert(value, memo, v)
                    for (key, value), (k, v) in zip(var.items.items(), existing.items())
                }
            if isinstance(var, (variables.ListVariable, variables.TupleVariable)):
                return type(existing)(
                    convert(item, memo, p) for item, p in zip(var.items, existing)
                )
            return existing

        # FX inlines container literals at each use. A constructor node has an identity
        # shared by all its users, including during fake execution.
        memo[key_id] = (var, source, None)
        tx = InstructionTranslator.current_tx()
        target: Callable[..., Any] = var.python_type()
        args: tuple[Any, ...]
        if isinstance(var, (variables.SliceVariable, variables.RangeVariable)):
            items = (
                var.tensor_items if isinstance(var, variables.SliceVariable) else None
            )
            args = tuple(convert(item, memo) for item in items or var.items)
        elif isinstance(var, (variables.ListVariable, variables.TupleVariable)):
            if isinstance(var, variables.TupleVariable) and (
                var.cached_key_items is not None or var.cached_hash is not None
            ):
                var.check_hash_cache()
            items = [convert(item, memo) for item in var.items]
            if isinstance(var, variables.NamedTupleVariable):
                cls = tx.output.register_static_attr_and_return_proxy(
                    "namedtuple_cls", var.tuple_cls
                )
                target, args = _rebuild_namedtuple, (cls, items)
            else:
                args = (items,)
        elif isinstance(var, (ConstDictVariable, FrozenDictVariable)):
            if isinstance(var, FrozenDictVariable):
                var.check_reconstruction()
            else:
                var.install_dict_order_guard(tx)
            extra: tuple[Any, ...] = ()
            pairs = var.items.items()
            if isinstance(var, (OrderedDictVariable, variables.DefaultDictVariable)):
                if not all(
                    _is_atomic_dict_value(key.vt) for key in dict.__iter__(var.items)
                ):
                    FrozenDictVariable.unsupported_proxy_mapping()
                if isinstance(var, OrderedDictVariable):
                    namespace = var._instance_dict(tx, lookup=True)
                    if namespace is not None:
                        namespace.install_dict_keys_match_guard()
                    if (
                        namespace is not None and namespace.items
                    ) or tx.output.side_effects.has_pending_mutation(var):
                        FrozenDictVariable.unsupported_proxy_mapping()
                    pairs = dict.items(var.items)
                    positions = {
                        id(key): i for i, key in enumerate(dict.__iter__(var.items))
                    }
                    order = tuple(positions[id(key)] for key in var.items)
                    if any(i != pos for i, pos in enumerate(order)):
                        target = _ordered_dict_with_link_order
                        extra = (order,)
                else:
                    factory = var.default_factory
                    if factory.is_constant_none():
                        extra = (None,)
                    elif isinstance(factory, variables.TypeVariable):
                        extra = (
                            tx.output.register_static_attr_and_return_proxy(
                                "default_factory", factory.as_python_constant()
                            ),
                        )
                    else:
                        FrozenDictVariable.unsupported_proxy_mapping()
            args = (
                *extra,
                tuple(
                    (convert(key.vt, memo), convert(value, memo))
                    for key, value in pairs
                ),
            )
        else:
            raise AssertionError(f"Unexpected frozendict proxy container: {type(var)}")
        proxy = tx.output.create_proxy("call_function", target, args, {})
        set_example_value(proxy.node, get_fake_value(proxy.node, tx))
        memo[key_id] = (var, source, proxy)
        return proxy

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return [key.vt for key in self.items]

    def reconstruct(self, codegen: "PyCodegen") -> None:
        self.check_reconstruction()
        codegen.add_push_null(
            lambda: codegen.load_import_from("builtins", "frozendict")
        )
        codegen(self.storage)
        codegen.extend_output(create_call_function(1, False))

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return ConstantVariable.create(len(self.raw_storage.items))

    _hashable_key = ConstDictVariable._hashable_key
    _lookup_key = ConstDictVariable._lookup_key

    def mp_subscript_impl(
        self, tx: "InstructionTranslatorBase", key: VariableTracker
    ) -> VariableTracker:
        hashed = self._lookup_key(tx, key)
        value = self.items.get(hashed)
        if value is None:
            if isinstance(self, variables.UserDefinedObjectVariable):
                result = self._maybe_call_special(tx, "__missing__", [key])
                if result is not None:
                    return result
            raise_observed_exception(KeyError, tx, args=[key])
        return value

    sq_contains_impl = ConstDictVariable.sq_contains_impl

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return DictKeysVariable.create(self).tp_iter_impl(tx)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return ConstantVariable.create(None)

    def frozen_keys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictKeysVariable.create(self)

    def frozen_values(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictValuesVariable.create(self)

    def frozen_items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictItemsVariable.create(self)

    def frozen_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return DictKeysVariable.create(self).dict_view_reversed(tx, args, kwargs)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        from .functions import SkipFunctionVariable
        from .hashable import RawHash
        from .object_protocol import generic_hash_impl

        if self.cached_hash is not None:
            return self.cached_hash

        keys_to_check = self._keys_to_check_for_hash()
        has_user_hash = check_hash_inputs(
            (keys_to_check, list(self.items.values())), check_history=True
        )
        if self.source and has_user_hash:
            unimplemented(
                gb_type="Preexisting frozendict with user-defined hashes",
                context=self.python_type_name(),
                explanation="The builtin may have cached a hash before user-defined keys or values changed. Dynamo cannot inspect that cache.",
                hints=["Construct the frozendict inside the compiled function."],
            )
        # CPython mixes saved key hashes with current value hashes, then caches
        # the successful result. Preserve collisions instead of building a set.
        mask = (1 << sys.hash_info.width) - 1
        acc = 0
        is_fake = False

        seen: set[VariableTracker] = set()

        def guard_identity_hash(item: VariableTracker) -> None:
            nonlocal is_fake
            item = item.realize()
            if item in seen:
                return
            seen.add(item)
            hash_fn = mro_lookup(item.python_type(), "__hash__")
            # Follow hash inputs only, not a method receiver's unrelated contents.
            if hash_fn is tuple.__hash__ and isinstance(item, variables.TupleVariable):
                for child in item.items:
                    guard_identity_hash(child)
            elif hash_fn is frozenset.__hash__ and isinstance(
                item, variables.FrozensetVariable
            ):
                for child in item.items:
                    guard_identity_hash(child.vt)
            elif (
                isinstance(item, FrozenDictVariable)
                and hash_fn is torch._frozendict.__hash__
            ):
                for key, value in item.items.items():
                    guard_identity_hash(key.vt)
                    guard_identity_hash(value)
            elif (
                isinstance(item, SkipFunctionVariable)
                and type(item.value) is types.BuiltinFunctionType
            ):
                # Preserve normal escape restrictions without rehashing user keys.
                _, fake = generic_hash_impl(tx, item)
                is_fake |= fake

        for key_to_check in keys_to_check:
            guard_identity_hash(key_to_check)
        for key, value in self.items.items():
            value_hash, fake = generic_hash_impl(tx, value)
            pair_hash = hash((RawHash(key._hash), RawHash(value_hash))) & mask
            acc ^= ((pair_hash ^ 89869747) ^ (pair_hash << 16)) * 3644798167 & mask
            is_fake |= key._hash_is_identity or fake
        acc ^= (len(self.items) + 1) * 1927868237 & mask
        acc ^= (acc >> 11) ^ (acc >> 25)
        acc = (acc * 69069 + 907133923) & mask
        if acc == mask:
            acc = 590923713
        if acc > sys.maxsize:
            acc -= mask + 1
        self.cached_hash = (acc, is_fake)
        self.reconstruction_unsafe |= has_user_hash
        return self.cached_hash

    def _comparison_items(
        self, tx: "InstructionTranslatorBase", other: VariableTracker
    ) -> Iterator[tuple[HashableTracker, VariableTracker]]:
        return iter(self.items.items())

    tp_richcompare_impl = ConstDictVariable.tp_richcompare_impl

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
        *,
        allow_identity_shortcut: bool = True,
    ) -> VariableTracker:
        if not pyanydict_check(other):
            return ConstantVariable.create(NotImplemented)
        if not all(
            isinstance(mapping, (ConstDictVariable, FrozenDictVariable))
            for mapping in (self, other)
        ):
            unimplemented(
                gb_type="Unsupported dictionary union storage",
                context=f"{type(self)}, {type(other)}",
                explanation="Dynamo cannot access this dictionary's stored keys and values.",
                hints=[*graph_break_hints.SUPPORTABLE],
            )
        left, right = (other, self) if reverse else (self, other)
        for mapping in (left, right):
            if isinstance(mapping, NNModuleHooksDictVariable):
                mapping._guard_type()
            if isinstance(mapping, ConstDictVariable):
                mapping.install_dict_keys_match_guard()
        # Only frozendict_or has identity shortcuts; _PyDict_Or always copies.
        if allow_identity_shortcut and pyfrozendict_checkexact(left):
            if not left.items and pyfrozendict_checkexact(right):
                return right
            if not right.items and pyanydict_checkexact(right):
                return left
        storage = ConstDictVariable({}, mutation_type=ValueMutationNew())
        if left.items:
            storage.dict_merge(tx, left)
        storage.dict_update(tx, [right], {})
        if pyfrozendict_check(left):
            return FrozenDictVariable.create(storage)
        return storage

    def frozen_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if pyfrozendict_checkexact(self):
            return self
        storage = ConstDictVariable({}, mutation_type=ValueMutationNew())
        if self.items:
            storage.dict_merge(tx, self)
        return FrozenDictVariable.create(storage)

    def frozen_fromkeys(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        cls = None
        if isinstance(self, variables.UserDefinedObjectVariable):
            cls = VariableTracker.build(tx, self.python_type(), self.cls_source)
        builtin = cast(
            variables.FrozenDictBuiltinVariable,
            VariableTracker.build(tx, torch._frozendict),
        )
        return builtin.fromkeys(tx, args, kwargs, cls=cls)

    tp_methods = {
        "__contains__": Method.from_slot(sq_contains_impl),
        "__getitem__": Method.from_slot(mp_subscript_impl),
        "copy": Method(frozen_copy),
        "fromkeys": Method(frozen_fromkeys),
        "get": Method(ConstDictVariable.dict_get),
        "keys": Method(frozen_keys),
        "values": Method(frozen_values),
        "items": Method(frozen_items),
        "__reversed__": Method(frozen_reversed),
    }


class MappingProxyVariable(VariableTracker):  # noqa: RVT001
    # PyDictProxy_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c#L1995
    _cpython_type = types.MappingProxyType

    # proxies to the VariableTracker of the wrapped mapping
    def __init__(self, dv_dict: VariableTracker, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.dv_dict = dv_dict

    def python_type(self) -> type:
        return types.MappingProxyType

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # mappingproxy.__hash__ delegates to the underlying dict, which
        # raises TypeError. Mirror that behavior.
        return self.dv_dict.tp_hash_impl(tx)

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return self.dv_dict.unpack_var_sequence(tx)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        # load types.MappingProxyType
        if self.source:
            msg = (
                f"Preexisting MappingProxyVariable (source: {self.source}) cannot be reconstructed "
                "because the connection to the original dict will be lost."
            )
            unimplemented(
                gb_type="mapping proxy cannot be reconstructed",
                context=f"Source: {self.source}",
                explanation=msg,
                hints=[
                    "Use a mapping proxy constructed in the same `torch.compile` region.",
                    *graph_break_hints.SUPPORTABLE,
                ],
            )
        codegen.add_push_null(
            lambda: codegen.extend_output(
                [
                    codegen.create_load_python_module(types),
                    codegen.create_load_attr("MappingProxyType"),
                ]
            )
        )
        codegen(self.dv_dict)
        codegen.extend_output(create_call_function(1, False))

    def mp_subscript_impl(
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
    ) -> VariableTracker:
        # mappingproxy_getitem: https://github.com/python/cpython/blob/62a6e898e01/Objects/descrobject.c#L1052-L1056
        # TODO(follow-up): add tests for invalid key type, missing key
        return self.dv_dict.mp_subscript_impl(tx, key)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        return self.dv_dict.call_method(tx, name, args, kwargs)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.dv_dict.tp_iter_impl(tx)

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # https://github.com/python/cpython/blob/60403a5409ff/Objects/descrobject.c#L1087-L1095
        return self.dv_dict.sq_contains_impl(tx, item)

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.dv_dict.mp_length_impl(tx)

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        # mappingproxy_or: unwrap either proxy operand, then PyNumber_Or.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c (mappingproxy_or)
        left, right = (other, self) if reverse else (self, other)
        if isinstance(left, MappingProxyVariable):
            left = left.dv_dict
        if isinstance(right, MappingProxyVariable):
            right = right.dv_dict
        return binary_op(tx, left, right, "nb_or", "|")

    def nb_inplace_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
    ) -> VariableTracker:
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/descrobject.c (mappingproxy_ior)
        msg = f"'|=' is not supported by {self.python_type_name()}; use '|' instead"
        raise_type_error(tx, msg)

    def _check_class_attr_mutation(self, tx: "InstructionTranslatorBase") -> None:
        # The wrapped mapping is built from the real object, so it does not see
        # class attribute writes made earlier in the trace until they replay.
        side_effects = tx.output.side_effects
        for vt in side_effects.store_attr_mutations:
            if not isinstance(vt, variables.UserDefinedClassVariable):
                continue
            if not side_effects.has_pending_mutation(vt):
                continue
            # type's own __dict__ getter, so a metaclass __dict__ is bypassed.
            class_dict = type.__dict__["__dict__"].__get__(vt.value)
            mapping = gc.get_referents(class_dict)[0]
            if mapping in side_effects and side_effects[mapping] is self.dv_dict:
                unimplemented(
                    gb_type="mapping proxy of class with pending attribute mutation",
                    context=f"class: {vt.value}",
                    explanation="The class __dict__ does not reflect class attributes set earlier in the traced code.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_class_attr_mutation(tx)
        return VariableTracker.build(
            tx, f"mappingproxy({tracked_repr(tx, self.dv_dict)})"
        )

    def tp_str_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self._check_class_attr_mutation(tx)
        return generic_str(tx, self.dv_dict)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # mappingproxy_richcompare delegates to the underlying mapping:
        # https://github.com/python/cpython/blob/60403a5409ff/Objects/descrobject.c#L1231-L1236
        from .object_protocol import generic_richcompare

        return generic_richcompare(tx, self.dv_dict, other, op)


class NNModuleHooksDictVariable(ConstDictVariable):
    # Defer local hook-ID guards so equivalent modules can reuse hook dispatch.
    def _guard_type(self) -> None:
        if self.source:
            install_guard(self.make_guard(GuardBuilder.TYPE_MATCH))

    def tp_getattro_impl(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> VariableTracker:
        # A missing OrderedDict-only attribute raises before call_method runs.
        if mro_lookup(dict, name) is NO_SUCH_SUBOBJ:
            self._guard_type()
        return super().tp_getattro_impl(tx, name)

    def call_method(
        self,
        tx: "InstructionTranslatorBase",
        name: str,
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if name in ("pop", "popitem", "move_to_end"):
            self._guard_type()
        return super().call_method(tx, name, args, kwargs)

    def call_obj_hasattr(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> ConstantVariable:
        self._guard_type()
        return super().call_obj_hasattr(tx, name)

    def as_python_constant(self) -> Any:
        self.materialize_keys(guard_type=True)
        return super().as_python_constant()

    def is_python_constant(self) -> bool:
        return not self.items

    def install_dict_keys_match_guard(
        self, *, recompile_hint: str | None = None
    ) -> None:
        if self.source and not is_constant_source(self.source):
            guard = self.make_guard(GuardBuilder.SEQUENCE_LENGTH)
            install_guard(guard, recompile_hint=recompile_hint)

    def _hashable_key(self, key: VariableTracker) -> HashableTracker:
        self.materialize_keys()
        return super()._hashable_key(key)

    def _store_item(self, key: HashableTracker, value: VariableTracker) -> None:
        self.materialize_keys(guard_type=True)
        super()._store_item(key, value)

    def _update_items(self, items: dict[HashableTracker, VariableTracker]) -> None:
        self.materialize_keys(guard_type=True)
        super()._update_items(items)

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        self.materialize_keys(guard_type=True)
        return super().tp_repr_impl(tx)

    def materialize_keys(
        self, *, guard_type: bool = False
    ) -> dict[HashableTracker, VariableTracker]:
        if guard_type:
            self._guard_type()
        # Key lookups, mutations and detached copies can observe IDs without
        # comparing every stored key. Ordinary hook iteration keeps them lazy.
        for key in self.items:
            original = key.vt
            key.vt = specialize_symnode(original.realize())
            if key.vt is not original and original in self.original_items:
                self.original_items[key.vt] = self.original_items.pop(original)
        return self.items

    def clone(self, **kwargs: Any) -> VariableTracker:
        if self.source is not None and kwargs.get("source", self.source) is None:
            self.materialize_keys(guard_type=True)
        return super().clone(**kwargs)

    def _new_dict(
        self, items: dict[HashableTracker, VariableTracker]
    ) -> "ConstDictVariable":
        self.materialize_keys(guard_type=True)
        cls = (
            OrderedDictVariable
            if isinstance(self, OrderedDictVariable)
            else ConstDictVariable
        )
        return cls(items, mutation_type=ValueMutationNew())


class NNModuleHooksOrderedDictVariable(NNModuleHooksDictVariable, OrderedDictVariable):
    pass


class NNModuleHookFlagsDictVariable(NNModuleHooksDictVariable):
    GLOBAL_FLAGS = False

    _nonvar_fields = {
        "_hook_flag_keys",
        "_hook_flag_keys_checked",
        "_hook_membership_sources",
        *ConstDictVariable._nonvar_fields,
    }

    def __init__(self, items: Any, **kwargs: Any) -> None:
        kwargs.pop("_hook_flag_keys", None)
        kwargs.pop("_hook_flag_keys_checked", None)
        kwargs.pop("_hook_membership_sources", None)
        super().__init__(items, **kwargs)
        self._hook_flag_keys: frozenset[int] | None = None
        self._hook_flag_keys_checked = False
        self._hook_membership_sources: set[Source] = set()

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        source = item.source
        # Global callback iteration already guards its integer IDs. Check a fixed
        # ID directly, regardless of how the callback registry was reached.
        hooks_source = source.base if isinstance(source, ConstDictKeySource) else None
        if not (
            isinstance(hooks_source, AttrSource)
            and hooks_source.member in ("_forward_hooks", "_forward_pre_hooks")
            and (
                self.GLOBAL_FLAGS
                or isinstance(self.source, AttrSource)
                and hooks_source.base == self.source.base
            )
        ):
            hooks_source = None
        if (
            (hooks_source is not None or type(item) is IntConstantVariable)
            and self.source is not None
            and not tx.output.side_effects.is_modified(self)
        ):
            key = _get_literal_key(item)
            if not self._hook_flag_keys_checked:
                self._hook_flag_keys_checked = True
                keys = [_get_literal_key(k.vt) for k in self.items]
                if all(type(k) is int for k in keys):
                    self._hook_flag_keys = frozenset(keys)
            if type(key) is int and self._hook_flag_keys is not None:
                contains = key in self._hook_flag_keys
                if hooks_source is None:
                    self.install_dict_contains_guard(
                        tx, HashableTracker(item), key_present=contains
                    )
                elif hooks_source not in self._hook_membership_sources:
                    hooks = tx.output.resolve_source_value(hooks_source)
                    if not all(type(k) is int for k in dict.keys(hooks)):
                        return super().sq_contains_impl(tx, item)
                    if not config.skip_nnmodule_hook_guards:
                        item.python_type()
                        for stored_key in self.items:
                            stored_key.vt.python_type()
                    if self.GLOBAL_FLAGS:
                        self.install_dict_keys_match_guard()
                    install_guard(
                        hooks_source.base.make_guard(
                            functools.partial(
                                GuardBuilder.NN_MODULE_HOOKS_DICT_CONTAINS,
                                hooks_name=hooks_source.member,
                                flags_source=self.source,
                            )
                        )
                    )
                    if not TracingContext.get().guards_context.skip_install:
                        self._hook_membership_sources.add(hooks_source)
                return ConstantVariable.create(contains)
        if not self.items and isinstance(item, variables.LazyConstantVariable):
            item.python_type()  # install TYPE_MATCH without specializing the value
            self.install_dict_keys_match_guard()
            return ConstantVariable.create(False)
        return super().sq_contains_impl(tx, item)


class NNModuleHookFlagsOrderedDictVariable(
    NNModuleHookFlagsDictVariable, OrderedDictVariable
):
    pass


class NNModuleGlobalHooksDictVariable(NNModuleHookFlagsDictVariable):
    # Global IDs may be pinned while local IDs vary across equivalent modules.
    GLOBAL_FLAGS = True

    install_dict_keys_match_guard = ConstDictVariable.install_dict_keys_match_guard


class NNModuleGlobalHooksOrderedDictVariable(
    NNModuleGlobalHooksDictVariable, OrderedDictVariable
):
    pass


class BaseDictViewVariable(VariableTracker):
    """Common behavior for the three dict view trackers; models no Python type."""

    kv: str | None = None

    def __init__(
        self,
        dv_dict: ConstDictVariable | FrozenDictVariable,
        *,
        is_ordered: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.kv not in ("keys", "values", "items"):
            raise AssertionError(
                f"Expected kv to be 'keys', 'values', or 'items', got {self.kv!r}"
            )
        if not isinstance(dv_dict, (ConstDictVariable, FrozenDictVariable)):
            raise AssertionError(f"Expected ConstDictVariable, got {type(dv_dict)}")
        self.dv_dict = dv_dict
        # The creating descriptor determines the view, not the receiver's type.
        self.is_ordered = is_ordered

    @classmethod
    def create(
        cls, dv_dict: ConstDictVariable | FrozenDictVariable
    ) -> "BaseDictViewVariable":
        return cls(dv_dict)

    @classmethod
    def ordered(
        cls, owner: ConstDictVariable, tx: "InstructionTranslatorBase"
    ) -> "BaseDictViewVariable":
        if type(owner) is not OrderedDictVariable:
            ConstDictVariable.install_dict_order_guard(owner, tx)
        return cls(owner, is_ordered=True)

    @property
    def iteration_items(self) -> dict[HashableTracker, VariableTracker]:
        if self.is_ordered or isinstance(self.dv_dict, FrozenDictVariable):
            return self.dv_dict.items
        return self.dv_dict.storage_items

    @property
    def view_items(self) -> Any:
        if self.kv is None:
            raise AssertionError("kv must not be None")
        items = self.iteration_items
        if not self.is_ordered and isinstance(items, dict):
            return getattr(dict, self.kv)(items)
        return getattr(items, self.kv)()

    def install_order_guard(
        self, tx: "InstructionTranslatorBase", *, recompile_hint: str | None = None
    ) -> None:
        owner = self.dv_dict
        if not isinstance(owner, ConstDictVariable):
            return
        if recompile_hint is None and owner.source:
            name = strip_local_scope(owner.source.name)
            recompile_hint = (
                f"Tracing a consumer of `{name}.{self.kv}()` specialized the view order; "
                "reordering the same entries can change the result even when their values "
                "still match. If the order should be dynamic, keep it outside the "
                "compiled region; if possible, write the operations for those keys explicitly, "
                'such as `fn(d["a"])` instead of iterating the dictionary.'
            )
        if self.is_ordered:
            owner.install_dict_order_guard(tx, recompile_hint=recompile_hint)
        else:
            ConstDictVariable.install_dict_order_guard(
                owner, tx, recompile_hint=recompile_hint
            )

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        # Implement in the subclasses
        raise NotImplementedError

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        if self.is_ordered:
            return list(lazily_unpack(tx, self.tp_iter_impl(tx)))
        self.install_order_guard(tx)
        return self.view_items_vt

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.kv is None:
            raise AssertionError("kv must not be None for reconstruct")

        if isinstance(self.dv_dict, FrozenDictVariable):
            codegen.load_import_from("builtins", "frozendict")
        else:
            owner = collections.OrderedDict if self.is_ordered else dict
            codegen.load_import_from(owner.__module__, owner.__name__)
        codegen.load_method(self.kv)
        codegen(self.dv_dict)
        codegen.call_method(1)

    # dictview_mapping getset returns a read-only mappingproxy of the underlying
    # dict. https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L5032-L5040
    tp_getset = {
        "mapping": GetSet(
            lambda s, _: MappingProxyVariable(s.dv_dict), readonly_setter
        ),
    }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5741-L5765
        self.install_order_guard(tx)
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "...")
            items = ", ".join(
                tracked_repr(tx, item) for item in self.unpack_var_sequence(tx)
            )
        return VariableTracker.build(tx, f"{self.python_type_name()}([{items}])")

    def dict_view_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
        *,
        recompile_hint: str | None = None,
    ) -> VariableTracker:
        # dict_keys/values/items __reversed__: reverse insertion order.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        self.install_order_guard(tx, recompile_hint=recompile_hint)
        if isinstance(self.dv_dict, FrozenDictVariable):
            from .iter import DictViewIterator

            return DictViewIterator.create(self, reverse=True)
        if isinstance(self.iteration_items, dict):
            from .iter import DictReverseIterator

            return DictReverseIterator.from_view(tx, self)
        return variables.ListIteratorVariable(
            list(reversed(self.view_items_vt)),
            mutation_type=ValueMutationNew(),
        )

    def isdisjoint(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        return SourcelessBuilder.create(
            tx, polyfills.dictview_isdisjoint
        ).call_function(tx, [self, *args], kwargs)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L6992-L6998
    tp_methods = {
        "__reversed__": Method(dict_view_reversed),
    }

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for dict view objects."""
        owner = self.dv_dict
        if type(owner) not in (ConstDictVariable, OrderedDictVariable) or (
            tx.output.side_effects.is_modified(owner)
        ):
            if isinstance(owner, ConstDictVariable):
                owner.install_dict_keys_match_guard()
        elif owner.source and not is_constant_source(owner.source):
            install_guard(owner.make_guard(GuardBuilder.SEQUENCE_LENGTH))
        count = (
            owner.item_count()
            if isinstance(owner, ConstDictVariable)
            else len(owner.items)
        )
        return VariableTracker.build(tx, count)


def _dictview_set_is_hashable(self: BaseDictViewVariable) -> bool:
    return False


def _dictview_set_hash_impl(
    self: BaseDictViewVariable, tx: "InstructionTranslatorBase"
) -> tuple[int, bool]:
    raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")


def _dictviews_or(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6142-L6155 (dictviews_or)
    s = VariableTracker.build(tx, set).call_function(tx, [self], {})
    s.call_method(tx, "update", [other], {})
    return s


def _dictviews_sub(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6036 (dictviews_sub)
    self_, other_ = (other, self) if reverse else (self, other)
    s = VariableTracker.build(tx, set).call_function(tx, [self_], {})
    s.call_method(tx, "difference_update", [other_], {})
    return s


def _dictview_intersect(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L6105-L6188 (_PyDictView_Intersect)
    s = VariableTracker.build(tx, set).call_function(tx, [self], {})
    s.call_method(tx, "intersection_update", [other], {})
    return s


def _dictviews_xor(
    self: BaseDictViewVariable,
    tx: "InstructionTranslatorBase",
    other: VariableTracker,
    reverse: bool = False,
) -> VariableTracker:
    # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L6305-L6325 (dictviews_xor)
    s = VariableTracker.build(tx, set).call_function(tx, [self], {})
    s.call_method(tx, "symmetric_difference_update", [other], {})
    return s


class DictKeysVariable(BaseDictViewVariable):
    # PyDictKeys_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6365
    _cpython_type = (dict_keys, odict_keys)

    kv = "keys"

    is_hashable = _dictview_set_is_hashable
    tp_hash_impl = _dictview_set_hash_impl
    nb_or_impl = _dictviews_or
    nb_subtract_impl = _dictviews_sub
    nb_and_impl = _dictview_intersect
    nb_xor_impl = _dictviews_xor

    @property
    def set_items(self) -> set[VariableTracker]:
        return set(self.view_items)

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        return [x.vt for x in self.view_items]

    def python_type(self) -> type:
        return odict_keys if self.is_ordered else dict_keys

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictKeysIterator

        self.install_order_guard(tx)
        return DictKeysIterator.create(self)

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_keys([])"
        else:
            items: list[str] = []
            for k in self.view_items:
                key_str = _item_debug_repr(k.vt)
                items.append(key_str)
            return "dict_keys([" + ", ".join(items) + "])"

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # dictkeys_contains hands dv_dict to PyDict_Contains, a struct lookup,
        # so a dict subclass's __contains__ never runs -- call the base slot
        # rather than dispatching on dv_dict's type.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L5998-L6005
        return ConstDictVariable.sq_contains_impl(self.dv_dict, tx, item)

    tp_methods = {
        "isdisjoint": Method(BaseDictViewVariable.isdisjoint),
    }

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dictview_richcompare: accepts set/frozenset and dict_keys/dict_items.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L5952-L6010
        # Uses a polyfill with len() and ``in`` so that Dynamo traces through
        # sq_length/sq_contains, matching CPython's use of PyObject_Size and
        # PySequence_Contains.
        from .builder import SourcelessBuilder

        if not _is_set_or_dictview(other):
            return ConstantVariable.create(NotImplemented)
        return SourcelessBuilder.create(
            tx, polyfills.dictview_richcompare
        ).call_function(
            tx,
            [
                SourcelessBuilder.create(tx, cmp_name_to_op_mapping[op]),
                self,
                other,
            ],
            {},
        )


class DictValuesVariable(BaseDictViewVariable):
    # PyDictValues_Type: https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L6615
    _cpython_type = (dict_values, odict_values)

    kv = "values"

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        return list(self.view_items)

    def python_type(self) -> type:
        return odict_values if self.is_ordered else dict_values

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictValuesIterator

        owner = self.dv_dict
        if (
            self.is_ordered
            and type(owner) is OrderedDictVariable
            and owner.source
            and owner.storage_only_items is not None
            and len(owner.storage_only_items) == 1
            and not tx.output.side_effects.is_modified(owner)
            and isinstance(
                key := next(iter(dict.keys(owner.storage_only_items))).vt,
                (variables.NamedTupleVariable, variables.FrozenDataClassVariable),
            )
        ):
            # Linked iteration hashes the sole key but never compares it to another key.
            # The value is loaded by storage position. Its key's identity is unobserved.
            install_guard(key.make_guard(GuardBuilder.TYPE_MATCH))
            install_guard(owner.make_guard(GuardBuilder.ORDERED_DICT_ORDER_MATCH))
        else:
            self.install_order_guard(tx)
        return DictValuesIterator.create(self)

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_values([])"
        else:
            items: list[str] = []
            for v in self.view_items:
                val_str = _item_debug_repr(v)
                items.append(val_str)
            return "dict_values([" + ", ".join(items) + "])"


class DictItemsVariable(BaseDictViewVariable):
    # PyDictItems_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6477
    _cpython_type = (dict_items, odict_items)

    kv = "items"

    is_hashable = _dictview_set_is_hashable
    tp_hash_impl = _dictview_set_hash_impl
    nb_or_impl = _dictviews_or
    nb_subtract_impl = _dictviews_sub
    nb_and_impl = _dictview_intersect
    nb_xor_impl = _dictviews_xor

    @property
    def set_items(self) -> set["HashableTracker"]:
        return {
            HashableTracker(variables.TupleVariable([k.vt, v]))
            for k, v in self.view_items
        }

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        return [variables.TupleVariable([k.vt, v]) for k, v in self.view_items]

    def python_type(self) -> type:
        return odict_items if self.is_ordered else dict_items

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_items([])"
        else:
            items: list[str] = []
            for k, v in self.view_items:
                key_str = _item_debug_repr(k.vt)
                val_str = _item_debug_repr(v)
                items.append(f"({key_str}, {val_str})")
            return "dict_items([" + ", ".join(items) + "])"

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        # CPython's dictitems_contains rejects non-pairs before hashing the key.
        if not isinstance(item, variables.TupleVariable) or len(item.items) != 2:
            return ConstantVariable.create(False)
        key, val = item.items
        key_ht = self.dv_dict._lookup_key(
            tx,
            key,
            site_orig=(
                f"({key.source.name if key.source else 'key'}, value) in "
                f"{self.dv_dict.source.name if self.dv_dict.source else 'dict'}.items()"
            ),
        )
        stored = self.dv_dict.items.get(key_ht)
        present = stored is not None and type(stored) is not variables.DeletedVariable
        if isinstance(self.dv_dict, ConstDictVariable):
            self.dv_dict.install_dict_contains_guard(tx, key_ht, key_present=present)
        if not present:
            return ConstantVariable.create(False)
        return generic_richcompare_bool(tx, stored, val, "__eq__")

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dictview_richcompare: accepts set/frozenset and dict_keys/dict_items.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L5952-L6010
        # Uses a polyfill with len() and ``in`` so that Dynamo traces through
        # sq_length/sq_contains, matching CPython's use of PyObject_Size and
        # PySequence_Contains.
        from .builder import SourcelessBuilder

        if not _is_set_or_dictview(other):
            return ConstantVariable.create(NotImplemented)
        return SourcelessBuilder.create(
            tx, polyfills.dictview_richcompare
        ).call_function(
            tx,
            [
                SourcelessBuilder.create(tx, cmp_name_to_op_mapping[op]),
                self,
                other,
            ],
            {},
        )

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        from .iter import DictItemsIterator

        self.install_order_guard(tx)
        return DictItemsIterator.create(self)

    tp_methods = {
        "isdisjoint": Method(BaseDictViewVariable.isdisjoint),
    }


kV = HashableTracker | str


class SideEffectsProxyDict(collections.abc.MutableMapping[kV, VariableTracker]):
    """
    A proxy dict that allows us to track mutations to the dict using side
    effects table as storage.
    """

    @staticmethod
    def get_example_value_dict(vt: VariableTracker) -> dict[str, object]:
        if type(vt) is OrderedDictVariable and vt.source is None:
            return {}  # a locally constructed OrderedDict starts with no attributes
        if istype(vt, variables.NestedUserFunctionVariable):
            # NestedUserFunctionVariable is created with MAKE_FUNCTION and its
            # __dict__ starts empty. Any mutation will actually be recorded in
            # the side effects table.
            return {}
        elif isinstance(vt, variables.LocalGeneratorFunctionVariable):
            return SideEffectsProxyDict.get_example_value_dict(vt.vt)
        elif isinstance(vt, variables.UserMethodVariable):
            # method_getattro forwards __dict__ to __func__; a bound method has
            # no __dict__ of its own. Read-only: CPython rejects writes through
            # a method ("'method' object has no attribute 'x'"), and Dynamo
            # matches that because UserMethodVariable does not override
            # get_value_for_setattr, so the VT default declines the store
            # rather than mutating the function's shared __dict__.
            return object.__getattribute__(vt.get_function(), "__dict__")
        elif istype(vt, variables.ExceptionVariable):
            # Synthetic exceptions created during tracing have no backing
            # Python object; their __dict__ starts empty and any custom
            # attribute is recorded in the side effects table.
            return {}
        else:
            value = vt.get_real_python_backed_value()
            if value is not NO_SUCH_SUBOBJ:
                if isinstance(vt, variables.UserDefinedOrderedDictVariable):
                    return object.__getattribute__(value, "__dict__")
                if isinstance(vt, variables.UserDefinedObjectVariable):
                    return vt._getattr_static("__dict__")  # type: ignore[bad-return]
                else:
                    return object.__getattribute__(value, "__dict__")
            else:
                unimplemented(
                    gb_type="unsupported variable type for __dict__ access",
                    context=f"VariableTracker type: {type(vt)}",
                    explanation=f"Dynamo does not know how to get __dict__ from {type(vt)}",
                    hints=[
                        *graph_break_hints.DYNAMO_BUG,
                    ],
                )

    @staticmethod
    def get_value___dict__(
        tx: "InstructionTranslatorBase", vt: VariableTracker
    ) -> dict[str, VariableTracker]:
        # GENERIC_SETATTR on "__dict__" means the whole instance dict was
        # replaced through the __dict__ getset descriptor (obj.__dict__ = ...).
        # Per-key obj.__dict__[name] mutations are tracked as INSTANCE_DICT.
        if isinstance(
            vt, variables.UserDefinedObjectVariable
        ) and tx.output.side_effects.has_pending_mutation_of_attr(
            vt, "__dict__", AttrMutationKind.GENERIC_SETATTR
        ):
            dict_vt = tx.output.side_effects.load_attr(vt, "__dict__")
            if isinstance(dict_vt, ConstDictVariable):
                result = {}
                for key, value in dict_vt.items.items():
                    try:
                        key_value = key.vt.as_python_constant()
                    except NotImplementedError:
                        unimplemented(
                            gb_type="non-constant key in object __dict__",
                            context=f"key={key.vt}",
                            explanation="Dynamo expects object __dict__ replacement keys to be constants.",
                            hints=[*graph_break_hints.SUPPORTABLE],
                        )
                    if not isinstance(key_value, str):
                        unimplemented(
                            gb_type="non-string key in object __dict__",
                            context=f"key={key_value!r}",
                            explanation="Dynamo expects object __dict__ keys to be strings.",
                            hints=[*graph_break_hints.USER_ERROR],
                        )
                    result[key_value] = value
                return result
            # Other replacement forms are not materialized here yet. Leave
            # them on the normal example-value path until Dynamo models their
            # contents explicitly.

        example_value_dict = SideEffectsProxyDict.get_example_value_dict(vt)
        dict_source = vt.source and AttrSource(vt.source, "__dict__")
        if vt.source and issubclass(vt.python_type(), type):
            # A class __dict__ is a mappingproxy; guard its items through tp_dict.
            dict_source = TypeDictSource(vt.source)

        for key in example_value_dict:
            # DictGetItemSource and ConstantVariable model instance dict keys as
            # literals, which excludes the str subclasses PyUnicode_Check allows.
            if not variables.ConstantVariable.is_literal(key):
                unimplemented(
                    gb_type="non-literal key in object __dict__",
                    context=f"key={key!r}, type={type(key)}",
                    explanation="Dynamo models object __dict__ keys as literal constants.",
                    hints=[*graph_break_hints.SUPPORTABLE],
                )

        return {
            key: VariableTracker.build(
                tx,
                value,
                source=dict_source and DictGetItemSource(dict_source, key),
            )
            for key, value in example_value_dict.items()
        }

    def __init__(self, item: VariableTracker, tx: "InstructionTranslatorBase") -> None:
        self.item = item
        self.output_graph_weakref = weakref.ref(tx.output)
        self.item_dict = self.get_value___dict__(tx, item)

    @property
    def side_effects(self) -> "SideEffects":
        """
        Resolved per access, not captured in __init__: speculate_subgraph
        replaces the table after tracing a HOP body, so a captured one would
        be stale and its mutations never replayed. It would also form a cycle
        (the table owns this proxy via store_attr_mutations) that keeps
        keepalive tensors alive until a full GC.
        """
        output_graph = self.output_graph_weakref()
        if output_graph is None:
            raise AssertionError("output_graph weakref is dead")
        return output_graph.side_effects

    def _maybe_unwrap_key(self, key: kV) -> str:
        Hasher = HashableTracker
        return key.vt.as_python_constant() if istype(key, Hasher) else key

    def side_effects_table(self) -> dict[str, VariableTracker]:
        return {
            name: value
            for name, value in self.side_effects.store_attr_mutations.get(
                self.item, {}
            ).items()
            if self.side_effects.has_pending_mutation_of_attr(
                self.item, name, AttrMutationKind.INSTANCE_DICT
            )
        }

    def __getitem__(self, key: kV) -> VariableTracker:
        name = self._maybe_unwrap_key(key)
        if self.side_effects.has_pending_mutation_of_attr(
            self.item, name, AttrMutationKind.INSTANCE_DICT
        ):
            return self.side_effects.load_attr(self.item, name, deleted_ok=True)
        return self.item_dict[name]

    def __setitem__(self, key: kV, value: VariableTracker) -> None:
        # Find a way to not hash the key using HashableTracker. CPython's
        # instance __dict__ accepts arbitrary hashable keys when set via the
        # mapping API (only attribute access via setattr requires str), and
        # instance-dict mutations replay with object_setattr_ignore_descriptor
        # (a plain __dict__ store), so a non-str constant key is fine.
        name = self._maybe_unwrap_key(key)
        self.side_effects.store_instance_dict_attr(self.item, name, value)

    def __delitem__(self, key: kV) -> None:
        name = self._maybe_unwrap_key(key)
        self.side_effects.store_instance_dict_attr(
            self.item, name, variables.DeletedVariable()
        )

    def __contains__(self, key: kV) -> bool:  # type: ignore[bad-override]
        name = self._maybe_unwrap_key(key)
        if self.side_effects.has_pending_mutation_of_attr(
            self.item, name, AttrMutationKind.INSTANCE_DICT
        ):
            value = self.side_effects.load_attr(self.item, name, deleted_ok=True)
            return not isinstance(value, variables.DeletedVariable)
        return name in self.item_dict

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __iter__(self) -> Iterator[HashableTracker]:
        Hasher = HashableTracker
        d = self.side_effects_table()
        for k, v in d.items():
            if isinstance(v, variables.DeletedVariable):
                continue
            yield Hasher(ConstantVariable.create(k))

        for k, v in self.item_dict.items():
            if k not in d:
                yield Hasher(ConstantVariable.create(k))


class DunderDictVariable(ConstDictVariable):
    """represents object.__dict__"""

    # Overrides ConstDictVariable.items: this class backs its storage with
    # the side-effects table (via SideEffectsProxyDict) instead of a real
    # dict, so self.items has a different runtime shape here.
    items: SideEffectsProxyDict  # pyrefly: ignore[bad-override]

    @classmethod
    def create(
        cls,
        tx: "InstructionTranslatorBase",
        vt: VariableTracker,
    ) -> "DunderDictVariable":
        mutation = AttributeMutationExisting() if vt.source else AttributeMutationNew()
        source = vt.source and AttrSource(vt.source, "__dict__")

        return cls(
            vt,
            tx=tx,
            mutation_type=mutation,
            source=source,
        )

    def __init__(
        self,
        vt: VariableTracker,
        tx: "InstructionTranslatorBase",
        **kwargs: Any,
    ) -> None:
        super().__init__({}, **kwargs)
        self.items = SideEffectsProxyDict(vt, tx)

    def setitem(self, name: str, value: VariableTracker) -> None:
        self.items[name] = value

    def delitem(self, name: str) -> None:
        if not self.contains(name):
            raise KeyError(name)
        del self.items[name]

    def getitem(self, name: str) -> VariableTracker:
        return self.items[name]

    def contains(self, name: str) -> bool:
        return name in self.items

    def getitem_or_default(
        self,
        name: str,
        default: Callable[[], VariableTracker],
    ) -> VariableTracker:
        if self.contains(name):
            return self.getitem(name)
        else:
            value = default()
            self.items[name] = value
            return value

    def dict_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "ConstDictVariable":
        # self.items is a SideEffectsProxyDict keyed by HashableTracker, which
        # is not a VariableTracker; dict()'s overloads (constrained here to
        # ConstDictVariable.__init__'s VariableTracker key type) have no shape
        # for a HashableTracker-keyed mapping, even though __init__ accepts it.
        return ConstDictVariable(
            # pyrefly: ignore[no-matching-overload]
            dict(self.items),
            mutation_type=ValueMutationNew(),
            split_copy=(
                self.source,
                tx.output.side_effects.is_modified(self.items.item),
            )
            if self.items
            else None,
        )

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L5252-L5273
    tp_methods = {
        "copy": Method(dict_copy),
    }

    # Mutations to __dict__ are tracked through side effects (SideEffectsProxyDict),
    # so we don't need to install guards. Guard installation is overridden to no-op.
    def install_dict_keys_match_guard(
        self, *, recompile_hint: str | None = None
    ) -> None:
        pass

    def install_dict_contains_guard(
        self,
        tx: "InstructionTranslatorBase",
        key: HashableTracker,
        *,
        key_present: bool | None = None,
        recompile_hint: str | None = None,
    ) -> None:
        pass
