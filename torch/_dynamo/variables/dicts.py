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
import functools
import gc
import sys
import types
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any, cast, NoReturn, TYPE_CHECKING, Union

import torch
from torch._guards import ReconstructionStatus
from torch.utils._pytree import MappingKey

from .. import graph_break_hints, polyfills, utils, variables
from ..bytecode_transformation import (
    create_call_function,
    create_call_method,
    create_dup_top,
    create_instruction,
)
from ..exc import (
    handle_observed_exception,
    ObservedTypeError,
    raise_observed_exception,
    raise_type_error,
    unimplemented,
    Unsupported,
    UserError,
)
from ..guards import GuardBuilder, install_guard, strip_local_scope
from ..source import (
    AttrSource,
    DictGetItemSource,
    DictSnapshotKeySource,
    is_constant_source,
    is_from_local_source,
    TypeDictSource,
)
from ..types import FrameAction, FrameExecStrategy
from ..utils import (
    _item_debug_repr,
    check_positional,
    cmp_name_to_op_mapping,
    dict_items,
    dict_keys,
    dict_values,
    guard_if_dyn,
    istype,
    lazily_unpack,
    tracked_repr,
    unpack_iterable,
)
from .base import (
    AttributeMutationExisting,
    AttributeMutationNew,
    AttrMutationKind,
    GetSet,
    Method,
    NO_SUCH_SUBOBJ,
    readonly_setter,
    ValueMutationNew,
    VariableTracker,
)
from .constant import ConstantVariable
from .hashable import HashableTracker, is_hashable
from .iter import (
    DictItemsIterator,
    DictKeysIterator,
    DictValuesIterator,
    DictViewIterator,
    OrderedDictItemsIterator,
    OrderedDictKeysIterator,
    OrderedDictValuesIterator,
)
from .object_protocol import (
    _is_method_type,
    binary_op,
    generic_getitem,
    generic_hasattr_str,
    generic_is_true,
    generic_richcompare_bool,
    generic_setitem,
    generic_str,
    mro_lookup,
    pydict_check,
    pysequence_contains,
    repr_guard,
)


if TYPE_CHECKING:
    from torch._dynamo.codegen import PyCodegen
    from torch._dynamo.side_effects import SideEffects
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase

    from .functions import UserFunctionVariable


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
    if type(value) in (list, frozenset, dict, slice) or issubclass(type(value), tuple):
        if seen is None:
            seen = set()
        if id(value) in seen:
            return False
        seen.add(id(value))
        if type(value) is dict:
            return any(
                _contains_nan(k, seen) or _contains_nan(v, seen)
                for k, v in value.items()
            )
        if type(value) is slice:
            value = (value.start, value.stop, value.step)
        elif issubclass(type(value), tuple):
            value = tuple.__iter__(value)
        return any(_contains_nan(item, seen) for item in value)
    return type(value) in (float, complex) and value != value


def _guard_nan_key(key: VariableTracker, *, site_orig: str | None = None) -> None:
    # CONSTANT_MATCH accepts distinct NaNs, but dictionary lookups depend
    # on their identity, including NaNs nested inside tuple keys.
    if (
        key.source
        and _contains_nan(_get_literal_key(key))
        and not is_constant_source(key.source)
    ):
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

    # What iter(d) or iter(d.keys()), iter(d.values()) and iter(d.items()) return.
    keys_iterator_cls: type[DictViewIterator] = DictKeysIterator
    values_iterator_cls: type[DictViewIterator] = DictValuesIterator
    items_iterator_cls: type[DictViewIterator] = DictItemsIterator

    _nonvar_fields = {
        "_checking_python_constant",
        "_keys_copied",
        # Codegen consults this snapshot only for keys still in self.items.
        # An update from a frozendict can replace their sources. Traversing
        # the snapshot would also make removed elements look reachable.
        "original_items",
        *VariableTracker._nonvar_fields,
    }

    def __init__(
        self,
        items: dict[VariableTracker, VariableTracker]
        | dict[HashableTracker, VariableTracker],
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
        self._keys_copied = kwargs.pop("_keys_copied", False)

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

        def make_hashable(
            key: Union[VariableTracker, "HashableTracker"],
        ) -> "HashableTracker":
            return key if isinstance(key, Hashable) else Hashable(key)

        items_cls = cast(type, self._cpython_type)
        storage_cls = dict if items_cls is collections.defaultdict else items_cls
        self.items: dict[HashableTracker, VariableTracker]
        if storage_cls is collections.OrderedDict and isinstance(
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
            self.items = storage_cls({make_hashable(x): v for x, v in items.items()})
        # need to reconstruct everything if the dictionary is an intermediate value
        # or if a pop/delitem was executed
        self.should_reconstruct_all = (
            not is_from_local_source(self.source) if self.source else True
        )
        self.original_items = {key.vt: value for key, value in self.items.items()}
        # Re-entrancy guard for is_python_constant against self-referential
        # dicts. Both forms re-enter this same instance's is_python_constant, so
        # a per-instance flag suffices.
        self._checking_python_constant = False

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

    def __contains__(self, vt: VariableTracker) -> bool:
        if not isinstance(vt, VariableTracker):
            raise AssertionError(f"Expected VariableTracker, got {type(vt)}")
        # Use is_hashable as a side-effect-free pre-check.  We can't catch
        # ObservedTypeError from HashableTracker because it modifies
        # tx.exn_vt_stack as a side effect.
        if not is_hashable(vt):
            return False
        key = HashableTracker(vt)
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
            other_dicts.append(candidate)

        new_items_hashed = type(self.items)()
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

        updated_original_items = {
            key_tracker.vt: new_items_hashed[key_tracker]
            for key_tracker in new_items_hashed
        }

        return self.clone(
            items=new_items_hashed,
            original_items=updated_original_items,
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
            other_dicts.append(candidate)

        new_items_hashed = type(self.items)()
        for key_tracker, value in self.items.items():
            sibling_leaves: list[VariableTracker] = []
            for candidate in other_dicts:
                try:
                    sibling_leaves.append(candidate.items[key_tracker])
                except KeyError:
                    return self._tree_map_with_path_fallback(
                        tx, tree_map_fn, map_fn, rest, tree_map_kwargs, keypath
                    )
            key_const = key_tracker.vt.as_python_constant()
            child_keypath = keypath + (MappingKey(key_const),)
            new_items_hashed[key_tracker] = value.call_tree_map_with_path(
                tx,
                tree_map_fn,
                map_fn,
                sibling_leaves,
                tree_map_kwargs,
                child_keypath,
            )

        updated_original_items = {
            key_tracker.vt: new_items_hashed[key_tracker]
            for key_tracker in new_items_hashed
        }

        return self.clone(
            items=new_items_hashed,
            original_items=updated_original_items,
            should_reconstruct_all=True,
            source=None,
            mutation_type=ValueMutationNew(),
        )

    def len(self) -> int:
        return sum(
            not isinstance(x, variables.DeletedVariable) for x in self.items.values()
        )

    def should_clear_before_replay(self) -> bool:
        return self.should_reconstruct_all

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
        for key, value in self.items.items():
            # We can safely call realize() here as it won't introduce any new guards
            item = self.original_items.get(key.vt)
            if self.is_new_item(item, value) or self.should_reconstruct_all:
                codegen(key.vt)
                codegen(value)
                num_args += 1
        codegen.append_output(create_instruction("BUILD_MAP", arg=num_args))

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if type(self) is not ConstDictVariable:
            return super().can_reconstruct(codegen, visiting=visiting)
        children: list[VariableTracker] = []
        for key, item in self.items.items():
            original = self.original_items.get(key.vt)
            if not self.should_reconstruct_all:
                if original is item:
                    continue
                if (
                    type.__instancecheck__(variables.LazyVariableTracker, original)
                    and cast(variables.LazyVariableTracker, original)._cache.vt is item
                ):
                    continue
            children.extend((key.vt, item))
        return codegen.can_reconstruct_values(children, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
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
        key = HashableTracker(arg)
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
        key = HashableTracker(arg)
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

        if not self.source:
            return

        if tx.output.side_effects.is_modified(self):
            return

        # Reuse a previous lookup result to avoid repeating key comparisons.
        # None means the caller has not looked up the key yet.
        arg = key.vt
        if key_present is None:
            value = self.items.get(key)
            key_present = (
                value is not None and type(value) is not variables.DeletedVariable
            )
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
        self,
        tx: "InstructionTranslatorBase",
        key: VariableTracker,
        *,
        site_orig: str | None = None,
    ) -> HashableTracker:
        _guard_nan_key(key, site_orig=site_orig)
        try:
            return HashableTracker(key)
        except ObservedTypeError:
            if sys.version_info < (3, 14):
                raise
            error = tx.exn_vt_stack.get_raised_exception()
            message = generic_str(tx, error).as_python_constant()
            handle_observed_exception(tx)
            raise_type_error(
                tx,
                f"cannot use '{key.python_qualified_name()}' as a dict key ({message})",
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
        self,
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
        self.install_dict_contains_guard(tx, key, key_present=contains)
        return VariableTracker.build(tx, contains)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`{name}` was iterated during tracing, so Dynamo can emit a fixed "
                "sequence of per-key work. Reordering the same entries can change "
                "that sequence even when each named value still matches. If "
                "possible, write the operations for those keys explicitly, such as "
                '`fn(d["a"])` instead of iterating the dictionary.'
            ),
        )
        return self.keys_iterator_cls.create(self.items)

    def tp_init_impl(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        from . import DictBuiltinVariable

        temp_dict_vt = DictBuiltinVariable.call_custom_dict(tx, dict, *args, **kwargs)
        tx.output.side_effects.mutation(self)
        self._merge_dict(tx, cast(ConstDictVariable, temp_dict_vt))
        return ConstantVariable.create(None)

    def _merge_dict(
        self, tx: "InstructionTranslatorBase", other: "ConstDictVariable"
    ) -> None:
        if (
            self.source
            and tx.output.frozendict_members
            and FrozenDictVariable.has_member(tx, (key.vt for key in other.items))
        ):
            # Only a nonempty destination can retain an equal key. Constants
            # shared by unrelated literals can also match a frozen member.
            if self.items:
                FrozenDictVariable.unsupported("dict merge from frozen keys")
            self.install_dict_keys_match_guard()
        self.items.update(other.items)

    # NB - Both key and value are LazyVariableTrackers in the beginning. So,
    # we have to insert guards when a dict method is accessed. For this to be
    # simple, we are conservative and overguard. We skip the guard only for
    # get/__getitem__ because the key guard will be inserted by the
    # corresponding value VT. For __contains__, we add a DICT_CONTAINS guard.
    # But for all the other methods, we insert the DICT_KEYS_MATCH guard to be
    # conservative.

    def dict_items(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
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

    def dict_copy(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.install_dict_keys_match_guard(
            recompile_hint=(
                f"`{self.source.name if self.source else 'dict'}.copy()` requires "
                "the key-set check to exactly match as the dict is captured at "
                "trace time."
            )
        )
        self.mark_keys_copied()
        return self._new_dict(self.items.copy())

    def mark_keys_copied(self) -> None:
        # Stored-hash fast paths can share key trackers without calling iter().
        self._keys_copied = True

    def dict_get(
        self,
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
        if value is None or type(value) is variables.DeletedVariable:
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
            if len(args) == 1:
                # if default is not given, return None
                return ConstantVariable.create(None)
            return args[1]
        # Key guarding - Nothing to do.
        return value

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
            key = HashableTracker(args[0])
        else:
            key = self._lookup_key(tx, args[0], site_orig=site_orig)
        # A __dict__ deletion marker is already absent; do not record another
        # attribute mutation (which may be forbidden inside a HOP).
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
        tx.output.side_effects.mutation(self)
        if is_proxy:
            del self.items[key]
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
        k, v = self.items.popitem()
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        return variables.TupleVariable([k.vt, v])

    def dict_clear(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        self.items.clear()
        return ConstantVariable.create(None)

    def dict_update(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        # Mirrors CPython PyDict_Merge: if arg has keys(), iterate keys and
        # __getitem__; else treat arg as iterable of (key, value) pairs.
        # kwargs are always merged on top.
        # ref: https://github.com/python/cpython/blob/60403a5409ff2c3f3b07dd2ca91a7a3e096839c7/Objects/dictobject.c#L3571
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
        check_positional(tx, "update", len(args), 0, 1)
        if args and isinstance(args[0], (DictItemsVariable, MappingProxyVariable)):
            # Treat views of a frozen mapping like the mapping itself.
            owner = args[0].dv_dict
            while isinstance(owner, MappingProxyVariable):
                owner = owner.dv_dict
            if isinstance(owner, FrozenDictVariable):
                args = [owner]
        if args and isinstance(args[0], FrozenDictVariable):
            if type(self) is not ConstDictVariable:
                FrozenDictVariable.unsupported("merging into a dict subclass")
            if self.items and self.source is None:
                FrozenDictVariable.unsupported(
                    "dict.update cannot recover local key identities"
                )
            if any(id(k) in tx.output.untracked_keyword_ids for k in kwargs):
                FrozenDictVariable.unsupported("dict.update with expanded keywords")
            # A copy (including dict union) or earlier iteration may still
            # reference the old key trackers, before we assign runtime sources.
            if self.source and (
                self._keys_copied or self.source in tx.output.guard_on_key_order
            ):
                FrozenDictVariable.unsupported("dict.update after exposing keys")
            items = FrozenDictVariable.snapshot_items(tx, self)
            # Identity comparisons must also account for retained destination keys.
            members = tx.output.frozendict_members
            if members is not None:
                members.update(key.vt.source or key.vt for key in items)
            if items is not self.items:
                self.items.clear()
                self.items.update(items)
                self.original_items = {k.vt: v for k, v in items.items()}
        if args or kwargs:
            tx.output.side_effects.mutation(self)
        if args:
            other = args[0]
            # An equal destination key can survive the update without a runtime
            # source, even when the frozen keys passed through a plain dict.
            members = tx.output.frozendict_members if self.source else None
            if isinstance(other, FrozenDictVariable):
                self.items.update(other.items)
            elif isinstance(other, ConstDictVariable):
                # NB - Guard on all the keys of the other dict to ensure
                # correctness.
                other_name = (
                    strip_local_scope(other.source.name) if other.source else "dict"
                )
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
                self._merge_dict(tx, other)
            elif isinstance(
                other,
                (variables.UserDefinedObjectVariable, MappingProxyVariable),
            ) and generic_hasattr_str(tx, other, "keys"):
                keys = other.call_method(tx, "keys", [], {})
                for key in unpack_iterable(tx, keys):
                    if members and (key.source or key) in members:
                        FrozenDictVariable.unsupported("dict merge from frozen keys")
                    self.items[HashableTracker(key)] = generic_getitem(tx, other, key)
            else:
                for idx, item in enumerate(unpack_iterable(tx, other)):
                    pair = unpack_iterable(tx, item)
                    if len(pair) != 2:
                        raise_observed_exception(
                            ValueError,
                            tx,
                            args=[
                                "dictionary update sequence element "
                                f"#{idx} has length {len(pair)}; 2 is required"
                            ],
                        )
                    key, value = pair
                    if members and (key.source or key) in members:
                        FrozenDictVariable.unsupported("dict merge from frozen keys")
                    self.items[HashableTracker(key)] = value
        for k, v in kwargs.items():
            self.items[HashableTracker(VariableTracker.build(tx, k))] = v
        return ConstantVariable.create(None)

    def dict_setdefault(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if not self.is_mutable():
            return None
        check_positional(tx, "setdefault", len(args), 1, 2)
        members = tx.output.frozendict_members
        if self.source and members and (args[0].source or args[0]) in members:
            FrozenDictVariable.unsupported("dict.setdefault with a frozen key")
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
        x = args[1] if len(args) == 2 else ConstantVariable.create(None)
        if isinstance(self, OrderedDictVariable):
            value = self.items.get(key)
        else:
            # dict_setdefault looks the key up and inserts into the slot it found
            # with a single probe, so the key's __eq__ runs once per collision.
            size = len(self.items)
            value = self.items.setdefault(key, x)
            if len(self.items) != size:
                # Recorded after the insert, as in dict_popitem: a rejected
                # mutation raises Unsupported and analysis restarts with new VTs.
                tx.output.side_effects.mutation(self)
                return x
        if value is not None and type(value) is not variables.DeletedVariable:
            return value
        tx.output.side_effects.mutation(self)
        if isinstance(self, OrderedDictVariable):
            # OrderedDict.setdefault looks up, then hashes again to insert.
            key = HashableTracker(args[0])
        self.items[key] = x
        return x

    def dict_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # dict.__reversed__: reverse insertion-order key iterator.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c (dict___reversed___impl)
        name = strip_local_scope(self.source.name) if self.source else "dict"
        self.install_dict_order_guard(
            tx,
            recompile_hint=(
                f"`reversed({name})` materialized the reverse key sequence during "
                "tracing, and its consumer can become a fixed reverse sequence of "
                "operations. Reordering the same entries changes that sequence "
                "even when every named value still matches. If possible, write the "
                'operations for those keys explicitly, such as `fn(d["a"])` '
                "instead of reversing the dictionary."
            ),
        )
        reversed_keys: list[VariableTracker] = [
            k.vt for k in reversed(list(self.items.keys()))
        ]
        return variables.ListIteratorVariable(
            reversed_keys, mutation_type=ValueMutationNew()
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
        # ref: https://github.com/python/cpython/blob/3.13/Objects/dictobject.c#L4643-L4658
        if isinstance(other, FrozenDictVariable):
            return other.nb_or_impl(tx, self, not reverse, from_dict=True)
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
            # As in update(), an equal key already in the input keeps its identity.
            members = tx.output.frozendict_members
            if self.source and members and (key.source or key) in members:
                FrozenDictVariable.unsupported("dict assignment from a frozen key")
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
            hkey = HashableTracker(key)
        else:
            hkey = self._lookup_key(tx, key, site_orig=site_orig)
        tx.output.side_effects.mutation(self)
        if value is None:
            if isinstance(self.items, SideEffectsProxyDict) and hkey not in self.items:
                raise_observed_exception(KeyError, tx, args=[key])
            try:
                del self.items[hkey]
            except KeyError:
                raise_observed_exception(KeyError, tx, args=[key])
            self.should_reconstruct_all = True
        else:
            self.items[hkey] = value
        return ConstantVariable.create(None)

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
        return VariableTracker.build(tx, len(self.items))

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

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dict_richcompare: https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L4198
        # Only supports eq/ne; returns NotImplemented for ordering.
        from .builder import SourcelessBuilder

        if op not in ("__eq__", "__ne__"):
            return ConstantVariable.create(NotImplemented)
        if isinstance(other, FrozenDictVariable):
            left = FrozenDictVariable.construct(tx, [self], {})
            return left.tp_richcompare_impl(tx, other, op)
        # Unwrap UserDefinedDictVariable to its base ConstDictVariable.
        # This is correct because CPython's dict_equal operates on the
        # internal C struct directly (ma_used, dk_entries, _Py_dict_lookup)
        # -- it never calls __getitem__ or __len__ on dict subclasses.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L4125-L4185
        if not isinstance(other, ConstDictVariable):
            return ConstantVariable.create(NotImplemented)
        eq_result = SourcelessBuilder.create(tx, polyfills.dict___eq__).call_function(
            tx, [self, other], {}
        )
        if op == "__ne__":
            return VariableTracker.build(tx, not eq_result.as_python_constant())
        return eq_result

    def tp_getattro_impl(self, tx: "InstructionTranslatorBase", name: str):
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
    # self.items is actually a collections.OrderedDict at runtime for this
    # class (see ConstDictVariable.__init__'s storage_cls), which is what
    # gives move_to_end/popitem(last=) below their real backing storage.
    items: "collections.OrderedDict[HashableTracker, VariableTracker]"  # pyrefly: ignore[bad-override]

    keys_iterator_cls = OrderedDictKeysIterator
    values_iterator_cls = OrderedDictValuesIterator
    items_iterator_cls = OrderedDictItemsIterator

    def install_dict_order_guard(
        self, tx: "InstructionTranslatorBase", *, recompile_hint: str | None = None
    ) -> None:
        super().install_dict_order_guard(tx, recompile_hint=recompile_hint)
        if self.source and not is_constant_source(self.source):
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

    # OrderedDict-exclusive C methods, declared like CPython's odict tp_methods.
    # move_to_end is odict-only; popitem honors last= (vs dict's LIFO popitem).
    # OrderedDict exposes no tp_getset / tp_members.
    # https://github.com/python/cpython/blob/v3.13.0/Objects/odictobject.c

    def python_type(self) -> type:
        return collections.OrderedDict

    def reduce_ex(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker | None:
        if type(self) is not OrderedDictVariable or not self.is_python_constant():
            return None

        if self.source and not is_constant_source(self.source):
            instance_dict = AttrSource(self.source, "__dict__")
            effects = tx.output.side_effects
            # A pending write to another input dict could alias self.__dict__
            # on a cache hit, even if the inputs did not alias during tracing.
            if tx.output.resolve_source_value(instance_dict) or any(
                var is not self
                and isinstance(var, ConstDictVariable)
                and var.source is not None
                and effects.is_modified(var)
                for var in effects.id_to_variable.values()
            ):
                unimplemented(
                    gb_type="Copying an OrderedDict with instance attributes",
                    context="OrderedDict.__reduce_ex__",
                    explanation="The OrderedDict has instance attributes, or a pending dictionary write could have modified them. Dynamo cannot preserve this state when tracing the copy.",
                    hints=["Copy the OrderedDict outside the compiled region."],
                )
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

        reduced = self.as_python_constant().__reduce_ex__(args[0].as_python_constant())
        return variables.TupleVariable(
            [VariableTracker.build(tx, item) for item in reduced[:-1]]
            + [OrderedDictItemsIterator.create(self.items)]
        )

    def move_to_end(
        self: "OrderedDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if self.source:
            unimplemented(
                gb_type="Input OrderedDict linked-order mutation",
                context="OrderedDict.move_to_end",
                explanation="Dynamo does not yet replay linked order for input OrderedDicts.",
                hints=[],
            )
        self.install_dict_keys_match_guard()
        tx.output.side_effects.mutation(self)
        if args[0] not in self:
            raise_observed_exception(KeyError, tx)

        last = True
        if len(args) == 2:
            last = _resolve_last_flag(tx, args[1])
        if "last" in kwargs:
            last = _resolve_last_flag(tx, kwargs["last"])

        self.items.move_to_end(HashableTracker(args[0]), last=last)
        return ConstantVariable.create(None)

    def popitem(
        self: "OrderedDictVariable",
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        if not self.items:
            raise_observed_exception(
                KeyError, tx, args=["popitem(): dictionary is empty"]
            )

        last = True
        if len(args) == 1:
            last = _resolve_last_flag(tx, args[0])
        if "last" in kwargs:
            last = _resolve_last_flag(tx, kwargs["last"])

        k, v = self.items.popitem(last=last)
        self.should_reconstruct_all = True
        tx.output.side_effects.mutation(self)
        return variables.TupleVariable([k.vt, v])

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/odictobject.c#L1378-L1403
    tp_methods = {
        "__reduce_ex__": Method(reduce_ex),
        "move_to_end": Method(move_to_end),
        "popitem": Method(popitem),
    }

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # odict_richcompare: https://github.com/python/cpython/blob/v3.13.0/Objects/odictobject.c#L1595-L1625
        # Runs dict_richcompare first; only an OrderedDict on both sides adds
        # the key-order check, so dict.__eq__(od1, od2) stays order-insensitive.
        result = super().tp_richcompare_impl(tx, other, op)
        if op not in ("__eq__", "__ne__") or not isinstance(other, OrderedDictVariable):
            return result
        if result.as_python_constant() is (op == "__ne__"):
            return result
        self.install_dict_order_guard(tx)
        other.install_dict_order_guard(tx)
        keys_equal = list(self.items) == list(other.items)
        return ConstantVariable.create(keys_equal is (op == "__eq__"))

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
        # ref: https://github.com/python/cpython/blob/3.13/Lib/collections/__init__.py#L327-L339
        if isinstance(other, FrozenDictVariable):
            other.unsupported("OrderedDict union with frozendict")
        if not issubclass(other.python_type(), dict):
            return ConstantVariable.create(NotImplemented)
        # Merge via the internal helper, bypassing a subclass's overridden
        # copy/update while preserving the OrderedDict subclass type.
        if reverse:
            new = cast(
                ConstDictVariable,
                VariableTracker.build(tx, self.python_type()).call_function(
                    tx, [other], {}
                ),
            )
            ConstDictVariable.dict_update(new, tx, [self], {})
        else:
            new = cast(ConstDictVariable, ConstDictVariable.dict_copy(self, tx, [], {}))
            ConstDictVariable.dict_update(new, tx, [other], {})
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
        if self._contains_self_reference() and self.source is None:
            codegen.extend_output(
                [
                    *create_call_function(0, False),
                    create_dup_top(),
                ]
            )
            codegen.add_cache(self)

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

    def reconstruct_pycode(self, codegen) -> str:
        raise NotImplementedError


_ODICT_KEYS = type(collections.OrderedDict().keys())
_BUILTIN_ITERABLES = (
    range,
    set,
    frozenset,
    str,
    bytes,
    collections.deque,
    dict_items,
    dict_values,
    type(iter([])),
    type(iter("")),
    utils.list_reverseiterator,
    utils.range_iterator,
    utils.tuple_iterator,
)


class FrozenDictVariable(VariableTracker):
    """An exact builtin frozendict. Reuse dict iterators, but never expose dict writes."""

    if torch._has_frozendict:
        _cpython_type = torch._frozendict

    keys_iterator_cls = DictKeysIterator
    values_iterator_cls = DictValuesIterator
    items_iterator_cls = DictItemsIterator

    def __init__(
        self,
        tx: "InstructionTranslatorBase",
        items: dict[HashableTracker, VariableTracker],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if self.source:
            # Returning an immutable input reloads it directly. Walking its items
            # during stack restoration would realize unrelated metadata.
            self._nonvar_fields = self._nonvar_fields | {"items"}
        if tx.output.frozendict_members is None:
            tx.output.frozendict_members = set()
        local_values: set[VariableTracker] = set()
        for key, value in items.items():
            value = value.unwrap()
            self.check_tensor_alias(tx, value)
            for vt in (key.vt, value):
                tx.output.frozendict_members.add(vt.source or vt)
            # Mutable children can alias other inputs. A later call may change
            # that aliasing without changing the mapping's keys.
            if type(value) is variables.LazyVariableTracker:
                kind = value.peek_type()
                if (
                    kind is torch.Tensor
                    or kind is torch.nn.Parameter
                    or kind is torch._frozendict
                    or kind is type(None)
                ):
                    continue
                if self.source and self.can_defer_value(kind):
                    # wrap_frozendict defers the refusal until the value is used.
                    continue
            elif isinstance(value, (variables.LazyConstantVariable, ConstantVariable)):
                if value.source is None:
                    local_values.add(value)
                continue
            elif isinstance(
                value,
                (
                    variables.TensorVariable,
                    variables.SymNodeVariable,
                    FrozenDictVariable,
                ),
            ):
                continue
            self.unsupported("frozendict value")
        self.check_constants(tx, local_values)
        self.items = items

    @staticmethod
    def can_defer_value(kind: type) -> bool:
        # Avoid invoking custom metaclass equality during input inspection.
        return type(kind) is type and kind in (
            list,
            dict,
            tuple,
            torch.dtype,
            torch.device,
        )

    @staticmethod
    def has_member(
        tx: "InstructionTranslatorBase", items: Iterable[VariableTracker]
    ) -> bool:
        members = tx.output.frozendict_members
        return members is not None and any(
            (item.source or item) in members for item in items
        )

    @staticmethod
    def guard_nan_hash(tx: "InstructionTranslatorBase", key: VariableTracker) -> None:
        # Hash misses bypass equality. Guard earlier probes as well, but only
        # once a frozen member actually participates in a NaN hash.
        if not torch._has_frozendict or key.source is None:
            return
        output = tx.output
        if output.hashed_frozen_nan:
            _guard_nan_key(key)
            return
        if output.pending_nan_hashes is None:
            output.pending_nan_hashes = set()
        output.pending_nan_hashes.add(key)
        if (
            output.frozendict_members
            and key.source in output.frozendict_members
            and _contains_nan(_get_literal_key(key))
        ):
            output.hashed_frozen_nan = True
            for probe in output.pending_nan_hashes:
                _guard_nan_key(probe)
            output.pending_nan_hashes = None

    @staticmethod
    def guard_nan_search(
        tx: "InstructionTranslatorBase",
        sequence: VariableTracker | list[VariableTracker],
        probe: VariableTracker,
        probe_value: object,
    ) -> None:
        # Folding skips generic_richcompare_bool. For composite probes, walk
        # the tracked leaves even if the wrapper (e.g. a namedtuple) is opaque.
        members = tx.output.frozendict_members
        if not members or (
            isinstance(probe, ConstantVariable) and not _contains_nan(probe_value)
        ):
            return
        operands: list[VariableTracker] = []
        VariableTracker.visit(operands.append, (sequence, probe))
        if FrozenDictVariable.has_member(tx, operands):
            for item in operands:
                if isinstance(item, ConstantVariable):
                    _guard_nan_key(item)

    @staticmethod
    def check_tensor_alias(
        tx: "InstructionTranslatorBase", value: VariableTracker
    ) -> None:
        aliases = tx.output.unguarded_tensor_aliases
        if aliases and value.source in aliases:
            FrozenDictVariable.unsupported("frozendict with an unguarded tensor alias")

    @staticmethod
    def unsupported(context: str) -> NoReturn:
        # Resume the original frame before consuming iterators or replaying callbacks.
        unimplemented(
            gb_type="Unsupported frozendict operation",
            context=context,
            explanation="Dynamo supports basic reads and construction of builtin frozendicts with string or integer keys.",
            hints=["Run this operation outside the compiled region."],
            skip_frame=True,
            preserve_skip_frame_after_inline=True,
            apply_to_code=False,
        )

    @classmethod
    def unsupported_iterable(cls, value: Any, context: str) -> NoReturn:
        # Keep unrelated child frames compilable for builtin iterables.
        kind = type(value)
        if any(kind is t for t in _BUILTIN_ITERABLES):
            cls.unsupported(context)
        if any(
            kind is t
            for t in (
                dict,
                collections.defaultdict,
                collections.OrderedDict,
                dict_keys,
                _ODICT_KEYS,
            )
        ):
            from .builder import _safe_ordered_dict_key

            # Read raw storage: traversing an OrderedDict can itself rehash
            # keys. A keys view can also yield a pair with a custom iterator.
            owner = (
                gc.get_referents(value)[0]
                if kind is dict_keys or kind is _ODICT_KEYS
                else value
            )
            keys = dict.__iter__(owner) if issubclass(type(owner), dict) else value
            if all(
                (type(k) is tuple and _safe_ordered_dict_key(k))
                or any(type(k) is t for t in (int, str, float, bool, bytes, type(None)))
                for k in keys
            ):
                cls.unsupported(context)
        # Even inspecting a user iterator's frame can trigger __class__.
        try:
            cls.unsupported(context)
        except Unsupported as exc:
            exc.frame_exec_strategy = FrameExecStrategy(
                FrameAction.SKIP, FrameAction.SKIP
            )
            raise

    @staticmethod
    def check_key(key: VariableTracker) -> None:
        # Restrict both the stored keys and the probe. A tensor can collide with an int.
        if (
            type(key.unwrap()) is variables.LazyVariableTracker
            or not isinstance(key, ConstantVariable)
            or not istype(key.value, (str, int))
        ):
            FrozenDictVariable.unsupported("frozendict key")

    @classmethod
    def snapshot_items(
        cls, tx: "InstructionTranslatorBase", mapping: ConstDictVariable
    ) -> dict[HashableTracker, VariableTracker]:
        if type(mapping) is not ConstDictVariable and not (
            type(mapping) is OrderedDictVariable and mapping.source is None
        ):
            cls.unsupported("cannot snapshot keys of a dict subclass")
        for key in mapping.items:
            cls.check_key(key.vt)
        source = mapping.source
        if not source or is_constant_source(source):
            return mapping.items
        if tx.output.side_effects.is_modified(mapping):
            cls.unsupported("modified dictionary")
        # Equal keys in a subsequent input can be distinct objects.
        mapping.install_dict_order_guard(tx)
        return {
            HashableTracker(
                key.vt.clone(source=DictSnapshotKeySource(source, i))
            ): value
            for i, (key, value) in enumerate(mapping.items.items())
        }

    @classmethod
    def construct(
        cls,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> "FrozenDictVariable":
        check_positional(tx, "frozendict", len(args), 0, 1)
        storage = ConstDictVariable({}, mutation_type=ValueMutationNew())
        if args:
            other = args[0]
            if type(other) is variables.LazyVariableTracker and not other.is_realized():
                kind = other.peek_type()
                # Wrapping a dict can inspect or hash a key before check_key runs.
                if kind is dict and any(
                    type(k) is not str and type(k) is not int
                    for k in other.peek_value()
                ):
                    cls.unsupported("frozendict key")
                if not any(kind is t for t in (dict, list, tuple, torch._frozendict)):
                    cls.unsupported_iterable(other.peek_value(), "frozendict iterable")
            other = other.realize()
            sequences = (variables.ListVariable, variables.TupleVariable)
            iterators = (
                variables.ListIteratorVariable,
                variables.TupleIteratorVariable,
            )
            if isinstance(other, FrozenDictVariable):
                if not kwargs:
                    return other
                storage.items.update(other.items)
            elif isinstance(other, ConstDictVariable):
                storage.items.update(cls.snapshot_items(tx, other))
            elif istype(other, sequences) or (
                isinstance(other, variables.ZipVariable)
                and all(istype(it, iterators) for it in other.iterable.items)
            ):
                # Validate each key before a strict zip can raise on a later pair.
                for pair in lazily_unpack(tx, other):
                    if (
                        type(pair) is variables.LazyVariableTracker
                        and not pair.is_realized()
                        and pair.peek_type() is not list
                        and pair.peek_type() is not tuple
                    ):
                        cls.unsupported("frozendict pair")
                    pair = pair.realize()
                    if not istype(pair, sequences) or len(pair.items) != 2:
                        cls.unsupported("frozendict pair")
                    key, value = pair.items
                    cls.check_key(key)
                    storage.items[HashableTracker(key)] = value
            else:
                cls.unsupported("frozendict iterable")
            if not isinstance(other, FrozenDictVariable):
                cls.check_key_sources(tx, storage.items)
        if any(id(name) in tx.output.untracked_keyword_ids for name in kwargs):
            cls.unsupported("keyword names without a runtime key source")
        storage.dict_update(tx, [], kwargs)
        return cls(tx, storage.items)

    @classmethod
    def fromkeys(
        cls,
        tx: "InstructionTranslatorBase",
        keys: VariableTracker,
        value: VariableTracker,
    ) -> "FrozenDictVariable":
        # Realizing an arbitrary iterable may invoke its __class__ property.
        if type(keys) is variables.LazyVariableTracker and not keys.is_realized():
            kind = keys.peek_type()
            if kind is dict or kind is dict_keys:
                # Realizing the owner can inspect or hash unsupported keys.
                owner = keys.peek_value()
                if kind is dict_keys:
                    owner = gc.get_referents(owner)[0]
                safe = type(owner) is dict and all(
                    type(k) is str or type(k) is int for k in owner
                )
            else:
                safe = any(kind is t for t in (list, tuple, str, torch._frozendict))
            if not safe:
                cls.unsupported_iterable(
                    keys.peek_value(), "frozendict.fromkeys iterable"
                )
        keys = keys.realize()
        if type(keys) is DictKeysVariable:
            # The owner's guards cannot distinguish keys(), values() and items().
            if keys.source and not is_constant_source(keys.source):
                install_guard(keys.make_guard(GuardBuilder.TYPE_MATCH))
            keys = keys.dv_dict
        if isinstance(keys, FrozenDictVariable):
            items = dict.fromkeys(keys.items, value)
        elif isinstance(keys, ConstDictVariable):
            items = dict.fromkeys(cls.snapshot_items(tx, keys), value)
            cls.check_key_sources(tx, items)
        elif istype(keys, (variables.ListVariable, variables.TupleVariable)):
            for key in keys.items:
                cls.check_key(key)
            items = dict.fromkeys(map(HashableTracker, keys.items), value)
            cls.check_key_sources(tx, items)
        elif (
            isinstance(keys, ConstantVariable)
            and type(keys.value) is str
            # CPython allocates fresh one-character strings outside Latin-1.
            and all(ord(c) < 256 for c in keys.value)
        ):
            items = dict.fromkeys(
                (HashableTracker(ConstantVariable.create(c)) for c in keys.value), value
            )
        else:
            cls.unsupported("frozendict.fromkeys iterable")
        return cls(tx, items)

    @classmethod
    def check_key_sources(
        cls,
        tx: "InstructionTranslatorBase",
        items: dict[HashableTracker, VariableTracker],
    ) -> None:
        # Copies retain the input's key trackers but lose the dictionary source
        # needed to reconstruct those keys. Local literal keys are safe.
        local_keys = {key.vt for key in items if key.vt.source is None}
        if local_keys and any(
            issubclass(type(d), ConstDictVariable)
            and d.source
            and not local_keys.isdisjoint(cast(ConstDictVariable, d).original_items)
            for d in tx.output.side_effects.id_to_variable.values()
        ):
            cls.unsupported("copied input dictionary keys")
        cls.check_constants(tx, local_keys)

    @classmethod
    def check_constants(
        cls, tx: "InstructionTranslatorBase", members: Iterable[VariableTracker]
    ) -> None:
        # A folded expression can alias a literal or an interned input on just
        # the first call. Only LOAD_CONST trackers prove literal provenance.
        pending = set()
        for member in members:
            value = member.as_python_constant()
            if value is None or type(value) is bool:
                continue
            if type(value) is int and 0 <= value < 256:  # LOAD_SMALL_INT
                continue
            pending.add(member)
        frame: InstructionTranslatorBase | None = tx
        while pending and frame is not None:
            VariableTracker.visit(pending.discard, frame._constants_cache)
            frame = frame.parent
        if pending:
            cls.unsupported("computed frozendict member")

    def python_type(self) -> type:
        return cast(type, self._cpython_type)

    def call_tree_map_with_path_branch(self, *args: Any, **kwargs: Any) -> NoReturn:
        # The default fast path treats the entire mapping as one leaf.
        self.unsupported("tree_map_with_path on frozendict")

    def call_getattr_fallback(
        self, tx: "InstructionTranslatorBase", name: str
    ) -> NoReturn:
        raise_observed_exception(
            AttributeError,
            tx,
            args=[f"'frozendict' object has no attribute '{name}'"],
            kwargs={"name": ConstantVariable.create(name), "obj": self},
        )

    def reconstruct(self, codegen: "PyCodegen") -> None:
        name = codegen.tx.output.install_global_by_id(
            "__frozendict", self.python_type()
        )
        codegen.extend_output(codegen.load_function_name(name, push_null=True))
        for key, value in self.items.items():
            codegen(key.vt)
            codegen(value)
        codegen.append_output(create_instruction("BUILD_MAP", arg=len(self.items)))
        codegen.extend_output(create_call_function(1, False))

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return [key.vt for key in self.items]

    def mp_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return ConstantVariable.create(len(self.items))

    @staticmethod
    def check_set_operand(other: VariableTracker) -> None:
        if isinstance(other, FrozenDictVariable) or (
            isinstance(other, BaseDictViewVariable)
            and isinstance(other.dv_dict, FrozenDictVariable)
        ):
            FrozenDictVariable.unsupported("set operation on a frozendict")

    def _lookup(self, key: VariableTracker) -> VariableTracker | None:
        self.check_key(key)
        return self.items.get(HashableTracker(key))

    def mp_subscript_impl(
        self, tx: "InstructionTranslatorBase", key: VariableTracker
    ) -> VariableTracker:
        value = self._lookup(key)
        if value is None:
            raise_observed_exception(KeyError, tx, args=[key])
        return value

    def sq_contains_impl(
        self, tx: "InstructionTranslatorBase", item: VariableTracker
    ) -> VariableTracker:
        return ConstantVariable.create(self._lookup(item) is not None)

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return self.keys_iterator_cls.create(self.items)

    def get(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        check_positional(tx, "get", len(args), 1, 2)
        value = self._lookup(args[0])
        if value is not None:
            return value
        return args[1] if len(args) == 2 else ConstantVariable.create(None)

    tp_methods = {
        "__contains__": Method.from_slot(sq_contains_impl),
        "__getitem__": Method.from_slot(mp_subscript_impl),
        "copy": Method(lambda self, *_: self),
        "get": Method(get),
        "keys": Method(lambda self, *_: DictKeysVariable.create(self)),
        "values": Method(lambda self, *_: DictValuesVariable.create(self)),
        "items": Method(lambda self, *_: DictItemsVariable.create(self)),
        "__reversed__": Method(lambda self, *_: self.unsupported("__reversed__")),
    }

    def _literal_snapshot(
        self,
        memo: "dict[FrozenDictVariable, torch._frozendict[Any, Any]]",
        *,
        for_repr: bool = False,
    ) -> "torch._frozendict[Any, Any]":
        # Let CPython hash and format only values with no user callbacks or identity hashes.
        items = {}
        for key, value in self.items.items():
            value = value.realize()
            if isinstance(value, FrozenDictVariable):
                # Preserve sharing within this operation, including CPython's cached hash.
                if value not in memo:
                    memo[value] = value._literal_snapshot(memo, for_repr=for_repr)
                item = memo[value]
            # Restrict symbolic values to integers. Float guards can lose the sign of zero.
            elif (
                isinstance(value, variables.SymNodeVariable)
                and isinstance(value.sym_num, torch.SymInt)
                and value.sym_num.node.has_hint()
            ):
                item = value.evaluate_expr()
            elif (
                ConstantVariable.is_constant_vt(value)
                and istype(
                    value.value, (str, bytes, int, bool, float, complex, type(None))
                )
                and not _contains_nan(value.value)
            ):
                item = value.value
            else:
                self.unsupported("non-literal frozendict hash or repr")
            name = key.vt.as_python_constant()
            # The decimal digit limit can change between calls. Three bits per
            # digit gives a conservative bound below Python's minimum limit.
            if for_repr and any(
                type(v) is int
                and v.bit_length() > 3 * sys.int_info.str_digits_check_threshold
                for v in (name, item)
            ):
                self.unsupported("frozendict repr with large integers")
            items[name] = item
        return torch._frozendict(items)

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        # AOT capture has no live frame state. A saved hash can outlive the hash seed.
        if tx.output.frame_state is None or tx.output.package is not None or tx.export:
            self.unsupported("process-dependent frozendict hash")
        return hash(self._literal_snapshot({})), False

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        return ConstantVariable.create(repr(self._literal_snapshot({}, for_repr=True)))

    def _non_mapping_result(self, other: VariableTracker) -> VariableTracker:
        # Eager ignores set elements. Tracing them can replay their __hash__.
        if isinstance(other, (variables.SetVariable, variables.FrozensetVariable)):
            self.unsupported("frozendict operation with a set")
        return ConstantVariable.create(NotImplemented)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        if not isinstance(other, (ConstDictVariable, FrozenDictVariable)):
            return self._non_mapping_result(other)
        if op not in ("__eq__", "__ne__"):
            return ConstantVariable.create(NotImplemented)
        if isinstance(other, ConstDictVariable):
            other = FrozenDictVariable.construct(tx, [other], {})
        if len(self.items) != len(other.items):
            return ConstantVariable.create(op == "__ne__")
        for key, value in self.items.items():
            rhs = other.items.get(key)
            if rhs is None or not guard_if_dyn(
                generic_richcompare_bool(tx, value, rhs, "__eq__")
            ):
                return ConstantVariable.create(op == "__ne__")
        return ConstantVariable.create(op == "__eq__")

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
        *,
        from_dict: bool = False,
    ) -> VariableTracker:
        other = other.realize()
        if isinstance(other, ConstDictVariable):
            if type(other) is not ConstDictVariable:
                self.unsupported("frozendict union with a dict subclass")
            # A local dict may be a copy of an input. Without its source we
            # cannot guard the order or recover the current call's key objects.
            if other.items and other.source is None:
                self.unsupported("frozendict union cannot recover local key identities")
            items = self.construct(tx, [other], {}).items
            if reverse:
                return other._new_dict(items | self.items)
            # Only the frozen slot reuses its operand. dict.__ror__ always copies.
            if not items and not from_dict:
                return self
            return type(self)(tx, self.items | items)
        if not isinstance(other, FrozenDictVariable):
            return self._non_mapping_result(other)
        left, right = (other, self) if reverse else (self, other)
        if not left.items:
            return right
        if not right.items:
            return left
        return type(self)(tx, left.items | right.items)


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
        if isinstance(self.dv_dict, FrozenDictVariable):
            # Proxy methods validate their own arguments before delegation.
            FrozenDictVariable.unsupported("frozendict proxy method")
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


class NNModuleHooksDictVariable(OrderedDictVariable):
    # Special class to avoid adding any guards on the nn module hook ids.
    # nn.Module hook dicts are OrderedDict, so back storage/reconstruct with it.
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


class BaseDictViewVariable(VariableTracker):
    """Common behavior for the three dict view trackers; models no Python type."""

    kv: str | None = None

    def __init__(
        self, dv_dict: ConstDictVariable | FrozenDictVariable, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        if self.kv not in ("keys", "values", "items"):
            raise AssertionError(
                f"Expected kv to be 'keys', 'values', or 'items', got {self.kv!r}"
            )
        if not isinstance(dv_dict, (ConstDictVariable, FrozenDictVariable)):
            raise AssertionError(f"Expected dictionary, got {type(dv_dict)}")
        self.dv_dict = dv_dict

    @classmethod
    def create(
        cls, dv_dict: ConstDictVariable | FrozenDictVariable
    ) -> "BaseDictViewVariable":
        return cls(dv_dict)

    @property
    def view_items(self) -> Any:
        if self.kv is None:
            raise AssertionError("kv must not be None")
        return getattr(self.dv_dict.items, self.kv)()

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        # Implement in the subclasses
        raise NotImplementedError

    def unpack_var_sequence(
        self, tx: "InstructionTranslatorBase"
    ) -> list[VariableTracker]:
        return self.view_items_vt

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if self.kv is None:
            raise AssertionError("kv must not be None for reconstruct")
        codegen(self.dv_dict)
        codegen.load_method(self.kv)
        codegen.call_method(0)

    # dictview_mapping getset returns a read-only mappingproxy of the underlying
    # dict. https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L5032-L5040
    tp_getset = {
        "mapping": GetSet(
            lambda s, _: MappingProxyVariable(s.dv_dict), readonly_setter
        ),
    }

    def tp_repr_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        # https://github.com/python/cpython/blob/v3.13.3/Objects/dictobject.c#L5741-L5765
        if isinstance(self.dv_dict, FrozenDictVariable):
            # Integer formatting depends on the current decimal digit limit.
            FrozenDictVariable.unsupported("frozendict view repr")
        with repr_guard(self) as recursive:
            if recursive:
                return VariableTracker.build(tx, "...")
            if self.kv == "keys":
                items = ", ".join(tracked_repr(tx, key.vt) for key in self.view_items)
            elif self.kv == "values":
                items = ", ".join(tracked_repr(tx, value) for value in self.view_items)
            else:  # items
                items = ", ".join(
                    f"({tracked_repr(tx, key.vt)}, {tracked_repr(tx, value)})"
                    for key, value in self.view_items
                )
        return VariableTracker.build(tx, f"{self.python_type_name()}([{items}])")

    def view_iterator_cls(self) -> type[DictViewIterator]:
        raise NotImplementedError

    def tp_iter_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        if (
            isinstance(self.dv_dict, ConstDictVariable)
            and self.dv_dict.source
            and not is_constant_source(self.dv_dict.source)
        ):
            tx.output.guard_on_key_order.add(self.dv_dict.source)
        return self.view_iterator_cls().create(self.dv_dict.items)

    def dict_view_reversed(
        self,
        tx: "InstructionTranslatorBase",
        args: list[VariableTracker],
        kwargs: dict[str, VariableTracker],
    ) -> VariableTracker:
        # dict_keys/values/items __reversed__: reverse insertion order.
        # Not a C-level slot, so it lives in tp_methods rather than call_method.
        if isinstance(self.dv_dict, FrozenDictVariable):
            FrozenDictVariable.unsupported("reversed frozendict view")
        if self.dv_dict.source and not is_constant_source(self.dv_dict.source):
            tx.output.guard_on_key_order.add(self.dv_dict.source)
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

        FrozenDictVariable.check_set_operand(self)
        if args:
            FrozenDictVariable.check_set_operand(args[0])
        return SourcelessBuilder.create(
            tx, polyfills.dictview_isdisjoint
        ).call_function(tx, [self, *args], kwargs)

    # ref: https://github.com/python/cpython/blob/c3aefdb9eff0734058376b96fc86d89b1a345d75/Objects/dictobject.c#L6992-L6998
    tp_methods = {
        "__reversed__": Method(dict_view_reversed),
    }

    def sq_length_impl(self, tx: "InstructionTranslatorBase") -> VariableTracker:
        """Sequence length for dict view objects."""
        return VariableTracker.build(tx, len(self.view_items))


class DictViewSetSlots(VariableTracker):
    """Slots of the set-like dict views, dict_keys and dict_items.

    Shared by DictKeysVariable and DictItemsVariable, including the sourced
    views that wrap an input dict_keys or dict_items. DictKeySetVariable
    inherits them too so it cannot drift again. The number slots accept any
    iterable on either side and always return a plain set.
    https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6333-L6350
    """

    def is_hashable(self) -> bool:
        return False

    def tp_hash_impl(self, tx: "InstructionTranslatorBase") -> tuple[int, bool]:
        raise_type_error(tx, f"unhashable type: '{self.python_type_name()}'")

    def _call_number_polyfill(
        self,
        tx: "InstructionTranslatorBase",
        polyfill: Callable[[Any, Any], set[Any]],
        other: VariableTracker,
        reverse: bool,
    ) -> VariableTracker:
        from .builder import SourcelessBuilder

        FrozenDictVariable.check_set_operand(self)
        FrozenDictVariable.check_set_operand(other)
        left, right = (other, self) if reverse else (self, other)
        return SourcelessBuilder.create(tx, polyfill).call_function(
            tx, [left, right], {}
        )

    def nb_or_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._call_number_polyfill(tx, polyfills.dictview_or, other, reverse)

    def nb_subtract_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._call_number_polyfill(tx, polyfills.dictview_sub, other, reverse)

    def nb_and_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._call_number_polyfill(tx, polyfills.dictview_and, other, reverse)

    def nb_xor_impl(
        self,
        tx: "InstructionTranslatorBase",
        other: VariableTracker,
        reverse: bool = False,
    ) -> VariableTracker:
        return self._call_number_polyfill(tx, polyfills.dictview_xor, other, reverse)

    def tp_richcompare_impl(
        self, tx: "InstructionTranslatorBase", other: VariableTracker, op: str
    ) -> VariableTracker:
        # dictview_richcompare: accepts set/frozenset and dict_keys/dict_items.
        # https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L5952-L6010
        # Uses a polyfill with len() and ``in`` so that Dynamo traces through
        # sq_length/sq_contains, matching CPython's use of PyObject_Size and
        # PySequence_Contains.
        from .builder import SourcelessBuilder

        FrozenDictVariable.check_set_operand(self)
        FrozenDictVariable.check_set_operand(other)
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


class DictKeysVariable(DictViewSetSlots, BaseDictViewVariable):
    # PyDictKeys_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6365
    _cpython_type = dict_keys

    kv = "keys"

    @property
    def set_items(self) -> set[VariableTracker]:
        return set(self.view_items)

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        # Returns an iterable of the unpacked items
        return [x.vt for x in self.view_items]

    def python_type(self) -> type:
        return dict_keys

    def view_iterator_cls(self) -> type[DictViewIterator]:
        return self.dv_dict.keys_iterator_cls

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
        if isinstance(self.dv_dict, FrozenDictVariable):
            return self.dv_dict.sq_contains_impl(tx, item)
        # dictkeys_contains calls PyDict_Contains, bypassing subclass overrides.
        # ref: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L5998-L6005
        return ConstDictVariable.sq_contains_impl(self.dv_dict, tx, item)

    tp_methods = {
        "isdisjoint": Method(BaseDictViewVariable.isdisjoint),
    }


class DictValuesVariable(BaseDictViewVariable):
    # PyDictValues_Type: https://github.com/python/cpython/blob/e76aa128fe/Objects/dictobject.c#L6615
    _cpython_type = dict_values

    kv = "values"

    @property
    def view_items_vt(self) -> list[VariableTracker]:
        return list(self.view_items)

    def python_type(self) -> type:
        return dict_values

    def view_iterator_cls(self) -> type[DictViewIterator]:
        return self.dv_dict.values_iterator_cls

    def debug_repr(self) -> str:
        if not self.view_items:
            return "dict_values([])"
        else:
            items: list[str] = []
            for v in self.view_items:
                val_str = _item_debug_repr(v)
                items.append(val_str)
            return "dict_values([" + ", ".join(items) + "])"


class DictItemsVariable(DictViewSetSlots, BaseDictViewVariable):
    # PyDictItems_Type: https://github.com/python/cpython/blob/v3.13.0/Objects/dictobject.c#L6477
    _cpython_type = dict_items

    kv = "items"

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
        return dict_items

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
        if isinstance(self.dv_dict, FrozenDictVariable):
            stored = self.dv_dict._lookup(key)
            if stored is None:
                return ConstantVariable.create(False)
            return generic_richcompare_bool(tx, stored, val, "__eq__")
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
        self.dv_dict.install_dict_contains_guard(tx, key_ht, key_present=present)
        if not present:
            return ConstantVariable.create(False)
        return generic_richcompare_bool(tx, stored, val, "__eq__")

    def view_iterator_cls(self) -> type[DictViewIterator]:
        return self.dv_dict.items_iterator_cls

    tp_methods = {
        "isdisjoint": Method(BaseDictViewVariable.isdisjoint),
    }


kV = HashableTracker | str


def unimplemented_non_literal_dict_key(key: object) -> NoReturn:
    unimplemented(
        gb_type="non-literal key in object __dict__",
        context=f"key={key!r}, type={type(key)}",
        explanation="Dynamo models object __dict__ keys as literal constants.",
        hints=[*graph_break_hints.SUPPORTABLE],
    )


class SideEffectsProxyDict(collections.abc.MutableMapping[kV, VariableTracker]):
    """
    A proxy dict that allows us to track mutations to the dict using side
    effects table as storage.
    """

    @staticmethod
    def get_example_value_dict(vt: VariableTracker) -> dict[str, object]:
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
                unimplemented_non_literal_dict_key(key)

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
            # SideEffects.store_attr only records a str subclass name (setattr
            # keeps it as the key) if a VT tracks that object.
            if ConstantVariable.is_literal(k):
                yield Hasher(ConstantVariable.create(k))
            else:
                yield Hasher(self.side_effects.id_to_variable[id(k)])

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
        # Keep owner as a direct VT field so VariableTracker.visit reaches it
        # (self.items is a SideEffectsProxyDict, not a plain dict) and
        # prune_dead_object_new keeps a newly created owner alive when only its
        # __dict__ escapes.
        self.owner = vt
        self.items = SideEffectsProxyDict(vt, tx)

    def can_reconstruct(
        self, codegen: "PyCodegen", *, visiting: set[int]
    ) -> ReconstructionStatus:
        if not codegen.value_from_source and self.source is not None:
            return super().can_reconstruct(codegen, visiting=visiting)
        return codegen.can_reconstruct(self.owner, visiting=visiting)

    def reconstruct(self, codegen: "PyCodegen") -> None:
        if not codegen.value_from_source and self.source is not None:
            super().reconstruct(codegen)
            return
        codegen.add_push_null(
            lambda: codegen.load_import_from(utils.__name__, "object_get_dict")
        )
        codegen(self.owner)
        codegen.extend_output(create_call_function(1, False))

    def reconstruct_pycode(self, codegen: Any) -> str:
        raise NotImplementedError(f"reconstruct_pycode not implemented for {self}")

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
            source=None,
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
