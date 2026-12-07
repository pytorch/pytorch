"""
Side effect tracking and management for TorchDynamo's compilation system.

This module provides infrastructure for tracking and managing side effects that occur
during symbolic execution, including:

- Tracking mutations to objects, attributes, and variables
- Managing context changes (cell variables, global namespace modifications)
- Handling aliasing and object identity preservation
- Managing stack frame state and local variable changes
- Tracking function calls with side effects

Key classes:
- SideEffects: Main container for tracking all side effects during execution
- MutableSideEffects: Specialization for mutable object tracking
- AttributeMutation/ValueMutation: Track specific types of mutations
- Various specialized side effect classes for different scenarios

The side effect system ensures that mutations performed during symbolic execution
are properly replayed during runtime, maintaining the correctness of compiled code
while enabling optimizations where safe.
"""

import collections
import contextlib
import dataclasses
import enum
import inspect
import logging
import sys
import textwrap
import traceback
import weakref
from collections.abc import Callable, Generator
from types import CellType, MemberDescriptorType, SimpleNamespace
from typing import Any, NoReturn, TYPE_CHECKING

import torch
import torch.nn
from torch._dynamo.variables.misc import AutogradFunctionContextVariable
from torch._library.utils import RegistrationHandle
from torch._logging._internal import trace_log
from torch.utils._ordered_set import OrderedSet
from torch.utils._pytree import is_structseq_class

from . import config, graph_break_hints, utils, variables
from .bytecode_transformation import (
    bytecode_from_template,
    create_build_tuple,
    create_call_function,
    create_call_method,
    create_instruction,
    Instruction,
)
from .codegen import PyCodegen
from .exc import collapse_resume_frames, get_stack_above_dynamo, unimplemented
from .guards import GuardBuilder, install_guard
from .source import (
    AttrSource,
    GetItemSource,
    GlobalSource,
    is_constant_source,
    is_from_source,
    LocalCellSource,
    LocalSource,
    Source,
    TempLocalSource,
)
from .utils import (
    is_frozen_dataclass,
    is_namedtuple_cls,
    is_pybind11_enum_member,
    nn_module_new,
    object_new,
)
from .variables.base import (
    AttributeMutation,
    AttributeMutationExisting,
    AttributeMutationNew,
    AttrMutationKind,
    is_side_effect_safe,
    ValueMutationExisting,
    ValueMutationNew,
    VariableTracker,
)
from .variables.dicts import _ATOMIC_DICT_TYPES, _contains_nan, _is_atomic_dict_value
from .variables.user_defined import FrozenDataClassVariable


if TYPE_CHECKING:
    from torch._dynamo.output_graph import OutputGraph
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._dynamo.variables.lists import ListVariable


side_effects_log = torch._logging.getArtifactLogger(__name__, "side_effects")


@dataclasses.dataclass(frozen=True)
class _RawOrderedDictWrite:
    mapping: "variables.OrderedDictVariable"
    previous_call: torch.fx.Node | None
    node_count: int

    @staticmethod
    def last_call(graph: torch.fx.Graph) -> torch.fx.Node | None:
        return next((n for n in reversed(graph.nodes) if n.op.startswith("call")), None)

    def guard_value(self, value: VariableTracker) -> None:
        if not _is_atomic_dict_value(value):
            self.refuse("replaying a container mutation may invoke user code")
        if value.source and not is_constant_source(value.source):
            install_guard(value.source.make_guard(GuardBuilder.TYPE_MATCH))

    @staticmethod
    def refuse(reason: str) -> NoReturn:
        unimplemented(
            gb_type="Interleaved dict storage mutation on OrderedDict",
            context=reason,
            explanation="Dynamo cannot replay this dictionary write in Python execution order.",
            hints=["Keep the raw write outside the compiled region."],
            cache_eager=True,
        )


@dataclasses.dataclass(frozen=True)
class SideEffectReplayContext:
    side_effects: "SideEffects"
    codegen: PyCodegen
    var: VariableTracker
    suffixes: list[list[Instruction]]
    log: Callable[[VariableTracker], None]


SideEffectReplayMatcher = Callable[[SideEffectReplayContext], bool]
SideEffectReplayCodegen = Callable[[SideEffectReplayContext], None]
SideEffectReplayHandlerDecorator = Callable[
    [SideEffectReplayCodegen], SideEffectReplayCodegen
]


@dataclasses.dataclass(frozen=True)
class SideEffectReplayHandler:
    name: str
    matcher: SideEffectReplayMatcher
    codegen: SideEffectReplayCodegen
    priority: int = 0


class _SideEffectReplayRegistry:
    def __init__(self) -> None:
        self.handlers: list[SideEffectReplayHandler] = []

    def register_handler(self, handler: SideEffectReplayHandler) -> RegistrationHandle:
        self.handlers.append(handler)

        def deregister() -> None:
            self.handlers.remove(handler)

        return RegistrationHandle(deregister)

    def lookup_handler(
        self, ctx: SideEffectReplayContext
    ) -> SideEffectReplayHandler | None:
        matches = [handler for handler in self.handlers if handler.matcher(ctx)]
        if not matches:
            return None
        matches.sort(key=lambda handler: handler.priority, reverse=True)
        top = matches[0]
        if len(matches) > 1 and matches[1].priority == top.priority:
            names = [
                handler.name for handler in matches if handler.priority == top.priority
            ]
            raise RuntimeError(
                f"Ambiguous side effect replay handler for "
                f"{type(ctx.var).__name__}: {names}"
            )
        return top


_side_effect_replay_registry = _SideEffectReplayRegistry()


def _register_side_effect_replay_handler(
    handler: SideEffectReplayHandler,
) -> RegistrationHandle:
    return _side_effect_replay_registry.register_handler(handler)


def register_side_effect_replay_handler(
    *,
    name: str,
    matcher: SideEffectReplayMatcher,
    priority: int = 0,
) -> SideEffectReplayHandlerDecorator:
    def decorator(
        codegen: SideEffectReplayCodegen,
    ) -> SideEffectReplayCodegen:
        _register_side_effect_replay_handler(
            SideEffectReplayHandler(
                name=name,
                matcher=matcher,
                codegen=codegen,
                priority=priority,
            )
        )
        return codegen

    return decorator


def _manual_dict_setitem(
    dict_from: dict[Any, Any], dict_to: dict[Any, Any], dict_class: type[dict[Any, Any]]
) -> None:
    # Replay the underlying storage without invoking subclass overrides.
    dict_class.clear(dict_to)
    for k, v in dict_from.items():
        dict_class.__setitem__(dict_to, k, v)


def _manual_list_update(list_from: list[Any], list_to: list[Any]) -> None:
    list.clear(list_to)
    list.extend(list_to, list_from)


def _manual_ordered_dict_update(
    target: collections.OrderedDict[Any, Any],
    items: tuple[tuple[Any, Any], ...],
    keys: tuple[Any, ...] | None,
    has_deleted_keys: bool,
    has_reordered_keys: bool,
    storage_edits: tuple[tuple[str, Any], ...] | None,
) -> None:
    if keys is None:
        for key, value in items:
            collections.OrderedDict.__setitem__(target, key, value)
        return
    # A caller's raw dict iterator retains its entry index across linked-order changes.
    if storage_edits is not None:
        final_values = {id(key): value for key, value in items}
        for operation, key in storage_edits:
            if operation == "insert":
                collections.OrderedDict.__setitem__(
                    target, key, final_values.get(id(key))
                )
            elif operation == "delete":
                collections.OrderedDict.__delitem__(target, key)
            else:
                collections.OrderedDict.clear(target)
    previous = tuple(dict.items(target))
    if storage_edits is None and (
        has_deleted_keys
        or len(previous) != len(items)
        or any(old_key is not key for (old_key, _), (key, _) in zip(previous, items))
    ):
        collections.OrderedDict.clear(target)
        previous = ()
    for index, (key, value) in enumerate(items):
        if index >= len(previous) or previous[index][1] is not value:
            collections.OrderedDict.__setitem__(target, key, value)
    if has_reordered_keys or any(
        old is not key for old, key in zip(collections.OrderedDict.keys(target), keys)
    ):
        for key in keys:
            collections.OrderedDict.move_to_end(target, key)


def _manual_set_update(set_from: Any, set_to: Any) -> None:
    # Call the set methods directly, not any overridden subclass methods.
    set.clear(set_to)
    set.update(set_to, set_from)


def _manual_deque_update(deque_from: Any, deque_to: Any) -> None:
    # Call the deque methods directly, not any overridden subclass methods.
    # deque_to keeps its (read-only) maxlen, so extend re-applies eviction.
    collections.deque.clear(deque_to)
    collections.deque.extend(deque_to, deque_from)


_MUTABLE_GETATTRIBUTES: tuple[Any, ...] = (
    object.__getattribute__,
    dict.__getattribute__,
    set.__getattribute__,
    frozenset.__getattribute__,
    int.__getattribute__,
    float.__getattribute__,
    complex.__getattribute__,
    str.__getattribute__,
    list.__getattribute__,
    tuple.__getattribute__,
    collections.defaultdict.__getattribute__,
    collections.deque.__getattribute__,
    BaseException.__getattribute__,
)
if sys.version_info < (3, 13):
    # SimpleNamespace names tp_getattro in its static struct before 3.13, so
    # PyType_Ready publishes its own __getattribute__ wrapper even though the
    # slot is PyObject_GenericGetAttr. BaseException above is the same case.
    _MUTABLE_GETATTRIBUTES += (SimpleNamespace.__getattribute__,)


class SideEffects:
    """
    Maintain records of mutations and provide methods to apply them during code generation.

    Handles tracking and applying side effects during PyTorch Dynamo compilation,
    maintaining Python semantics by managing mutations, attribute modifications,
    and other side effects that occur during program execution.

    Key responsibilities:
    - Tracks mutations to Python objects, lists, and dictionaries that need to be
    applied after an FX graph is run.
    - Manages attribute modifications and deletions
    - Handles tensor hooks and backward pass state
    - Tracks cell variable mutations and global variable changes
    - Ensures correct ordering and application of side effects after graph execution

    This ensures that optimized code behaves identically to the original Python code with
    respect to object mutations and other side effects.
    """

    id_to_variable: dict[int, VariableTracker]
    store_attr_mutations: dict[VariableTracker, dict[str, VariableTracker]]
    attr_mutation_kinds: dict[VariableTracker, dict[str, AttrMutationKind]]
    keepalive: list[object]
    # Keyed by id() of the globals dict; the value holds the dict alive so its
    # id cannot be reused. See OutputGraph.check_deleted_global_access.
    deleted_globals_by_dict: dict[int, tuple[Any, set[str]]]
    # Maps variable tracker to list of user stacks (StackSummary objects, formatted lazily)
    mutation_user_stacks: dict[VariableTracker, list[traceback.StackSummary]]
    _capture_user_stacks: bool

    def __init__(
        self,
        output_graph: "OutputGraph",
        id_to_variable: dict[int, VariableTracker] | None = None,
        store_attr_mutations: dict[VariableTracker, dict[str, VariableTracker]]
        | None = None,
        attr_mutation_kinds: dict[VariableTracker, dict[str, AttrMutationKind]]
        | None = None,
        mutation_user_stacks: dict[VariableTracker, list[traceback.StackSummary]]
        | None = None,
        deleted_globals_by_dict: dict[int, tuple[Any, set[str]]] | None = None,
        keepalive: list[object] | None = None,
        save_for_backward: list[
            tuple[AutogradFunctionContextVariable, list[VariableTracker]]
        ]
        | None = None,
        tensor_hooks: dict[
            int,
            tuple[
                "variables.TensorVariable",
                VariableTracker,
                "variables.RemovableHandleVariable",
                str,
            ],
        ]
        | None = None,
        *,
        mutated_dict_sources: OrderedSet[Source] | None = None,
    ) -> None:
        super().__init__()
        self.output_graph_weakref = weakref.ref(output_graph)
        self.raw_ordered_write: _RawOrderedDictWrite | None = None
        self.ordered_deletions: dict[VariableTracker, list[VariableTracker]] = {}
        self.id_to_variable = id_to_variable or {}
        self.store_attr_mutations = store_attr_mutations or {}
        self.attr_mutation_kinds = attr_mutation_kinds or {}
        self.mutation_user_stacks = mutation_user_stacks or {}
        self.deleted_globals_by_dict = deleted_globals_by_dict or {}
        # Snapshot per compile (policy must not change mid-compilation): stacks
        # are only read when formatting messages for the side_effects log or
        # the dynamo_side_effects structured-trace artifact.
        self._capture_user_stacks = config.side_effect_replay_policy != "silent" and (
            side_effects_log.isEnabledFor(logging.DEBUG) or bool(trace_log.handlers)
        )
        self.keepalive = keepalive or []
        self.save_for_backward = save_for_backward or []
        self.tensor_hooks = tensor_hooks or {}
        # Track Compiled Autograd final callbacks that must be called at the end of Compiled Autograd backward graph.
        # Only applicable if this graph is created from Dynamo tracing in Compiled Autograd.
        self.ca_final_callbacks_var: ListVariable | None = None

        # Tracks VariableTracker objects whose mutations can be skipped.
        # For normal mutated variables, Dynamo generates code to replay/reconstruct
        # the mutations after graph execution. However, variables in this set have
        # their mutations ignored - the mutations happen during
        # execution but don't need to be replayed in the generated code.
        # Used for temporary mutations in contexts like torch.func.functional_call,
        # where module parameters/buffers are modified but later restored.
        self.ignore_mutation_on_these_variables: set[VariableTracker] = set()
        # Sources mutated during tracing: AttrSource for attribute
        # mutations, var.source for value mutations (list/dict/etc).
        self.mutated_sources: OrderedSet[Source] = OrderedSet()
        # An escaping namespace iterator must see any aliased dictionary writes.
        self.mutated_dict_sources: OrderedSet[Source] = (
            mutated_dict_sources or OrderedSet()
        )

        # Deferred side-effect checking for nullified attribute mutations.
        # Maps (vt_id, attr_name) → (original_value, current_value).
        # On validation, we check original == current.
        self.deferred_attr_mutations: dict[tuple[int, str], tuple[object, object]] = {}

    def ignore_mutations_on(self, var: VariableTracker) -> None:
        """Mutations to this variable will be executed but not tracked,
        typically used for temporary mutations that are later restored."""
        self.ignore_mutation_on_these_variables.add(var)

    def stop_ignoring_mutations_on(self, var: VariableTracker) -> None:
        """Remove a variable from the skip mutation set, restoring normal mutation tracking."""
        if var in self.ignore_mutation_on_these_variables:
            self.ignore_mutation_on_these_variables.remove(var)

    @contextlib.contextmanager
    def defer_side_effect_checks(self) -> Generator[None, None, None]:
        """Defer outer-scope attribute mutation checks until tracing completes.

        Context managers that flip-flop a flag (set on enter, restore on exit)
        produce no net side effect. Instead of failing immediately, we track
        original and current values, then validate they match after tracing.

        Note: this context only validates that mutations were nullified — it
        does NOT roll back store_attr_mutations. Callers must restore
        side_effects separately (e.g., via prev_side_effects pattern) to
        discard the mutations after the HOP.
        """
        saved = self.deferred_attr_mutations
        self.deferred_attr_mutations = {}
        try:
            yield
            self.validate_deferred_attr_mutations()
        finally:
            self.deferred_attr_mutations = saved

    def snapshot_attr_mutation(
        self, item: VariableTracker, name: str, value: VariableTracker
    ) -> bool:
        """Record an attribute mutation for deferred validation.

        Returns True if successfully deferred, False if we cannot read the
        original value (tp_getattro_impl raises NotImplementedError) or the
        original is not a python constant — caller should fall back to
        check_allowed_side_effect.
        """
        key = (id(item), name)
        if not value.is_python_constant():
            raise AssertionError(
                "value must be a python constant (guaranteed by caller store_attr)"
            )
        current = value.as_python_constant()
        if key in self.deferred_attr_mutations:
            original = self.deferred_attr_mutations[key][0]
        else:
            output_graph = self.output_graph_weakref()
            if output_graph is None:
                raise AssertionError("output_graph weakref is dead")
            tx = output_graph.current_tx
            try:
                original_vt = item.tp_getattro_impl(tx, name)  # type: ignore[arg-type]
            except NotImplementedError:
                return False
            if not original_vt.is_python_constant():
                return False
            original = original_vt.as_python_constant()
        self.deferred_attr_mutations[key] = (original, current)
        return True

    def validate_deferred_attr_mutations(self) -> None:
        """Check that all deferred attribute mutations were nullified."""
        for (_, name), (original, current) in self.deferred_attr_mutations.items():
            if original != current:
                unimplemented(
                    gb_type="HOP: Non-nullified side effect",
                    context=f"Attribute '{name}' was not restored to its original value",
                    explanation=f"Attribute '{name}' on an outer-scope object was "
                    f"changed from {original!r} to {current!r} inside a "
                    "higher-order op subgraph. Dynamo only supports mutations "
                    "that are undone before the subgraph exits (e.g., context "
                    "managers that save/restore a flag). If you intentionally "
                    "want this side effect, move the mutation outside of the "
                    "higher-order op.",
                    hints=[*graph_break_hints.FUNDAMENTAL],
                )

    def _capture_user_stack(self, key: VariableTracker) -> None:
        """Capture the current user stack from the instruction translator."""
        if not self._capture_user_stacks:
            return
        if key not in self.mutation_user_stacks:
            self.mutation_user_stacks[key] = []
        self.mutation_user_stacks[key].append(
            torch._guards.TracingContext.extract_stack()
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SideEffects):
            raise AssertionError(f"Expected SideEffects, got {type(other)}")
        # NB: do NOT test keepalive
        return (
            self.id_to_variable == other.id_to_variable
            and self.store_attr_mutations == other.store_attr_mutations
            and self.attr_mutation_kinds == other.attr_mutation_kinds
            and self.ordered_deletions == other.ordered_deletions
            and self.save_for_backward == other.save_for_backward
            and self.tensor_hooks == other.tensor_hooks
        )

    def diff(self, other: "SideEffects") -> str | None:
        if self.id_to_variable != other.id_to_variable:
            sk_itv = self.id_to_variable.keys()
            ok_itv = other.id_to_variable.keys()
            if sk_itv != ok_itv:
                return f"id_to_variable keys: {sk_itv} != {ok_itv}"
            # Feel free to augment this with more fancy diffing logic
            # if needed for debugging
            return "id_to_variable: unknown diff"
        elif self.store_attr_mutations != other.store_attr_mutations:
            sk_sam = self.store_attr_mutations.keys()
            ok_sam = other.store_attr_mutations.keys()
            if sk_sam != ok_sam:
                return f"store_attr_mutations keys: {sk_sam} != {ok_sam}"
            return "store_attr_mutations: unknown diff"
        elif self.attr_mutation_kinds != other.attr_mutation_kinds:
            return "attr_mutation_kinds: unknown diff"
        elif self.ordered_deletions != other.ordered_deletions:
            return "ordered_deletions: different deletion replay"
        elif self.save_for_backward != other.save_for_backward:
            return "save_for_backward"
        elif self.tensor_hooks != other.tensor_hooks:
            return "tensor_hooks"
        else:
            return None

    def clone(self) -> "SideEffects":
        """Create a shallow copy"""
        ref = self.output_graph_weakref()
        if ref is None:
            raise AssertionError("output_graph weakref is dead during clone")
        result = self.__class__(
            output_graph=ref,
            id_to_variable=dict(self.id_to_variable),
            mutated_dict_sources=self.mutated_dict_sources.copy(),
            store_attr_mutations={
                k: dict(v) for k, v in self.store_attr_mutations.items()
            },
            attr_mutation_kinds={
                k: dict(v) for k, v in self.attr_mutation_kinds.items()
            },
            mutation_user_stacks=self.mutation_user_stacks,
            deleted_globals_by_dict={
                key: (globals_dict, set(names))
                for key, (globals_dict, names) in self.deleted_globals_by_dict.items()
            },
            keepalive=list(self.keepalive),
            save_for_backward=self.save_for_backward,
            tensor_hooks=self.tensor_hooks,
        )
        result.raw_ordered_write = self.raw_ordered_write
        result.ordered_deletions = {
            var: list(keys) for var, keys in self.ordered_deletions.items()
        }
        return result

    def __contains__(self, item: object) -> bool:
        return id(item) in self.id_to_variable

    def __getitem__(self, item: object) -> VariableTracker:
        return self.id_to_variable[id(item)]

    def should_allow_externally_visible_side_effects_in_subtracer(self) -> bool:
        output_graph = self.output_graph_weakref()
        return bool(
            output_graph
            and output_graph.current_tx.output.current_tracer.unsafe_allow_externally_visible_side_effects
        )

    def should_allow_side_effects_in_hop(self) -> bool:
        output_graph = self.output_graph_weakref()
        return bool(
            output_graph
            and output_graph.current_tx.output.current_tracer.allow_side_effects_in_hop
        )

    def is_reconstructing_generator(self) -> bool:
        output_graph = self.output_graph_weakref()

        return bool(
            output_graph
            and output_graph.current_tx.output.current_tracer.is_reconstructing_generator
        )

    def _maybe_record_side_effect(self, item: VariableTracker) -> None:
        """Record the first externally-visible side effect on the current tracer."""
        if item.mutation_type is not None and not is_side_effect_safe(
            item.mutation_type
        ):
            output_graph = self.output_graph_weakref()
            if output_graph:
                tracer = output_graph.current_tx.output.current_tracer
                if tracer.side_effect_stack is None:
                    tracer.side_effect_stack = (
                        torch._guards.TracingContext.extract_stack()
                    )

    def check_allowed_side_effect(self, item: VariableTracker) -> bool:
        from torch._dynamo.variables.misc import AutogradFunctionContextVariable

        # People do things like self.dim = dim inside autograd.Function.
        # These are benign.
        if isinstance(item, AutogradFunctionContextVariable):
            return True
        if self.should_allow_externally_visible_side_effects_in_subtracer():
            self._maybe_record_side_effect(item)
            return True
        if self.should_allow_side_effects_in_hop():
            self._maybe_record_side_effect(item)
            return True
        if self.is_reconstructing_generator():
            # This is missing the case where one mutates a tensor. See
            # test_generator.py::test_reconstruct_generator_tensor_mutation
            unimplemented(
                gb_type="Generator reconstruction with mutations",
                context=f"mutating object: {item}",
                explanation="Cannot reconstruct a generator with variable mutations. "
                "Dynamo needs to fully exhaust the generator, which may cause "
                "unintended variable modifications.",
                hints=[
                    "Remove mutations from the generator.",
                    *graph_break_hints.FUNDAMENTAL,
                ],
            )
        if item.mutation_type is None:
            raise AssertionError(
                f"mutation_type is None for {item} in check_allowed_side_effect"
            )
        if not is_side_effect_safe(item.mutation_type):
            unimplemented(
                gb_type="HOP: Unsafe side effect",
                context=f"Attempted to mutate {item}",
                explanation="Mutating a variable from outside the scope of this HOP is not supported.",
                hints=[
                    "If the HOP is activation checkpointing (torch.utils.checkpoint.checkpoint), this points to a "
                    "side effect in forward method. Eager activation checkpointing replays that side-effect while "
                    "recomputing the forward in the backward. If you are ok with side-effect not replayed in the "
                    "backward, try setting `torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True`",
                ],
            )
        return False

    def store_attr(
        self,
        item: VariableTracker,
        name: str,
        value: VariableTracker,
        mutation_kind: AttrMutationKind = AttrMutationKind.GENERIC_SETATTR,
        mutated_source: Source | None = None,
    ) -> None:
        if (
            self.deleted_globals_by_dict
            and not isinstance(value, variables.DeletedVariable)
            and isinstance(item, variables.PythonModuleVariable)
            and not self.has_pending_mutation_of_attr(item, name)
        ):
            # No pending on the module VT: the replayed delete races this
            # write. With one (e.g. an inlined delete), the setattr chain
            # orders them.
            output_graph = self.output_graph_weakref()
            if output_graph is not None:
                output_graph.check_deleted_global_access(item.value.__dict__, name)
        if not self.is_attribute_mutation(item):
            raise AssertionError(
                f"Expected attribute mutation for {item} in store_attr"
            )
        # For constant attribute mutations on outer-scope objects, defer
        # the side-effect check and validate after tracing that the
        # mutation was nullified (value restored to original).
        deferred = False
        if (
            isinstance(item.mutation_type, AttributeMutationExisting)
            and not is_side_effect_safe(item.mutation_type)
            and not isinstance(item, AutogradFunctionContextVariable)
            and not self.should_allow_side_effects_in_hop()
            and not self.should_allow_externally_visible_side_effects_in_subtracer()
            and value.is_python_constant()
        ):
            deferred = self.snapshot_attr_mutation(item, name, value)
        if not deferred:
            self.check_allowed_side_effect(item)
        if item not in self.store_attr_mutations:
            self.store_attr_mutations[item] = {}
        if item not in self.attr_mutation_kinds:
            self.attr_mutation_kinds[item] = {}
        self.store_attr_mutations[item][name] = value
        self.attr_mutation_kinds[item][name] = mutation_kind
        # Capture user stack for this mutation
        self._capture_user_stack(item)
        if mutated_source is not None:
            self.mutated_sources.add(mutated_source)
        else:
            item_source = getattr(item, "source", None)
            if item_source is not None:
                self.mutated_sources.add(AttrSource(item_source, name))

    def store_instance_dict_attr(
        self, item: VariableTracker, name: str, value: VariableTracker
    ) -> None:
        if type(item) is variables.OrderedDictVariable and isinstance(
            item.mutation_type, ValueMutationNew
        ):
            self.track_attribute_mutation_new(item)
        # `obj.__dict__` ordering is observable (e.g. list(obj.__dict__)). When a
        # key is re-added after being deleted, CPython appends it at the end
        # rather than reusing its old slot. store_attr_mutations is an
        # insertion-ordered dict, so a plain re-store of an existing key would
        # keep the stale position; drop the deleted entry first so the new value
        # re-inserts at the end.
        if not isinstance(value, variables.DeletedVariable):
            existing = self.store_attr_mutations.get(item, {}).get(name)
            if isinstance(existing, variables.DeletedVariable):
                # store_attr always writes both maps together, so the
                # attr_mutation_kinds entry is guaranteed present here; use del
                # for both to surface any invariant violation.
                del self.store_attr_mutations[item][name]
                del self.attr_mutation_kinds[item][name]
        self.store_attr(item, name, value, AttrMutationKind.INSTANCE_DICT)

    def get_attr_mutation_kind(
        self, item: VariableTracker, name: str
    ) -> AttrMutationKind:
        if name not in self.store_attr_mutations.get(item, ()):
            return AttrMutationKind.GENERIC_SETATTR
        if name not in self.attr_mutation_kinds.get(item, ()):
            raise AssertionError(f"Missing attribute mutation kind for {item}.{name}")
        return self.attr_mutation_kinds[item][name]

    def load_attr(
        self,
        item: VariableTracker,
        name: str,
        deleted_ok: bool = False,
        check: bool = False,
    ) -> VariableTracker:
        if check:
            if not self.is_attribute_mutation(item):
                raise AssertionError(
                    f"Expected attribute mutation for {item} in load_attr"
                )
        result = self.store_attr_mutations[item][name]
        if not deleted_ok and isinstance(result, variables.DeletedVariable):
            unimplemented(
                gb_type="Attempted to read a deleted variable",
                context=f"item: {item}, name: {name}",
                explanation="",
                hints=[*graph_break_hints.USER_ERROR],
            )
        return result

    def store_cell(self, cellvar: VariableTracker, value: VariableTracker) -> None:
        if cellvar.is_immutable():
            unimplemented(
                gb_type="Write to immutable cell",
                context=f"cellvar: {cellvar}, value: {value}",
                explanation="Dynamo doesn't support writing to immutable/sourceless cell variables.",
                hints=[*graph_break_hints.DIFFICULT],
            )
        if not isinstance(cellvar, variables.CellVariable):
            raise AssertionError(
                f"Expected CellVariable, got {type(cellvar)} in store_cell"
            )
        if not isinstance(value, variables.VariableTracker):
            raise AssertionError(
                f"Expected VariableTracker, got {type(value)} in store_cell"
            )
        self.store_attr(cellvar, "cell_contents", value)

    def load_cell(self, cellvar: VariableTracker) -> VariableTracker:
        if not isinstance(cellvar, variables.CellVariable):
            raise AssertionError(
                f"Expected CellVariable, got {type(cellvar)} in load_cell"
            )
        # Track the cell_contents source during subgraph tracing so that
        # mutations (e.g. nonlocal counter = 3) are detected by the reuse
        # mechanism via set intersection with mutated_sources.
        output_graph = self.output_graph_weakref()
        if output_graph:
            cell_source = getattr(cellvar, "source", None)
            if cell_source is not None:
                output_graph.current_tx.output.current_tracer.traced_sources.add(
                    AttrSource(cell_source, "cell_contents")
                )
        if self.has_pending_mutation_of_attr(cellvar, "cell_contents"):
            return self.load_attr(cellvar, "cell_contents", check=False)
        if cellvar.pre_existing_contents:
            return cellvar.pre_existing_contents
        unimplemented(
            gb_type="Read uninitialized cell",
            context=str(cellvar),
            explanation="Attempted to read a cell variable that has not been populated yet.",
            hints=[*graph_break_hints.USER_ERROR],
        )

    def load_global(self, gvar: VariableTracker, name: str) -> VariableTracker:
        if not isinstance(gvar, variables.VariableTracker):
            raise AssertionError(
                f"Expected VariableTracker, got {type(gvar)} in load_global"
            )
        # This path serves the read out of side effects, bypassing
        # VariableBuilder, so record the source here the way load_cell does --
        # otherwise a subgraph reading a rebound global has no traced source to
        # intersect with mutated_sources and is wrongly considered reusable.
        output_graph = self.output_graph_weakref()
        if output_graph:
            output_graph.current_tx.output.current_tracer.traced_sources.add(
                GlobalSource(name)
            )
        return self.load_attr(gvar, name)

    def store_global(
        self, gvar: VariableTracker, name: str, value: VariableTracker
    ) -> None:
        if not isinstance(gvar, variables.VariableTracker):
            raise AssertionError(
                f"Expected VariableTracker for gvar, got {type(gvar)} in store_global"
            )
        if not isinstance(value, variables.VariableTracker):
            raise AssertionError(
                f"Expected VariableTracker for value, got {type(value)} in store_global"
            )
        # gvar is a per-global sentinel holder whose own source already names
        # the global, so store_attr's default AttrSource(item.source, name)
        # would name a nonexistent `G.G`. Record the source readers actually
        # use, so mutated_sources intersects with traced_sources.
        self.store_attr(gvar, name, value, mutated_source=GlobalSource(name))

    @staticmethod
    def cls_supports_mutation_side_effects(cls: type) -> bool:
        getattribute = inspect.getattr_static(cls, "__getattribute__", None)
        return getattribute in _MUTABLE_GETATTRIBUTES

    def is_attribute_mutation(self, item: VariableTracker) -> bool:
        return isinstance(item.mutation_type, AttributeMutation)

    def has_pending_mutation(self, item: VariableTracker) -> bool:
        return self.is_attribute_mutation(item) and bool(
            self.store_attr_mutations.get(item)
        )

    def check_slot_mutations(
        self, cls: type, names: set[str], *, write: bool = False
    ) -> None:
        for base, namespace in utils.iter_mro_static_dicts(cls):
            if base in self:
                changes = self.store_attr_mutations.get(self[base], {})
                for name in names & changes.keys():
                    if write and not isinstance(
                        changes[name], variables.MemberDescriptorVariable
                    ):
                        # A delete can uncover an inherited slot behind a plain attribute.
                        bindings = utils.iter_mro_static_attrs(cls, name)
                        if not any(
                            type(attr) is MemberDescriptorType for attr in bindings
                        ):
                            continue
                    unimplemented(
                        gb_type="Slot lookup after a class mutation",
                        context=f"slot={name}",
                        explanation="Dynamo cannot resolve a slot while its descriptor or lookup hook has a pending class write.",
                        hints=[
                            "Move the class write outside the compiled region.",
                            *graph_break_hints.SUPPORTABLE,
                        ],
                    )
            names.difference_update(namespace)
            if not names:
                break

    def has_pending_mutation_of_attr(
        self,
        item: VariableTracker,
        name: str,
        mutation_kinds: AttrMutationKind | tuple[AttrMutationKind, ...] | None = None,
    ) -> bool:
        if not (
            self.is_attribute_mutation(item)
            and name in self.store_attr_mutations.get(item, ())
        ):
            return False
        if mutation_kinds is None:
            return True
        mutation_kind = self.get_attr_mutation_kind(item, name)
        if isinstance(mutation_kinds, AttrMutationKind):
            return mutation_kind is mutation_kinds
        return mutation_kind in mutation_kinds

    def is_modified(self, item: VariableTracker) -> bool:
        if item.is_immutable():
            return False
        if isinstance(item.mutation_type, (AttributeMutationNew, ValueMutationNew)):
            return True

        # Either axis counts: a value-axis content mutation (is_modified on
        # ValueMutationExisting) or an attribute-axis store.
        modified = False
        if isinstance(item.mutation_type, ValueMutationExisting):
            modified = item.mutation_type.is_modified
        if self.is_attribute_mutation(item):
            modified = modified or item in self.store_attr_mutations
        return modified

    def _track_obj(
        self,
        item: object,
        variable: VariableTracker,
        mutation_type_cls: type = ValueMutationExisting,
    ) -> VariableTracker:
        """Start tracking an existing or new variable for mutation"""
        if id(item) in self.id_to_variable:
            raise AssertionError(
                f"{variable} is already tracked for mutation. This could be "
                "because you are not using VariableBuilder to construct "
                "the variable tracker. "
                f"Source of new object: {variable.source}. "
                f"Source of previously tracked object: {self.id_to_variable[id(item)].source}."
            )

        variable.mutation_type = mutation_type_cls()
        self.id_to_variable[id(item)] = variable
        self.keepalive.append(item)
        return variable

    track_mutable = _track_obj

    def track_object_existing(
        self,
        item: object,
        variable: VariableTracker,
        mutation_type_cls: type = AttributeMutationExisting,
    ) -> VariableTracker:
        # TODO: Modify this API so that we preserve type info of
        # variable
        return self._track_obj(
            item,
            variable,
            mutation_type_cls=mutation_type_cls,
        )

    def track_attribute_mutation_new(self, variable: VariableTracker) -> None:
        """Register a sourceless VT (e.g. a synthetic exception) as a new
        attribute-mutation object so its attribute mutations are codegen'd.
        Keyed by the VT's id since there is no backing Python object."""
        if id(variable) in self.id_to_variable:
            return
        variable.mutation_type = AttributeMutationNew()
        self.id_to_variable[id(variable)] = variable
        self.keepalive.append(variable)

    def track_object_new(
        self,
        cls_source: Source | None,
        user_cls: Any,
        variable_cls: Any,
        options: dict[str, Any],
    ) -> VariableTracker:
        obj = object_new(user_cls)
        variable = variable_cls(
            obj,
            mutation_type=AttributeMutationNew(cls_source),
            **options,
        )
        self.id_to_variable[id(obj)] = variable
        self.keepalive.append(obj)
        return variable

    def get_variable_cls(self, user_cls: type) -> type:
        from torch.overrides import TorchFunctionMode

        from .variables.ctx_manager import GenericContextWrappingVariable
        from .variables.torch_function import TorchFunctionModeVariable
        from .variables.user_defined import is_generic_ctx_manager_cls

        variable_cls: type[variables.UserDefinedObjectVariable] = (
            variables.UserDefinedObjectVariable
        )
        if torch._has_frozendict and issubclass(user_cls, torch._frozendict):
            variable_cls = variables.UserDefinedFrozenDictVariable
        elif issubclass(
            user_cls, TorchFunctionMode
        ) and TorchFunctionModeVariable.is_supported_torch_function_mode(user_cls):
            variable_cls = TorchFunctionModeVariable
        elif is_generic_ctx_manager_cls(user_cls):
            variable_cls = GenericContextWrappingVariable
        elif issubclass(user_cls, torch.nn.Module):
            variable_cls = variables.UnspecializedNNModuleVariable
        elif issubclass(user_cls, collections.defaultdict):
            variable_cls = variables.UserDefinedDefaultDictVariable
        elif issubclass(user_cls, collections.OrderedDict):
            # OrderedDict-backed store + move_to_end / popitem(last=).
            variable_cls = variables.UserDefinedOrderedDictVariable
        elif issubclass(user_cls, dict):
            variable_cls = variables.UserDefinedDictVariable
        elif issubclass(user_cls, frozenset):
            variable_cls = variables.UserDefinedFrozensetVariable
        elif issubclass(user_cls, set):
            variable_cls = variables.UserDefinedSetVariable
        elif issubclass(user_cls, tuple):
            if is_namedtuple_cls(user_cls):
                variable_cls = variables.UserDefinedTupleVariable.get_vt_cls(user_cls)
            else:
                variable_cls = variables.UserDefinedTupleVariable
        elif issubclass(user_cls, list):
            variable_cls = variables.UserDefinedListVariable
        elif issubclass(user_cls, collections.deque):
            variable_cls = variables.UserDefinedDequeVariable
        elif is_frozen_dataclass(user_cls):
            variable_cls = FrozenDataClassVariable
        elif issubclass(user_cls, BaseException):
            variable_cls = variables.UserDefinedExceptionObjectVariable
        elif issubclass(
            user_cls,
            variables.user_defined._CONSTANT_BASE_TYPES,
        ):
            variable_cls = variables.UserDefinedConstantVariable.cls_for(user_cls)
        elif variables.InspectVariable.is_matching_class(user_cls):
            variable_cls = variables.InspectVariable
        elif variables.SimpleNamespaceVariable.is_matching_cls(user_cls):
            variable_cls = variables.SimpleNamespaceVariable
        if not issubclass(variable_cls, variables.UserDefinedObjectVariable):
            raise AssertionError(
                f"Expected subclass of UserDefinedObjectVariable, got {variable_cls}"
            )
        return variable_cls

    def get_example_value(
        self,
        base_cls_vt: VariableTracker,
        cls_vt: VariableTracker,
        init_args: list[VariableTracker],
    ) -> Any:
        user_cls = cls_vt.value  # type: ignore[attr-defined]
        if issubclass(user_cls, torch.nn.Module):
            # TODO(anijain2305) - Is it possible to remove this specialization?
            obj = nn_module_new(user_cls)
        else:
            base_cls: Any
            if isinstance(base_cls_vt, variables.BuiltinVariable):
                base_cls = base_cls_vt.fn
            elif isinstance(base_cls_vt, variables.TypeVariable):
                base_cls = base_cls_vt._fn
            elif isinstance(base_cls_vt, variables.UserDefinedClassVariable):
                base_cls = base_cls_vt.value
            else:
                raise RuntimeError(f"Unexpected base_cls_vt {base_cls_vt}")

            if not variables.UserDefinedClassVariable.is_supported_new_method(
                base_cls.__new__
            ):
                raise AssertionError(f"Unsupported __new__ method for {base_cls}")
            if is_structseq_class(user_cls):
                # Structseq tp_new requires a sequence argument and rejects
                # tuple.__new__, so create a dummy with None placeholders.
                obj = user_cls([None] * user_cls.n_fields)
            elif init_args and issubclass(
                user_cls,
                variables.user_defined._CONSTANT_BASE_TYPES,
            ):
                example_args = [arg.as_python_constant() for arg in init_args]
                try:
                    obj = base_cls.__new__(  # pyrefly: ignore[bad-specialization]
                        user_cls, *example_args
                    )
                except Exception:
                    # __new__ can raise (e.g., exceeding int str digit limits).
                    # Fall back to creating without args — the example value is
                    # only used for tracing, not for correctness.
                    obj = base_cls.__new__(  # pyrefly: ignore[bad-specialization]
                        user_cls
                    )
            else:
                try:
                    obj = base_cls.__new__(user_cls)
                except TypeError as exc:
                    # Backstop for direct construction paths that bypass the
                    # UserDefinedClassVariable object.__new__ preflight.
                    unimplemented(
                        gb_type="Unsupported user-defined object construction during side-effect tracking",
                        context=f"class={user_cls}, base={base_cls}, error={exc}",
                        explanation=(
                            "Dynamo could not construct an example object for "
                            "side-effect replay using the class __new__ method."
                        ),
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
        return obj

    def track_new_user_defined_object(
        self,
        base_cls_vt: VariableTracker,
        cls_vt: VariableTracker,
        init_args: list[VariableTracker],
        *,
        tx: "InstructionTranslatorBase | None" = None,
    ) -> VariableTracker:
        """
        Creates a UserDefinedObjectVariable (or its subclass) variable tracker
        and mark it for attribute mutation tracking.

        Also records the variable trackers to call __new__ method on
        reconstruction. Roughly, the reconstruction looks like this
            base_cls_vt.__new__(user_cls, *init_args)
        """
        cls_source = cls_vt.source
        user_cls = cls_vt.value  # type: ignore[attr-defined]
        variable_cls = self.get_variable_cls(user_cls)
        obj = self.get_example_value(base_cls_vt, cls_vt, init_args)

        kwargs: dict[str, Any] = {}
        if tx is not None:
            kwargs["tx"] = tx
        variable = variable_cls(
            obj,
            cls_source=cls_vt.source,
            base_cls_vt=base_cls_vt,
            init_args=init_args,
            mutation_type=AttributeMutationNew(cls_source),
            **kwargs,
        )
        self.id_to_variable[id(obj)] = variable
        self.keepalive.append(obj)
        return variable

    def track_cell_new(
        self,
    ) -> VariableTracker:
        obj = object()
        variable = variables.CellVariable(
            mutation_type=AttributeMutationNew(),
        )
        self.id_to_variable[id(obj)] = variable
        self.keepalive.append(obj)
        return variable

    def track_cell_existing(
        self, source: Source | None, cell: CellType, contents: VariableTracker
    ) -> VariableTracker:
        variable = variables.CellVariable(
            # We don't support mutation to cell without source because we need
            # source to properly codegen the mutations.
            mutation_type=None if source is None else AttributeMutationExisting(),
            pre_existing_contents=contents,
            source=source,
        )
        self.id_to_variable[id(cell)] = variable
        self.keepalive.append(cell)
        return variable

    def track_global_existing(self, source: Source, item: object) -> VariableTracker:
        # Re-tracks are keyed by object identity and return the vt the first
        # call built; the source of a later call is not honored.
        if id(item) in self.id_to_variable:
            return self.id_to_variable[id(item)]
        variable = variables.NewGlobalVariable.create(source)
        self.id_to_variable[id(item)] = variable
        self.keepalive.append(item)
        return variable

    def track_save_for_backward(
        self, ctx: VariableTracker, args: list[VariableTracker]
    ) -> None:
        if not isinstance(ctx, variables.AutogradFunctionContextVariable):
            raise AssertionError(
                f"Expected AutogradFunctionContextVariable, got {type(ctx)}"
            )
        self.save_for_backward.append((ctx, args))

    def track_runahead_tensor_and_symvar_side_effects(
        self, other: "SideEffects"
    ) -> None:
        # In higher order ops we want to keep track of tensors seen in the
        # speculate_subgraph so that we don't lift them again as a new input in
        # other speculate_subgraph or in the root tracer.
        for other_item in other.keepalive:
            other_id = id(other_item)
            other_variable = other.id_to_variable[other_id]
            if other_id not in self.id_to_variable and isinstance(
                other_variable, (variables.TensorVariable, variables.SymNodeVariable)
            ):
                self.track_object_existing(other_item, other_variable)

    def prune_dead_object_new(self, tx: "InstructionTranslatorBase") -> None:
        # Avoid VT cycles from e.g., recursive function.
        visited: set[VariableTracker] = set()
        live_new_objects: set[VariableTracker] = set()
        # Writes to a new object remain observable through its assigned __dict__.
        namespace_owners: dict[VariableTracker, list[VariableTracker]] = {}
        for owner, attrs in self.store_attr_mutations.items():
            if (
                isinstance(owner.mutation_type, AttributeMutationNew)
                and len(attrs) > 1
                and "__dict__" in attrs
            ):
                namespace_owners.setdefault(attrs["__dict__"].unwrap(), []).append(
                    owner
                )

        def visit(var: VariableTracker) -> None:
            if var in visited:
                return
            visited.add(var)
            if var in namespace_owners:
                VariableTracker.visit(visit, namespace_owners[var])  # noqa: F821
            # Object may have been mutated, store this mutation.
            if isinstance(var.mutation_type, AttributeMutationNew):
                live_new_objects.add(var)
            # It's possible that we have mutated the value of this variable
            # to be another one. The new value is in store_attr_mutations.
            # Also recurse through the new value to detect alive AttributeMutationNew.
            if var in self.store_attr_mutations:
                VariableTracker.visit(
                    visit,  # noqa: F821
                    self.store_attr_mutations[var],
                )

        def is_live(var: VariableTracker) -> bool:
            if isinstance(var.mutation_type, AttributeMutationNew):
                return var in live_new_objects
            return True

        pre_existing_vars = [
            var
            for var in self.id_to_variable.values()
            if not isinstance(var.mutation_type, AttributeMutationNew)
        ]

        # The only live side effects come from returns (tx.stack), any intermediates
        # during a graph break (tx.symbolic_locals), and mutation on pre-existing variables.
        # Recursively visit Variables and see if any of them have been mutated.
        init_live_vars = []
        # gather stack/symbolic_locals for all tx's up the chain
        cur_tx: InstructionTranslatorBase | None = tx
        while cur_tx is not None:
            init_live_vars.extend([cur_tx.stack, cur_tx.symbolic_locals])
            if cur_tx.parent is not None:
                # for non-root tx'es, also keep the cells/freevars alive so they get codegen'd properly
                # TODO see if we could prune dead cells - cell pruning information needs to be forwarded
                # to the resume function creation as well.
                if cur_tx.post_prune_cell_and_freevars is None:
                    raise AssertionError(
                        "post_prune_cell_and_freevars is None for non-root tx"
                    )
                init_live_vars.append(cur_tx.post_prune_cell_and_freevars)
            cur_tx = cur_tx.parent

        # Generators tracked for close-on-exit have their close() called in
        # compile_subgraph after pruning.
        gen_reachable_new: set[VariableTracker] = set()

        def visit_gen(var: VariableTracker) -> None:
            if isinstance(var.mutation_type, AttributeMutationNew):
                gen_reachable_new.add(var)

        # Pass side_effects so the walk follows store_attr_mutations, and share
        # one cache across all generators to dedup shared subiterators.
        gen_visit_cache: dict[int, Any] = {}
        for gen in tx.output.local_generators:
            gen_tracer = gen.inline_tracer
            VariableTracker.visit(
                visit_gen,
                [gen_tracer.stack, gen_tracer.symbolic_locals],
                gen_visit_cache,
                self,
            )

        VariableTracker.visit(
            visit,
            # TODO track from all possible sources.
            init_live_vars
            + [
                pre_existing_vars,
                tx.output.backward_state,
                self.tensor_hooks,
            ],
        )
        # Manually release the self-referential function, which indirectly
        # captures certain `VariableTracker` and affects parts of PT test/logic
        # that are sensitive to when certain objects get released.
        del visit

        # NB: cell variable handling is tricky.
        # cell variables must stay alive if any NestedUserFunctionVariable
        # are live. "visit"-ing the NestedUserFunctionVariable visits
        # the .closures field, from which we will see if we need to keep
        # any mutations to cell variables alive.

        self.id_to_variable = {
            k: v for k, v in self.id_to_variable.items() if is_live(v)
        }
        self.store_attr_mutations = {
            k: v
            for k, v in self.store_attr_mutations.items()
            if is_live(k) or k in gen_reachable_new
        }
        self.attr_mutation_kinds = {
            k: v
            for k, v in self.attr_mutation_kinds.items()
            if is_live(k) or k in gen_reachable_new
        }

    def track_raw_ordered_write(
        self, tx: "InstructionTranslatorBase", var: "variables.OrderedDictVariable"
    ) -> None:
        if tx.output.current_tracer is not tx.output.root_tracer:
            _RawOrderedDictWrite.refuse("raw write in a nested graph")
        if self.raw_ordered_write is not None:
            if self.raw_ordered_write.mapping is not var:
                _RawOrderedDictWrite.refuse("raw writes to multiple mappings")
            return
        previous_call = _RawOrderedDictWrite.last_call(tx.output.graph)
        if previous_call is not None and any(
            isinstance(
                v.mutation_type, (ValueMutationExisting, AttributeMutationExisting)
            )
            for v in self._get_modified_vars()
        ):
            _RawOrderedDictWrite.refuse(
                "external mutations before a tensor operation and a raw write"
            )
        self.raw_ordered_write = _RawOrderedDictWrite(
            var, previous_call, len(tx.output.root_tracer._used_names)
        )

    def mutation(
        self,
        var: VariableTracker,
        *,
        dict_contents: bool = True,
        ordered_deletion: VariableTracker | None = None,
    ) -> None:
        if var in self.ignore_mutation_on_these_variables:
            return

        if type(var) is variables.ConstDictVariable and var.split_copy is not None:
            var.split_copy = (var.split_copy[0], True)

        if self.raw_ordered_write is not None:
            output = self.output_graph_weakref()
            # Names are monotonic, including nodes that graph cleanup later removes.
            # A new placeholder conservatively marks a mixed sequence as well.
            if (
                output is not None
                and len(output.root_tracer._used_names)
                != self.raw_ordered_write.node_count
            ):
                self.raw_ordered_write.refuse(
                    "mutation after a raw write and a graph node"
                )
        self.check_allowed_side_effect(var)
        # Capture user stack for this mutation
        self._capture_user_stack(var)

        if ordered_deletion is not None and (
            var in self.ordered_deletions or not self.is_modified(var)
        ):
            self.ordered_deletions.setdefault(var, []).append(ordered_deletion)
        elif self.ordered_deletions:
            self.ordered_deletions.pop(var, None)
        if isinstance(var.mutation_type, ValueMutationExisting):
            var.mutation_type.is_modified = True
        if var.source is not None:
            self.mutated_sources.add(var.source)
            if dict_contents and isinstance(var, variables.ConstDictVariable):
                self.mutated_dict_sources.add(var.source)

    def _get_modified_vars(self) -> list[VariableTracker]:
        return [var for var in self.id_to_variable.values() if self.is_modified(var)]

    def codegen_save_tempvars(self, cg: PyCodegen) -> None:
        # We must codegen modified VT to their source by default, so that
        # mutation and aliasing are properly accounted for.
        #
        # Since newly constructed objects don't have a source, we manually
        # codegen their construction and store them to a newly assigned local
        # source. Note that `ValueMutationNew` isn't tracked by SideEffects.
        for var in self._get_modified_vars():
            if not isinstance(var.mutation_type, AttributeMutationNew):
                if var.source is None:
                    raise AssertionError(
                        f"Expected source for modified var {var} "
                        "with non-new mutation type"
                    )
                continue

            # Namedtuples/structseqs with no pending mutations should skip
            # codegen_save_tempvars so that restore_stack handles them. In
            # export, restore_stack uses value_from_source=False which makes
            # child tensors become graph outputs. If we processed them here,
            # add_cache would assign a TempLocalSource and restore_stack would
            # load from cache with value_from_source=True, hiding the tensors
            # from export.
            if isinstance(
                var,
                (variables.NamedTupleVariable, variables.StructSequenceVariable),
            ) and not self.has_pending_mutation(var):
                continue

            # Sourceless enum members registered with AttributeMutationNew
            # don't need __new__-based tempvar reconstruction -- they are
            # reconstructible as constants.
            if (
                var.is_python_constant()
                and isinstance(var.mutation_type, AttributeMutationNew)
                and isinstance(var, variables.UserDefinedObjectVariable)
                and (
                    isinstance(
                        var.value,
                        (
                            enum.Enum,
                            torch.DispatchKey,
                            torch._C._functorch.TransformType,
                        ),
                    )
                    or is_pybind11_enum_member(var.value)
                )
            ):
                continue

            if isinstance(var, variables.CellVariable):
                # Cells created in the root frame are created either by
                # `MAKE_CELL` or by them being in `co_cellvars`, so we only emit
                # `make_cell` for the non-root-frame cells here.
                # TODO generalize this so we never need to call `make_cell`.
                if var.local_name is None:
                    cg.add_push_null(
                        lambda: cg.load_import_from(utils.__name__, "make_cell")
                    )
                    cg.extend_output(create_call_function(0, False))
                    cg.add_cache(var)
                    var.source = TempLocalSource(cg.tempvars[var])  # type: ignore[attr-defined]
                elif var.source is None:
                    var.source = LocalCellSource(var.local_name)
            elif var.is_tensor():
                # NOTE: for historical reasons we never assigned local sources
                # to newly constructed tensor object, so we keep it that way.
                # They are always loaded from output of the fx graph, so one can
                # think of it as having a "OutputGraphSource" for codegen
                # purposes.
                #
                # However, tensor subclass objects are different, because the
                # reconstruction logic in `PyCodegen` loads the data tensor from
                # graph output and then calls `as_subclass`, meaning we must
                # assign a source to it to ensure we only reconstruct one
                # subclass instance.
                if isinstance(
                    var, variables.torch_function.TensorWithTFOverrideVariable
                ):
                    # Don't codegen from temp source assigned from the 1st pass.
                    cg(var, allow_cache=False)
                    cg.add_cache(var)
                    # `add_cache` generates STORE and consumes TOS, but we never
                    # cleared it. TODO move this call into `add_cache`
                    cg.clear_tos()
                    var.source = TempLocalSource(cg.tempvars[var])
            elif isinstance(var, variables.AutogradFunctionContextVariable):
                unimplemented(
                    gb_type="AutogradFunctionContextVariable escaped Dynamo-traced region",
                    context="",
                    explanation="We cannot reconstruct a torch.autograd.Function's context object.",
                    hints=[],
                )
            elif isinstance(var, variables.ExceptionVariable):
                # Exceptions cannot be built via object.__new__ (CPython rejects
                # it), so reconstruct() constructs by calling the type. Cache
                # the result so later references load the single instance; any
                # __dict__ attributes replay in codegen_update_mutated.
                var.reconstruct(cg)
                cg.add_cache(var)
                var.source = TempLocalSource(cg.tempvars[var])
            else:
                # Reconstruct the bytecode for
                # base_cls.__new__(user_cls, *args)
                if isinstance(var, variables.UserDefinedObjectVariable):
                    if isinstance(var, variables.UserDefinedFrozenDictVariable):
                        var.check_reconstruction()

                    def load_new_method() -> None:
                        # pyrefly: ignore [missing-attribute]
                        if var.base_cls_vt is None:
                            raise AssertionError(
                                "base_cls_vt is None in load_new_method"
                            )
                        cg(var.base_cls_vt)  # type: ignore[attr-defined]
                        cg.extend_output([cg.create_load_attr("__new__")])

                    cg.add_push_null(load_new_method)
                else:
                    cg.add_push_null(
                        lambda: cg.load_import_from(utils.__name__, "object_new")
                    )
                if var.mutation_type.cls_source is None:
                    if type(var) is variables.OrderedDictVariable:
                        var.unsupported_instance_state(
                            "OrderedDict reconstruction",
                            "the locally created instance has no class source",
                            hint="Return the entries and attributes and construct the OrderedDict outside the compiled region.",
                        )
                    unimplemented(
                        gb_type="Reconstruct user defined class without a source",
                        context=f"Class: {var.python_type().__name__}",
                        explanation=(
                            f"Cannot reconstruct an instance of {var.python_type().__name__} "
                            "that escapes the compiled region. This happens when the class is "
                            "defined dynamically (e.g., inside the compiled function) and the "
                            "class object itself has no source that can be reconstructed. "
                            "To fix this, move the class definition outside the compiled function "
                            "or prevent the object from escaping the compiled region."
                        ),
                        hints=[*graph_break_hints.SUPPORTABLE],
                    )
                cg(var.mutation_type.cls_source)

                # Generate the args to the __new__ method
                for arg in var.init_args:  # type: ignore[attr-defined]
                    cg(arg)

                # Call the __new__ method
                cg.extend_output(create_call_function(1 + len(var.init_args), False))  # type: ignore[attr-defined]

                cg.add_cache(var)
                var.source = TempLocalSource(cg.tempvars[var])

                # For frozen dataclasses, we must emit object.__setattr__
                # immediately after __new__ — before any other code can
                # access the object.  The suffix-based codegen in
                # codegen_update_mutated runs too late: if intervening code
                # calls __repr__ (e.g. f-strings), the attributes won't be
                # set yet.
                if (
                    isinstance(var, variables.FrozenDataClassVariable)
                    and var in self.store_attr_mutations
                ):
                    for name, value in self.store_attr_mutations[var].items():
                        cg.load_import_from("builtins", "object")
                        cg.load_method("__setattr__")
                        cg(var.source)
                        cg(variables.ConstantVariable.create(name))
                        cg(value)
                        cg.extend_output(
                            [*create_call_method(3), create_instruction("POP_TOP")]
                        )

        for ctx, args in self.save_for_backward:
            cg(ctx.source)
            cg.load_method("save_for_backward")
            for arg in args:
                cg(arg)
            cg.extend_output(
                [
                    *create_call_method(len(args)),
                    create_instruction("POP_TOP"),
                ]
            )

    def register_hook(
        self,
        tensor: "variables.TensorVariable",
        hook: VariableTracker,
        handle: "variables.RemovableHandleVariable",
        name: str,
    ) -> None:
        if not tensor.is_tensor():
            raise AssertionError(
                f"Expected tensor variable, got {type(tensor)} in register_hook"
            )
        if not isinstance(hook, variables.VariableTracker):
            raise AssertionError(f"Expected VariableTracker for hook, got {type(hook)}")
        if not isinstance(handle, variables.RemovableHandleVariable):
            raise AssertionError(
                f"Expected RemovableHandleVariable, got {type(handle)}"
            )
        if not handle.is_mutable():
            raise AssertionError("handle must be mutable in register_hook")
        if not hasattr(torch.Tensor, name):
            raise AssertionError(f"torch.Tensor has no attribute '{name}'")
        idx = len(self.tensor_hooks.keys())
        # duplicate index possible because of self.remove_hook()
        while idx in self.tensor_hooks:
            idx += 1
        self.tensor_hooks[idx] = (tensor, hook, handle, name)
        if handle.idx:
            raise AssertionError(f"handle.idx should be falsy, got {handle.idx}")
        handle.idx = idx

    def remove_hook(self, idx: int) -> None:
        del self.tensor_hooks[idx]

    def codegen_hooks(self, cg: PyCodegen) -> None:
        for (
            tensor,
            hook,
            handle,
            name,
        ) in self.tensor_hooks.values():
            # Note: [On tensor.register_hook]
            #
            # register_hook on a tensor, AKA backward hooks, have slightly nuanced differences in how they are implemented
            # when it comes to hooks on objects with sources (inputs, params) vs objects without sources (intermediaries).
            #
            # For tensors with a source, we bypass direct inclusion of register_hook calls in the graph.
            # Instead, these are tracked and stashed as a global variable, enabling their association with tensors in
            # the residuals. During dynamo's frame creation, these hooks are invoked seamlessly on known reconstructible/fetch-able
            # tensors. Because a source indicates knowledge of this object outside the torch compile region, and
            # because we are running residuals firmly before .backward() can be run, it is sound to invoke
            # `register_hook` on a known tensor.
            #
            # For tensors without a source, we support a limited subset of hooks. Global functions only, and
            # compiled_autograd must be enabled or we will graph break.
            #
            # Handling the Handle: When a user retains the register_hook result in a handle, we intercept the
            # STORE_FAST operation to record the user-designated local variable name. This ensures the reconstructed
            # bytecode retains this name. If no handle is defined, we simply pop the generated value to keep the
            # stack intact.
            #
            # Dynamo Tensor Hooks Workflow:
            # - Functions passed to register_hook are lifted globally.
            # - For tensors with sources:
            #   - In the "side_effects" phase of codegen, we iterate over tensors with hooks to:
            #     - Generate the tensor.
            #     - Issue a register_hook call on the tensor, linking to the globally stored function.
            #     - Incorporate a handle if one was established in the eager phase.
            #  - For tensors without sources:
            #    - We don't generate any instructions for registering a hook.
            #    - Handles from intermediary hooks are NYI.
            #    - We produce a call function that utilizes the trace_wrapped higher order op, closing over it.
            #    - We then manually insert the call function above into the graph.
            # - The handle's exact user-specified name, "user_code_variable_name", is discerned and associated during STORE_FAST.
            if not tensor.source:
                raise AssertionError(
                    "Hooks on non input tensors NYI - should not get here"
                )

            def gen_fn() -> None:
                cg(tensor)
                cg.extend_output([cg.create_load_attr(name)])

            cg.add_push_null(gen_fn)
            cg(hook)
            cg.extend_output(create_call_function(1, False))

            # Adding the handle to the cache means RemovableHandleVariable().reconstruct() will
            # be associated with the return value of register_hook().  This consumes the top of stack.
            cg.add_cache(handle)

    def get_ca_final_callbacks_var(self) -> "variables.ListVariable":
        from .variables.base import ValueMutationNew

        if self.ca_final_callbacks_var is None:
            self.ca_final_callbacks_var = variables.ListVariable(
                [], mutation_type=ValueMutationNew()
            )

        return self.ca_final_callbacks_var

    def _format_side_effect_message(self, var: VariableTracker) -> str:
        """Format a side effect log message with user stack."""
        if config.side_effect_replay_policy == "silent":
            raise AssertionError(
                "_format_side_effect_message should not be called "
                "when side_effect_replay_policy is 'silent'"
            )
        locations = self.mutation_user_stacks.get(var, [])
        description = f"Mutating object of type {var.python_type_name()}"
        source_info = " (no source)"
        if var.source is not None:
            if isinstance(var.source, TempLocalSource):
                source_info = " (source: created in torch.compile region)"
            elif isinstance(var, variables.CellVariable) and var.local_name is not None:
                source_info = f" (source: {var.local_name})"
            elif isinstance(
                var, variables.torch_function.TorchFunctionModeStackVariable
            ):
                source_info = " (source: torch function mode stack mutation)"
            else:
                # NOTE: NotImplementedError from var.source.name is a bug and must be fixed!
                source_info = f" (source name: {var.source.name})"

        if locations:
            # Format and dedupe stacks using tuple representation for efficiency
            seen = set()
            unique_formatted_stacks: list[str] = []
            stack_above_dynamo = collapse_resume_frames(get_stack_above_dynamo())
            for stack in locations:
                # Use tuple of frame info for fast deduplication
                # Include position info (colno, end_lineno, end_colno) to distinguish
                # multiple mutations on the same line (when available in Python 3.11+)
                stack_tuple = tuple(
                    (
                        f.filename,
                        f.lineno,
                        f.name,
                        f.line,
                        getattr(f, "colno", None),
                        getattr(f, "end_lineno", None),
                        getattr(f, "end_colno", None),
                    )
                    for f in stack
                )
                if stack_tuple not in seen:
                    seen.add(stack_tuple)
                    stack_augmented = collapse_resume_frames(stack_above_dynamo + stack)
                    unique_formatted_stacks.append(
                        "".join(traceback.format_list(stack_augmented))
                    )
            formatted_lines: str = "\n********\n\n".join(unique_formatted_stacks)
            log_str = f"{description}{source_info}\n\n{textwrap.indent(formatted_lines, '    ')}"
        else:
            log_str = (
                f"{description}{source_info} (unable to find user stacks for mutations)"
            )

        return log_str

    def _emit_side_effect_messages(self, side_effect_messages: list[str]) -> None:
        if not side_effect_messages:
            return

        for msg in side_effect_messages:
            side_effects_log.debug(msg)

        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "dynamo_side_effects",
                "encoding": "string",
            },
            payload_fn=lambda: "\n\n========================================\n\n".join(
                side_effect_messages
            ),
        )

    def _replay_before_graph(
        self,
        cg: PyCodegen,
        modified: list[VariableTracker],
        write: _RawOrderedDictWrite,
    ) -> bool:
        raw = write.mapping
        # A later tensor operation can raise even when fake propagation succeeded.
        last_call = write.last_call(cg.tx.output.graph)
        if last_call is write.previous_call:
            return False
        if (
            write.previous_call is not None
            or cg.tx.export
            or raw.key_deletions
            or self.store_attr_mutations
            or self.tensor_hooks
            or self.save_for_backward
            or cg.tx.debug_locals
        ):
            write.refuse("raw write interleaved with graph operations or other effects")
        # Reconstruct all operands before mutating either container. Atomic values cannot
        # run finalizers when the raw write and a preceding list mutation are applied.
        overwritten: set[Source] = set()
        for key, value in dict.items(raw.items):
            old = raw.original_items.get(key.vt)
            if not raw.is_new_item(old, value):
                continue
            write.guard_value(key.vt)
            write.guard_value(value)
            if old is not None:
                write.guard_value(old)
                if old.source:
                    overwritten.add(old.source)
        for var in modified:
            # New tensors without attribute writes have no mutation bytecode to replay.
            if var is raw or (
                type(var) is variables.TensorVariable
                and isinstance(var.mutation_type, AttributeMutationNew)
            ):
                continue
            if type(var) is not variables.ListVariable or not isinstance(
                var.source, LocalSource
            ):
                write.refuse("mutation of another external object")
            original = cg.tx.output.resolve_source_value(var.source)
            if type(original) is not list:
                write.refuse("replaying a list subclass mutation")
            for i, item in enumerate(original):
                if not any(type(item) is cls for cls in _ATOMIC_DICT_TYPES):
                    write.refuse("a list mutation may run a finalizer")
                install_guard(
                    GetItemSource(var.source, i).make_guard(GuardBuilder.TYPE_MATCH)
                )
            for item in var.items:
                write.guard_value(item)
            overwritten.add(var.source)
        # A returned value or graph input can still read storage from before the raw write.
        if any(
            is_from_source(source, old)
            for source in (*cg.uses, *(arg.source for arg in cg.tx.output.graphargs))
            if isinstance(source, Source)
            for old in overwritten
        ):
            write.refuse("retained source reads pre-mutation storage")
        return True

    def codegen_update_mutated(
        self, cg: PyCodegen, log_side_effects: bool = False
    ) -> None:
        modified = self._get_modified_vars()
        before_graph = self.raw_ordered_write is not None and self._replay_before_graph(
            cg, modified, self.raw_ordered_write
        )
        if before_graph:
            cg = PyCodegen(cg.tx)
        side_effect_messages: list[str] = []

        # NOTE: should only be called once per VT - only if a side effect actually gets codegen'd!
        def _maybe_log_side_effect(var: VariableTracker) -> None:
            nonlocal logged
            if log_side_effects and self._capture_user_stacks and not logged:
                logged = True
                msg = self._format_side_effect_message(var)
                side_effect_messages.append(msg)

        suffixes: list[list[Instruction]] = []
        for var in modified:
            logged = False
            # When replay_side_effects=False, only update variables with TempLocalSource
            if not config.replay_side_effects and not isinstance(
                var.source, TempLocalSource
            ):
                continue

            ctx = SideEffectReplayContext(
                side_effects=self,
                codegen=cg,
                var=var,
                suffixes=suffixes,
                log=_maybe_log_side_effect,
            )
            handler = _side_effect_replay_registry.lookup_handler(ctx)
            if handler is None:
                raise AssertionError(type(var))
            handler.codegen(ctx)

        # do all the actual mutations at the very end to handle dependencies
        for suffix in reversed(suffixes):
            cg.extend_output(suffix)

        if before_graph and log_side_effects:
            cg.tx.output.add_output_instructions(cg.get_instructions())

        # Send batched structured trace for all side effects in this compilation
        if log_side_effects and side_effect_messages:
            self._emit_side_effect_messages(side_effect_messages)

    def log_side_effects_summary(self) -> None:
        if not self._capture_user_stacks:
            return
        if not side_effects_log.isEnabledFor(logging.DEBUG):
            return
        for var in self._get_modified_vars():
            msg = self._format_side_effect_message(var)
            side_effects_log.debug(msg)

    def is_empty(self) -> bool:
        return not (
            any(map(self.is_modified, self.id_to_variable.values()))
            or self.tensor_hooks
            or self.save_for_backward
            or self.tensor_hooks
        )

    def clear(self) -> None:
        self.keepalive.clear()
        self.id_to_variable.clear()
        self.ordered_deletions.clear()


@register_side_effect_replay_handler(
    name="list_mutation",
    matcher=lambda ctx: isinstance(ctx.var, variables.ListVariable)
    and not isinstance(ctx.var, variables.UserDefinedObjectVariable),
    priority=90,
)
def _codegen_list_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.ListVariable):
        raise AssertionError(type(var))
    # old[:] = new
    cg(var, allow_cache=False)  # Don't codegen via source
    cg(var.source)  # type: ignore[attr-defined]
    cg.extend_output(
        [
            cg.create_load_const(None),
            cg.create_load_const(None),
            create_instruction("BUILD_SLICE", arg=2),
        ]
    )
    ctx.suffixes.append([create_instruction("STORE_SUBSCR")])
    ctx.log(var)


@register_side_effect_replay_handler(
    name="bytearray_mutation",
    matcher=lambda ctx: isinstance(ctx.var, variables.ByteArrayVariable),
    priority=85,
)
def _codegen_bytearray_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.ByteArrayVariable):
        raise AssertionError(type(var))
    # old[:] = new  (same pattern as list_mutation)
    cg(var, allow_cache=False)
    cg(var.source)  # type: ignore[attr-defined]
    cg.extend_output(
        [
            cg.create_load_const(None),
            cg.create_load_const(None),
            create_instruction("BUILD_SLICE", arg=2),
        ]
    )
    ctx.suffixes.append([create_instruction("STORE_SUBSCR")])
    ctx.log(var)


@register_side_effect_replay_handler(
    name="deque_mutation",
    matcher=lambda ctx: isinstance(ctx.var, variables.lists.DequeVariable)
    and not isinstance(ctx.var, variables.UserDefinedObjectVariable),
    priority=80,
)
def _codegen_deque_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.lists.DequeVariable):
        raise AssertionError(type(var))
    # Replay the final contents and maxlen, including changes from `deque.__init__`.
    cg(var.source)
    cg.load_method("__init__")
    cg(var, allow_cache=False)  # Don't codegen via source
    cg(var.maxlen)
    ctx.suffixes.append(
        [
            *create_call_method(2),
            create_instruction("POP_TOP"),
        ]
    )
    ctx.log(var)


@register_side_effect_replay_handler(
    name="const_dict_or_set_mutation",
    matcher=lambda ctx: isinstance(
        ctx.var,
        (
            variables.ConstDictVariable,
            variables.SetVariable,
            variables.OrderedSetVariable,
        ),
    )
    # A UserDefined dict/set (is-a ConstDictVariable/SetVariable under MI) has
    # both a content and an attribute compartment; it is replayed by the
    # composite attribute handler instead.
    and not isinstance(
        ctx.var,
        (
            variables.UserDefinedDictVariable,
            variables.UserDefinedSetVariable,
            # defaultdict has a settable member (default_factory) alongside its
            # contents, so it needs the composite handler.
            variables.DefaultDictVariable,
        ),
    ),
    priority=70,
)
def _codegen_const_dict_or_set_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(
        var,
        (
            variables.ConstDictVariable,
            variables.SetVariable,
            variables.OrderedSetVariable,
        ),
    ):
        raise AssertionError(type(var))
    # Reconstruct works as follow:
    # (1) Skip codegen if there are no new items
    # (2) codegen(...) each pair of key/value
    # (3) create a new dictionary with the pairs of key/values above
    # (4) clear the original dictionary
    #   + only if a key was removed from the input dict
    # (5) update the original dictionary with the dict created in (2)
    if var.has_new_items():
        if isinstance(var, variables.OrderedDictVariable):
            _codegen_ordered_dict_mutation(ctx)
            return
        clear = var.should_reconstruct_all
        if (
            clear
            and type(var) is variables.ConstDictVariable
            and not var.key_deletions
            and not any(op == "clear" for op, _, _ in var.storage_edits or ())
            and all(_is_atomic_dict_value(k.vt) for k in var.items)
        ):
            # Updating in place preserves an instance dictionary's shared key table.
            clear = False

        if (
            clear
            and type(var) is variables.ConstDictVariable
            and var.storage_edits
            and all(_is_atomic_dict_value(key) for key in var.original_items)
            and all(
                key is None or _is_atomic_dict_value(key)
                for _, key, _ in var.storage_edits
            )
        ):
            # Preserve shared keys and the values visible to finalizers during replay.
            var.install_dict_order_guard(cg.tx)
            for operation, key, value in reversed(var.storage_edits):
                if key is None:
                    cg(var.source)
                    cg.load_method(operation)
                    ctx.suffixes.append(
                        [*create_call_method(0), create_instruction("POP_TOP")]
                    )
                else:
                    if value is not None:
                        cg(value)
                    cg(var.source)
                    cg(key)
                    opcode = "STORE_SUBSCR" if value is not None else "DELETE_SUBSCR"
                    ctx.suffixes.append([create_instruction(opcode)])
            ctx.log(var)
            return

        cg(var.source)  # type: ignore[attr-defined]
        cg.load_method("update")
        if (
            type(var) is variables.SetVariable
            and var.source is not None
            and var.insertion_history is not None
            and not var.dict_seed_size
            and len(var.items) == len(var.original_items) + len(var.insertion_history)
            and all(_is_atomic_dict_value(key.vt) for key in var.items)
        ):
            # A bulk set update can resize the table even when most keys already exist.
            cg(variables.TupleVariable([key.vt for key in var.insertion_history]))
            clear = False
        else:
            cg(var, allow_cache=False)  # Don't codegen via source
        ctx.suffixes.append([*create_call_method(1), create_instruction("POP_TOP")])
        if clear:
            cg(var.source)  # type: ignore[attr-defined]
            cg.load_method("clear")
            ctx.suffixes.append(
                [
                    *create_call_method(0),  # clear
                    create_instruction("POP_TOP"),
                ]
            )
        ctx.log(var)


@register_side_effect_replay_handler(
    name="torch_function_mode_stack_mutation",
    matcher=lambda ctx: isinstance(
        ctx.var, variables.torch_function.TorchFunctionModeStackVariable
    ),
    priority=60,
)
def _codegen_torch_function_mode_stack_mutation(
    ctx: SideEffectReplayContext,
) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.torch_function.TorchFunctionModeStackVariable):
        raise AssertionError(type(var))
    cg.add_push_null(
        lambda: cg.load_import_from(utils.__name__, "set_torch_function_mode_stack")
    )

    cg.foreach(var.symbolic_stack)
    cg.append_output(create_instruction("BUILD_LIST", arg=len(var.symbolic_stack)))
    cg.call_function(1, False)
    cg.append_output(create_instruction("POP_TOP"))
    ctx.log(var)


@register_side_effect_replay_handler(
    name="cell_mutation",
    matcher=lambda ctx: isinstance(ctx.var, variables.CellVariable)
    and ctx.var.local_name is not None,
    priority=50,
)
def _codegen_cell_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.CellVariable):
        raise AssertionError(type(var))
    if var.local_name is None:
        raise AssertionError("cell mutation local name must be set")
    # Emit more readable and performant bytecode.
    # TODO generalize this for cells created during inlining.
    if var in ctx.side_effects.store_attr_mutations:
        contents_var = ctx.side_effects.load_attr(var, "cell_contents", deleted_ok=True)
        if isinstance(contents_var, variables.DeletedVariable):
            # DELETE_DEREF on an already-empty cell raises NameError, and the
            # real cell may be empty at replay time (e.g. a fresh MAKE_CELL
            # cell whose store happened only in the traced region), so store a
            # dummy value first to make the delete unconditional.
            ctx.suffixes.append(
                [
                    create_instruction("LOAD_CONST", argval=None),
                    cg.create_store_deref(var.local_name),
                    create_instruction("DELETE_DEREF", argval=var.local_name),
                ]
            )
        else:
            cg(contents_var)
            ctx.suffixes.append([cg.create_store_deref(var.local_name)])
        ctx.log(var)


def _codegen_ordered_dict_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.OrderedDictVariable):
        raise AssertionError(type(var))
    if deletions := ctx.side_effects.ordered_deletions.get(var):
        var.install_dict_keys_match_guard()
        for key in reversed(deletions):
            cg(var.source)
            cg(key)
            ctx.suffixes.append([create_instruction("DELETE_SUBSCR")])
        ctx.log(var)
        return
    if (
        len(var.original_items) == 1
        and not var.items
        and var.storage_edits
        and len(var.storage_edits) == 1
        and var.storage_edits[0][0] == "delete"
    ):
        # popitem uses the stored hash. The sole key cannot collide with another
        # entry, so replay does not repeat the traced hash or equality callbacks.
        var.install_dict_order_guard(cg.tx)
        cg.load_import_from("collections", "OrderedDict")
        cg.load_method("popitem")
        cg(var.source)
        ctx.suffixes.append([*create_call_method(1), create_instruction("POP_TOP")])
        ctx.log(var)
        return
    rebuild = var.should_reconstruct_all
    existing = isinstance(
        var.mutation_type, (ValueMutationExisting, AttributeMutationExisting)
    )
    clears_input = bool(var.storage_edits and var.storage_edits[0][0] == "clear")
    if rebuild and existing and var.source and not clears_input:
        # Even an empty result must not discard untracked input keys during replay.
        var.install_dict_keys_match_guard()
        if var.items:
            cg.tx.output.guard_on_key_order.add(var.source)
            install_guard(var.make_guard(GuardBuilder.ORDERED_DICT_KEYS_MATCH))
    constant = variables.ConstantVariable
    updates: list[tuple[VariableTracker, VariableTracker]] = []
    for key, value in dict.items(var.items):
        key_vt = key.vt
        if not rebuild:
            original_value = var.original_items.get(key_vt)
            if not var.is_new_item(original_value, value):
                continue
            key_vt = key_vt.unwrap()
            # Update lookups preserve existing key objects without positional sources.
            # Use an exact type check to avoid realizing lazy nonliteral keys.
            if original_value is not None and constant.is_constant_vt(key_vt):
                key_value = key_vt.as_python_constant()
                if constant.is_literal(key_value) and not _contains_nan(key_value):
                    key_vt = constant.create(key_value)
        updates.append((key_vt, value))
    if type(var) is variables.OrderedDictVariable and not rebuild and len(updates) == 1:
        key, value = updates[0]
        cg(var.source)
        cg(key)
        cg(value)
        suffix = [*cg.rot_n(3), create_instruction("STORE_SUBSCR")]
    else:
        cg.add_push_null(
            lambda: cg.load_import_from(__name__, "_manual_ordered_dict_update")
        )
        cg(var.source)
        # Build tuples explicitly so constant folding cannot discard key sources.
        for key, value in updates:
            cg(key)
            cg(value)
            cg.append_output(create_build_tuple(2))
        cg.append_output(create_build_tuple(len(updates)))
        if rebuild:
            for key in var.items:
                cg(key.vt)
            cg.append_output(create_build_tuple(len(var.items)))
        else:
            cg(constant.create(None))
        cg(constant.create(bool(var.key_deletions)))
        cg(constant.create(var.has_reordered_keys))
        if rebuild and var.storage_edits:
            # A leading clear drops every original key without hashing or comparing it.
            original_keys = () if clears_input else var.original_items
            var.check_replay_keys(
                cg.tx,
                (
                    *original_keys,
                    *(key for _, key, _ in var.storage_edits if key is not None),
                ),
            )
            for operation, key, _ in var.storage_edits:
                cg(constant.create(operation))
                cg(key if key is not None else constant.create(None))
                cg.append_output(create_build_tuple(2))
            cg.append_output(create_build_tuple(len(var.storage_edits)))
        else:
            cg(constant.create(None))
        suffix = [*create_call_function(6, False), create_instruction("POP_TOP")]
    ctx.suffixes.append(suffix)
    ctx.log(var)


def _codegen_user_defined_dict_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.UserDefinedDictVariable):
        raise AssertionError(type(var))
    if isinstance(var, variables.OrderedDictVariable):
        _codegen_ordered_dict_mutation(ctx)
        return
    # Do dict related update manually here. The store_attr mutations will be
    # applied later.
    varname_map = {}
    for name in _manual_dict_setitem.__code__.co_varnames:
        varname_map[name] = cg.tx.output.new_var()

    cg.load_import_from("builtins", "dict")
    cg.append_output(create_instruction("STORE_FAST", argval=varname_map["dict_class"]))

    cg(var.source)  # type: ignore[attr-defined]
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["dict_to"]),
        ]
    )

    # Reconstruct all items - _manual_dict_setitem clears dict_to first, so we
    # need every key/value, not just the ones that differ from original_items.
    var.should_reconstruct_all = True
    cg(var, allow_cache=False)  # Don't codegen via source
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["dict_from"]),
        ]
    )

    dict_update_insts = bytecode_from_template(
        _manual_dict_setitem, varname_map=varname_map
    )

    ctx.suffixes.append(
        [
            *dict_update_insts,
            create_instruction("POP_TOP"),
        ]
    )
    ctx.log(var)


def _codegen_user_defined_list_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.UserDefinedListVariable):
        raise AssertionError(type(var))
    # Update the list to the updated items. Be careful in calling the list
    # methods and not the overridden methods.
    varname_map = {}
    for name in _manual_list_update.__code__.co_varnames:
        varname_map[name] = cg.tx.output.new_var()

    cg(var.source)  # type: ignore[attr-defined]
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["list_to"]),
        ]
    )

    cg(var, allow_cache=False)  # Don't codegen via source
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["list_from"]),
        ]
    )

    list_update_insts = bytecode_from_template(
        _manual_list_update, varname_map=varname_map
    )

    ctx.suffixes.append(
        [
            *list_update_insts,
            create_instruction("POP_TOP"),
        ]
    )
    ctx.log(var)


def _codegen_user_defined_set_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.UserDefinedSetVariable):
        raise AssertionError(type(var))
    # Update the set to the updated items. Be careful in calling the set
    # methods and not the overridden methods.
    varname_map = {}
    for name in _manual_set_update.__code__.co_varnames:
        varname_map[name] = cg.tx.output.new_var()

    cg(var.source)  # type: ignore[attr-defined]
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["set_to"]),
        ]
    )

    cg(var, allow_cache=False)  # Don't codegen via source
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["set_from"]),
        ]
    )

    set_update_insts = bytecode_from_template(
        _manual_set_update, varname_map=varname_map
    )

    ctx.suffixes.append(
        [
            *set_update_insts,
            create_instruction("POP_TOP"),
        ]
    )
    ctx.log(var)


def _codegen_user_defined_deque_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.UserDefinedDequeVariable):
        raise AssertionError(type(var))
    # Update the deque to the updated items. Be careful in calling the deque
    # methods and not the overridden methods.
    varname_map = {}
    for name in _manual_deque_update.__code__.co_varnames:
        varname_map[name] = cg.tx.output.new_var()

    cg(var.source)  # type: ignore[attr-defined]
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["deque_to"]),
        ]
    )

    cg(var, allow_cache=False)  # Don't codegen via source
    cg.extend_output(
        [
            create_instruction("STORE_FAST", argval=varname_map["deque_from"]),
        ]
    )

    deque_update_insts = bytecode_from_template(
        _manual_deque_update, varname_map=varname_map
    )

    ctx.suffixes.append(
        [
            *deque_update_insts,
            create_instruction("POP_TOP"),
        ]
    )
    ctx.log(var)


def _skip_attribute_mutation_replay(var: VariableTracker) -> bool:
    # FrozenDataClassVariable attributes were emitted in codegen_save_tempvars
    # right after __new__. Skip here to avoid double-emitting.
    if isinstance(var.mutation_type, AttributeMutationNew) and isinstance(
        var, variables.FrozenDataClassVariable
    ):
        return True

    # Sourceless enum members: mutations (like _inverted_ caching) already
    # happened on the real object during tracing.
    return (
        var.is_python_constant()
        and isinstance(var.mutation_type, AttributeMutationNew)
        and isinstance(var, variables.UserDefinedObjectVariable)
        and (
            isinstance(
                var.value,
                (
                    enum.Enum,
                    torch.DispatchKey,
                    torch._C._functorch.TransformType,
                ),
            )
            or is_pybind11_enum_member(var.value)
        )
    )


@register_side_effect_replay_handler(
    name="attribute_mutation",
    matcher=lambda ctx: ctx.side_effects.is_attribute_mutation(ctx.var),
    priority=40,
)
def _codegen_attribute_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    side_effects = ctx.side_effects
    if _skip_attribute_mutation_replay(var):
        return

    # Dict content-modification is self-contained (items vs. original_items),
    # so it doesn't need the mutation_type dance that list/deque still do.
    if isinstance(var, variables.UserDefinedDictVariable) and var.has_new_items():
        _codegen_user_defined_dict_mutation(ctx)
    elif isinstance(var, variables.UserDefinedSetVariable) and var.has_new_items():
        _codegen_user_defined_set_mutation(ctx)
    elif isinstance(var, variables.DefaultDictVariable) and var.has_new_items():
        _codegen_const_dict_or_set_mutation(ctx)
    else:
        mt = var.mutation_type
        if isinstance(mt, AttributeMutationNew):
            contents_modified = True
        elif isinstance(mt, ValueMutationExisting):
            contents_modified = mt.is_modified
        else:
            contents_modified = False
        if isinstance(var, variables.UserDefinedListVariable) and contents_modified:
            _codegen_user_defined_list_mutation(ctx)
        elif isinstance(var, variables.UserDefinedDequeVariable) and contents_modified:
            _codegen_user_defined_deque_mutation(ctx)

    if isinstance(var, variables.DefaultDictVariable) and var.default_factory_modified:
        # defaultdict.__init__ writes the C member even when a subclass shadows the name.
        cg.load_import_from("collections", "defaultdict")
        cg.load_attr("default_factory")
        cg.load_method("__set__")
        cg(var)
        cg(var.default_factory)
        ctx.suffixes.append([*create_call_method(2), create_instruction("POP_TOP")])
        ctx.log(var)

    # Applying mutations involves two steps: 1) Push all reconstructed objects
    # onto the stack. 2) Call STORE_ATTR to apply the mutations.
    #
    # Dynamo must ensure that mutations are applied in the same order as in the
    # original program. Therefore, two reverse operations occur below.
    #
    # The first reverse operation concerns `suffixes`. We apply suffixes in
    # reverse order due to the way Python handles the stack. In Step 1, we push
    # all reconstructed objects onto the stack, but the item at the top of the
    # stack refers to the last attribute in the mutation order. If not fixed,
    # this will apply the mutations of attributes in the reverse order. To
    # account for this reversal, we iterate through the mutable attributes in
    # reverse order.
    side_effect_occurred = False
    for name, value in reversed(side_effects.store_attr_mutations.get(var, {}).items()):
        mutation_kind = side_effects.get_attr_mutation_kind(var, name)
        if mutation_kind is AttrMutationKind.GENERIC_SETATTR and isinstance(
            var, variables.UserDefinedObjectVariable
        ):
            # STORE_ATTR resolves the slot again when replaying the deferred write.
            side_effects.check_slot_mutations(var.value_type, {name}, write=True)
        if isinstance(var, variables.NewGlobalVariable):
            if not isinstance(var.source, GlobalSource):  # type: ignore[attr-defined]
                raise AssertionError(
                    f"Expected GlobalSource for NewGlobalVariable, "
                    f"got {type(var.source)}"  # type: ignore[attr-defined]
                )
            if isinstance(value, variables.DeletedVariable):
                # TODO(3.16): CPython 3.16 compiles `del name` to PUSH_NULL;
                # STORE_GLOBAL, so emit that pair once 3.16 is supported.
                # Through 3.15, STORE_GLOBAL would write the null as an
                # ordinary value into the dict, so DELETE_GLOBAL must be
                # emitted.
                if name in cg.tx.output.global_scope:
                    cg.tx.output.update_co_names(name)
                    ctx.suffixes.append(
                        [create_instruction("DELETE_GLOBAL", argval=name)]
                    )
                    side_effect_occurred = True
            else:
                cg.tx.output.update_co_names(name)
                cg(value)
                ctx.suffixes.append([create_instruction("STORE_GLOBAL", argval=name)])
                side_effect_occurred = True
        elif isinstance(value, variables.DeletedVariable):
            if isinstance(var, variables.CellVariable):
                # Cells created during inlining (no local_name) are rebuilt via
                # make_cell(), which leaves None in the cell; existing cells
                # keep their pre-graph contents. Replay the DELETE_DEREF by
                # emptying the cell so later reads raise NameError.
                cg.add_push_null(
                    lambda: cg.load_import_from(utils.__name__, "clear_cell")
                )
                cg(var.source)  # type: ignore[attr-defined]
                ctx.suffixes.append(
                    [*create_call_function(1, False), create_instruction("POP_TOP")]
                )
                side_effect_occurred = True
            elif (
                isinstance(var, variables.UserDefinedObjectVariable)
                and mutation_kind is AttrMutationKind.INSTANCE_DICT
            ):
                original_dict = getattr(getattr(var, "value", None), "__dict__", {})
                # If the key only existed in the traced instance dict, the
                # add/delete sequence is a replay no-op.
                if name in original_dict:
                    cg.add_push_null(
                        lambda: cg.load_import_from(
                            utils.__name__,
                            "object_delattr_ignore_descriptor",
                        )
                    )
                    cg(var.source)  # type: ignore[attr-defined]
                    cg(variables.ConstantVariable.create(name))
                    ctx.suffixes.append(
                        [
                            *create_call_function(2, False),
                            create_instruction("POP_TOP"),
                        ]
                    )
                    side_effect_occurred = True
            # GENERIC_SETATTR deletions on UDOV fall through to the normal
            # DELETE_ATTR path below so descriptor semantics are preserved
            # during replay.
            elif isinstance(var.mutation_type, AttributeMutationExisting) and hasattr(
                var.value
                if hasattr(var, "value")
                else var.get_real_python_backed_value(),
                name,
            ):
                cg.tx.output.update_co_names(name)
                cg(var.source)
                ctx.suffixes.append([create_instruction("DELETE_ATTR", argval=name)])
                side_effect_occurred = True
        elif (
            isinstance(var, variables.UserDefinedObjectVariable)
            and mutation_kind is AttrMutationKind.INSTANCE_DICT
        ):
            cg.add_push_null(
                lambda: cg.load_import_from(
                    utils.__name__, "object_setattr_ignore_descriptor"
                )
            )
            cg(var.source)  # type: ignore[attr-defined]
            cg(variables.ConstantVariable.create(name))
            cg(value)
            ctx.suffixes.append(
                [
                    *create_call_function(3, False),
                    create_instruction("POP_TOP"),
                ]
            )
            side_effect_occurred = True
        elif (
            isinstance(var, variables.UserDefinedObjectVariable)
            and var.needs_slow_setattr()
        ):
            # __setattr__ is defined on this object, so call object.__setattr__
            # directly.
            cg.load_import_from("builtins", "object")
            cg.load_method("__setattr__")
            cg(var.source)  # type: ignore[attr-defined]
            cg(variables.ConstantVariable.create(name))
            cg(value)
            ctx.suffixes.append([*create_call_method(3), create_instruction("POP_TOP")])
            side_effect_occurred = True
        else:
            cg.tx.output.update_co_names(name)
            cg(value)
            cg(var)
            ctx.suffixes.append([create_instruction("STORE_ATTR", argval=name)])
            side_effect_occurred = True

    if side_effect_occurred:
        ctx.log(var)


@register_side_effect_replay_handler(
    name="list_iterator_mutation",
    # Lazy: builder imports side_effects while variables/ is still initializing.
    matcher=lambda ctx: isinstance(
        ctx.var,
        (
            variables.ListIteratorVariable,
            variables.TupleIteratorVariable,
            variables.ListReverseIteratorVariable,
        ),
    ),
    priority=30,
)
def _codegen_list_iterator_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(
        var,
        (
            variables.ListIteratorVariable,
            variables.TupleIteratorVariable,
            variables.ListReverseIteratorVariable,
        ),
    ):
        raise AssertionError(type(var))
    for _ in range(var.index):
        cg.add_push_null(lambda: cg.load_import_from(utils.__name__, "iter_next"))
        cg(var.source)  # type: ignore[attr-defined]
        cg.call_function(1, False)
        cg.pop_top()
    ctx.log(var)


@register_side_effect_replay_handler(
    name="count_iterator_mutation",
    matcher=lambda ctx: isinstance(ctx.var, variables.CountIteratorVariable),
    priority=20,
)
def _codegen_count_iterator_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.CountIteratorVariable):
        raise AssertionError(type(var))
    for _ in range(var.advance_count):
        cg.add_push_null(lambda: cg.load_import_from(utils.__name__, "iter_next"))
        cg(var.source)  # type: ignore[attr-defined]
        cg.call_function(1, False)
        cg.pop_top()
    ctx.log(var)


@register_side_effect_replay_handler(
    name="random_mutation",
    matcher=lambda ctx: isinstance(ctx.var, variables.RandomVariable),
    priority=10,
)
def _codegen_random_mutation(ctx: SideEffectReplayContext) -> None:
    cg = ctx.codegen
    var = ctx.var
    if not isinstance(var, variables.RandomVariable):
        raise AssertionError(type(var))

    def gen_fn() -> None:
        cg(var.source)  # type: ignore[attr-defined]
        cg.load_attr("setstate")

    cg.add_push_null(gen_fn)
    cg(var.wrap_state(var.random.getstate()))

    ctx.suffixes.append(
        [
            *create_call_function(1, False),  # setstate
            create_instruction("POP_TOP"),
        ]
    )
    ctx.log(var)


@contextlib.contextmanager
def allow_side_effects_in_hop(
    tx: "InstructionTranslatorBase",
) -> Generator[None, None, None]:
    """Context manager to temporarily allow side effects with extra outputs.

    This is used for special cases (like FSDP functions) that need to perform
    side effects even when the general policy is to disallow them.
    """
    orig_val = tx.output.current_tracer.allow_side_effects_in_hop
    try:
        tx.output.current_tracer.allow_side_effects_in_hop = True
        yield
    finally:
        tx.output.current_tracer.allow_side_effects_in_hop = orig_val


@contextlib.contextmanager
def allow_externally_visible_side_effects_in_subtracer(
    tx: "InstructionTranslatorBase",
) -> Generator[None, None, None]:
    orig_val = tx.output.current_tracer.unsafe_allow_externally_visible_side_effects
    try:
        tx.output.current_tracer.unsafe_allow_externally_visible_side_effects = True
        tx.output.current_tracer.traced_with_externally_visible_side_effects = True
        yield
    finally:
        tx.output.current_tracer.unsafe_allow_externally_visible_side_effects = orig_val


@contextlib.contextmanager
def disallow_side_effects_in_generator(
    tx: "InstructionTranslatorBase",
) -> Generator[None, None, None]:
    orig_val = tx.output.current_tracer.is_reconstructing_generator
    try:
        tx.output.current_tracer.is_reconstructing_generator = True
        yield
    finally:
        tx.output.current_tracer.is_reconstructing_generator = orig_val
