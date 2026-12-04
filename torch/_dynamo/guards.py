"""
Core guard system for Dynamo that detects when compiled code needs to be recompiled due to
changes in program state. Guards are conditions that must remain true for previously-compiled
code to be valid for reuse.

This module provides the infrastructure for creating, managing and checking guards, including:
- Guard creation and composition
- Guard state management and invalidation
- Guard checking and failure handling
- Utilities for guard optimization and debugging
- Integration with Dynamo's compilation caching

The guard system is critical for Dynamo's ability to efficiently reuse compiled code while
maintaining correctness by detecting when recompilation is necessary due to changes in
program state, tensor properties, or control flow.
"""

from __future__ import annotations

import ast
import builtins
import collections
import contextlib
import copyreg
import dataclasses
import dis
import enum
import functools
import gc
import hashlib
import importlib
import inspect
import io
import itertools
import logging
import math
import pickle
import sys
import textwrap
import traceback
import types
import warnings
import weakref
from contextlib import contextmanager
from copy import deepcopy
from inspect import currentframe
from typing import Any, cast, LiteralString, NamedTuple, NoReturn, TYPE_CHECKING
from typing_extensions import TypeAliasType, TypeVar
from weakref import ReferenceType

import torch
import torch.overrides
import torch.utils._device
from torch._C._dynamo import _lookup_member_descriptor, is_generic_getattr
from torch._C._dynamo.eval_frame import (
    _invalidate_cache_entry,
    _update_diff_guard_root_manager,
    code_framelocals_names,
)
from torch._C._dynamo.guards import (
    check_obj_id,
    check_type_id,
    ClosureGuardAccessor,
    CodeGuardAccessor,
    dict_version,
    DictGetItemGuardAccessor,
    DictGuardManager,
    FuncDefaultsGuardAccessor,
    FuncKwDefaultsGuardAccessor,
    GetAttrGuardAccessor,
    GetGenericDictGuardAccessor,
    GuardAccessor,
    GuardDebugInfo,
    GuardManager,
    install_nn_module_hook_membership_guard,
    install_no_tensor_aliasing_guard,
    install_object_alias_pattern_guard,
    install_object_aliasing_guard,
    install_storage_overlap_partition_guard,
    install_storage_overlapping_guard,
    install_symbolic_shape_guard,
    LeafGuard,
    ORDERED_DICT_ORDER_MATCH,
    profile_guard_manager,
    RelationalGuard,
    RootGuardManager,
    TupleGetItemGuardAccessor,
    TypeDictGuardAccessor,
    TypeGuardAccessor,
    TypeMROGuardAccessor,
)
from torch._C._functorch import (
    get_unwrapped,
    is_batchedtensor,
    is_functorch_wrapped_tensor,
)
from torch._dynamo.package import (
    _globals_module,
    _Missing,
    _PRUNED_VALUE_PID,
    FunctionPicklerBase,
    SerializedCode,
)
from torch._dynamo.source import (
    get_global_source_name,
    get_local_source_name,
    IndexedSource,
    is_from_flatten_script_object_source,
    is_from_local_source,
    is_from_optimizer_source,
    is_from_skip_guard_source,
    is_from_source,
    is_from_unspecialized_builtin_nn_module_source,
    TensorProperty,
    TensorPropertySource,
)
from torch._dynamo.utils import (
    CompileEventLogger,
    get_metrics_context,
    get_type_dict_no_user_code,
    has_custom_metaclass_accessor,
    iter_mro_static_attrs,
    iter_mro_static_dicts,
)
from torch._guards import (
    CompileContext,
    CompileId,
    DuplicateInputs,
    Guard,
    GuardBuilderBase,
    GuardEnvExpr,
    GuardSource,
    Source,
    StorageOverlap,
    StorageOverlapPartition,
)
from torch._library.custom_ops import CustomOpDef, OPDEFS
from torch._library.fake_class_registry import FakeScriptObject
from torch._library.opaque_object import get_opaque_obj_info, is_opaque_constant_type
from torch._logging import structured
from torch._subclasses.fake_tensor import (
    _FAKE_TENSOR_CONSTRUCTOR_IGNORED_STATE_ATTRS,
    FakeTensor,
    is_fake_tensor,
    maybe_get_fake_constant,
    maybe_get_fake_dispatch_keys,
    maybe_get_fake_pytype,
)
from torch._subclasses.meta_utils import safe_grad
from torch._utils_internal import justknobs_check
from torch.fx.experimental.sym_node import SymNode
from torch.fx.experimental.symbolic_shapes import (
    _CppShapeGuardsHelper,
    _get_placeholder_expr,
    _ShapeGuardsHelper,
    EqualityConstraint,
    has_free_unbacked_symbols,
    is_symbolic,
    SYMPY_INTERP,
)
from torch.utils import _pytree as pytree
from torch.utils._indented_buffer import IndentedBuffer
from torch.utils._mode_utils import no_dispatch
from torch.utils._ordered_set import OrderedSet
from torch.utils._traceback import format_frame, report_compile_source_on_error
from torch.utils.weak import TensorWeakRef

from . import config, convert_frame, exc, graph_break_hints
from .eval_frame import set_guard_error_hook
from .source import (
    AttrProxySource,
    AttrSource,
    CallFunctionNoArgsSource,
    CallMethodItemSource,
    CellContentsSource,
    ChainedSource,
    ClosureSource,
    CodeSource,
    ConstantSource,
    ConstDictKeySource,
    ContextVarGetSource,
    CurrentStreamSource,
    DataclassFieldsSource,
    DefaultsSource,
    DictGetItemSource,
    DictSubclassGetItemSource,
    DynamicScalarSource,
    FlattenScriptObjectSource,
    FloatTensorSource,
    FrozenDictItemsSource,
    FSDPNNModuleSource,
    GenericAttrSource,
    GetItemSource,
    GlobalSource,
    GlobalStateSource,
    GlobalWeakRefSource,
    GradSource,
    ImportSource,
    ListGetItemSource,
    ListReverseIteratorBackingListSource,
    LocalSource,
    MappingProxyMappingSource,
    NamedTupleFieldsSource,
    NNModuleSource,
    NonSerializableSetGetItemSource,
    NumpyTensorSource,
    ObjectHashSource,
    OptimizerSource,
    ScriptObjectQualifiedNameSource,
    ShapeEnvSource,
    SkipGuardSource,
    SubclassAttrListSource,
    TorchFunctionModeStackSource,
    TupleIteratorGetItemSource,
    TypeDictSource,
    TypeMROSource,
    TypeSource,
    UnspecializedBuiltinNNModuleSource,
    UnspecializedNNModuleSource,
    UnspecializedParamBufferSource,
    UnwrapCollectiveTensorSource,
    WeakRefCallSource,
)
from .types import (  # noqa: F401
    CacheEntry,
    DynamoFrameType,
    GuardedCode,
    GuardFail,
    GuardFilterEntry,
    GuardFn,
)
from .utils import (
    builtin_dict_keys,
    common_constant_types,
    constants_identical,
    dataclass_fields,
    dict_keys,
    enumerate_items_with_dict_position,
    frozendict_items,
    get_current_stream,
    get_torch_function_mode_stack,
    get_torch_function_mode_stack_at,
    guard_failures,
    InvalidOrderedDict,
    istype,
    key_is_id,
    key_to_id,
    list_reverseiterator_backing_list,
    list_reverseiterator_len,
    normalize_count_iter,
    normalize_range_iter,
    orig_code_map,
    set_getitem,
    tuple_iterator_getitem,
    tuple_iterator_len,
    verify_guard_fn_signature,
)


if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator

    GuardCheckGetMetadataFn = Callable[[Guard, Any], Any]
    GuardCheckEvalFn = Callable[[Any, Any], bool]


guard_manager_testing_hook_fn: Callable[[Any, Any, Any], Any] | None = None
_COUNT_ITERATOR_TYPE = type(itertools.count())
_RETURN_OPCODES = {op for name, op in dis.opmap.items() if name.startswith("RETURN")}

try:
    import numpy as np
except ModuleNotFoundError:
    np = None  # type: ignore[assignment]


if TYPE_CHECKING:
    from collections.abc import Generator, KeysView, Sequence, Sized

    from sympy import Symbol

    from torch._C import DispatchKeySet
    from torch._dynamo.output_graph import OutputGraphCommon, OutputGraphGuardsState
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch.utils._python_dispatch import TraceableWrapperSubclass

T = TypeVar("T")
log = logging.getLogger(__name__)
guards_log = torch._logging.getArtifactLogger(__name__, "guards")
recompiles_log = torch._logging.getArtifactLogger(__name__, "recompiles")
recompiles_verbose_log = torch._logging.getArtifactLogger(
    __name__, "recompiles_verbose"
)
verbose_guards_log = torch._logging.getArtifactLogger(__name__, "verbose_guards")


def _sequence_length(value: object) -> int:
    if issubclass(type(value), dict):
        return dict.__len__(cast(dict[Any, Any], value))
    if isinstance(value, set):
        return set.__len__(value)
    if isinstance(value, frozenset):
        return frozenset.__len__(value)
    return len(cast("Sized", value))


_COW_TENSOR_UNSUPPORTED = object()


def _try_is_cow_tensor(value: object) -> bool | object:
    if not isinstance(value, torch.Tensor):
        return _COW_TENSOR_UNSUPPORTED
    is_python = torch._C._dispatch_keys(value).has(torch._C.DispatchKey.Python)
    if is_python or torch._subclasses.fake_tensor.is_fake_tensor(value):
        return _COW_TENSOR_UNSUPPORTED
    return torch._C._is_cow_tensor(value)  # pyrefly: ignore[missing-attribute]


class FunctionCodeMetadata(NamedTuple):
    code: types.CodeType
    globals_module: str

    def qualified_name(self) -> str:
        # co_qualname is new in Python 3.11.
        name = getattr(self.code, "co_qualname", self.code.co_name)
        return f"{self.globals_module}.{name}"


def _function_code_metadata(value: object) -> FunctionCodeMetadata | None:
    if type(value) is not types.FunctionType:
        return None
    module = _globals_module(value.__globals__)
    if module is None or value.__builtins__ is not builtins.__dict__:
        return None
    return FunctionCodeMetadata(value.__code__, module.__name__)


def _function_code_matches(value: object, expected: FunctionCodeMetadata) -> bool:
    # The code first: a different function fails there, before the globals
    # module is resolved.
    return (
        type(value) is types.FunctionType
        and value.__code__ == expected.code
        and value.__builtins__ is builtins.__dict__
        and getattr(_globals_module(value.__globals__), "__name__", None)
        == expected.globals_module
    )


class NativeMethodMetadata(NamedTuple):
    # Pickled by reference, so it is the loading process's class.
    receiver: type
    name: str
    receiver_id: int | None = None  # process-local instance identity


def _native_method_metadata(
    value: object, *, portable: bool = True
) -> NativeMethodMetadata | None:
    # A builtin bound to a class, like an autograd Function's ``apply``: every
    # attribute read makes a new bound object, so only equality is portable.
    if type(value) is not types.BuiltinMethodType:
        return None
    receiver = value.__self__
    is_cls = issubclass(type(receiver), type)
    if not portable:
        from .variables.object_protocol import type_is_immutable

        owner = receiver if is_cls else type(receiver)
        if type(owner) is not type or not type_is_immutable(owner):
            return None
        kind = types.ClassMethodDescriptorType if is_cls else types.MethodDescriptorType
        if type(inspect.getattr_static(owner, value.__name__, None)) is not kind:
            return None
        if not is_cls:
            expected = NativeMethodMetadata(owner, value.__name__, id(receiver))
            return expected if _native_method_matches(value, expected) else None
    if not is_cls or not _resolves_by_reference(receiver):
        return None
    if getattr(receiver, value.__name__, None) != value:
        return None
    return NativeMethodMetadata(cast(type, receiver), value.__name__)


def _native_method_matches(value: object, expected: NativeMethodMetadata) -> bool:
    if expected.receiver_id is not None:
        owner, name = expected.receiver, expected.name
        if type(value) is not types.BuiltinMethodType or value.__name__ != name:
            return False
        receiver = value.__self__
        if type(receiver) is not owner or id(receiver) != expected.receiver_id:
            return False
        return value == getattr(owner, name).__get__(receiver, owner)
    # The type check first: == would otherwise run the new value's __eq__.
    return (
        type(value) is types.BuiltinMethodType
        and value.__self__ is expected.receiver
        and value.__name__ == expected.name
        and value == getattr(expected.receiver, expected.name)
    )


def _method_identity_guards_filtered(
    tx: InstructionTranslatorBase, *, binding_only: bool = False
) -> bool:
    guards = tx.output.tracing_context.guards_context
    if guards.skip_install:
        return not (binding_only and guards.tracing_reuse_hash)
    if tx.output.package is None and (tx.export or torch.compiler.is_exporting()):
        # Export can call a bound method on the captured module.
        return not binding_only
    context = CompileContext.try_get()
    return tx.output.package is not None or bool(context and context.is_aot_capture)


def install_builtin_method_guard(
    tx: InstructionTranslatorBase, source: Source, value: object = None
) -> None:
    filtered = _method_identity_guards_filtered(tx, binding_only=True)
    if value is None:
        value = tx.output.resolve_source_value(source)
    expected = _native_method_metadata(value, portable=filtered)
    if expected is not None:
        create = functools.partial(GuardBuilder.NATIVE_METHOD_MATCH, expected=expected)
        install_guard(source.make_guard(create))
    elif filtered:
        exc.unimplemented_identity(
            f"Prebound method at {source.name} requires a process-local identity guard.",
            prebound_method=True,
        )
    else:
        install_guard(source.make_guard(GuardBuilder.ID_MATCH))


def _mapping_proxy_mapping(value: object) -> object:
    # A mappingproxy's only GC referent is the mapping it wraps.
    return gc.get_referents(value)[0]


def _slot_is_set(value: object, name: str) -> bool | None:
    slot = _lookup_member_descriptor(value, name)
    if slot is None:
        return None
    try:
        slot.__get__(value)
    except AttributeError:
        return False
    except TypeError:
        return None  # A borrowed slot does not apply to this receiver.
    return True


def _cow_tensor_matches(value: object, expected: object) -> bool:
    if not isinstance(expected, bool):
        return False
    actual = _try_is_cow_tensor(value)
    return actual is not _COW_TENSOR_UNSUPPORTED and actual == expected


def _has_tangent(value: object) -> bool:
    """Whether `value`, or a functorch layer under it, holds a forward-AD tangent.

    `_unpack_dual` has no batching rule and a BatchedTensor never holds the
    tangent (under jvp(vmap(f)) it is on an inner layer), so batched layers are
    skipped. A tensor that cannot be unpacked cannot hold a tangent either:
    unpacking dispatches `aten.alias`, which a subclass's `__torch_dispatch__`
    may reject with any exception.
    """
    while isinstance(value, torch.Tensor):
        if not is_batchedtensor(value):
            try:
                dual = torch.autograd.forward_ad.unpack_dual(value, level=0)
            except Exception:
                pass
            else:
                if dual.tangent is not None:
                    return True
        value = get_unwrapped(value) if is_functorch_wrapped_tensor(value) else None
    return False


def _has_no_tangent(value: object) -> bool:
    return not _has_tangent(value)


dunder_attrs_assumed_constants = (
    "__defaults__",
    "__kwdefaults__",
    "__code__",
    "__closure__",
    "__annotations__",
    "__func__",
    "__mro__",
)


def get_framelocals_idx(code: types.CodeType, var_name: str) -> int:
    # Refer to index in the frame's localsplus directly.
    # NOTE: name order for a code object doesn't change.
    # NOTE: we need to find the LAST matching index because localsplus can
    # contain duplicate names in the case of cells (e.g. in Dynamo's resume
    # functions): a name can be both local and cell and will take up 2 slots of
    # the frame's localsplus. The correct behavior is to refer to the cell,
    # which has a higher index.
    framelocals_names_reversed = code_framelocals_names_reversed_cached(code)
    framelocals_idx = (
        len(framelocals_names_reversed) - framelocals_names_reversed.index(var_name) - 1
    )
    return framelocals_idx


class IndentedBufferWithPrefix(IndentedBuffer):
    def prefix(self) -> str:
        return "| " * (self._indent * self.tabwidth)

    def writeline(self, line: str, skip_prefix: bool = False) -> None:  # type: ignore[override]
        if skip_prefix:
            super().writeline(line)
        else:
            super().writeline("+- " + line)


class GuardManagerWrapper:
    """
    A helper class that contains the root guard manager. An instance of this
    class is stored in the Dynamo cache entry, so that the cache entry can
    access the RootGuardManager stored in the "root" attribute and directly call
    the check_nopybind from C++.
    """

    def __init__(
        self,
        root: RootGuardManager | None = None,
        local_state: Any | None = None,
    ) -> None:
        if root is None:
            self.root = RootGuardManager()
        else:
            self.root = root

        if local_state is not None:
            self.root.set_local_state(local_state)

        self.diff_guard_root: RootGuardManager | None = None
        self.closure_vars: dict[str, Any] | None = None
        self.args: list[str] | None = None
        self.code_parts: list[str] = []
        self.verbose_code_parts: list[str] | None = None
        self.global_scope: dict[str, Any] | None = None
        self.guard_fail_fn: Callable[[GuardFail], None] | None = None
        # Set when the guard manager is cached, to find its cache entry.
        self.code_ref: ReferenceType[types.CodeType] | None = None
        self.id_matched_objs: dict[str, ReferenceType[object]] = {}
        self.no_tensor_aliasing_sources: list[Source] = []

        # A relational guard spanning several inputs is attached to each of
        # them, and the copies share their verbose code parts, so key on those.
        self.printed_relational_guards: set[tuple[str, ...]] = set()

        self.diff_guard_sources: OrderedSet[str] = OrderedSet()

    @contextmanager
    def _preserve_printed_relational_guards(self) -> Generator[None, None, None]:
        self.printed_relational_guards = set()
        try:
            yield
        finally:
            self.printed_relational_guards = set()

    # TODO: clarify what fn and attributes guard manager has to get the right things here
    def collect_diff_guard_sources(self) -> OrderedSet[str]:
        # At the time of finalize, we have only marked guard managers with
        # TENSOR_MATCH guards as diff guard managers. So, we do a tree traversal
        # and collect all the nodes in the tree (branches) that lead to tensor
        # guards.

        # After a recompilation, some of guard managers will have a fail_count >
        # 0, so we collect them as well. Later on, we accumulate the diff guard
        # sources for all the guard managers.

        # A relational check needs all participants, including their access paths.
        # This closure applies only to unsafe diff selection, not explicit filters.
        parents: dict[str, OrderedSet[str]] = {}
        groups: dict[int, OrderedSet[str]] = {}
        source_groups: dict[str, list[int]] = {}

        def visit(node: GuardManager, parent: str | None = None) -> None:
            source = node.get_source()
            if parent is not None:
                parents.setdefault(source, OrderedSet()).add(parent)
            if node.fail_count() > 0:
                self.diff_guard_sources.add(source)
            for guard in node.get_leaf_guards():
                if isinstance(guard, RelationalGuard):
                    group = guard.get_group_id()
                    groups.setdefault(group, OrderedSet()).add(source)
                    source_groups.setdefault(source, []).append(group)
            children = node.get_child_managers()
            if isinstance(node, DictGuardManager):
                children.extend(
                    manager
                    for pair in node.get_key_value_managers().values()
                    for manager in pair
                    if manager is not None
                )
            for child in children:
                visit(child, source)

        visit(self.root)
        pending = list(self.diff_guard_sources)
        retained_groups: set[int] = set()
        while pending:
            source = pending.pop()
            dependencies = OrderedSet(parents.get(source, ()))
            for group in source_groups.get(source, ()):
                if group not in retained_groups:
                    retained_groups.add(group)
                    dependencies.update(groups[group])
            for dependency in dependencies:
                if dependency not in self.diff_guard_sources:
                    self.diff_guard_sources.add(dependency)
                    pending.append(dependency)

        return self.diff_guard_sources

    def finalize(self) -> None:
        if config.use_recursive_dict_tags_for_guards and justknobs_check(
            "pytorch/compiler:use_recursive_dict_tags_for_guards"
        ):
            self.find_tag_safe_roots()
        self.prepare_diff_guard_manager()

    def prepare_diff_guard_manager(self) -> None:
        self.collect_diff_guard_sources()
        self.populate_diff_guard_manager()

    def find_tag_safe_roots(self) -> None:
        """
        Identify ``tag safe nodes`` and ``tag safe roots`` within a guard tree.

        -----------------------------------------------------------------------
        tag safe node
        -----------------------------------------------------------------------
        A *tag safe node* is a ``GuardManager`` whose guarded value satisfies one
        of the following conditions:

        1. Immutable value - The value is intrinsically immutable according to
        ``is_immutable_object``. Tensors are considered immutable. To ensure
        that symbolic guards run, we also check that the GuardManager has no
        accessors.

        2. Nested tag safe dictionary - The value is a ``dict`` whose keys and
        values are all tag safe nodes  (checked recursively).  Such dictionaries
        allow entire nested structures to be skipped once their identity tag
        matches.

        3. Pure ``nn.Module`` - The value is an ``nn.Module`` whose sole
        accessor is ``GetGenericDictGuardAccessor``—i.e., it only exposes its
        ``__dict__`` and nothing else that could mutate between runs.

        A node whose subtree contains a relational guard with no dedicated
        dict-tag fast path is not tag safe. Relational guards carry state across
        multiple guarded values, so skipping one side of the relation can turn
        a real failure into a false positive.

        For every tag safe node, verifying the identity/tag of just the top-level
        dictionary is enough to guarantee the entire subtree is unchanged, enabling
        a *fast-path* guard check.

        -----------------------------------------------------------------------
        tag safe root
        -----------------------------------------------------------------------
        A ``tag safe root`` is a tag safe node whose parent is not tag safe.
        These boundary nodes mark the points where guard evaluation can safely
        prune traversal: if a tag-safe root's dictionary tag matches, the entire
        subtree beneath it is skipped.

        One strong requirement for tag safe root is for the guarded object to
        support weakref. Refer to more details in the Recursive dict tag
        matching note. In short, we need to save the weakref of the object on
        first invocation, and check if it is still valid in later iterations, to
        apply recursive dict tag optimizations. `dict` objects do NOT support
        weakref. Therefore, as of now, we only mark nn module related guard
        managers as tag safe roots.

        Algorithm
        ---------
        The search runs in post-order traversal

        1. Visit leaves and classify them as tag safe or not.
        2. Propagate tag-safety upward: a parent dictionary becomes tag safe only if
        all of its children are already tag-safe.
        3. Propagate unoptimized relational guards upward so no ancestor can
        skip a stateful guard in its subtree.
        4. Propagate tag-safe-rootness upward: if the whole subtree is tag safe,
        the current node becomes the new tag safe root, otherwise propagate the
        subtree tag safe roots.
        5. Collect every tag safe node and, by inspecting parent tags, label the
        subset that are tag safe roots.
        """

        def check_tag_safety(
            node: GuardManager, accepted_accessors: tuple[type[GuardAccessor], ...]
        ) -> bool:
            accessors = node.get_accessors()
            child_mgrs = node.get_child_managers()
            return all(
                isinstance(accessor, accepted_accessors) and mgr.is_tag_safe()
                for accessor, mgr in zip(accessors, child_mgrs)
            )

        def ordered_dict_tag_safe(node: GuardManager) -> bool:
            # Subclass type changes do not update dictionary version tags.
            return (
                node.get_type_of_guarded_value() is collections.OrderedDict
                or not any(
                    isinstance(guard, ORDERED_DICT_ORDER_MATCH)
                    for guard in node.get_leaf_guards()
                )
            )

        def visit_dict_manager(
            node: DictGuardManager,
        ) -> tuple[list[GuardManager], bool]:
            # Just recurse through the key and value dict managers and check if
            # all of them are tag safe nodes.
            if not issubclass(node.get_type_of_guarded_value(), dict):
                raise AssertionError(
                    f"Expected dict subclass, got {node.get_type_of_guarded_value()}"
                )

            tag_safe_roots = []
            has_unoptimized_relational_guard = node.has_unoptimized_relational_guard()

            # Recurse to get the tag safe roots from subtree.
            for _idx, (key_mgr, val_mgr) in sorted(
                node.get_key_value_managers().items()
            ):
                if key_mgr is not None:
                    _, child_has_unoptimized_relational_guard = visit(key_mgr)
                    has_unoptimized_relational_guard |= (
                        child_has_unoptimized_relational_guard
                    )
                if val_mgr is not None:
                    (
                        child_tag_safe_roots,
                        child_has_unoptimized_relational_guard,
                    ) = visit(val_mgr)
                    tag_safe_roots.extend(child_tag_safe_roots)
                    has_unoptimized_relational_guard |= (
                        child_has_unoptimized_relational_guard
                    )

            # The mapping's tag does not cover its attributes, including its instance dictionary.
            if has_unoptimized_relational_guard or not node.has_no_accessors():
                return tag_safe_roots, True

            is_subtree_tag_safe = ordered_dict_tag_safe(node)
            for key_mgr, val_mgr in node.get_key_value_managers().values():
                if key_mgr:
                    is_subtree_tag_safe &= key_mgr.is_tag_safe()

                if val_mgr:
                    is_subtree_tag_safe &= val_mgr.is_tag_safe()

            if is_subtree_tag_safe:
                node.mark_tag_safe()
            return tag_safe_roots, has_unoptimized_relational_guard

        def visit_manager(node: GuardManager) -> tuple[list[GuardManager], bool]:
            if isinstance(node, DictGuardManager):
                raise AssertionError(
                    f"Expected non-DictGuardManager node, got {type(node)}"
                )

            # Collect the subtree tag safe roots
            tag_safe_roots = []
            has_unoptimized_relational_guard = node.has_unoptimized_relational_guard()
            for child_mgr in node.get_child_managers():
                (
                    child_tag_safe_roots,
                    child_has_unoptimized_relational_guard,
                ) = visit(child_mgr)
                tag_safe_roots.extend(child_tag_safe_roots)
                has_unoptimized_relational_guard |= (
                    child_has_unoptimized_relational_guard
                )

            if has_unoptimized_relational_guard:
                return tag_safe_roots, has_unoptimized_relational_guard

            if node.is_guarded_value_immutable():
                # If the node guards a tensor, mark it tag safe only if there
                # are no accessors. Presence of accessors means presence of
                # symbolic shape guards.
                if issubclass(node.get_type_of_guarded_value(), torch.Tensor):
                    if node.has_no_accessors():
                        node.mark_tag_safe()
                elif any(
                    a.repr() == "PythonLambdaGuardAccessor"
                    for a in node.get_accessors()
                ):
                    # PythonLambdaGuardAccessor produces ephemeral objects
                    # (e.g., ___from_numpy converts np.float64 to a temporary
                    # tensor). These must not be stashed by the tag-safe
                    # recording pass since they are freed after each check.
                    pass
                else:
                    node.mark_tag_safe()
            elif issubclass(node.get_type_of_guarded_value(), dict):
                accessors = node.get_accessors()
                child_mgrs = node.get_child_managers()
                is_subtree_tag_safe = all(
                    isinstance(accessor, DictGetItemGuardAccessor) and mgr.is_tag_safe()
                    for accessor, mgr in zip(accessors, child_mgrs)
                ) and ordered_dict_tag_safe(node)
                if is_subtree_tag_safe:
                    node.mark_tag_safe()
            elif issubclass(node.get_type_of_guarded_value(), torch.nn.Module):
                is_subtree_tag_safe = check_tag_safety(
                    node, (GetGenericDictGuardAccessor, TypeGuardAccessor)
                )
                if is_subtree_tag_safe:
                    node.mark_tag_safe()
                    # Return the current node as tag safe root, discarding the
                    # subtree tag safe roots.
                    return [node], has_unoptimized_relational_guard
            elif (
                node.get_type_of_guarded_value()
                in (
                    types.FunctionType,
                    types.MethodType,
                    staticmethod,
                    classmethod,
                )
                and config.assume_dunder_attributes_remain_unchanged
            ):
                # Assumption: callers will not reassign the attributes
                #   func.__code__, func.__closure__, func.__defaults__, or func.__kwdefaults__.
                # Mutating the objects those attributes point to is fine;
                # rebinding the attribute itself is not.
                # Example ─ allowed:   foo.__defaults__[0].bar = 99
                #          forbidden: foo.__defaults__ = (3, 4)
                is_subtree_tag_safe = check_tag_safety(
                    node,
                    (
                        CodeGuardAccessor,
                        ClosureGuardAccessor,
                        FuncDefaultsGuardAccessor,
                        FuncKwDefaultsGuardAccessor,
                        GetAttrGuardAccessor,
                    ),
                )

                for accessor in node.get_accessors():
                    if isinstance(accessor, GetAttrGuardAccessor):
                        is_subtree_tag_safe &= (
                            accessor.get_attr_name() in dunder_attrs_assumed_constants
                        )

                if is_subtree_tag_safe:
                    node.mark_tag_safe()
            elif issubclass(node.get_type_of_guarded_value(), types.CellType):
                is_subtree_tag_safe = check_tag_safety(node, (GetAttrGuardAccessor,))

                is_subtree_tag_safe &= all(
                    isinstance(accessor, GetAttrGuardAccessor)
                    and accessor.get_attr_name() == "cell_contents"
                    for accessor in node.get_accessors()
                )
                if is_subtree_tag_safe:
                    node.mark_tag_safe()
            elif (
                issubclass(node.get_type_of_guarded_value(), tuple)
                and node.get_source().endswith(dunder_attrs_assumed_constants)
                and config.assume_dunder_attributes_remain_unchanged
            ):
                # We trust tuples obtained from a function's __closure__ or
                # __defaults__. Any *other* tuple-valued attribute can be
                # silently replaced—for example:
                #
                #     foo.bar = (1, 2)      # original
                #     foo.bar = (3, 4)      # rebinding that our dict-tag optimisation won't see
                #
                # Therefore only tuples from __closure__ / __defaults__ participate in the
                # recursive-dict-tag optimization; all others are ignored.
                is_subtree_tag_safe = check_tag_safety(
                    node, (TupleGetItemGuardAccessor,)
                )
                if is_subtree_tag_safe:
                    node.mark_tag_safe()
            elif issubclass(node.get_type_of_guarded_value(), type):
                is_subtree_tag_safe = check_tag_safety(
                    node, (TypeDictGuardAccessor, TypeMROGuardAccessor)
                )
                if is_subtree_tag_safe:
                    node.mark_tag_safe()

            return tag_safe_roots, has_unoptimized_relational_guard

        def visit(node: GuardManager) -> tuple[list[GuardManager], bool]:
            if node is None:
                return [], False
            if isinstance(node, DictGuardManager):
                return visit_dict_manager(node)
            return visit_manager(node)

        tag_safe_roots, _ = visit(self.root)
        for node in tag_safe_roots:
            if issubclass(node.get_type_of_guarded_value(), torch.nn.Module):
                node.mark_tag_safe_root()

    def populate_diff_guard_manager(self) -> None:
        if self.diff_guard_root is not self.root:
            self.diff_guard_root = self.clone_with_chosen_sources(
                self.diff_guard_sources
            )

        # Ensure that C++ side points to the updated diff guard manager.  A new
        # GuardManagerWrapper is not cached yet, so this does nothing and the
        # CacheEntry constructor reads diff_guard_root instead.  On recompiles,
        # the guard managers already in the cache are updated in place.
        _update_diff_guard_root_manager(self)

    def clone_with_chosen_sources(
        self, chosen_sources: OrderedSet[str]
    ) -> RootGuardManager:
        def filter_fn(node_mgr: GuardManager) -> bool:
            return node_mgr.get_source() in chosen_sources

        return self.root.clone_manager(filter_fn)

    def get_guard_lines(self, guard: LeafGuard) -> list[str]:
        guard_name = guard.__class__.__name__
        parts = guard.verbose_code_parts()
        parts = [guard_name + ": " + part for part in parts]
        return parts

    def get_manager_line(
        self, guard_manager: GuardManager, accessor_str: str | None = None
    ) -> str:
        source = guard_manager.get_source()
        t = guard_manager.__class__.__name__
        s = t + ": source=" + source
        if accessor_str:
            s += ", " + accessor_str
        s += f", type={guard_manager.get_type_of_guarded_value()}"
        s += f", tag_safe=({guard_manager.is_tag_safe()}, {guard_manager.is_tag_safe_root()})"
        return s

    def construct_dict_manager_string(
        self, mgr: DictGuardManager, body: IndentedBufferWithPrefix
    ) -> None:
        for idx, (key_mgr, val_mgr) in sorted(mgr.get_key_value_managers().items()):
            body.writeline(f"KeyValueManager pair at index={idx}")
            with body.indent():
                if key_mgr:
                    body.writeline(f"KeyManager: {self.get_manager_line(key_mgr)}")
                    self.construct_manager_string(key_mgr, body)

                if val_mgr:
                    body.writeline(f"ValueManager: {self.get_manager_line(val_mgr)}")
                    self.construct_manager_string(val_mgr, body)

    def construct_manager_string(
        self, mgr: GuardManager, body: IndentedBufferWithPrefix
    ) -> None:
        with body.indent():
            for guard in mgr.get_leaf_guards():
                if isinstance(guard, RelationalGuard):
                    key = tuple(guard.verbose_code_parts())
                    if key not in self.printed_relational_guards:
                        self.printed_relational_guards.add(key)

                        body.writelines(self.get_guard_lines(guard))
                    else:
                        body.writelines(
                            [
                                guard.__class__.__name__,
                            ]
                        )
                else:
                    body.writelines(self.get_guard_lines(guard))

            # This works for both DictGuardManager and SubclassedDictGuardManager
            if isinstance(mgr, DictGuardManager):
                self.construct_dict_manager_string(mgr, body)

            # General case of GuardManager/RootGuardManager
            for accessor, child_mgr in zip(
                mgr.get_accessors(), mgr.get_child_managers()
            ):
                body.writeline(
                    self.get_manager_line(child_mgr, f"accessed_by={accessor.repr()}")
                )
                self.construct_manager_string(child_mgr, body)

    def __str__(self) -> str:
        with self._preserve_printed_relational_guards():
            body = IndentedBufferWithPrefix()
            body.tabwidth = 1
            body.writeline("", skip_prefix=True)
            body.writeline("TREE_GUARD_MANAGER:", skip_prefix=True)
            body.writeline("RootGuardManager")
            self.construct_manager_string(self.root, body)
            if hasattr(self.root, "get_epilogue_lambda_guards"):
                for guard in self.root.get_epilogue_lambda_guards():
                    body.writelines(self.get_guard_lines(guard))
            return body.getvalue()

    def check(self, x: Any) -> bool:
        return self.root.check(x)

    def check_verbose(self, x: Any) -> GuardDebugInfo:
        return self.root.check_verbose(x)

    def populate_code_parts_for_debugging(self) -> None:
        # This should be called when the guard manager is fully populated
        relational_guards_seen: set[tuple[str, ...]] = set()

        def get_code_parts(leaf_guard: LeafGuard) -> list[str]:
            code_parts = []
            for verbose_code_part in leaf_guard.verbose_code_parts():
                code_part = verbose_code_part.split("#")[0].rstrip()
                code_parts.append(code_part)
            return code_parts

        def add_code_parts(guard: LeafGuard) -> None:
            nonlocal relational_guards_seen
            if isinstance(guard, RelationalGuard):
                key = tuple(guard.verbose_code_parts())
                if key not in relational_guards_seen:
                    self.code_parts.extend(get_code_parts(guard))
                    relational_guards_seen.add(key)
            else:
                self.code_parts.extend(get_code_parts(guard))

        def visit(mgr: GuardManager) -> None:
            for guard in mgr.get_leaf_guards():
                add_code_parts(guard)

            for child_mgr in mgr.get_child_managers():
                visit(child_mgr)

        visit(self.root)
        for guard in self.root.get_epilogue_lambda_guards():
            add_code_parts(guard)


def from_numpy(a: Any) -> torch.Tensor:
    # If not numpy array, piggy back on e.g. tensor guards to check type
    # Re-enable torch function since we disable it on leaf guards
    # we need it to properly construct the tensor if a default device is set
    with torch.overrides._enable_torch_function():
        # pyrefly: ignore [missing-attribute]
        return torch.as_tensor(a) if isinstance(a, (np.generic, np.ndarray)) else a


_async_collective_tensor_type: type | None = None


def unwrap_async_collective_tensor(x: torch.Tensor) -> torch.Tensor:
    # Backing callable for UnwrapCollectiveTensorSource: yield an
    # AsyncCollectiveTensor's inner tensor and leave everything else unchanged,
    # so a graph traced on an ACT input is guarded against the unwrapped tensor.
    # Runs on the guard-eval hot path, so memoize the ACT type once resolved.
    global _async_collective_tensor_type
    if _async_collective_tensor_type is None:
        from torch._functorch._aot_autograd.utils import (
            get_loaded_async_collective_tensor_type,
        )

        _async_collective_tensor_type = get_loaded_async_collective_tensor_type()
    if (
        _async_collective_tensor_type is not None
        and type(x) is _async_collective_tensor_type
    ):
        return x.elem  # type: ignore[attr-defined]
    return x


# For user stack printing
@functools.cache
def uninteresting_files() -> set[str]:
    import torch._dynamo.external_utils
    import torch._dynamo.polyfills

    mods = [torch._dynamo.external_utils, torch._dynamo.polyfills]

    from torch._dynamo.polyfills.loader import POLYFILLED_MODULES

    # pyrefly: ignore [bad-argument-type]
    mods.extend(POLYFILLED_MODULES)

    return {inspect.getfile(m) for m in mods}


def _owned_tensor_storage(tensor: torch.Tensor) -> bool:
    # External buffers can wrap overlapping memory in separate non-resizable storages.
    with torch._C.DisableTorchFunction():
        return tensor.untyped_storage().resizable()


def _receiver_alias_pattern(receivers: tuple[object, ...]) -> tuple[int, ...]:
    positions: dict[int, int] = {}
    return tuple(
        positions.setdefault(id(receiver), index)
        for index, receiver in enumerate(receivers)
    )


_CLOSURE_VARS: dict[str, object] | None = None


def _get_closure_vars() -> dict[str, object]:
    global _CLOSURE_VARS
    if _CLOSURE_VARS is None:
        _CLOSURE_VARS = {
            "___check_type_id": check_type_id,
            "___receiver_alias_pattern": _receiver_alias_pattern,
            "___owned_tensor_storage": _owned_tensor_storage,
            "___check_obj_id": check_obj_id,
            "___odict_getitem": collections.OrderedDict.__getitem__,
            "___key_to_id": key_to_id,
            "___dict_version": dict_version,
            "___dict_contains": lambda a, b: dict.__contains__(b, a),
            "___ordered_dict_order": _ordered_dict_order,
            "___tuple_iterator_len": tuple_iterator_len,
            "___normalize_count_iter": normalize_count_iter,
            "___normalize_range_iter": normalize_range_iter,
            "___tuple_iterator_getitem": tuple_iterator_getitem,
            "___list_reverseiterator_len": list_reverseiterator_len,
            "___list_reverseiterator_backing_list": list_reverseiterator_backing_list,
            "___set_getitem": set_getitem,
            "___dataclass_fields": dataclass_fields,
            "___namedtuple_fields": lambda x: x._fields,
            "___get_torch_function_mode_stack_at": get_torch_function_mode_stack_at,
            "___get_current_stream": get_current_stream,
            "___slot_is_set": _slot_is_set,
            "___cow_tensor_matches": _cow_tensor_matches,
            "___has_no_tangent": _has_no_tangent,
            "__math_isnan": math.isnan,
            "__numpy_isnan": None if np is None else np.isnan,
            "inf": float("inf"),
            "__load_module": importlib.import_module,
            "utils_device": torch.utils._device,
            "device": torch.device,
            "___from_numpy": from_numpy,
            "___frozendict_items": frozendict_items,
            "___unwrap_async_collective_tensor": unwrap_async_collective_tensor,
            "___as_tensor": torch._as_tensor_fullprec,
            "torch": torch,
            "inspect": inspect,
        }
    return _CLOSURE_VARS


def _ast_unparse(node: ast.AST) -> str:
    return ast.unparse(node).replace("\n", "")


strip_function_call = torch._C._dynamo.strip_function_call


def _safe_type_repr(t: type[Any]) -> str:
    return type.__repr__(t)


def get_verbose_code_part(code_part: str, guard: Guard | None) -> str:
    extra = ""
    if guard is not None:
        if guard.user_stack:
            for fs in reversed(guard.user_stack):
                if fs.filename not in uninteresting_files():
                    extra = f"  # {format_frame(fs, line=True)}"
                    if len(extra) > 1024:
                        # For fx graphs, the line can be very long in case of
                        # torch.stack ops, where many inputs are set to None
                        # after the operation.  This increases the size of the
                        # guards log file.  In such cases, do not print the line
                        # contents.
                        extra = f"  # {format_frame(fs)}"
                    break
        elif guard.stack:
            summary = guard.stack.summary()
            if len(summary) > 0:
                extra = f"  # {format_frame(summary[-1])}"
            else:
                extra = "  # <unknown>"
    return f"{code_part:<60}{extra}"


_LIVE_SAVED_TENSORS_HOOKS = object()


def _saved_tensors_hooks_fingerprint(hooks: Any) -> tuple[str | None, ...] | None:
    """
    What AUTOGRAD_SAVED_TENSORS_HOOKS compares, named by content rather than id.

    A hook graph whose code does not pin down what it computes gets a None part,
    which a serialized guard never accepts.
    """
    from torch._functorch._aot_autograd.autograd_cache import check_node_safe

    if not torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable(
        hooks
    ):
        return None
    parts: list[str | None] = []
    for gm in hooks:
        h = hashlib.sha256(gm.code.encode())
        try:
            for node in gm.graph.nodes:
                # gm.code names a call_function target only by name; the
                # AOTAutograd cache's safety rule says which names that is
                # enough for, and an fx.wrap user_cache_hash names the body.
                # A call_method's name and receiver are both in gm.code.
                if node.op == "call_function":
                    check_node_safe(node)
                if (user_hash := node.meta.get("user_cache_hash")) is not None:
                    h.update(str(user_hash).encode())
        except Exception:
            # Anything check_node_safe cannot vouch for, including targets it
            # fails to introspect, is a cache bypass there and unverifiable here.
            parts.append(None)
            continue
        parts.append(h.hexdigest())
    return tuple(parts)


def get_verbose_code_parts(
    code_parts: str | list[str],
    guard: Guard | None,
    recompile_hint: str | None = None,
) -> list[str]:
    if not isinstance(code_parts, list):
        code_parts = [code_parts]

    verbose_code_parts = [
        get_verbose_code_part(code_part, guard) for code_part in code_parts
    ]

    # For CellContentsSource (or any source with a CellContentsSource ancestor),
    # add a hint explaining which closure variable is being checked.
    # This helps users understand which closure variable caused the guard failure.
    if guard is not None:
        if guard.recompile_hint is not None:
            recompile_hint = guard.recompile_hint
        closure_hint = _get_closure_var_hint(guard.originating_source)
        if closure_hint:
            recompile_hint = (
                f"{closure_hint}, {recompile_hint}" if recompile_hint else closure_hint
            )

    if recompile_hint:
        verbose_code_parts = [
            f"{part} (HINT: {recompile_hint})" for part in verbose_code_parts
        ]

    return verbose_code_parts


def _get_closure_var_hint(source: Source | None) -> str | None:
    """
    Walk up the source chain to find a CellContentsSource ancestor.
    Returns a hint like 'guard on "varname".attr' or None if not found.
    """
    if source is None:
        return None

    full_name = source.name
    current: Source | None = source
    while current is not None:
        if isinstance(current, CellContentsSource) and current.freevar_name:
            # Compute the path suffix by comparing names
            # e.g., full_name="x.__closure__[0].cell_contents.scale"
            #       current.name="x.__closure__[0].cell_contents"
            #       suffix=".scale"
            path_suffix = full_name[len(current.name) :]
            return f'guard on "{current.freevar_name}"{path_suffix}'
        current = current.base if isinstance(current, ChainedSource) else None
    return None


def convert_int_to_concrete_values(dim: Any) -> int | None:
    if dim is None:
        return None
    if not is_symbolic(dim):
        return dim
    else:
        if not isinstance(dim, torch.SymInt):
            raise AssertionError(f"Expected torch.SymInt, got {type(dim)}")
        node = dim.node
        if isinstance(node, SymNode) and node.shape_env is not None:
            expr = _get_placeholder_expr(node)
            # An unbacked input dim refined to a constant (e.g. by
            # torch._check(x.shape[0] == 1)) stays None, so TENSOR_MATCH does not
            # check it and the runtime assert enforces the value instead.
            if expr.is_Symbol and has_free_unbacked_symbols(expr):
                return None
        return node.maybe_as_int()


def convert_to_concrete_values(size_or_stride: Sequence[Any]) -> list[int | None]:
    return [convert_int_to_concrete_values(dim) for dim in size_or_stride]


def _guard_device_index_is_current(
    value: torch.Tensor, compile_on_one_rank: bool
) -> bool:
    """Whether this tensor's device index may be guarded as "the current device".

    Only under compile_on_one_rank, and only for an accelerator tensor. There the
    index is just the compiling rank's and carries no information: any tensor on a
    different accelerator was already refused while tracing, by
    _coor_check_tensor_device. cpu is left alone -- it is portable across ranks
    already, and its index is not a rank identity. Outside CooR several accelerator
    devices can legitimately be live at once, so there the index stays pinned.

    *compile_on_one_rank* comes from the traced graph's recorded state, not from the
    ambient config. Loading a serialized guard rebuilds it through here, and the two
    kinds of guard are not interchangeable: a relaxed one reloaded with CooR off
    would be rebuilt pinned and reject the very device it was saved to accept, and a
    pinned one reloaded with CooR on would be rebuilt relaxed and accept a device it
    was saved to reject.

    This deliberately does not compare against the current index. Guards are rebuilt
    when a serialized state is loaded on another rank, where the saved tensor carries
    the *saving* rank's device; anything derived from that comparison would be the
    wrong answer there. Keyed on the device type alone, the answer is the same on
    every rank, so there is nothing to record and replay.
    """
    if not compile_on_one_rank:
        return False
    acc = torch.accelerator.current_accelerator()
    return acc is not None and value.device.type == acc.type


def _stream_is_current(stream: torch.Stream) -> bool:
    # Identity only: the stream's type is guarded separately, while subclasses such
    # as torch.cuda.Stream override __eq__ to compare types too.
    acc = torch.accelerator.current_accelerator()
    if acc is None or stream.device.type != acc.type:
        return False
    return torch.Stream.__eq__(stream, get_current_stream(torch.device(acc.type)))


def get_tensor_guard_code_part(
    value: torch.Tensor,
    name: str,
    sizes: list[int | None],
    strides: list[int | None],
    pytype: type,
    dispatch_keys: DispatchKeySet,
    device_index_is_current: bool = False,
) -> str:
    dispatch_key = (
        dispatch_keys | torch._C._dispatch_tls_local_include_set()
    ) - torch._C._dispatch_tls_local_exclude_set()
    dtype = value.dtype
    # Render the relaxed form as "current" so diagnostics describe the
    # rank-relative runtime check rather than the compiling rank's device index.
    device_index: int | str | None = (
        "current" if device_index_is_current else value.device.index
    )
    requires_grad = value.requires_grad
    guard_str = (
        f"check_tensor({name}, {pytype.__qualname__}, {dispatch_key}, {dtype}, "
        f"device={device_index}, requires_grad={requires_grad}, size={sizes}, stride={strides})"
    )
    return guard_str


def get_key_index(dct: dict[Any, Any], key: object) -> int:
    # Ensure that we call dict.keys and not value.keys (which can call
    # overridden keys method). In the C++ guards, we relied on PyDict_Next
    # to traverse the dictionary, which uses the internal data structure and
    # does not call the overridden keys method.
    return list(builtin_dict_keys(dct)).index(key)


def get_key_index_source(source: Any, index: Any) -> str:
    return f"list(dict.keys({source}))[{index}]"


def raise_local_type_error(t: type) -> NoReturn:
    # A PackageError like the sibling checks in serialize_guards: a bypass, or
    # an error under strict_precompile, never an internal compiler error. The
    # message names the type only: repr(obj) is user code that can raise (one
    # caller runs outside the mapped dump) and can be a multi-KB nn.Module
    # printout.
    raise torch._dynamo.exc.PackageError(
        f"Type {t} cannot be saved "
        + "into torch.compile() package since it's defined in local scope. "
        + "Please define the class at global scope (top level of a module)."
    )


def should_optimize_getattr_on_nn_module(value: object) -> bool:
    return isinstance(value, torch.nn.Module)


@dataclasses.dataclass(frozen=True)
class NNModuleAttrAccessorInfo:
    # Represents where is the attr name is present in the nn module attribute
    # access

    # Tells that the attribute can be accessed via __dict__
    present_in_generic_dict: bool = False

    # Either the actual name or _parameters/_buffers/_modules
    l1_key: str | None = None

    # Actual parameter/buffer/submodule name
    l2_key: str | None = None


def getitem_on_dict_manager(
    source: DictGetItemSource | DictSubclassGetItemSource,
    base_guard_manager: DictGuardManager,
    base_example_value: Any,
    example_value: Any,
    guard_manager_enum: GuardManagerType,
) -> GuardManager:
    base_source_name = source.base.name
    if isinstance(source.index, ConstDictKeySource):
        index = source.index.index
    else:
        if not isinstance(base_example_value, dict):
            raise AssertionError(f"Expected dict, got {type(base_example_value)}")
        index = get_key_index(base_example_value, source.index)

    key_source = get_key_index_source(base_source_name, index)

    # Ensure that we call dict.keys and not value.keys (which can call
    # overridden keys method). In the C++ guards, we relied on PyDict_Next
    # to traverse the dictionary, which uses the internal data structure and
    # does not call the overridden keys method.
    key_example_value = list(builtin_dict_keys(base_example_value))[index]
    if isinstance(key_example_value, (int, str)):
        value_source = f"{base_source_name}[{key_example_value!r}]"
    else:
        value_source = f"{base_source_name}[{key_source}]"
    if not isinstance(source.index, ConstDictKeySource):
        # We have to insert a key manager guard here
        # TODO - source debug string is probably wrong here.
        base_guard_manager.get_key_manager(
            index=index,
            source=key_source,
            example_value=source.index,
            guard_manager_enum=GuardManagerType.GUARD_MANAGER,
        ).add_equals_match_guard(
            source.index, [f"{key_source} == {key_example_value!r}"], None
        )

    return base_guard_manager.get_value_manager(
        index=index,
        source=value_source,
        example_value=example_value,
        guard_manager_enum=guard_manager_enum,
    )


def match_on_id_for_tensor(guard: Guard) -> bool:
    source = guard.originating_source
    # For numpy tensors, always use TENSOR_MATCH because __from_numpy leads
    # to a new tensor every time and therefore id differs.
    if isinstance(source, NumpyTensorSource):
        return False

    if guard.is_specialized_nn_module():
        return True

    return source.is_dict_key() and not isinstance(source, GradSource)


# The ready to eval generated code (possibly multiple parts) for a guard, plus
# the original guard object that created it for provenance
@dataclasses.dataclass
class GuardCodeList:
    code_list: list[str]
    guard: Guard


class GuardManagerType(enum.Enum):
    GUARD_MANAGER = 1
    DICT_GUARD_MANAGER = 2


@functools.cache
def code_framelocals_names_reversed_cached(code: types.CodeType) -> list[str]:
    return list(reversed(code_framelocals_names(code)))


class GuardCheckSpec(NamedTuple):
    """Lightweight guard evaluation for subgraph reuse during tracing.

    WHY IS THIS NEEDED?
    Normal guards are collected during tracing, installed via GuardBuilder, and
    evaluated in C++ at runtime. GuardCheckSpec serves a different purpose: we
    want to evaluate a guard *during tracing* to check whether a previously
    traced partial subgraph can be reused. The guard is collected during the
    first trace of subgraph and then evaluated with a new source value before we
    begin tracing the second subgraph.

    Existing C++ guards don't satisfy this need because they're designed for
    runtime evaluation, not mid-trace comparisons with different source values.

    NB - This separate spec table *increases maintenance burden*, but each
    handler is small and the number of guard types is finite, so it's tractable.

    get_metadata_fn: (guard, value) -> metadata  — captures the minimum
        information from the guarded value at build time.
    eval_fn: (value, metadata) -> bool  — re-evaluates the guard at lookup
        time using a fresh value and the previously saved metadata.
    get_extra_sources_fn: optional ordered dependencies. Both functions receive the
        tuple (originating value, *dependency values) for a relational check.
    """

    get_metadata_fn: GuardCheckGetMetadataFn
    eval_fn: GuardCheckEvalFn
    # Relational checks receive (originating value, *dependency values).
    get_extra_sources_fn: Callable[[Guard], tuple[Source, ...]] | None = None


SKIP_GUARD = object()


# Used by TENSOR_MATCH guard check spec
def extract_tensor_metadata(t: torch.Tensor) -> tuple[Any, ...]:
    return (t.shape, t.stride(), t.dtype, t.device, t.requires_grad)


def _subclass_metadata_contains_tensor(metadata: Any) -> bool:
    if isinstance(metadata, torch.Tensor):
        return True

    node_type = pytree._get_node_type(metadata)
    if node_type not in pytree.SUPPORTED_NODES:
        return False

    if isinstance(metadata, collections.abc.Mapping):
        for key in metadata:
            if _subclass_metadata_contains_tensor(key):
                return True

    children, _ = pytree.SUPPORTED_NODES[node_type].flatten_fn(metadata)
    for child in children:
        if _subclass_metadata_contains_tensor(child):
            return True
    return False


def _validate_default_subclass_metadata_guard(metadata: Any, cls: type[Any]) -> None:
    if not _subclass_metadata_contains_tensor(metadata):
        return

    raise exc.InternalTorchDynamoError(
        f"Tensor subclass {cls.__module__}.{cls.__qualname__} returned Tensor "
        "metadata from __tensor_flatten__() but does not define "
        "__metadata_guard__. Dynamo's default tensor subclass metadata guard "
        "uses Python equality, which is not valid for Tensor metadata. Move "
        "tensor values to the inner tensor names returned by "
        "__tensor_flatten__(), or define a classmethod __metadata_guard__"
        "(original_metadata, current_metadata) to compare tensor metadata "
        "explicitly."
    )


# Used by TENSOR_SUBCLASS_METADATA_MATCH guard check spec.
# Unlike check_dtensor_spec below, this pair is only reached at trace time:
# TENSOR_SUBCLASS_METADATA_MATCH has its own inlined metadata_checker closure
# for the C++ path, so narrowing with a typing.cast is free here.
def extract_subclass_metadata(guard: Any, value: object) -> tuple[Any, ...]:
    cls = type(value)
    has_custom_guard = hasattr(value, "__metadata_guard__")
    metadata = cast("TraceableWrapperSubclass", value).__tensor_flatten__()[1]
    if not has_custom_guard:
        _validate_default_subclass_metadata_guard(metadata, cls)
    metadata = deepcopy(metadata)
    return (metadata, cls, has_custom_guard)


# Used by TENSOR_SUBCLASS_METADATA_MATCH guard check spec
def check_subclass_metadata(value: object, metadata: tuple[Any, ...]) -> bool:
    saved_metadata, cls, has_custom_guard = metadata
    subclass_metadata = cast("TraceableWrapperSubclass", value).__tensor_flatten__()[1]
    if has_custom_guard:
        return cls.__metadata_guard__(saved_metadata, subclass_metadata)
    return subclass_metadata == saved_metadata


# Used by DTENSOR_SPEC_MATCH guard check spec
def extract_dtensor_spec(guard: Any, value: object) -> Any:
    return deepcopy(value)


# Used by DTENSOR_SPEC_MATCH guard check spec
def check_dtensor_spec(value: object, metadata: Any) -> bool:
    # DTENSOR_SPEC_MATCH's lambda guard calls this on every guard evaluation,
    # so narrow with a suppression rather than a typing.cast, which would be a
    # real call on the check path.
    # pyrefly: ignore[missing-attribute]
    return value._check_equals(metadata, skip_shapes=True)


# Used by OPAQUE_OBJ_GUARD_FN_MATCH guard check spec
def extract_opaque_obj(guard: Any, value: object) -> Any:
    opaque_info = get_opaque_obj_info(type(value))
    if not opaque_info or not opaque_info.guard_fn:
        return None
    return deepcopy(opaque_info.guard_fn(value))


# Used by OPAQUE_OBJ_GUARD_FN_MATCH guard check spec
def check_opaque_obj(value: object, metadata: Any) -> bool:
    if metadata is None:
        return True
    opaque_info = get_opaque_obj_info(type(value))
    if not opaque_info or not opaque_info.guard_fn:
        return metadata is None
    return opaque_info.guard_fn(value) == metadata


# Used by CLOSURE_MATCH guard check spec
def extract_closure(guard: Any, value: object) -> Any:
    if type(value) is types.FunctionType and hasattr(value, "__code__"):
        return value.__code__
    return id(value)


# Used by CLOSURE_MATCH guard check spec
def check_closure(value: object, metadata: Any) -> bool:
    if type(value) is types.FunctionType and hasattr(value, "__code__"):
        return value.__code__ is metadata
    return id(value) == metadata


def _ordered_dict_key_signature(
    value: collections.OrderedDict[Any, Any],
) -> list[tuple[type[Any] | None, Any]]:
    from .variables.constant import ConstantVariable
    from .variables.dicts import _contains_nan

    # NaN-containing keys and nonliteral keys require identity matching.
    return [
        (type(key), key)
        if ConstantVariable.is_literal(key) and not _contains_nan(key)
        else (None, id(key))
        for key in collections.OrderedDict.keys(value)
    ]


def _ordered_dict_keys_match(
    value: collections.OrderedDict[Any, Any],
    signature: list[tuple[type[Any] | None, Any]],
) -> bool:
    if collections.OrderedDict.__len__(value) != len(signature):
        return False
    for key, (key_type, expected) in zip(
        collections.OrderedDict.keys(value), signature
    ):
        if key_type is None:
            if id(key) != expected:
                return False
        elif key is not expected and (
            type(key) is not key_type or not constants_identical(key, expected)
        ):
            return False
    return True


def _constant_subclass_base_value(value: object) -> Any:
    """Extract the base constant value from a constant subclass instance."""
    from .variables.user_defined import _CONSTANT_BASE_TYPES

    for t in _CONSTANT_BASE_TYPES:
        if isinstance(value, t):
            return t(value)  # pyrefly: ignore[bad-argument-type]
    raise TypeError(f"Not a constant subclass: {type(value)}")


def _nn_module_hook_membership(hooks: Any, flags: Any) -> tuple[bool, ...] | None:
    if not issubclass(type(hooks), dict) or not issubclass(type(flags), dict):
        return None
    hooks = cast(dict[Any, Any], hooks)
    if any(
        type(key) is not int for mapping in (hooks, flags) for key in dict.keys(mapping)
    ):
        return None
    if dict.__len__(flags) == 0:
        return (False,) * dict.__len__(hooks)
    return tuple(dict.__contains__(flags, key) for key in dict.keys(hooks))


def _nn_module_hook_membership_from_sources(
    values: tuple[Any, Any], hooks_name: str
) -> tuple[bool, ...] | None:
    module, flags = values
    return _nn_module_hook_membership(getattr(module, hooks_name, None), flags)


def _guard_create_fn_keyword(guard: Guard, name: str) -> Any:
    """Read a keyword bound into a guard's create_fn functools.partial."""
    create_fn = guard.create_fn
    if not isinstance(create_fn, functools.partial):
        raise TypeError(f"Guard create_fn is not a functools.partial: {create_fn}")
    return create_fn.keywords[name]


def register_guard_check_spec(
    get_metadata_fn: GuardCheckGetMetadataFn,
    eval_fn: GuardCheckEvalFn,
    *,
    get_extra_sources_fn: Callable[[Guard], tuple[Source, ...]] | None = None,
):
    """Attach a GuardCheckSpec to a guard method for auto-dispatch."""
    handler = GuardCheckSpec(
        get_metadata_fn=get_metadata_fn,
        eval_fn=eval_fn,
        get_extra_sources_fn=get_extra_sources_fn,
    )

    def decorator(fn):
        fn.guard_check_spec = handler
        return fn

    return decorator


def skip_guard_check_spec(fn):
    """Mark a guard method as skipped during auto-cache dispatch."""
    fn.guard_check_spec = SKIP_GUARD
    return fn


class UnsupportedGuardCheckSpec:
    """Sentinel for guards with no check spec yet.

    Raises NotImplementedError if get_metadata_fn/eval_fn are accidentally called.
    """

    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def get_metadata_fn(self):
        raise NotImplementedError(f"Guard check spec not implemented for {self._name}")

    @property
    def eval_fn(self):
        raise NotImplementedError(f"Guard check spec not implemented for {self._name}")


def unsupported_guard_check_spec(fn):
    """Mark a guard method as unsupported for auto-cache dispatch."""
    fn.guard_check_spec = UnsupportedGuardCheckSpec(fn.__name__)
    return fn


def _ordered_dict_order(value: object) -> tuple[int, ...] | None:
    if not issubclass(type(value), collections.OrderedDict):
        return None
    try:
        value = cast(collections.OrderedDict[Any, Any], value)
        return tuple(index for index, _, _ in enumerate_items_with_dict_position(value))
    except InvalidOrderedDict:
        return None


class GuardBuilder(GuardBuilderBase):
    def __init__(
        self,
        f_code: types.CodeType,
        id_ref: Callable[[object, str], int],
        source_ref: Callable[[Source], str],
        lookup_weakrefs: Callable[[object], weakref.ref[object] | None],
        local_scope: dict[str, object],
        global_scope: dict[str, object],
        guard_manager: GuardManagerWrapper,
        check_fn_manager: CheckFunctionManager,
        save_guards: bool = False,
        runtime_global_scope: dict[str, object] | None = None,
        guard_filter_fn: Callable[[Sequence[GuardFilterEntry]], Sequence[bool]]
        | None = None,
    ) -> None:
        self.f_code = f_code
        self.id_ref = id_ref
        self.source_ref = source_ref
        self.lookup_weakrefs = lookup_weakrefs
        self.scope: dict[str, dict[str, object]] = {"L": local_scope, "G": global_scope}
        self.src_get_value_cache: dict[Source, object] = {}
        # An EMPTY dict is a scope, not the absence of one: falling back on a
        # falsy dict would re-root a loaded artifact's guards at the globals
        # serialized with it.
        self.runtime_global_scope = (
            global_scope if runtime_global_scope is None else runtime_global_scope
        )
        self.scope["__builtins__"] = builtins.__dict__.copy()
        for (
            name,
            package_module,
        ) in torch.package.package_importer._package_imported_modules.items():
            name = name.replace(">", "_").replace("<", "_").replace(".", "_dot_")
            # Write the package module into the scope so that we can import it
            self.scope["__builtins__"][name] = package_module
            # Write the demangled name to the scope so that we can use it
            self.scope[name] = package_module
        self.guard_manager = guard_manager

        self.argnames: list[str] = []
        # Code is python expression strings generated for each guard
        self.code: list[GuardCodeList] = []
        # shape_env_code is only used by builder and is used for
        # shape env code.  This exists only because we need to make sure
        # shape env guards get run after tensor match guards (since the
        # tensor match guards make sure we actually have tensors)
        self.shape_env_code: list[GuardCodeList] = []

        # Collect the guard managers and debug info to insert no tensor aliasing
        # guards.
        self.no_tensor_aliasing_names: list[str] = []
        self.no_tensor_aliasing_sources: list[Source] = []
        self.no_tensor_aliasing_guard_managers: list[GuardManager] = []
        self.has_metadata_only_tensor = False

        self.check_fn_manager: CheckFunctionManager = check_fn_manager

        # Values the pickler must retain, independently of manager selection.
        self.guard_tree_values: dict[int, Any] = {}
        # Transient manager IDs select order sources; loading rebuilds their dictionary IDs.
        self.dict_guard_manager_ids: set[int] = set()
        # The plain tuples an EQUALS_MATCH reads whole, keyed by id and holding
        # the value so the id stays live; see Note [Reconstructing a function a
        # guard is rooted at] in GuardsStatePickler. Save-path only.
        self.value_guarded_containers: dict[int, Any] = {}
        self.saved_tensors_hooks_fingerprint: object = _LIVE_SAVED_TENSORS_HOOKS
        self.save_guards = save_guards
        self.guard_filter_fn = guard_filter_fn

        # Collect the ids of dicts which need key order guarding. source_name is
        # not sufficient because for nn modules, we can have different sources
        # to access the same object - self._module["param"] is same as
        # self.param.
        self.key_order_guarded_dict_ids = set()
        if self.check_fn_manager.output_graph is None:
            raise AssertionError("check_fn_manager.output_graph must not be None")
        for source in self.check_fn_manager.output_graph.guard_on_key_order:
            dict_obj = self.get(source)
            self.key_order_guarded_dict_ids.add(id(dict_obj))

        # Keep track of weak references of objects with ID_MATCH guard. This
        # info is stored alongside optimized_code and guard_manager and is used to
        # limit the number of cache entries with same ID_MATCH'd object.
        self.id_matched_objs: dict[str, ReferenceType[object]] = {}

        # Save the guard managers to avoid repeatedly traversing sources.
        self._cached_guard_managers: dict[str, GuardManager] = {}
        self._cached_duplicate_input_guards: set[tuple[str, str]] = set()
        self._pinned_immutable_types: dict[Source, type] = {}
        self._distinct_inputs: dict[Source, dict[Source, Guard]] = {}
        self.object_aliasing_guard_codes: list[tuple[str, str]] = []
        self.guard_nn_modules = config.guard_nn_modules and justknobs_check(
            "pytorch/compiler:guard_nn_modules"
        )
        self.already_added_code_parts: OrderedSet[str] = OrderedSet()

    def guard_on_dict_keys_and_ignore_order(
        self, example_value: dict[Any, Any], guard: Guard
    ) -> None:
        dict_mgr = self.get_guard_manager(guard)
        if isinstance(dict_mgr, DictGuardManager):
            raise NotImplementedError(
                "Not expecting a DictGuardManager. Seems like Dynamo incorrectly "
                f"added the dict to tx.output.guard_on_key_order for {guard.name}"
            )

        # Iterate over the dicts and install a dict_getitem_manager.
        dict_source = guard.originating_source.name

        # Ensure that we call dict.keys and not value.keys (which can call
        # overridden keys method). In the C++ guards, we relied on PyDict_Next
        # to traverse the dictionary, which uses the internal data structure and
        # does not call the overridden keys method.
        for key in builtin_dict_keys(example_value):
            if self.save_guards and type(key) is not str:
                self.guard_tree_values[id(key)] = key
            value = example_value[key]
            value_source = DictGetItemSource(guard.originating_source, index=key)
            guard_manager_enum = self.get_guard_manager_type(value_source, value)
            dict_mgr.dict_getitem_manager(
                key=key,
                source=f"{dict_source}[{key!r}]",
                example_value=value,
                guard_manager_enum=guard_manager_enum,
            )

    def guard_on_dict_keys_and_order(self, value: dict[Any, Any], guard: Guard) -> None:
        # Add key managers for the DictGuardManager. Then add either an
        # ID_MATCH or EQUALS_MATCH guard on the key.
        dict_mgr = self.get_guard_manager(guard)
        if not isinstance(dict_mgr, DictGuardManager):
            raise NotImplementedError(
                "Expecting a DictGuardManager. Seems like Dynamo forgot "
                f"to set the right guard manager enum for {guard.name}"
            )
        if not isinstance(dict_mgr, DictGuardManager):
            raise AssertionError(f"Expected DictGuardManager, got {type(dict_mgr)}")

        # Ensure that we call dict.keys and not value.keys (which can call
        # overridden keys method). In the C++ guards, we relied on PyDict_Next
        # to traverse the dictionary, which uses the internal data structure and
        # does not call the overridden keys method.
        for idx, key in enumerate(builtin_dict_keys(value)):
            if self.save_guards and type(key) is not str:
                self.guard_tree_values[id(key)] = key
            key_source = get_key_index_source(guard.name, idx)
            key_manager = dict_mgr.get_key_manager(
                index=idx,
                source=key_source,
                example_value=key,
                guard_manager_enum=GuardManagerType.GUARD_MANAGER,
            )
            if key_is_id(key):
                # Install ID_MATCH guard
                id_val = self.id_ref(key, key_source)
                key_manager.add_id_match_guard(
                    id_val,
                    get_verbose_code_parts(
                        f"__check_obj_id({key_source}, {id_val})", guard
                    ),
                    guard.user_stack,
                )
            else:
                # Install EQUALS_MATCH guard
                key_manager.add_equals_match_guard(
                    key,
                    get_verbose_code_parts(f"{key_source} == {key!r}", guard),
                    guard.user_stack,
                )

    @staticmethod
    def _get_generic_dict_manager_example_value(example_value: Any) -> Any | None:
        # due to a bug in 3.13.0 (introduced by https://github.com/python/cpython/pull/116115,
        # reported in https://github.com/python/cpython/issues/125608,
        # fixed by https://github.com/python/cpython/pull/125611), we cannot take
        # advantage of __dict__ versions to speed up guard checks.
        if (
            config.issue_3_13_0_warning
            and sys.version_info >= (3, 13)
            and sys.version_info < (3, 13, 1)
        ):
            warnings.warn(
                "Guards may run slower on Python 3.13.0. Consider upgrading to Python 3.13.1+.",
                RuntimeWarning,
            )
            return None
        return example_value

    def getattr_on_nn_module(
        self,
        source: AttrSource,
        base_guard_manager: GuardManager,
        base_example_value: Any,
        example_value: Any,
        base_source_name: str,
        source_name: str,
        guard_manager_enum: GuardManagerType,
    ) -> GuardManager:
        """
        This tries to avoid calling the expensive nn module custom getattr method by
        checking if the attribute is accessible via __dict__. For attributes that
        are not accessible via __dict__ (like descriptors), we fallback to
        PyObject_GetAttr.

        There are two cases that we optimize for
        1) attributes present directly in __dict__, e.g training.
        2) parameters/buffers/modules - they can be accessed via _parameters,
        _buffers, _modules keys in __dict__. For example, mod.linear can be
        accessed as mod.__dict__["_parameters"]["linear"]

        The most common and expensive case for nn module guards is of type
        mod.submod1.submod2.submod3.training. We avoid the python getattr of nn
        modules by going through the __dict__.
        """

        def getitem_on_dict_mgr(
            mgr: GuardManager,
            key: Any,
            source_name: str,
            base_example_value: Any,
            example_value: Any,
            guard_manager_enum: GuardManagerType,
        ) -> GuardManager:
            if isinstance(mgr, DictGuardManager):
                # Case where the user code relies on key order, e.g.,
                # named_parameters
                index = get_key_index(base_example_value, key)

                # Install the key manager and add equals match guard
                key_source = f"list(dict.keys({source_name}))[{index!r}]"
                mgr.get_key_manager(
                    index=index,
                    source=key_source,
                    example_value=key,
                    guard_manager_enum=GuardManagerType.GUARD_MANAGER,
                ).add_equals_match_guard(key, [f"{key_source} == {key!r}"], None)

                # Install the value manager
                return mgr.get_value_manager(
                    index=index,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
            else:
                return mgr.dict_getitem_manager(
                    key=key,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )

        attr_name = source.member
        mod_dict = base_example_value.__dict__

        all_class_attribute_names: set[str] = set()
        for x in inspect.getmro(base_example_value.__class__):
            all_class_attribute_names.update(x.__dict__.keys())

        accessor_info = NNModuleAttrAccessorInfo(False, None, None)

        if attr_name in mod_dict:
            accessor_info = NNModuleAttrAccessorInfo(True, attr_name, None)
        elif "_parameters" in mod_dict and attr_name in mod_dict["_parameters"]:
            accessor_info = NNModuleAttrAccessorInfo(True, "_parameters", attr_name)
        elif "_buffers" in mod_dict and attr_name in mod_dict["_buffers"]:
            accessor_info = NNModuleAttrAccessorInfo(True, "_buffers", attr_name)
        elif (
            attr_name not in all_class_attribute_names
            and "_modules" in mod_dict
            and attr_name in mod_dict["_modules"]
        ):
            # Check test_attr_precedence test - instance attributes always take precedence unless its an nn.Module.
            accessor_info = NNModuleAttrAccessorInfo(True, "_modules", attr_name)

        if not accessor_info.present_in_generic_dict:
            # The attribute can be accessed by __getattribute__ call, so rely on
            # PyObject_GetAttr
            return base_guard_manager.getattr_manager(
                attr=source.member,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        else:
            if not accessor_info.l1_key:
                raise AssertionError("accessor_info.l1_key must not be empty")
            l1_key = accessor_info.l1_key
            l2_key = accessor_info.l2_key

            # Set source strings for debug info
            mod_dict_source = f"{base_source_name}.__dict__"
            l1_source_name = l2_source_name = None
            l1_value = l2_value = None
            l1_guard_manager_enum = l2_guard_manager_enum = None
            if l2_key:
                l1_source = AttrSource(source.base, l1_key)
                l1_source_name = l1_source.name
                l1_value = mod_dict[l1_key]
                # do not guard on key order for _parameters etc unless the user code
                # actually needs the key order (e.g. calling named_parameters)
                l1_guard_manager_enum = self.get_guard_manager_type(l1_source, l1_value)

                l2_source_name = source_name
                l2_value = example_value
                l2_guard_manager_enum = self.get_guard_manager_type(
                    source, example_value
                )
            else:
                l1_source_name = source_name
                l1_value = example_value
                l1_guard_manager_enum = self.get_guard_manager_type(
                    source, example_value
                )

            # Get __dict__ accessor. No need to guard on dict key order, so use base
            # Guard Manager
            mod_generic_dict_manager = base_guard_manager.get_generic_dict_manager(
                source=mod_dict_source,
                example_value=self._get_generic_dict_manager_example_value(mod_dict),
                guard_manager_enum=GuardManagerType.GUARD_MANAGER,
            )

            l1_mgr = getitem_on_dict_mgr(
                mgr=mod_generic_dict_manager,
                key=l1_key,
                source_name=l1_source_name,
                base_example_value=mod_dict,
                example_value=l1_value,
                guard_manager_enum=l1_guard_manager_enum,
            )

            if l2_key:
                if l2_source_name is None or l2_guard_manager_enum is None:
                    raise AssertionError(
                        "l2_source_name and l2_guard_manager_enum must not be None"
                    )
                return getitem_on_dict_mgr(
                    mgr=l1_mgr,
                    key=l2_key,
                    source_name=l2_source_name,
                    base_example_value=l1_value,
                    example_value=l2_value,
                    guard_manager_enum=l2_guard_manager_enum,
                )
            return l1_mgr

    def requires_key_order_guarding(self, source: Source) -> bool:
        source_name = source.name
        if source_name == "":
            return False
        obj_id = id(self.get(source))
        return obj_id in self.key_order_guarded_dict_ids

    def get_guard_manager_type(
        self,
        source: Source,
        example_value: KeysView[Any]
        | set[Any]
        | frozenset[Any]
        | dict[Any, Any]
        | None,
    ) -> GuardManagerType:
        guard_manager_enum = GuardManagerType.GUARD_MANAGER
        example_type: type[object] = type(example_value)
        if self.requires_key_order_guarding(source):
            if issubclass(example_type, dict_keys):
                guard_manager_enum = GuardManagerType.DICT_GUARD_MANAGER
            elif issubclass(example_type, (set, frozenset)):
                # we don't need to guard on key order for set/frozenset
                # but the if above will be true for these types as set is
                # implemented using a dict in Dynamo
                guard_manager_enum = GuardManagerType.GUARD_MANAGER
            else:
                if not issubclass(example_type, dict):
                    raise AssertionError(f"Expected dict, got {type(example_value)}")
                guard_manager_enum = GuardManagerType.DICT_GUARD_MANAGER
        if self.save_guards and self.manager_guards_on_keys(guard_manager_enum):
            self.dict_guard_manager_ids.add(id(example_value))
        return guard_manager_enum

    def manager_guards_on_keys(self, mgr_enum: GuardManagerType) -> bool:
        return mgr_enum == GuardManagerType.DICT_GUARD_MANAGER

    def get_global_guard_manager(self) -> GuardManager:
        return self.guard_manager.root.globals_dict_manager(
            f_globals=self.runtime_global_scope,
            source="G",
            example_value=self.scope["G"],
            guard_manager_enum=GuardManagerType.GUARD_MANAGER,
        )

    def get_guard_manager_from_source(self, source: Source) -> GuardManager:
        if isinstance(source, SkipGuardSource):
            # A relational check can depend on a skipped source without guarding it alone.
            return self.get_guard_manager_from_source(source.base)
        root_guard_manager = self.guard_manager.root

        example_value = None
        source_name = source.name

        if source_name != "" and source_name in self._cached_guard_managers:
            return self._cached_guard_managers[source_name]

        if source_name != "":
            example_value = self.get(source)
            self.guard_tree_values[id(example_value)] = example_value
            # A guard rooted at a bound method reads through method.__func__,
            # which _reduce_bound_method carries explicitly, so the function must
            # be registered before pickle can reach it: an unseeded fqn-mismatched
            # func reduces to _Missing and the load AttributeErrors on it. Every
            # method anywhere in the guard tree passes here before anything is
            # pickled, so this one seed suffices. Only a plain function can be
            # rebuilt by value (the reducer's isfunction branch), so only that is
            # seeded; a partial or builtin __func__ would merely be kept verbatim
            # wherever else it appears. The serializer is the only reader, hence
            # the save_guards gate. See Note [Reconstructing a function a guard
            # is rooted at] in GuardsStatePickler for the rebuild rule.
            if self.save_guards and inspect.ismethod(example_value):
                func = example_value.__func__
                if inspect.isfunction(func):
                    self.guard_tree_values[id(func)] = func

        guard_manager_enum = self.get_guard_manager_type(source, example_value)

        # Get base manager related information
        base_source_name = None
        base_example_value = None
        base_guard_manager = None
        base_guard_manager_enum = GuardManagerType.GUARD_MANAGER
        if isinstance(source, ChainedSource):
            base_source_name = source.base.name
            base_example_value = self.get(source.base)
            base_guard_manager = self.get_guard_manager_from_source(source.base)
            base_guard_manager_enum = self.get_guard_manager_type(
                source.base, base_example_value
            )

        # Use istype instead of isinstance to check for exact type of source.
        if istype(source, LocalSource):
            framelocals_idx = get_framelocals_idx(self.f_code, source.local_name)
            out = root_guard_manager.framelocals_manager(
                key=(source.local_name, framelocals_idx),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, GlobalSource):
            # Global manager accepts a dict but it is not a DictGuardManager
            # because globals dict is big and we typically guard on a very
            # selected items on globals.
            out = self.get_global_guard_manager().dict_getitem_manager(
                key=source.global_name,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, GlobalWeakRefSource):
            out = self.get_global_guard_manager().global_weakref_manager(
                global_name=source.global_name,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, GlobalStateSource):
            # Don't do anything here. We guard on global state completely in
            # C++. So just return the root mgr.
            return root_guard_manager
        elif istype(source, ShapeEnvSource):
            return root_guard_manager
        elif istype(source, TypeSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.type_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, TypeDictSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.type_dict_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, TypeMROSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.type_mro_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(
            source,
            (
                OptimizerSource,
                NNModuleSource,
                UnspecializedNNModuleSource,
                UnspecializedBuiltinNNModuleSource,
                FSDPNNModuleSource,
            ),
        ):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager
        elif istype(source, ImportSource):
            module = importlib.import_module(source.module_name)
            out = root_guard_manager.lambda_manager(
                python_lambda=lambda _, m=module: m,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, TorchFunctionModeStackSource):
            out = root_guard_manager.lambda_manager(
                python_lambda=lambda _: get_torch_function_mode_stack_at(
                    source._get_index()
                ),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, CurrentStreamSource):
            out = root_guard_manager.lambda_manager(
                python_lambda=lambda _: get_current_stream(source.device),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, GradSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.grad_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, GenericAttrSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.generic_getattr_manager(
                attr=source.member,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(
            source, (AttrSource, CellContentsSource, UnspecializedParamBufferSource)
        ):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            if not isinstance(source, AttrSource):
                raise AssertionError(f"Expected AttrSource, got {type(source)}")
            if should_optimize_getattr_on_nn_module(base_example_value):
                if not base_source_name:
                    raise AssertionError("base_source_name must not be empty")
                out = self.getattr_on_nn_module(
                    source,
                    base_guard_manager,
                    base_example_value,
                    example_value,
                    base_source_name,
                    source_name,
                    guard_manager_enum,
                )
            else:
                out = base_guard_manager.getattr_manager(
                    attr=source.member,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
        elif istype(source, (DictGetItemSource, DictSubclassGetItemSource)):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            if not isinstance(base_example_value, (dict, collections.OrderedDict)):
                raise AssertionError(
                    f"Expected dict or OrderedDict, got {type(base_example_value)}"
                )
            if not isinstance(source, (DictGetItemSource, DictSubclassGetItemSource)):
                raise AssertionError(
                    f"Expected DictGetItemSource or DictSubclassGetItemSource, got {type(source)}"
                )
            if isinstance(base_guard_manager, DictGuardManager):
                if not self.manager_guards_on_keys(base_guard_manager_enum):
                    raise AssertionError("DictGuardManager must guard on keys")
                out = getitem_on_dict_manager(
                    source,
                    base_guard_manager,
                    base_example_value,
                    example_value,
                    guard_manager_enum,
                )
            else:
                if isinstance(source.index, ConstDictKeySource):
                    raise RuntimeError(
                        "Expecting clean index here. Likely Dynamo forgot to mark"
                        " a dict as guard_on_key_order"
                    )
                out = base_guard_manager.dict_getitem_manager(
                    key=source.index,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
        elif istype(source, TensorPropertySource):
            out = getattr(
                base_guard_manager,
                f"tensor_property_{source.prop.name.lower()}_manager",
            )(
                idx=source.idx,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, IndexedSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")

            out = base_guard_manager.indexed_manager(
                idx=source.idx,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, ListGetItemSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.list_getitem_manager(
                key=source.index,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, GetItemSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            if isinstance(base_example_value, (dict, collections.OrderedDict)):
                raise AssertionError("Use DictGetItemSource")
            if isinstance(base_example_value, list) and not source.index_is_slice:
                out = base_guard_manager.list_getitem_manager(
                    key=source.index,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
            elif isinstance(base_example_value, tuple) and not source.index_is_slice:
                out = base_guard_manager.tuple_getitem_manager(
                    key=source.index,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
            else:
                index = source.index
                if source.index_is_slice:
                    index = source.unpack_slice()
                out = base_guard_manager.getitem_manager(
                    key=index,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
        elif istype(source, DefaultsSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            if not base_source_name:
                raise AssertionError("base_source_name must not be empty")
            if not callable(base_example_value):
                raise AssertionError("base_example_value must be callable")
            if not source.is_kw:
                out = base_guard_manager.func_defaults_manager(
                    source=base_source_name,
                    example_value=base_example_value.__defaults__,
                    guard_manager_enum=GuardManagerType.GUARD_MANAGER,
                ).getitem_manager(
                    key=source.idx_key,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
            else:
                # kwdefauts is a dict, so use a DictGuardManager
                kwdefaults = base_example_value.__kwdefaults__
                if base_source_name is None:
                    raise AssertionError("base_source_name must not be None")
                kw_source = base_source_name + ".__kwdefaults__"

                # kwdefaults is a dict. No need to guard on dict order.
                dict_mgr = base_guard_manager.func_kwdefaults_manager(
                    source=kw_source,
                    example_value=kwdefaults,
                    guard_manager_enum=GuardManagerType.GUARD_MANAGER,
                )
                if isinstance(dict_mgr, DictGuardManager):
                    raise AssertionError("Expected non-DictGuardManager for kwdefaults")

                out = dict_mgr.dict_getitem_manager(
                    key=source.idx_key,
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
        elif istype(source, ObjectHashSource):
            if base_guard_manager is None:
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=object.__hash__,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, FrozenDictItemsSource):
            if base_guard_manager is None:
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=frozendict_items,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, NumpyTensorSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=from_numpy,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, SubclassAttrListSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: x.__tensor_flatten__()[0],
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, UnwrapCollectiveTensorSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=unwrap_async_collective_tensor,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, FlattenScriptObjectSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: x.__obj_flatten__(),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, ScriptObjectQualifiedNameSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: x._type().qualified_name(),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, MappingProxyMappingSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            # TODO: migrate this to a C++ accessor that reads the proxy's mapping.
            out = base_guard_manager.lambda_manager(
                python_lambda=_mapping_proxy_mapping,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, AttrProxySource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: x.get_base(),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, CallMethodItemSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: x.item(),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, ContextVarGetSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            if source.has_default:
                default_val = source.default_value
                out = base_guard_manager.lambda_manager(
                    python_lambda=lambda x, d=default_val: x.get(d),
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
            else:
                out = base_guard_manager.lambda_manager(
                    python_lambda=lambda x: x.get(),
                    source=source_name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
        elif istype(source, FloatTensorSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: torch._as_tensor_fullprec(x),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, TupleIteratorGetItemSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.tuple_iterator_getitem_manager(
                index=source.index,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, ListReverseIteratorBackingListSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=list_reverseiterator_backing_list,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif isinstance(source, ConstDictKeySource):
            if not isinstance(base_guard_manager, DictGuardManager):
                raise AssertionError(
                    "ConstDictKeySource can only work on DictGuardManager"
                )
            out = base_guard_manager.get_key_manager(
                index=source.index,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, NonSerializableSetGetItemSource):
            if not base_guard_manager:
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.set_getitem_manager(
                index=source.index,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, WeakRefCallSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.weakref_call_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, CallFunctionNoArgsSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.call_function_no_args_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, DataclassFieldsSource):
            if not base_guard_manager:
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: dataclass_fields(x),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, NamedTupleFieldsSource):
            if not base_guard_manager:
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: x._fields,
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, CodeSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.code_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, ClosureSource):
            if not base_guard_manager:  # to make mypy happy
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.closure_manager(
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        elif istype(source, DynamicScalarSource):
            if not base_guard_manager:
                raise AssertionError("base_guard_manager must not be None")
            out = base_guard_manager.lambda_manager(
                python_lambda=lambda x: int(x),
                source=source_name,
                example_value=example_value,
                guard_manager_enum=guard_manager_enum,
            )
        else:
            raise AssertionError(
                f"missing guard manager builder {source} - {source.name}"
            )

        self._cached_guard_managers[source.name] = out
        return out

    def get_guard_manager(self, guard: Guard) -> GuardManager:
        return self.get_guard_manager_from_source(guard.originating_source)

    def add_python_lambda_leaf_guard_to_root(
        self,
        code_parts: list[str],
        verbose_code_parts: list[str],
        closure_vars: dict[str, object] | None = None,
        is_epilogue: bool = True,
    ) -> None:
        if closure_vars is None:
            closure_vars = _get_closure_vars()
        # Adds a lambda leaf guard to the root guard manager. It wraps the
        # code_parts in a function object which is then passed on to the leaf
        # guard.
        make_guard_fn_args = ", ".join(closure_vars.keys())
        pycode, code = _compile_guard(tuple(code_parts), make_guard_fn_args)
        out: dict[str, Any] = {}
        # The dict the C++ globals tree is rooted at, so a G['NAME'] in a lambda
        # guard and in an accessor guard read the same scope on a loaded artifact.
        globals_for_guard_fn = {"G": self.runtime_global_scope}
        guards_log.debug("Python shape guard function:\n%s", pycode)
        exec(code, globals_for_guard_fn, out)
        guard_fn = out["___make_guard_fn"](*closure_vars.values())
        if is_epilogue:
            # Epilogue guards are run after all the other guards have finished.
            # If epilogue guards contain a getattr or getitem access, one of the
            # other guards would fail preventing the epilogue guards to run.
            self.guard_manager.root.add_epilogue_lambda_guard(
                guard_fn,
                verbose_code_parts,
                None,
            )
        else:
            self.guard_manager.root.add_lambda_guard(guard_fn, verbose_code_parts, None)

    # Warning: use this with care!  This lets you access what the current
    # value of the value you are guarding on is.  You probably don't want
    # to actually durably save this value though (because it's specific
    # to this frame!)  Instead, you should be reading out some property
    # (like its type) which is what you permanently install into the
    # guard code.
    def get(
        self,
        guard_or_source: Guard | Source,
        closure_vars: dict[str, Any] | None = None,
    ) -> Any:
        if isinstance(guard_or_source, Source):
            src = guard_or_source
        else:
            src = guard_or_source.originating_source
        if closure_vars is None:
            closure_vars = _get_closure_vars()
        ret = src.get_value(self.scope, closure_vars, self.src_get_value_cache)
        return ret

    # Registers the usage of the source name referenced by the
    # string (or stored in the Guard) as being guarded upon.  It's important
    # to call this before generating some code that makes use of 'guard',
    # because without this call, we won't actually bind the variable
    # you reference in the actual guard closure (oops!)
    def arg_ref(self, guard: str | Guard) -> str:
        name: str
        if isinstance(guard, str):
            name = guard
        else:
            name = guard.name
        base = strip_function_call(name)
        if base not in self.argnames:
            is_valid = torch._C._dynamo.is_valid_var_name(base)
            if is_valid:
                if is_valid == 2:
                    log.warning("invalid var name: %s", guard)
                self.argnames.append(base)

        return name

    def _guard_on_attribute(
        self,
        guard: Guard,
        attr_name: str,
        guard_fn: Callable[[GuardBuilderBase, Guard], Any],
    ) -> None:
        if attr_name == "__code__":
            attr_source = CodeSource(guard.originating_source)
        else:
            attr_source = AttrSource(guard.originating_source, attr_name)  # type: ignore[assignment]
        # Copy the stack info
        new_guard = Guard(
            attr_source, guard_fn, stack=guard.stack, user_stack=guard.user_stack
        )
        new_guard.create(self)

    # Note: the order of the guards in this file matters since we sort guards on the same object by lineno

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: (
            _guard_create_fn_keyword(guard, "attr"),
            hasattr(value, _guard_create_fn_keyword(guard, "attr")),
        ),
        eval_fn=lambda value, metadata: hasattr(value, metadata[0]) == metadata[1],
    )
    def HASATTR(self, guard: Guard, attr: str | None = None) -> None:
        if attr is None:
            raise AssertionError("attr must not be None for HASATTR guard")
        source = guard.originating_source
        if isinstance(source, NNModuleSource):
            source = source.base

        ref = self.arg_ref(guard)
        val = hasattr(self.get(guard), attr)
        code = None
        if val:
            code = f"hasattr({ref}, {attr!r})"
        else:
            code = f"not hasattr({ref}, {attr!r})"

        if code in self.already_added_code_parts:
            return

        self._set_guard_export_info(
            guard, [code], provided_guarded_object=self.get(guard)
        )

        base_manager = self.get_guard_manager_from_source(source)
        # An exact dict has no instance attributes and its manager checks its type.
        if isinstance(base_manager, DictGuardManager) and type(self.get(guard)) is dict:
            return
        if val:
            # Just install a getattr manager. GetAttrGuardAccessor itself
            # acts as hasattr guard.
            attr_source = AttrSource(source, attr)
            example_value = self.get(attr_source)
            base_example_value = self.get(guard)
            guard_manager_enum = self.get_guard_manager_type(attr_source, example_value)

            # if the base value is nn.Module, check if we can speedup the
            # guard by going through __dict__ attrs.
            if should_optimize_getattr_on_nn_module(base_example_value):
                self.getattr_on_nn_module(
                    attr_source,
                    base_manager,
                    base_example_value,
                    example_value,
                    source.name,
                    attr_source.name,
                    guard_manager_enum,
                )
            else:
                base_manager.getattr_manager(
                    attr=attr,
                    source=guard.name,
                    example_value=example_value,
                    guard_manager_enum=guard_manager_enum,
                )
        else:
            base_manager.add_no_hasattr_guard(
                attr, get_verbose_code_parts(code, guard), guard.user_stack
            )
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(guard, "attr"),
        eval_fn=lambda value, metadata: metadata not in value.__dict__,
    )
    def NOT_PRESENT_IN_GENERIC_DICT(
        self, guard: Guard, attr: str | None = None
    ) -> None:
        if attr is None:
            raise AssertionError(
                "attr must not be None for NOT_PRESENT_IN_GENERIC_DICT guard"
            )
        ref = self.arg_ref(guard)
        val = self.get(guard)

        base_manager = self.get_guard_manager(guard)

        code = f"not ___dict_contains({attr!r}, {ref}.__dict__)"
        if code in self.already_added_code_parts:
            return

        mod_dict_source = f"{guard.name}.__dict__"
        mod_generic_dict_manager = base_manager.get_generic_dict_manager(
            source=mod_dict_source,
            example_value=self._get_generic_dict_manager_example_value(val.__dict__),
            guard_manager_enum=GuardManagerType.GUARD_MANAGER,
        )

        mod_generic_dict_manager.add_dict_contains_guard(
            False,
            attr,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: type(value),
        eval_fn=lambda value, metadata: type(value) is metadata,
    )
    def TYPE_MATCH(self, guard: Guard) -> None:
        # ___check_type_id is same as `id(type(x)) == y`
        value = self.get(guard)
        t = maybe_get_fake_pytype(value) or type(value)

        if t.__qualname__ != t.__name__:
            # A local-scope type cannot be serialized; serialize_guards raises
            # for it, naming this type rather than re-reading the value.
            guard._unserializable = t

        obj_id = self.id_ref(t, f"type({guard.name})")
        type_repr = _safe_type_repr(t)
        code = f"___check_type_id({self.arg_ref(guard)}, {obj_id}), type={type_repr}"
        self._set_guard_export_info(guard, [code])

        self.get_guard_manager(guard).add_type_match_guard(
            obj_id,
            get_verbose_code_parts(
                code, guard, recompile_hint=f"type {t.__qualname__}"
            ),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: type(
            value.real_obj if isinstance(value, FakeScriptObject) else value
        ),
        eval_fn=lambda value, metadata: type(
            value.real_obj if isinstance(value, FakeScriptObject) else value
        )
        is metadata,
    )
    def FAKE_SCRIPT_TYPE_MATCH(self, guard: Guard) -> None:
        # Like TYPE_MATCH, but for sources that may resolve to either a
        # FakeScriptObject (during outer AOTAutograd tracing) or the
        # underlying real opaque object (at runtime). The C++ leaf guard
        # unwraps FakeScriptObject before comparing types.
        value = self.get(guard)
        if isinstance(value, FakeScriptObject):
            t = type(value.real_obj)
        else:
            t = type(value)

        if t.__qualname__ != t.__name__:
            guard._unserializable = t

        obj_id = self.id_ref(t, f"type({guard.name})")
        type_repr = _safe_type_repr(t)
        code = f"___check_fake_script_type({self.arg_ref(guard)}, {obj_id}), type={type_repr}"
        self._set_guard_export_info(guard, [code])

        self.get_guard_manager(guard).add_fake_script_type_match_guard(
            FakeScriptObject,
            obj_id,
            get_verbose_code_parts(
                code, guard, recompile_hint=f"type {t.__qualname__}"
            ),
            guard.user_stack,
        )

    # Dict versions change on any mutation, so a version captured during one
    # trace is meaningless for a later subgraph reuse check.
    @unsupported_guard_check_spec
    def DICT_VERSION(self, guard: Guard) -> None:
        # ___check_dict_version is same as `dict_version(x) == y`
        ref = self.arg_ref(guard)
        val = self.get(guard)
        version = dict_version(self.get(guard))
        code = f"___dict_version({ref}) == {version}"
        self._set_guard_export_info(guard, [code])

        # TODO(anijain2305) - Delete this when DictGuardManager uses tags
        # for dicts.
        self.get_guard_manager(guard).add_dict_version_guard(
            val, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(guard, "key"),
        eval_fn=lambda value, metadata: metadata in value,
    )
    def DICT_CONTAINS(self, guard: Guard, key: str) -> None:
        dict_ref = self.arg_ref(guard)

        code = f"___dict_contains({key!r}, {dict_ref})"
        if code in self.already_added_code_parts:
            return
        self._set_guard_export_info(guard, [code])
        reason = (
            f"Dictionary {dict_ref} must contain key {key!r}; Dynamo specialized the "
            "compiled code on this key being present."
        )

        self.get_guard_manager(guard).add_dict_contains_guard(
            True,
            key,
            get_verbose_code_parts(code, guard, recompile_hint=reason),
            guard.user_stack,
        )
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(guard, "key"),
        eval_fn=lambda value, metadata: metadata not in value,
    )
    def DICT_NOT_CONTAINS(self, guard: Guard, key: str) -> None:
        dict_ref = self.arg_ref(guard)

        code = f"not ___dict_contains({key!r}, {dict_ref})"
        if code in self.already_added_code_parts:
            return
        self._set_guard_export_info(guard, [code])
        source = guard.originating_source
        if isinstance(source, TypeDictSource):
            owner = self._pinned_immutable_types.get(source.base)
            if owner is not None and key not in get_type_dict_no_user_code(owner):
                # The retained class guard pins this immutable namespace after filtering.
                return
        reason = (
            f"Dictionary {dict_ref} must not contain key {key!r}; Dynamo specialized "
            "the compiled code on this key being absent."
        )

        self.get_guard_manager(guard).add_dict_contains_guard(
            False,
            key,
            get_verbose_code_parts(code, guard, recompile_hint=reason),
            guard.user_stack,
        )
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(guard, "key"),
        eval_fn=lambda value, metadata: metadata in value,
    )
    def SET_CONTAINS(self, guard: Guard, key: object) -> None:
        set_ref = self.arg_ref(guard)
        item = key

        code = f"set.__contains__({set_ref}, {item!r})"
        if code in self.already_added_code_parts:
            return

        self._set_guard_export_info(guard, [code])
        reason = (
            f"Set {set_ref} must contain item {item!r}; Dynamo specialized the "
            "compiled code on this item being present."
        )

        self.get_guard_manager(guard).add_set_contains_guard(
            True,
            item,
            get_verbose_code_parts(code, guard, recompile_hint=reason),
            guard.user_stack,
        )
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(guard, "key"),
        eval_fn=lambda value, metadata: metadata not in value,
    )
    def SET_NOT_CONTAINS(self, guard: Guard, key: object) -> None:
        set_ref = self.arg_ref(guard)
        item = key

        code = f"not set.__contains__({set_ref}, {item!r})"
        if code in self.already_added_code_parts:
            return

        self._set_guard_export_info(guard, [code])
        reason = (
            f"Set {set_ref} must not contain item {item!r}; Dynamo specialized the "
            "compiled code on this item being absent."
        )

        self.get_guard_manager(guard).add_set_contains_guard(
            False,
            item,
            get_verbose_code_parts(code, guard, recompile_hint=reason),
            guard.user_stack,
        )
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value == metadata,
    )
    def BOOL_MATCH(self, guard: Guard) -> None:
        # checks val == True or val == False
        ref = self.arg_ref(guard)
        val = self.get(guard)
        if not istype(val, bool):
            raise AssertionError(f"Expected bool, got {type(val)}")
        code = [f"{ref} == {val!r}"]
        self._set_guard_export_info(guard, code)

        if val:
            self.get_guard_manager(guard).add_true_match_guard(
                get_verbose_code_parts(code, guard), guard.user_stack
            )
        else:
            self.get_guard_manager(guard).add_false_match_guard(
                get_verbose_code_parts(code, guard), guard.user_stack
            )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: (
            _guard_create_fn_keyword(guard, "name"),
            _guard_create_fn_keyword(guard, "present"),
        ),
        eval_fn=lambda value, metadata: _slot_is_set(value, metadata[0]) is metadata[1],
    )
    def SLOT_PRESENCE(self, guard: Guard, *, name: str, present: bool) -> None:
        code = f"___slot_is_set({self.arg_ref(guard)}, {name!r}) is {present}"
        if code in self.already_added_code_parts:
            return
        self.already_added_code_parts.add(code)
        self._set_guard_export_info(guard, [code])
        self.get_guard_manager(guard).add_lambda_guard(
            lambda value: _slot_is_set(value, name) is present,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _try_is_cow_tensor(value),
        eval_fn=lambda value, metadata: _cow_tensor_matches(value, metadata),
    )
    def COW_TENSOR_MATCH(self, guard: Guard) -> None:
        expected = _try_is_cow_tensor(self.get(guard))
        if not isinstance(expected, bool):
            raise AssertionError("COW_TENSOR_MATCH requires a plain Tensor")

        def guard_fn(x: object) -> bool:
            return _cow_tensor_matches(x, expected)

        code = f"___cow_tensor_matches({self.arg_ref(guard)}, {expected!r})"
        self._set_guard_export_info(guard, [code])
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(
            guard, "expected"
        ),
        eval_fn=lambda value, metadata: (
            isinstance(value, torch.Tensor)
            and torch._C._is_fake_tensor(value) == metadata
        ),
    )
    def FAKE_TENSOR_MATCH(self, guard: Guard, expected: bool | None = None) -> None:
        # Whether the tensor is a C++ fake, which TENSOR_MATCH does not check.
        # expected is bound into the guard rather than read from the value,
        # which is a stand-in when the guard is rebuilt from saved state.
        if expected is None:
            raise AssertionError("expected must not be None for FAKE_TENSOR_MATCH")
        code = [f"torch._C._is_fake_tensor({self.arg_ref(guard)}) == {expected!r}"]
        self._set_guard_export_info(guard, code)
        self.get_guard_manager(guard).add_fake_tensor_match_guard(
            expected, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: None,
        eval_fn=lambda value, metadata: _has_no_tangent(value),
    )
    def NO_TANGENT_MATCH(self, guard: Guard) -> None:
        code = f"___has_no_tangent({self.arg_ref(guard)})"
        self._set_guard_export_info(guard, [code])
        self.get_guard_manager(guard).add_lambda_guard(
            _has_no_tangent, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: None,
        eval_fn=lambda value, metadata: value is None,
    )
    def NONE_MATCH(self, guard: Guard) -> None:
        # checks `val is None`
        ref = self.arg_ref(guard)
        val = self.get(guard)
        if val is not None:
            raise AssertionError(f"Expected None, got {type(val)}")
        code = [f"{ref} is None"]
        self._set_guard_export_info(guard, code)

        self.get_guard_manager(guard).add_none_match_guard(
            get_verbose_code_parts(code, guard), guard.user_stack
        )

    @unsupported_guard_check_spec
    def DEEPCOPY_MEMO_CONTAINS_ID(
        self, guard: Guard, tokens: tuple[int, ...], present: bool
    ) -> None:
        # Memo tokens may come from arbitrary input computations.
        self.guard_manager.diff_guard_root = self.guard_manager.root
        excluded = frozenset(tokens)
        code = [f"(id({self.arg_ref(guard)}) in {tokens!r}) == {present}"]
        self._set_guard_export_info(guard, code)
        self.get_guard_manager(guard).add_lambda_guard(
            lambda value: (id(value) in excluded) == present,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value is metadata,
    )
    def ID_MATCH(self, guard: Guard, recompile_hint: str | None = None) -> None:
        # TODO - Run a CI with the following uncommented to find the remaining places
        # val = self.get(guard)
        # if inspect.isclass(val):
        #     raise AssertionError(f"{guard.name} is a class, use CLASS_MATCH guard")
        # if inspect.ismodule(val):
        #     raise AssertionError(f"{guard.name} is a module, use MODULE_MATCH guard")
        return self.id_match_unchecked(guard, recompile_hint)

    def id_match_unchecked(
        self, guard: Guard, recompile_hint: str | None = None
    ) -> None:
        # ___check_obj_id is same as `id(x) == y`
        if isinstance(guard.originating_source, TypeSource):
            # optional optimization to produce cleaner/faster guard code
            return self.TYPE_MATCH(
                Guard(guard.originating_source.base, GuardBuilder.TYPE_MATCH)  # type: ignore[arg-type]
            )

        ref = self.arg_ref(guard)
        val = self.get(guard)
        id_val = self.id_ref(val, guard.name)
        type_repr = _safe_type_repr(val if inspect.isclass(val) else type(val))
        code = f"___check_obj_id({ref}, {id_val}), type={type_repr}"
        self._set_guard_export_info(guard, [code], provided_func_name="ID_MATCH")
        self.get_guard_manager(guard).add_id_match_guard(
            id_val,
            get_verbose_code_parts(code, guard, recompile_hint),
            guard.user_stack,
        )

        # Keep track of ID_MATCH'd objects. This will be used to modify the
        # cache size logic
        if isinstance(guard.originating_source, LocalSource):
            # TODO(anijain2305) - This is currently restricted to nn.Module objects
            # because many other ID_MATCH'd objects fail - like DeviceMesh.
            # Increase the scope of ID_MATCH'd objects.
            if isinstance(val, torch.nn.Module):
                local_name = guard.originating_source.local_name
                weak_id = self.lookup_weakrefs(val)
                if weak_id is not None:
                    self.id_matched_objs[local_name] = weak_id

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: None,
        eval_fn=lambda value, metadata: value is not None,
    )
    def NOT_NONE_MATCH(self, guard: Guard, value: object | None = None) -> None:
        ref = self.arg_ref(guard)
        val = self.get(guard)
        if not isinstance(val, torch.Tensor):
            raise AssertionError(f"Expected torch.Tensor, got {type(val)}")
        code = f"{ref} is not None"
        self._set_guard_export_info(guard, [code])

        self.get_guard_manager(guard).add_not_none_guard(
            get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value.raw_repr(),
        eval_fn=lambda value, metadata: value.raw_repr() == metadata,
    )
    def DISPATCH_KEY_SET_MATCH(self, guard: Guard) -> None:
        ref = self.arg_ref(guard)
        val = self.get(guard)
        if not isinstance(val, torch._C.DispatchKeySet):
            raise AssertionError(f"Expected DispatchKeySet, got {type(val)}")
        code_parts = f"{ref}.raw_repr() == {val!r}.raw_repr()"

        self.get_guard_manager(guard).add_dispatch_key_set_guard(
            val,
            get_verbose_code_parts(code_parts, guard),
            guard.user_stack,
        )

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def DUAL_LEVEL(self, guard: Guard) -> None:
        # Invalidate dual level if current dual level is different than the one
        # in the fx graph
        if self.check_fn_manager.output_graph is None:
            raise AssertionError("check_fn_manager.output_graph must not be None")
        dual_level = self.check_fn_manager.output_graph.dual_level
        code = [f"torch.autograd.forward_ad._current_level == {dual_level}"]
        self._set_guard_export_info(guard, code)
        self.guard_manager.root.add_dual_level_match_guard(
            dual_level,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def FUNCTORCH_STACK_MATCH(self, guard: Guard) -> None:
        # Invalidate functorch code if current level is different than
        # the one when FX graph was generated
        if self.check_fn_manager.output_graph is None:
            raise AssertionError("check_fn_manager.output_graph must not be None")
        cis = self.check_fn_manager.output_graph.functorch_layers
        states = [ci.get_state() for ci in cis]
        code = [f"torch._functorch.pyfunctorch.compare_functorch_state({states})"]
        self._set_guard_export_info(guard, code)

        # TODO(anijain2305) - Consider this moving this guard to C++
        compare_fn = torch._functorch.pyfunctorch.compare_functorch_state

        def fn(x: object) -> bool:
            return compare_fn(states)

        self.guard_manager.root.add_lambda_guard(
            fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def AUTOGRAD_SAVED_TENSORS_HOOKS(
        self, guard: Guard, hooks_fingerprint: object = _LIVE_SAVED_TENSORS_HOOKS
    ) -> None:
        get_hooks = torch._functorch._aot_autograd.utils.top_saved_tensors_hooks
        are_inline_hooks = (
            torch._functorch._aot_autograd.utils.saved_tensors_hooks_are_inlineable
        )

        if hooks_fingerprint is not _LIVE_SAVED_TENSORS_HOOKS:
            self._portable_saved_tensors_hooks_guard(
                guard, hooks_fingerprint, get_hooks, are_inline_hooks
            )
            return

        hooks = get_hooks()
        guard_hooks_ids: tuple[int, int] | None = None
        if are_inline_hooks(hooks):
            # The C++ guard compares only the hooks' addresses, and a freed
            # hook's address can be reused by new hooks, so freeing either hook
            # must invalidate this entry.
            pack, unpack = hooks
            guard_hooks_ids = (
                self.id_ref(pack, "saved_tensors_hooks pack hook"),
                self.id_ref(unpack, "saved_tensors_hooks unpack hook"),
            )
        if self.save_guards:
            self.saved_tensors_hooks_fingerprint = _saved_tensors_hooks_fingerprint(
                hooks
            )

        code = [
            f"torch._functorch.aot_autograd.utils.top_saved_tensors_hooks ids == {guard_hooks_ids}"
        ]
        self._set_guard_export_info(guard, code)
        self.guard_manager.root.add_autograd_saved_tensors_hooks_guard(
            torch.fx.GraphModule, get_verbose_code_parts(code, guard), guard.user_stack
        )

    def _portable_saved_tensors_hooks_guard(
        self,
        guard: Guard,
        hooks_fingerprint: object,
        get_hooks: Callable[[], Any],
        are_inline_hooks: Callable[[Any], bool],
    ) -> None:
        # The capturing process's hook ids mean nothing here, and the hooks
        # active while loading need not be the ones active while serving, so
        # the hooks are compared by content against the capture's.
        code = [
            f"torch._functorch.aot_autograd.utils.top_saved_tensors_hooks fingerprint == {hooks_fingerprint}"
        ]
        self._set_guard_export_info(guard, code)
        last: list[tuple[tuple[weakref.ref[Any], ...], bool]] = []

        def fn(x: object) -> bool:
            hooks = get_hooks()
            if not are_inline_hooks(hooks):
                return hooks_fingerprint is None
            if last and all(r() is h for r, h in zip(last[0][0], hooks)):
                return last[0][1]
            fingerprint = _saved_tensors_hooks_fingerprint(hooks)
            result = (
                fingerprint is not None
                and None not in fingerprint
                and fingerprint == hooks_fingerprint
            )
            last[:] = [(tuple(weakref.ref(h) for h in hooks), result)]
            return result

        self.guard_manager.root.add_lambda_guard(
            fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=extract_subclass_metadata,
        eval_fn=check_subclass_metadata,
    )
    def TENSOR_SUBCLASS_METADATA_MATCH(self, guard: Guard) -> None:
        value = self.get(guard)

        # Deepcopying SymInts result in an error from copying FakeTensors.
        # Instead we just always assume the metadata is the same.
        class _AnyCompare:
            def __eq__(self, other: object) -> bool:
                return True

            def __ne__(self, other: object) -> bool:
                return False

        metadata = value.__tensor_flatten__()[1]
        cls = type(value)
        class_name = f"{cls.__module__}.{cls.__qualname__}"
        ref = self.arg_ref(guard)
        has_custom_guard = hasattr(value, "__metadata_guard__")
        if has_custom_guard:
            verify_guard_fn_signature(value)
            reason = (
                f"{class_name}.__metadata_guard__() rejected the metadata "
                f"for {ref}. Keep the metadata stable or change the check "
                "if this difference is safe."
            )
        else:
            _validate_default_subclass_metadata_guard(metadata, cls)
            reason = (
                f"Metadata from {class_name}.__tensor_flatten__() for "
                f"{ref} no longer matches what Dynamo saw during compilation. "
                "This metadata can affect tensor subclass behavior; keep it stable "
                "or define __metadata_guard__() if some differences are safe."
            )

        original_metadata = deepcopy(
            pytree.tree_map_only(torch.SymInt, lambda _: _AnyCompare(), metadata)
        )
        # Either arm runs on every guard evaluation, so they narrow the opaque
        # guarded value with a suppression rather than a typing.cast, which
        # would be a real call on the check path.
        if has_custom_guard:

            def metadata_checker(x: object) -> bool:
                return cls.__metadata_guard__(
                    original_metadata,
                    x.__tensor_flatten__()[1],  # pyrefly: ignore[missing-attribute]
                )

        else:

            def metadata_checker(x: object) -> bool:
                # pyrefly: ignore[missing-attribute]
                return x.__tensor_flatten__()[1] == original_metadata

        global_name = f"___check_metadata_{id(metadata_checker)}_c{CompileContext.current_compile_id()}"
        self.get_guard_manager(guard).add_lambda_guard(
            metadata_checker,
            get_verbose_code_parts(global_name, guard, recompile_hint=reason),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=extract_dtensor_spec,
        eval_fn=check_dtensor_spec,
    )
    def DTENSOR_SPEC_MATCH(self, guard: Guard) -> None:
        # Copied from DTensor __metadata_guard__
        # TODO - Consider moving this to C++ if stable
        expected = extract_dtensor_spec(guard, self.get(guard))

        def guard_fn(x: object) -> bool:
            return check_dtensor_spec(x, expected)

        code = f"__dtensor_spec_{id(guard_fn)}"
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=extract_opaque_obj,
        eval_fn=check_opaque_obj,
    )
    def OPAQUE_OBJ_GUARD_FN_MATCH(self, guard: Guard) -> None:
        """Guard on the values returned by the opaque object's guard_fn."""

        value = self.get(guard)
        original_values = extract_opaque_obj(guard, value)

        if original_values is None:
            return

        def opaque_guard_checker(x: object) -> bool:
            return check_opaque_obj(x, original_values)

        global_name = f"___check_opaque_guard_fn_{id(opaque_guard_checker)}_c{CompileContext.current_compile_id()}"
        self.get_guard_manager(guard).add_lambda_guard(
            opaque_guard_checker,
            get_verbose_code_parts(global_name, guard),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: constants_identical(value, metadata),
    )
    def EQUALS_MATCH(self, guard: Guard, recompile_hint: str | None = None) -> None:
        ref = self.arg_ref(guard)
        val = self.get(guard)
        # See Note [Reconstructing a function a guard is rooted at] in
        # GuardsStatePickler: a plain tuple this guard compares whole must be
        # carried verbatim by the serializer.
        if self.save_guards and type(val) is tuple:
            self.value_guarded_containers[id(val)] = val
        if np:
            np_types: tuple[type[Any], ...] = (
                np.int8,
                np.int16,
                np.int32,
                np.int64,
                np.uint8,
                np.uint16,
                np.uint32,
                np.uint64,
                np.float16,
                np.float32,
                np.float64,
            )
        else:
            np_types = ()

        ok_mutable_types = (list, set, bytearray)

        ok_types = tuple(
            common_constant_types
            | {
                type,
                tuple,
                frozenset,
                slice,
                range,
                dict_keys,
                torch.Size,
                torch.Stream,
                torch.cuda.streams.Stream,
                *np_types,
                *ok_mutable_types,
            }
        )

        if torch.distributed.is_available():
            from torch.distributed.device_mesh import _MeshLayout, DeviceMesh
            from torch.distributed.tensor.placement_types import (
                _StridedShard,
                Partial,
                Replicate,
                Shard,
            )

            ok_types = ok_types + (
                Shard,
                Replicate,
                Partial,
                DeviceMesh,
                _StridedShard,
                _MeshLayout,
            )

        from torch.export.dynamic_shapes import _IntWrapper

        ok_types = ok_types + (_IntWrapper,)

        import torch.utils._pytree as pytree

        if not (
            isinstance(val, ok_types)
            or pytree.is_constant_class(type(val))
            or is_opaque_constant_type(type(val))
        ):
            raise AssertionError(f"Unexpected type {type(val)}")

        # Special case for nan because float("nan") == float("nan") evaluates to False
        if istype(val, float) and math.isnan(val):
            code = [f"(type({ref}) is float and __math_isnan({ref}))"]
            self._set_guard_export_info(guard, code)

            self.get_guard_manager(guard).add_float_is_nan_guard(
                val,
                get_verbose_code_parts(code, guard),
                guard.user_stack,
            )
            return

        # Python math library doesn't support complex nan, so we need to use numpy
        # pyrefly: ignore [missing-attribute]
        if istype(val, complex) and np.isnan(val):
            code = [f"(type({ref}) is complex and __numpy_isnan({ref}))"]
            self._set_guard_export_info(guard, code)

            self.get_guard_manager(guard).add_complex_is_nan_guard(
                val,
                get_verbose_code_parts(code, guard),
                guard.user_stack,
            )
            return

        # Construct a debug string to put into the c++ equals match guard.
        code = [f"{ref} == {val!r}"]
        if istype(val, ok_mutable_types):
            # C++ guards perform a pointer equality check to speedup guards, but the assumption is that the object
            # is immutable. For a few corner cases like sets and lists, we make a deepcopy to purposefully fail the
            # pointer equality check.
            val = deepcopy(val)

        verbose_code_parts = get_verbose_code_parts(code, guard)
        if recompile_hint:
            verbose_code_parts = [
                f"{part} (HINT: {recompile_hint})" for part in verbose_code_parts
            ]

        self.get_guard_manager(guard).add_equals_match_guard(
            val, verbose_code_parts, guard.user_stack
        )
        self._set_guard_export_info(guard, code)
        return

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: (
            value.device.type,
            _stream_is_current(value),
        ),
        eval_fn=lambda value, metadata: value.device.type == metadata[0]
        and _stream_is_current(value) == metadata[1],
    )
    def CURRENT_STREAM_MATCH(self, guard: Guard) -> None:
        ref = self.arg_ref(guard)
        value = self.get(guard)
        device_type = value.device.type
        expected = _stream_is_current(value)

        def guard_fn(stream: torch.Stream) -> bool:
            return (
                stream.device.type == device_type
                and _stream_is_current(stream) == expected
            )

        relation = "==" if expected else "!="
        code = f"{ref} {relation} ___get_current_stream(torch.device('{device_type}'))"
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn, get_verbose_code_parts(code, guard), guard.user_stack
        )
        self._set_guard_export_info(guard, [code])

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: constants_identical(value, metadata),
    )
    def CONSTANT_MATCH(self, guard: Guard) -> None:
        val = self.get(guard)
        if istype(val, bool):
            self.BOOL_MATCH(guard)
        elif val is None:
            self.NONE_MATCH(guard)
        elif istype(val, types.CodeType):
            self.ID_MATCH(guard)
        else:
            self.EQUALS_MATCH(guard)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _constant_subclass_base_value(value),
        eval_fn=lambda value, metadata: constants_identical(
            _constant_subclass_base_value(value), metadata
        ),
    )
    def CONSTANT_SUBCLASS_MATCH(self, guard: Guard) -> None:
        """Guard for subclasses of constant types (int, float, str, etc.).

        Extracts the base value using the base type's converter (e.g.,
        int.__int__) to avoid calling user-overridden __eq__.
        """
        from .variables.user_defined import _CONSTANT_BASE_TYPES

        val = self.get(guard)
        ref = self.arg_ref(guard)

        # Find the constant base type
        base_type = None
        for t in _CONSTANT_BASE_TYPES:
            if isinstance(val, t):
                base_type = t
                break
        if base_type is None:
            raise AssertionError(f"No constant base type found for {type(val)}")

        base_value = base_type(val)
        code = [f"{base_type.__name__}({ref}) == {base_value!r}"]

        def check_fn(x: object) -> bool:
            # Mirrors _constant_subclass_base_value: base_type is a union of
            # int/float/str/complex, none of which typecheck against an opaque arg,
            # but x is an instance of base_type by construction.
            # pyrefly: ignore[bad-argument-type, no-matching-overload]
            return base_type(x) == base_value

        self.get_guard_manager(guard).add_lambda_guard(
            check_fn,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value is metadata,
    )
    def NN_MODULE(self, guard: Guard) -> None:
        # don't support this in serialization because it uses unsupported ID_MATCH
        self.ID_MATCH(guard, "[inline-inbuilt-nn-modules-candidate]")
        val = self.get(guard)
        if hasattr(val, "training"):
            if not istype(val.training, bool):
                raise AssertionError(
                    f"Expected val.training to be bool, got {type(val.training)}"
                )
            if not self.guard_nn_modules:
                # If guard_nn_modules is true, we will guard on the right set of guards
                self._guard_on_attribute(guard, "training", GuardBuilder.CONSTANT_MATCH)  # type: ignore[arg-type]
        else:
            exc.unimplemented(
                gb_type="Attempted to guard on uninitialized nn.Module",
                context="",
                explanation="Attempted to setup an NN_MODULE guard on uninitialized "
                f"nn.Module subclass `{type(val)}`.",
                hints=[
                    "Ensure the `nn.Module` subclass instance has called `super().__init__()`.",
                ],
            )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value is metadata,
    )
    def FUNCTION_MATCH(self, guard: Guard) -> None:
        """things like torch.add and user defined functions"""
        # Serialized only when is_portable_identity_guard accepts the function.
        return self.ID_MATCH(guard)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value is metadata,
    )
    def CLASS_MATCH(self, guard: Guard) -> None:
        """Equals ID_MATCH on classes - better readability than directly calling ID_MATCH"""
        val = self.get(guard)
        if not inspect.isclass(val):
            raise AssertionError(
                f"{guard.name} is not a class, but CLASS_MATCH is used"
            )
        self.id_match_unchecked(guard)
        from .variables.object_protocol import type_is_immutable

        if type_is_immutable(val):
            self._pinned_immutable_types[guard.originating_source] = val

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value is metadata,
    )
    def MODULE_MATCH(self, guard: Guard) -> None:
        """Equals ID_MATCH on modules - better readability than directly calling ID_MATCH"""
        val = self.get(guard)
        if not inspect.ismodule(val):
            raise AssertionError(
                f"{guard.name} is not a module, but MODULE_MATCH is used"
            )
        self.id_match_unchecked(guard)

    @register_guard_check_spec(
        get_metadata_fn=extract_closure,
        eval_fn=check_closure,
    )
    def CLOSURE_MATCH(self, guard: Guard) -> None:
        """matches a closure by __code__ id."""
        # don't support this in serialization because it uses unsupported FUNCTION_MATCH
        val = self.get(guard)
        # Strictly only want user-defined functions
        if type(val) is types.FunctionType and hasattr(val, "__code__"):
            # No explicit HASATTR guard needed for __code__ — the getattr
            # accessor installed by CONSTANT_MATCH implicitly guards hasattr.
            self._guard_on_attribute(guard, "__code__", GuardBuilder.CONSTANT_MATCH)  # type: ignore[arg-type]
        else:
            self.FUNCTION_MATCH(guard)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(
            guard, "expected"
        ),
        eval_fn=_function_code_matches,
    )
    def FUNCTION_CODE_MATCH(self, guard: Guard, expected: FunctionCodeMetadata) -> None:
        """A function by its code and globals module, compared by value so the
        check survives serialization; defaults and cells keep their own guards."""

        last_match: list[tuple[types.CodeType, dict[str, object]]] = []

        def guard_fn(value: object) -> bool:
            if type(value) is not types.FunctionType:
                return False
            if (
                last_match
                and value.__code__ is last_match[0][0]
                and value.__globals__ is last_match[0][1]
                and value.__builtins__ is builtins.__dict__
            ):
                return True
            if not _function_code_matches(value, expected):
                return False
            # Holding both keeps their ids from being reused.
            last_match[:] = [(value.__code__, value.__globals__)]
            return True

        code = (
            f"___check_function_code({self.arg_ref(guard)}, "
            f"{expected.qualified_name()})"
        )
        self._set_guard_export_info(guard, [code])
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _guard_create_fn_keyword(
            guard, "expected"
        ),
        eval_fn=_native_method_matches,
    )
    def NATIVE_METHOD_MATCH(self, guard: Guard, expected: NativeMethodMetadata) -> None:
        if self.save_guards and expected.receiver_id is not None:
            raise torch._dynamo.exc.PackageError(
                f"Instance method {expected.name!r} at {guard.name} needs receiver identity. "
                f"{graph_break_hints.PREBOUND_METHOD[0]}"
            )
        last_match: weakref.ReferenceType[object] | None = None

        def guard_fn(value: object) -> bool:
            nonlocal last_match
            if value is not None and last_match is not None and value is last_match():
                return True
            if not _native_method_matches(value, expected):
                return False
            last_match = weakref.ref(value)
            return True

        code = (
            f"___check_native_method({self.arg_ref(guard)}, "
            f"{expected.receiver.__module__}.{expected.receiver.__qualname__}.{expected.name})"
        )
        self._set_guard_export_info(guard, [code])
        key = f"{code} {(id(expected.receiver), expected.receiver_id)}"
        if key in self.already_added_code_parts:
            return
        self.already_added_code_parts.add(key)
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: value,
        eval_fn=lambda value, metadata: value is metadata,
    )
    def BUILTIN_MATCH(self, guard: Guard) -> None:
        if self.save_guards:
            # Record which builtin variables are used for pruning later.
            source = guard.originating_source
            if isinstance(source, DictGetItemSource) and isinstance(source.index, str):
                self.check_fn_manager.used_builtin_vars.add(source.index)
        return self.id_match_unchecked(guard)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _sequence_length(value),
        eval_fn=lambda value, metadata: _sequence_length(value) == metadata,
    )
    def SEQUENCE_LENGTH(self, guard: Guard, *, length: int | None = None) -> None:
        # This guard is used to check length of PySequence objects like list,
        # tuple, collections.deque etc
        ref = self.arg_ref(guard)
        value = self.get(guard)
        if length is None:
            length = _sequence_length(value)

        if not issubclass(type(value), dict) and not istype(
            guard.originating_source, TypeMROSource
        ):
            # DICT_LENGTH checks its type; TypeMROSource reads the always-tuple tp_mro.
            self.TYPE_MATCH(guard)

        code = []
        if issubclass(type(value), dict):
            code.append(f"dict.__len__({ref}) == {length}")
        elif isinstance(value, set):
            code.append(f"set.__len__({ref}) == {length}")
        elif isinstance(value, frozenset):
            code.append(f"frozenset.__len__({ref}) == {length}")
        elif length == 0:
            code.append(f"not {ref}")
        else:
            code.append(f"len({ref}) == {length}")

        self._set_guard_export_info(guard, code)
        if issubclass(type(value), dict):
            self.get_guard_manager(guard).add_dict_length_check_guard(
                length,
                get_verbose_code_parts(code, guard),
                guard.user_stack,
            )
        else:
            self.get_guard_manager(guard).add_length_check_guard(
                length,
                get_verbose_code_parts(code, guard),
                guard.user_stack,
            )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: tuple_iterator_len(value),
        eval_fn=lambda value, metadata: tuple_iterator_len(value) == metadata,
    )
    def TUPLE_ITERATOR_LEN(self, guard: Guard) -> None:
        ref = self.arg_ref(guard)
        value = self.get(guard)
        t = type(value)
        remaining = tuple_iterator_len(value)

        code = []
        code.append(f"___tuple_iterator_len({ref}) == {remaining}")
        self._set_guard_export_info(guard, code)
        item_word = "item" if remaining == 1 else "items"
        reason = (
            f"Iterator {ref} must be a tuple iterator with {remaining} {item_word} left; "
            "Dynamo specialized the compiled code on the tuple iterator type and remaining count."
        )

        obj_id = self.id_ref(t, f"type({guard.name})")

        self.get_guard_manager(guard).add_tuple_iterator_length_guard(
            remaining,
            obj_id,
            get_verbose_code_parts(code, guard, recompile_hint=reason),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: normalize_range_iter(value),
        eval_fn=lambda value, metadata: normalize_range_iter(value) == metadata,
    )
    def RANGE_ITERATOR_MATCH(self, guard: Guard) -> None:
        ref = self.arg_ref(guard)
        value = self.get(guard)
        t = type(value)

        code = []
        normalized_range_iter = normalize_range_iter(value)
        code.append(f"___normalize_range_iter({ref}) == {normalized_range_iter}")
        self._set_guard_export_info(guard, code)

        t = type(value)
        obj_id = self.id_ref(t, f"type({guard.name})")

        start, stop, step = normalized_range_iter
        self.get_guard_manager(guard).add_range_iterator_match_guard(
            start,
            stop,
            step,
            obj_id,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: (type(value), normalize_count_iter(value)),
        eval_fn=lambda value, metadata: (
            type(value) is metadata[0] and normalize_count_iter(value) == metadata[1]
        ),
    )
    def COUNT_ITERATOR_MATCH(self, guard: Guard) -> None:
        ref = self.arg_ref(guard)
        value = self.get(guard)
        count_type = type(value)
        normalized_count_iter = normalize_count_iter(value)

        def guard_fn(x: object) -> bool:
            return (
                type(x) is count_type
                and normalize_count_iter(x) == normalized_count_iter
            )

        code = [f"___normalize_count_iter({ref}) == {normalized_count_iter}"]
        self._set_guard_export_info(guard, code)
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: (
            type(value),
            list_reverseiterator_len(value),
        ),
        eval_fn=lambda value, metadata: (
            type(value) is metadata[0]
            and list_reverseiterator_len(value) == metadata[1]
        ),
    )
    def LIST_REVERSEITERATOR_LEN(self, guard: Guard) -> None:
        ref = self.arg_ref(guard)
        value = self.get(guard)
        it_type = type(value)
        length = list_reverseiterator_len(value)

        def guard_fn(x: object) -> bool:
            return type(x) is it_type and list_reverseiterator_len(x) == length

        code = [f"___list_reverseiterator_len({ref}) == {length}"]
        self._set_guard_export_info(guard, code)
        self.get_guard_manager(guard).add_lambda_guard(
            guard_fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    def _alias_ref(self, source: Source) -> str:
        if self.save_guards:
            if name := get_local_source_name(source):
                self.check_fn_manager.additional_used_local_vars.add(name)
            if name := get_global_source_name(source):
                self.check_fn_manager.additional_used_global_vars.add(name)
        return self.arg_ref(source.name)

    @skip_guard_check_spec
    def BUILTIN_METHOD_RECEIVER_ALIAS(
        self, guard: Guard, sources: tuple[Source, ...], aliases: tuple[int, ...]
    ) -> None:
        aliases = tuple(aliases)
        refs = ", ".join(map(self._alias_ref, sources))
        code = [f"___receiver_alias_pattern(({refs},)) == {aliases!r}"]
        name = guard.create_fn_name()
        self._set_guard_export_info(guard, code, provided_func_name=name)
        install_object_alias_pattern_guard(
            [self.get_guard_manager_from_source(source) for source in sources],
            aliases,
            get_verbose_code_parts(code, guard),
            guard.user_stack,
        )

    @skip_guard_check_spec
    def TENSOR_STORAGE_DISJOINT(self, guard: Guard, other: Source) -> None:
        if self.save_guards:
            if name := get_local_source_name(other):
                self.check_fn_manager.additional_used_local_vars.add(name)
            if name := get_global_source_name(other):
                self.check_fn_manager.additional_used_global_vars.add(name)
        a, b = self.arg_ref(guard), self.arg_ref(other.name)
        code = [
            f"___owned_tensor_storage({a}) and ___owned_tensor_storage({b}) "
            f"and not torch._C._overlaps({a}, {b})"
        ]
        self._set_guard_export_info(guard, code)
        self.add_python_lambda_leaf_guard_to_root(
            code, get_verbose_code_parts(code, guard)
        )

    # TODO(voz): Deduplicate w/ AOTAutograd dupe input guards
    _identity_check_spec = register_guard_check_spec(
        get_metadata_fn=lambda guard, values: values[0] is values[1],
        eval_fn=lambda values, expected: (values[0] is values[1]) == expected,
        get_extra_sources_fn=lambda g: (_guard_create_fn_keyword(g, "source_b"),),
    )

    @_identity_check_spec
    def NOT_DUPLICATE_INPUT(self, guard: Guard, source_b: Source) -> None:
        pair = (guard.originating_source, source_b)
        if any(
            is_from_skip_guard_source(s) or is_from_optimizer_source(s) for s in pair
        ):
            return
        a, b = pair
        if b in self._distinct_inputs.get(a, ()) or a in self._distinct_inputs.get(
            b, ()
        ):
            return
        self._distinct_inputs.setdefault(a, {})[b] = guard
        code = [f"{self._alias_ref(a)} is not {self._alias_ref(b)}"]
        self._set_guard_export_info(guard, code)

    def install_distinct_input_guards(self) -> None:
        # Combine only retained pairs with identical peers. Either side can alias internally.
        groups: dict[frozenset[Source], list[Source]] = collections.defaultdict(list)
        for source, edges in self._distinct_inputs.items():
            groups[frozenset(edges)].append(source)
        for sources in groups.values():
            edges = self._distinct_inputs[sources[0]]
            guard = next(iter(edges.values()))
            left = ", ".join(s.name for s in sources)
            right = ", ".join(s.name for s in edges)
            code = [f"set(map(id, ({left},))).isdisjoint(map(id, ({right},)))"]
            install_object_alias_pattern_guard(
                [self.get_guard_manager_from_source(s) for s in (*sources, *edges)],
                [0] * len(sources) + [len(sources)] * len(edges),
                get_verbose_code_parts(code, guard),
                guard.user_stack,
                disjoint=True,
            )

    @_identity_check_spec
    def DUPLICATE_INPUT(self, guard: Guard, source_b: Source) -> None:
        if is_from_skip_guard_source(
            guard.originating_source
        ) or is_from_skip_guard_source(source_b):
            return

        if self.save_guards:
            if name := get_local_source_name(source_b):
                self.check_fn_manager.additional_used_local_vars.add(name)
            if name := get_global_source_name(source_b):
                self.check_fn_manager.additional_used_global_vars.add(name)

        ref_a = self.arg_ref(guard)
        ref_b = self.arg_ref(source_b.name)

        if is_from_optimizer_source(
            guard.originating_source
        ) or is_from_optimizer_source(source_b):
            return

        # Check that the guard has not been inserted already
        key = (ref_a, ref_b)
        if key in self._cached_duplicate_input_guards:
            return

        self._cached_duplicate_input_guards.add((ref_a, ref_b))
        self._cached_duplicate_input_guards.add((ref_b, ref_a))

        code = [f"{ref_b} is {ref_a}"]
        self._set_guard_export_info(guard, code)

        if config.use_lamba_guard_for_object_aliasing:
            # Save the code part so that we can install a lambda guard at the
            # end.  Read the Note - On Lambda guarding of object aliasing - to
            # get more information.
            code_part = code[0]
            verbose_code_part = get_verbose_code_parts(code_part, guard)[0]
            self.object_aliasing_guard_codes.append((code_part, verbose_code_part))
        else:
            install_object_aliasing_guard(
                self.get_guard_manager(guard),
                self.get_guard_manager_from_source(source_b),
                get_verbose_code_parts(code, guard),
                guard.user_stack,
            )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: None,
        eval_fn=lambda value, metadata: value is not None,
    )
    def WEAKREF_ALIVE(self, guard: Guard) -> None:
        code = [f"{self.arg_ref(guard)} is not None"]

        self._set_guard_export_info(guard, code)
        self.get_guard_manager(guard).add_not_none_guard(
            get_verbose_code_parts(code, guard), guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: list(value.keys()),
        eval_fn=lambda value, metadata: constants_identical(
            list(value.keys()), metadata
        ),
    )
    def MAPPING_KEYS_CHECK(self, guard: Guard) -> None:
        """Guard on the key order of types.MappingProxyType object"""
        ref = self.arg_ref(guard)
        value = self.get(guard)

        code = []
        code.append(f"list({ref}.keys()) == {list(value.keys())}")
        self._set_guard_export_info(guard, code)
        self.get_guard_manager(guard).add_mapping_keys_guard(
            value, code, guard.user_stack
        )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _ordered_dict_key_signature(value),
        eval_fn=_ordered_dict_keys_match,
    )
    def ORDERED_DICT_KEYS_MATCH(self, guard: Guard) -> None:
        value = self.get(guard)
        key_signature = _ordered_dict_key_signature(value)
        for key, (key_type, _) in zip(
            collections.OrderedDict.keys(value), key_signature
        ):
            if key_type is None:
                self.id_ref(key, guard.name)

        def guard_fn(value: collections.OrderedDict[Any, Any]) -> bool:
            return _ordered_dict_keys_match(value, key_signature)

        code = [f"___check_order({self.arg_ref(guard)})"]
        self.add_python_lambda_leaf_guard_to_root(
            code,
            get_verbose_code_parts(code, guard),
            _get_closure_vars() | {"___check_order": guard_fn},
        )
        self._set_guard_export_info(guard, code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: _ordered_dict_order(value),
        eval_fn=lambda value, order: order is not None
        and _ordered_dict_order(value) == order,
    )
    def ORDERED_DICT_ORDER_MATCH(self, guard: Guard) -> None:
        order = _ordered_dict_order(self.get(guard))
        if order is None:
            raise AssertionError("Expected a valid OrderedDict snapshot")
        ref = self.arg_ref(guard)
        code = [f"___ordered_dict_order({ref}) == {order!r}"]
        self.get_guard_manager(guard).add_ordered_dict_order_guard(
            order, get_verbose_code_parts(code, guard), guard.user_stack
        )
        self._set_guard_export_info(guard, code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: (
            _guard_create_fn_keyword(guard, "hooks_name"),
            _nn_module_hook_membership_from_sources(
                value, _guard_create_fn_keyword(guard, "hooks_name")
            ),
        ),
        eval_fn=lambda value, metadata: metadata[1] is not None
        and _nn_module_hook_membership_from_sources(value, metadata[0]) == metadata[1],
        get_extra_sources_fn=lambda guard: (
            _guard_create_fn_keyword(guard, "flags_source"),
        ),
    )
    def NN_MODULE_HOOKS_DICT_CONTAINS(
        self,
        guard: Guard,
        *,
        hooks_name: str,
        flags_source: Source,
    ) -> None:
        """Guard flag membership by hook storage position. OrderedDict iteration
        also needs ORDERED_DICT_ORDER_MATCH. For empty flags, the runtime guard
        checks only that they stay empty. Nested reuse requires both registries to be
        dictionaries with exact integer keys and the same membership tuple.
        """
        hooks_source = AttrSource(guard.originating_source, hooks_name)
        flags = self.get(flags_source)
        if self.save_guards:
            if name := get_local_source_name(flags_source):
                self.check_fn_manager.additional_used_local_vars.add(name)
            if name := get_global_source_name(flags_source):
                self.check_fn_manager.additional_used_global_vars.add(name)
        flags_ref = self.arg_ref(flags_source.name)
        hooks_ref = self.arg_ref(hooks_source.name)
        if issubclass(type(flags), dict) and dict.__len__(flags) == 0:
            # Empty flags make every membership false, independent of hook IDs.
            # Keep the logical relation for nested reuse, but use a tag-safe leaf.
            code = f"dict.__len__({flags_ref}) == 0"
            if code in self.already_added_code_parts:
                return
            self.already_added_code_parts.add(code)
            self.get_guard_manager_from_source(
                flags_source
            ).add_dict_length_check_guard(
                0, get_verbose_code_parts([code], guard), guard.user_stack
            )
            self._set_guard_export_info(guard, [code])
            return
        membership = _nn_module_hook_membership(self.get(hooks_source), flags)
        if membership is None:
            raise AssertionError(
                "Expected hook and flag dictionaries with exact int keys"
            )
        code = (
            f"tuple(dict.__contains__({flags_ref}, key) for key in "
            f"dict.keys({hooks_ref})) == {membership!r}"
        )
        if code in self.already_added_code_parts:
            return
        # Attach both leaves to their dictionaries so version-tag shortcuts
        # cannot skip changes to either side of this membership relation.
        install_nn_module_hook_membership_guard(
            self.get_guard_manager_from_source(hooks_source),
            self.get_guard_manager_from_source(flags_source),
            membership,
            get_verbose_code_parts([code], guard),
            guard.user_stack,
        )
        self._set_guard_export_info(guard, [code])
        self.already_added_code_parts.add(code)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: list(dict.keys(value)),
        eval_fn=lambda value, metadata: constants_identical(
            list(dict.keys(value)), metadata
        ),
    )
    def DICT_KEYS_MATCH(self, guard: Guard) -> None:
        """Insert guard to check that the keys of a dict are same"""
        ref = self.arg_ref(guard)
        value = self.get(guard)

        # SUPPORTED_NODES normally uses DICT_VERSION (PEP 509) as an O(1) fast
        # path. That guard cannot be serialized, so when saving we fall through
        # to keys-match and stick the choice on the Guard. Load rebuilds with
        # save_guards=False but sees the pickled flag, so it keeps keys-match
        # instead of re-promoting to DICT_VERSION.
        if value is torch.utils._pytree.SUPPORTED_NODES:
            if self.save_guards:
                guard._force_dict_keys_match = True
            if not guard._force_dict_keys_match:
                self.DICT_VERSION(guard)
                return

        self.SEQUENCE_LENGTH(guard)

        code = []
        # Ensure that we call dict.keys and not value.keys (which can call
        # overridden keys method). In the C++ guards, we relied on PyDict_Next
        # to traverse the dictionary, which uses the internal data structure and
        # does not call the overridden keys method.
        code.append(f"list(dict.keys({ref})) == {list(builtin_dict_keys(value))!r}")
        self._set_guard_export_info(guard, code)

        if self.requires_key_order_guarding(guard.originating_source):
            self.guard_on_dict_keys_and_order(value, guard)
        else:
            self.guard_on_dict_keys_and_ignore_order(value, guard)

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: None,
        eval_fn=lambda value, metadata: len(value) == 0,
    )
    def EMPTY_NN_MODULE_HOOKS_DICT(self, guard: Guard) -> None:
        """Special guard to skip guards on empty hooks. This is controlled by skip_nnmodule_hook_guards"""
        if config.skip_nnmodule_hook_guards:
            # This is unsafe if you add/remove a hook on nn module variable
            return
        self.SEQUENCE_LENGTH(guard)

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def GRAD_MODE(self, guard: Guard) -> None:
        pass  # we always guard on this via GlobalStateGuard()

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def DETERMINISTIC_ALGORITHMS(self, guard: Guard) -> None:
        pass  # we always guard on this via GlobalStateGuard()

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def FSDP_TRAINING_STATE(self, guard: Guard) -> None:
        pass  # we always guard on this via GlobalStateGuard()

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def GLOBAL_STATE(self, guard: Guard) -> None:
        output_graph = self.check_fn_manager.output_graph
        if output_graph is None:
            raise AssertionError("output_graph must not be None")
        global_state = output_graph.global_state_guard
        self.check_fn_manager.global_state = global_state

        code = [
            f"___check_global_state() against {self.check_fn_manager.global_state.__getstate__()}"
        ]

        self.guard_manager.root.add_global_state_guard(
            global_state, code, guard.user_stack
        )

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def TORCH_FUNCTION_STATE(self, guard: Guard) -> None:
        if self.check_fn_manager.torch_function_mode_stack is None:
            raise AssertionError("torch_function_mode_stack must not be None")
        self.check_fn_manager.torch_function_mode_stack_check_fn = (
            make_torch_function_mode_stack_guard(
                self.check_fn_manager.torch_function_mode_stack
            )
        )
        self.guard_manager.root.add_torch_function_mode_stack_guard(
            self.check_fn_manager.torch_function_mode_stack,
            ["___check_torch_function_mode_stack()"],
            guard.user_stack,
        )

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def FX_ANNOTATION(self, guard: Guard) -> None:
        """Guard on the torch.fx.traceback annotation active at frame entry."""
        output_graph = self.check_fn_manager.output_graph
        if output_graph is None:
            raise AssertionError("check_fn_manager.output_graph must not be None")
        annotation = output_graph.fx_annotation
        code = [f"torch.fx.traceback._get_current_annotation() == {annotation!r}"]
        self._set_guard_export_info(guard, code)

        get_annotation = torch.fx.traceback._get_current_annotation

        # If == raises (e.g. multi-element tensor values), LAMBDA_GUARD treats it
        # as a guard failure, so the frame recompiles.
        def fn(x: object) -> bool:
            return get_annotation() == annotation

        self.guard_manager.root.add_lambda_guard(
            fn, get_verbose_code_parts(code, guard), guard.user_stack
        )

    # Global state guard — not source-specific, checked separately at runtime.
    @skip_guard_check_spec
    def DEFAULT_DEVICE(self, guard: Guard) -> None:
        """Guard on CURRENT_DEVICE per torch.utils._device"""
        if guard.source is not GuardSource.GLOBAL:
            raise AssertionError(f"Expected GuardSource.GLOBAL, got {guard.source}")

        if self.check_fn_manager.output_graph is None:
            raise AssertionError("check_fn_manager.output_graph must not be None")
        code = [
            f"utils_device.CURRENT_DEVICE == {self.check_fn_manager.output_graph.current_device!r}"
        ]
        self._set_guard_export_info(guard, code)

        self.get_guard_manager(guard).add_default_device_guard(
            get_verbose_code_parts(code, guard), guard.user_stack
        )

    @skip_guard_check_spec
    def SHAPE_ENV(self, guard: Guard) -> None:
        from torch._dynamo.output_graph import OutputGraphCommon

        if guard.name != "":
            raise AssertionError(f"Expected empty guard name, got {guard.name!r}")
        output_graph = self.check_fn_manager.output_graph
        if output_graph is None:
            raise AssertionError("output_graph must not be None")
        if self.check_fn_manager.shape_code_parts is not None:
            shape_code_parts = self.check_fn_manager.shape_code_parts
            python_code_parts = shape_code_parts.python_code_parts
            verbose_code_parts = shape_code_parts.verbose_code_parts
            if shape_code_parts.cpp_code_parts is not None:
                cpp_code_parts = shape_code_parts.cpp_code_parts
            python_fallback = shape_code_parts.python_fallback
        else:
            # Let's handle ShapeEnv guards.  To do this, we will resolve
            # shape variables to sources from tracked_fakes.  This must happen after
            # tensor checks.
            # NB: self.output_graph can be None in the debug_nops tests
            if not isinstance(output_graph, OutputGraphCommon):
                raise AssertionError(
                    f"Expected OutputGraphCommon, got {type(output_graph)}"
                )
            if output_graph.shape_env is None:
                raise AssertionError("output_graph.shape_env must not be None")
            fs = output_graph.shape_env.tracked_fakes or []
            input_contexts = [a.symbolic_context for a in fs]

            def get_sources(t_id: int, dim: int) -> list[Source]:
                # Looks up base sources mapped to a tensor id and uses them to create
                # sources for the corresponding tensor dimension.
                return [
                    TensorPropertySource(source, TensorProperty.SIZE, dim)
                    # pyrefly: ignore [missing-attribute]
                    for source in output_graph.tracked_fakes_id_to_source[t_id]
                ]

            if output_graph.export_constraints:
                names: dict[str, tuple[int, int]] = {}
                source_pairs: list[tuple[Source, Source]] = []
                derived_equalities: list[  # type: ignore[type-arg]
                    # pyrefly: ignore [implicit-any]
                    tuple[Source, Source | Symbol, Callable]
                ] = []
                phantom_symbols: dict[str, Symbol] = {}
                relaxed_sources: set[Source] = set()
                for constraint in output_graph.export_constraints:  # type: ignore[attr-defined]
                    if constraint.t_id in output_graph.tracked_fakes_id_to_source:
                        torch.export.dynamic_shapes._process_equalities(
                            constraint,
                            get_sources,
                            output_graph.shape_env,
                            names,
                            source_pairs,
                            derived_equalities,
                            phantom_symbols,
                            relaxed_sources,
                        )
                    else:
                        log.warning("Untracked tensor used in export constraints")
                equalities_inputs = EqualityConstraint(
                    source_pairs=source_pairs,
                    derived_equalities=derived_equalities,
                    phantom_symbols=list(phantom_symbols.values()),
                    relaxed_sources=relaxed_sources,
                    warn_only=False,
                )
            else:
                equalities_inputs = None

            def _get_code_parts(langs: tuple[str, ...]) -> list[_ShapeGuardsHelper]:
                # pyrefly: ignore [missing-attribute]
                return output_graph.shape_env.produce_guards_verbose(
                    [a.fake for a in fs],  # type: ignore[misc]
                    [a.source for a in fs],
                    input_contexts=input_contexts,  # type: ignore[arg-type]
                    equalities_inputs=equalities_inputs,
                    source_ref=self.source_ref,
                    # Export keeps static.
                    # pyrefly: ignore [missing-attribute]
                    ignore_static=(not output_graph.export),
                    langs=langs,
                )

            if config.enable_cpp_symbolic_shape_guards:
                try:
                    # For exporting we need the python code parts
                    python_code_parts, verbose_code_parts, cpp_code_parts = (
                        _get_code_parts(("python", "verbose_python", "cpp"))  # type: ignore[assignment]
                    )
                    python_fallback = False
                except OverflowError:
                    # Cannot use int64_t
                    python_fallback = True
                    python_code_parts, verbose_code_parts = _get_code_parts(
                        ("python", "verbose_python")
                    )
            else:
                python_fallback = True
                python_code_parts, verbose_code_parts = _get_code_parts(
                    ("python", "verbose_python")
                )

            # When exporting, we may work with the shape constraints some more in
            # postprocessing, so don't freeze yet
            if not output_graph.export:
                output_graph.shape_env.freeze()

        if self.save_guards:
            # For SHAPE_ENV we want to skip serializing the entire ShapeEnv so instead
            # we directly serialize the generated code here.
            maybe_cpp_code_parts = locals().get("cpp_code_parts")
            if maybe_cpp_code_parts is not None and not isinstance(
                maybe_cpp_code_parts, _CppShapeGuardsHelper
            ):
                raise AssertionError(
                    f"Expected None or _CppShapeGuardsHelper, got {type(maybe_cpp_code_parts)}"
                )
            maybe_shape_env_sources = (
                []
                if maybe_cpp_code_parts is None
                else list(maybe_cpp_code_parts.source_to_symbol.keys())
            )
            self.check_fn_manager.shape_code_parts = ShapeCodeParts(
                python_code_parts=python_code_parts,
                verbose_code_parts=verbose_code_parts,
                cpp_code_parts=maybe_cpp_code_parts,
                python_fallback=python_fallback,
                shape_env_sources=maybe_shape_env_sources,
            )

        for code in python_code_parts.exprs:
            self._set_guard_export_info(guard, [code])

        # Make ShapeEnv guards available for testing.
        if compile_context := CompileContext.try_get():
            compile_context.shape_env_guards.extend(verbose_code_parts.exprs)

        int_source_to_symbol = []
        float_source_to_symbol = []

        if not python_fallback:
            if not cpp_code_parts:  # type: ignore[possibly-undefined]
                raise AssertionError(
                    "cpp_code_parts must be set when not using python_fallback"
                )
            code_parts, source_to_symbol = (
                # pyrefly: ignore [unbound-name]
                cpp_code_parts.exprs,
                # pyrefly: ignore [unbound-name, missing-attribute]
                cpp_code_parts.source_to_symbol,
            )

            if not code_parts:
                return

            for source, symbol in source_to_symbol.items():
                if isinstance(source, ConstantSource):
                    python_fallback = True
                else:
                    example_value = self.get(
                        source,
                        closure_vars={**SYMPY_INTERP, **_get_closure_vars()},
                    )
                    if isinstance(example_value, int):
                        int_source_to_symbol.append((source, symbol))
                    elif isinstance(example_value, float):
                        float_source_to_symbol.append((source, symbol))
                    else:
                        # SymInts/SymFloats go through python guard as we only support
                        # int64_t/double in C++ guards for now.
                        python_fallback = True

        if not python_fallback:
            import ctypes

            from torch._inductor.codecache import CppCodeCache

            if not cpp_code_parts:  # type: ignore[possibly-undefined]
                raise AssertionError(
                    "cpp_code_parts must be set when not using python_fallback"
                )
            code_parts, source_to_symbol = (
                # pyrefly: ignore [unbound-name]
                cpp_code_parts.exprs,
                # pyrefly: ignore [unbound-name, missing-attribute]
                cpp_code_parts.source_to_symbol,
            )

            source_to_symbol = dict(int_source_to_symbol + float_source_to_symbol)
            try:
                guard_managers = [
                    self.get_guard_manager_from_source(IndexedSource(source, i))
                    for i, source in enumerate(source_to_symbol)
                ]

                int_symbols_str = ", ".join(
                    f"{symbol} = int_values[{i}]"
                    for i, (_, symbol) in enumerate(int_source_to_symbol)
                )
                float_symbols_str = ", ".join(
                    f"{symbol} = float_values[{i}]"
                    for i, (_, symbol) in enumerate(float_source_to_symbol)
                )

                if int_symbols_str:
                    int_symbols_str = f"int64_t {int_symbols_str};"
                if float_symbols_str:
                    float_symbols_str = f"double {float_symbols_str};"

                func_str = textwrap.dedent(
                    f"""
                #include <algorithm>
                #include <cstdint>
                #include <cmath>
                #include <c10/util/generic_math.h>

                #if defined(_MSC_VER)
                #  define EXTERN_DLL_EXPORT extern "C" __declspec(dllexport)
                #else
                #  define EXTERN_DLL_EXPORT extern "C"
                #endif

                EXTERN_DLL_EXPORT int8_t guard(int64_t *int_values, double *float_values) {{
                  {int_symbols_str}
                  {float_symbols_str}
                  return ({") && (".join(code_parts)});
                }}
                """
                )
                guards_log.debug(
                    "C++ shape guard function: %s %s",
                    func_str,
                    verbose_code_parts.exprs,
                )
                clib = CppCodeCache.load(func_str)
                cguard = ctypes.cast(clib.guard, ctypes.c_void_p).value
                if not cguard:
                    raise AssertionError("Failed to load C++ shape guard function")
            except torch._inductor.exc.InvalidCxxCompiler:
                # No valid C++ compiler to compile the shape guard
                pass
            else:
                install_symbolic_shape_guard(
                    guard_managers,
                    len(int_source_to_symbol),
                    len(float_source_to_symbol),
                    cguard,
                    clib,
                    verbose_code_parts.exprs,
                    guard.user_stack,
                )
                return

        # Install all the symbolic guards in one python lambda guard. These are run
        # at the very end of the RootGuardManager via epilogue guards.
        # TODO(anijain2305,williamwen42) - Consider moving this to C++.
        if python_code_parts.exprs:
            self.add_python_lambda_leaf_guard_to_root(
                python_code_parts.exprs,
                verbose_code_parts.exprs,
                closure_vars={**SYMPY_INTERP, **_get_closure_vars()},
            )

    @register_guard_check_spec(
        get_metadata_fn=lambda guard, value: extract_tensor_metadata(value),
        eval_fn=lambda value, metadata: (
            isinstance(value, torch.Tensor)
            and extract_tensor_metadata(value) == metadata
        ),
    )
    def TENSOR_MATCH(self, guard: Guard, value: Any | None = None) -> None:
        if config._unsafe_skip_fsdp_module_guards and guard.is_fsdp_module():
            return
        # For tensors that are part of the Dynamo extracted Fx graph module, an
        # ID_MATCH suffices.
        if match_on_id_for_tensor(guard):
            self.ID_MATCH(guard)
        else:
            if isinstance(value, TensorWeakRef):
                value = value()

            value = value if value is not None else self.get(guard)

            pytype = type(value)
            dispatch_keys = maybe_get_fake_dispatch_keys(value)
            if dispatch_keys is None:
                dispatch_keys = torch._C._dispatch_keys(value)
            fake_pytype = maybe_get_fake_pytype(value)
            if fake_pytype is not None:
                pytype = fake_pytype

            if not isinstance(value, torch.Tensor):
                raise AssertionError(f"Expected torch.Tensor, got {type(value)}")

            if config.log_compilation_metrics and isinstance(value, torch.nn.Parameter):
                metrics_context = get_metrics_context()
                if metrics_context.in_progress():
                    metrics_context.increment("param_numel", value.numel())
                    metrics_context.increment("param_bytes", value.nbytes)
                    metrics_context.increment("param_count", 1)

            tensor_name = self.arg_ref(guard)
            # [Note - On Export Tensor Guards]
            #
            # In eager mode, tensor guards are evaluated through C++, in guards.cpp
            # see [Note - On Eager Tensor Guards] for more info.
            #
            # In export mode, we instead maintain parallel logic between C++ and python
            # here, with an exception of checking the dispatch key - with the idea that a dispatch key
            # is an entirely runtime notion that would make no sense to keep in an exported graph.
            #
            # Now, this idea is okay, but to paraphrase @ezyang, this mental model is sufficient for now, although
            # not entirely true.
            # For example, suppose one of the input tensors had the negative dispatch key.
            # You should end up with a graph that is specialized for tensors that have a negative dispatch key.
            # If you allow a Tensor that does NOT have this bit set, you will accidentally run it "as if" it were negated.
            # Now, negative key only shows up for complex numbers, and most likely, the exported to target doesn't
            # support this feature at all, but the point stands that :some: tensor state only shows up on dispatch key.
            # TODO(voz): Either populate a dispatch_key check into the guards, or error on users passing in an unsupported
            # subset of keys during export.
            #
            # The list of tensor fields and calls we care about can be found in `terms` below.
            # TODO(voz): We are missing storage offset in all our tensor guards?
            code: list[str] = []
            if self.check_fn_manager.output_graph is None:
                raise AssertionError("check_fn_manager.output_graph must not be None")
            if self.check_fn_manager.output_graph.export:
                self.TYPE_MATCH(guard)
                terms = [
                    "dtype",
                    "device",
                    "requires_grad",
                    "ndimension",
                ]

                for term in terms:
                    term_src = AttrSource(guard.originating_source, term)
                    if term == "ndimension":
                        term = "ndimension()"
                        term_src = CallFunctionNoArgsSource(term_src)
                    real_value = self.get(term_src)
                    if istype(real_value, (torch.device, torch.dtype)):
                        # copy pasted from EQUALS_MATCH
                        code.append(f"str({tensor_name}.{term}) == {str(real_value)!r}")
                    else:
                        code.append(f"{tensor_name}.{term} == {real_value}")
            else:
                guard_manager = self.get_guard_manager(guard)

                # skip_no_tensor_aliasing_guards_on_parameters bring
                # unsoundness. If you compile a function with two different
                # parameters, but later on you pass on same tensor as two
                # different outputs (aliasing), Dynamo will not detect this.
                # But we deliberately take this soundness hit because this
                # usecase is quite rare and there is substantial reduction in
                # guard overhead.
                # For numpy tensors, since those are ephemeral, we don't have to
                # insert aliasing guards on them
                if not (
                    config.skip_no_tensor_aliasing_guards_on_parameters
                    and (
                        istype(value, torch.nn.Parameter)
                        or is_from_unspecialized_builtin_nn_module_source(
                            guard.originating_source
                        )
                    )
                ) and not isinstance(guard.originating_source, NumpyTensorSource):
                    # Keep track of all the tensor guard managers to insert
                    # NoAliasing check at the end.
                    self.no_tensor_aliasing_names.append(tensor_name)
                    self.no_tensor_aliasing_sources.append(guard.originating_source)
                    self.no_tensor_aliasing_guard_managers.append(guard_manager)

                output_graph = self.check_fn_manager.output_graph
                metadata = output_graph.input_source_to_sizes_strides[
                    guard.originating_source
                ]
                if metadata.get("needs_alias_check", False):
                    self.has_metadata_only_tensor = True
                size = convert_to_concrete_values(metadata["size"])
                stride = convert_to_concrete_values(metadata["stride"])
                device_index_is_current = _guard_device_index_is_current(
                    value, output_graph.compile_on_one_rank
                )

                verbose_code_parts = get_verbose_code_parts(
                    get_tensor_guard_code_part(
                        value,
                        tensor_name,
                        size,
                        stride,
                        pytype,
                        dispatch_keys,
                        device_index_is_current,
                    ),
                    guard,
                )
                user_stack = guard.user_stack
                guard_manager.add_tensor_match_guard(
                    value,
                    size,  # type: ignore[arg-type]
                    stride,  # type: ignore[arg-type]
                    tensor_name,
                    verbose_code_parts,
                    user_stack,
                    pytype,
                    dispatch_keys,
                    device_index_is_current,
                )

                # We consider TENSOR_MATCH guard to be important enough to be
                # included in diff guard manager by default.
                if not isinstance(value, torch.nn.Parameter):
                    self.guard_manager.diff_guard_sources.add(guard.name)

            if guard.source is None:
                raise AssertionError("guard.source must not be None")

            # [Note: Dimension Marking Guards]
            # Guards for user explicit dynamism (mark_dynamic, mark_unbacked, mark_static..).
            #
            # Marking APIs express additive constraints: mark_dynamic(x, [0]) means
            # "ensure dim 0 is dynamic" — it says nothing about other dims. If you
            # want a dim to NOT be dynamic, explicitly mark it static (or unbacked).
            #
            # Guard semantics (subset matching):
            #   - Compiled WITH attribute, runtime HAS attribute → runtime markings
            #     must be a SUBSET of compiled markings. This means the compiled graph
            #     can satisfy the requested marking.
            #   - Compiled WITH attribute, runtime NO attribute → pass (unspecified = don't care)
            #   - Compiled WITHOUT attribute, runtime HAS attribute → recompile (new marking)
            #
            # Passing an empty list [] to any marking API is a no-op (same as not calling
            # the function at all). Calls are additive.
            #
            # Examples:
            #   1. Compile with mark_dynamic(x, [0,1]), call with mark_dynamic(x, [0]) → no recompile (subset)
            #   2. Compile with mark_dynamic(x, [0]), call with mark_dynamic(x, [0,1]) → recompile (not a subset)
            #   3. Compile with mark_dynamic(x, [0]), call with plain tensor → no recompile (unspecified = don't care)
            #   4. Compile with plain tensor, call with mark_dynamic(x, [0]) → recompile (new marking added)
            #
            # _dynamo_weak_dynamic_indices vs _dynamo_propagated_dynamic_indices:
            #   _dynamo_weak_dynamic_indices is the user-facing attribute, set via
            #   maybe_mark_dynamic(), and guarded on like the other dimension marking
            #   attributes above.
            #   _dynamo_dynamic_range holds the min/max declared through
            #   mark_dynamic() or maybe_mark_dynamic(). It is compared by VALUE, as one
            #   set, so declaring a different range for a dim recompiles instead of
            #   silently reusing a graph built for another range. Comparing the set as a
            #   whole also means a graph compiled from {dim 0: [2, 5], dim 1: [3, 7]} is
            #   not reused by a tensor declaring only {dim 0: [2, 5]}, even though the
            #   marking indices of that tensor would match. TODO we can optimize that
            #   recompilation by comparing value per dim.
            #   _dynamo_propagated_dynamic_indices is a compiler-internal attribute set by
            #   AOTAutograd's mark_dynamo_propagated_dynamic_indices() to propagate dynamism across
            #   graph breaks. It is NOT guarded on. When AOTAutograd discovers that an
            #   output dimension is symbolic, it stamps this attribute on the output tensor
            #   so that Dynamo treats those dims as weakly dynamic when the tensor appears
            #   as input to a subsequent graph. Using a separate unguarded attribute avoids
            #   spurious guard failures when the compiler mutates an input tensor's
            #   attributes through an input-aliased output.
            #
            # Collect dimension marking guard info for a single C++ guard.
            dim_marking_attrs = (
                "_dynamo_dynamic_indices",
                "_dynamo_weak_dynamic_indices",
                "_dynamo_unbacked_indices",
                "_dynamo_strict_unbacked_indices",
                "_dynamo_static_indices",
            )

            def read_marking(attr_name: str) -> Any:
                marking = getattr(value, attr_name, None)
                if self.save_guards and marking is not None:
                    self.guard_tree_values[id(marking)] = marking
                return marking

            expected_attrs: dict[str, set[int]] = {}
            absent_attrs: list[str] = []
            for attr_name in dim_marking_attrs:
                if hasattr(value, attr_name):
                    expected_attrs[attr_name] = read_marking(attr_name)
                    code_part = f"((getattr({tensor_name}, '{attr_name}', set()).issubset({expected_attrs[attr_name]!r})) if hasattr({tensor_name}, '{attr_name}') else True)"
                    code.append(code_part)
                else:
                    absent_attrs.append(attr_name)
                    code_part = f"hasattr({tensor_name}, '{attr_name}') == False"
                    code.append(code_part)

            # Dependent attributes: compared by value, and only when their gate
            # attribute is present.
            dependent_attrs: dict[str, tuple[Any, str]] = {}
            gated_attrs = (
                (
                    "_dynamo_unbacked_indices",
                    ("_dynamo_shape_ids", "_dynamo_unbacked_bounds"),
                ),
                ("_has_dynamo_dim_marking", ("_dynamo_dynamic_range",)),
            )
            for gate_attr, dep_attr_names in gated_attrs:
                if not hasattr(value, gate_attr):
                    continue
                for attr_name in dep_attr_names:
                    attr_value = read_marking(attr_name)
                    dependent_attrs[attr_name] = (attr_value, gate_attr)
                    code_part = f"((getattr({tensor_name}, '{attr_name}', None) == {attr_value!r}) if hasattr({tensor_name}, '{gate_attr}') else True)"
                    code.append(code_part)

            # Install a single C++ guard for all dimension marking attributes.
            if expected_attrs or absent_attrs or dependent_attrs:
                self.get_guard_manager(guard).add_dimension_marking_guard(
                    expected_attrs,
                    absent_attrs,
                    dependent_attrs,
                    get_verbose_code_parts(code, guard),
                    guard.user_stack,
                )

            if len(code) > 0:
                self._set_guard_export_info(guard, code)

    # A util that in the case of export, adds data onto guards
    def _set_guard_export_info(
        self,
        guard: Guard,
        code_list: list[str],
        provided_guarded_object: object | None = None,
        provided_func_name: str | None = None,
    ) -> None:
        # WARNING: It is important that cur_frame/caller do NOT stay in
        # the current frame, because they will keep things live longer
        # than they should.  See TestMisc.test_release_module_memory
        cur_frame = currentframe()
        if cur_frame is None:
            raise AssertionError("currentframe() returned None")
        caller = cur_frame.f_back
        del cur_frame
        if caller is None:
            raise AssertionError("caller frame must not be None")
        func_name = provided_func_name or caller.f_code.co_name
        del caller
        # We use func_name for export, so might as well get a nice defensive check out of it
        if func_name not in self.__class__.__dict__:
            raise AssertionError(
                f"_produce_guard_code must be called from inside GuardedCode. Called from {func_name}"
            )

        # Not all guards have names, some can be installed globally (see asserts on HAS_GRAD)
        if provided_guarded_object is None:
            name = guard.name
            guarded_object = None if not name else self.get(guard)
        else:
            guarded_object = provided_guarded_object

        guarded_object_type = (
            weakref.ref(type(guarded_object)) if guarded_object is not None else None
        )
        obj_ref = None
        # Not necessary to have weakref for Enum type, but there is a bug that
        # makes hasattr(guarded_object.__class__, "__weakref__") return True.
        supports_weakref = (
            getattr(guarded_object.__class__, "__weakrefoffset__", 0) != 0
        )
        # See D64140537 for why we are checking for tuple.
        if supports_weakref and not isinstance(
            guarded_object, (enum.Enum, tuple, weakref.ProxyTypes)
        ):
            obj_ref = weakref.ref(guarded_object)

        guard.set_export_info(
            func_name,
            guarded_object_type,
            code_list,
            obj_ref,
        )


# Common Sub-Expression Elimination for Python expressions.
#
# There are 2 steps to this pass:
#     1. Count the frequency of each sub-expression (i.e. inner
#        node in the AST tree)
#
#     2. Replace those that occur more than once by a fresh variable 'v'.
#        'v' will be defined in the 'preface' list (output argument to
#        'NodeTransformer')
#
# NB: the use of 'ast.unparse' while visiting the nodes makes this pass
# quadratic on the depth of the tree.
#
# NB: this pass creates a new variable for each AST node that is repeated
# more than 'USE_THRESHOLD'. e.g. if 'a.b.c.d' is used 10 times, 'a.b.c'
# and 'a.b' are also used 10 times. So, there will be a new variable for
# each of them.
class PyExprCSEPass:
    # Maximum number of times a given expression can be used without being
    # replaced by a fresh variable.
    USE_THRESHOLD = 1

    # Ad-Hoc: AST nodes this pass focuses on.
    ALLOWED_NODE_TYPES = (ast.Attribute, ast.Call, ast.Subscript)

    @dataclasses.dataclass
    class Config:
        expr_count: dict[str, int]
        expr_to_name: dict[str, str]

    class ExprCounter(ast.NodeVisitor):
        def __init__(self, config: PyExprCSEPass.Config) -> None:
            self._config = config

        def visit(self, node: ast.AST) -> None:
            if isinstance(node, PyExprCSEPass.ALLOWED_NODE_TYPES):
                self._config.expr_count[_ast_unparse(node)] += 1
            super().visit(node)

    class Replacer(ast.NodeTransformer):
        def __init__(
            self,
            config: PyExprCSEPass.Config,
            gen_name: Callable[[], str],
        ) -> None:
            super().__init__()
            self._config = config
            self._gen_name = gen_name
            self.preface: list[str] = []

        def visit(self, node: ast.AST) -> Any:
            if isinstance(node, PyExprCSEPass.ALLOWED_NODE_TYPES):
                expr = _ast_unparse(node)

                # Replacement only occurs if a given expression is used more
                # than once.
                if self._config.expr_count[expr] > PyExprCSEPass.USE_THRESHOLD:
                    if expr not in self._config.expr_to_name:
                        # Parent 'visit' is called so that we CSE the inner expressions first.
                        #
                        # The resulting expression is used as right-hand-side of the variable
                        # assignment. i.e. we are CSE-ing the children before the parents.
                        #
                        # Indexing still uses the old 'node', since that's what was counted
                        # by the 'NodeVisitor'.
                        node_ = super().visit(node)
                        expr_ = _ast_unparse(node_)
                        var_name = self._gen_name()
                        self.preface.append(f"{var_name} = {expr_}")
                        self._config.expr_to_name[expr] = var_name
                    else:
                        var_name = self._config.expr_to_name[expr]
                    return ast.Name(var_name, ast.Load())

            return super().visit(node)

    def __init__(self) -> None:
        self._counter = 0
        self._config = self.Config(
            expr_count=collections.defaultdict(lambda: 0), expr_to_name={}
        )

    def _new_var(self, prefix: str = "_var") -> str:
        name = f"{prefix}{self._counter}"
        self._counter += 1
        return name

    def count(self, exprs: list[str]) -> None:
        counter = self.ExprCounter(self._config)
        for e in exprs:
            try:
                counter.visit(ast.parse(e))
            except SyntaxError as ex:
                log.exception("Failed to visit expr at line %s.\n%s", ex.lineno, e)
                raise

    def replace(self, expr: str) -> tuple[list[str], str]:
        replacer = self.Replacer(self._config, self._new_var)
        new_node = replacer.visit(ast.parse(expr))
        return replacer.preface, _ast_unparse(new_node)


def must_add_nn_module_guards(guard: Guard) -> bool:
    # For config.guard_nn_modules=False, we can skip all the guards that
    # originate from inside of nn module except for a few categories.
    return (
        # Guard for defaults
        isinstance(guard.originating_source, DefaultsSource)
        # Guard using dict tags if the config flag is set
        or (
            config.guard_nn_modules_using_dict_tags
            and guard.create_fn is GuardBuilder.NN_MODULE
        )
    )


class DeletedGuardManagerWrapper(GuardManagerWrapper):
    def __init__(self, reason: str) -> None:
        super().__init__()
        self.invalidation_reason = reason

    def populate_diff_guard_manager(self) -> None:
        self.diff_guard_root = None


@dataclasses.dataclass
class ShapeCodeParts:
    python_code_parts: _ShapeGuardsHelper
    verbose_code_parts: _ShapeGuardsHelper
    cpp_code_parts: _CppShapeGuardsHelper | None
    python_fallback: bool
    shape_env_sources: list[Source]


@dataclasses.dataclass
class GuardsState:
    output_graph: OutputGraphGuardsState
    shape_code_parts: ShapeCodeParts | None
    local_state: Any | None = None


class _LiveBuiltins:
    """Stands in a snapshot for builtins.__dict__: resolves to the loading
    process's own, by reference, rather than a copy of the saving one's."""

    def __reduce__(self) -> tuple[Any, ...]:
        return vars, (builtins,)


# One instance, so a scope binding the dict twice (__builtins__ and Dynamo's
# __builtins_dict___N alias) carries the reduce once and a memo get for the rest.
_live_builtins = _LiveBuiltins()


# FakeTensor state held in __dict__, and the setters on FakeTensor that write
# it (fake_device, the memo descriptors); never carried off a fake. _is_param
# is not here: FakeTensor sets it only when asked, so restoring it is correct.
_FAKE_TENSOR_OWNED_ATTRIBUTES = (
    _FAKE_TENSOR_CONSTRUCTOR_IGNORED_STATE_ATTRS
    | {
        "_fake_device",
        "_fake_pytype",
        "fake_mode",
        "constant",
        "pytype",
        "dispatch_keys",
        "real_tensor",
    }
    | {
        name
        for name, attr in vars(FakeTensor).items()
        if hasattr(attr, "__set__") and not hasattr(torch.Tensor, name)
    }
)


@functools.cache
def _get_unsupported_types() -> tuple[type, ...]:
    # We only do ID_MATCH on C objects which is already banned from guards serialization.
    ret: tuple[type, ...] = (
        torch._C.Stream,
        weakref.ReferenceType,
    )
    try:
        # A concrete C++ backend such as ProcessGroupNCCL is bound as
        # a subclass of Backend, NOT of ProcessGroup, so listing ProcessGroup
        # alone let an unguarded one fail the whole frame with "cannot pickle".
        # The C++ Backend is also the Python backend extension point (a Python
        # class subclasses it through its pybind trampoline), so a subclass
        # carrying instance state is covered too, deliberately: it cannot be
        # pickled either, and nothing rebuilds it at load.
        ret += (
            torch._C._distributed_c10d.ProcessGroup,
            torch._C._distributed_c10d.Backend,
        )
    except AttributeError:
        pass
    return ret


class _PickleState(enum.Enum):
    DEFAULT = enum.auto()
    MEMBERS = enum.auto()
    OPAQUE = enum.auto()


@functools.lru_cache(maxsize=32)
def _namedtuple_pickle_code(
    fields: tuple[str, ...],
) -> tuple[types.CodeType, types.CodeType]:
    template = cast(Any, collections.namedtuple)("_Record", fields, rename=True)
    return template.__new__.__code__, template.__getnewargs__.__code__


def _pickle_state(
    value: object, *, base: type = object, view_only: bool = False
) -> _PickleState:
    """Which state reconstruction can inspect beyond explicitly guarded values."""
    cls = type(value)
    lookup = inspect.getattr_static
    ordered = base is object and issubclass(cls, collections.OrderedDict)
    meta = type(cls)
    if meta is not type and (
        next(iter_mro_static_attrs(meta, "__eq__"), None) is not object.__eq__
        or has_custom_metaclass_accessor(cls, "__dict__")
        or has_custom_metaclass_accessor(cls, "__mro__")
        or (
            ordered
            and next(iter_mro_static_attrs(meta, "__call__")) is not type.__call__
        )
    ):
        return _PickleState.OPAQUE
    if any(cls is t for t in copyreg.dispatch_table):
        return _PickleState.OPAQUE
    for base_cls, namespace in iter_mro_static_dicts(cls):
        if "__dict__" in namespace and (
            type(desc := namespace["__dict__"]) is not types.GetSetDescriptorType
            or desc.__name__ != "__dict__"
            or base_cls is functools.partial  # vars() would change nested partials
            or (desc.__objclass__ is not object and desc.__objclass__ is not base_cls)
        ):
            return _PickleState.OPAQUE
    if (
        base is object
        and lookup(cls, "__slots__", None) is not None
        and lookup(cls, "__setattr__") is not object.__setattr__
    ):
        return _PickleState.OPAQUE
    if issubclass(cls, dict):
        dict_base = collections.OrderedDict if ordered else dict
        methods = ("__new__", "__setitem__")
        if ordered and not view_only:
            methods += ("__init__",)
        if any(lookup(cls, name) is not getattr(dict_base, name) for name in methods):
            return _PickleState.OPAQUE
    protocol_base = collections.OrderedDict if ordered else base
    hooks = ("__getstate__", "__setstate__", "__getnewargs_ex__")
    for name in ("__reduce__", "__reduce_ex__", *hooks):
        expected = getattr(protocol_base, name, None)
        if lookup(value, name, None) is not expected:
            return _PickleState.OPAQUE
    if base is object:
        if not is_generic_getattr(cls):
            # BUILD can obtain a setter from __getattr__ only if the fallback can return.
            fallback = lookup(cls, "__getattr__", None)
            if (
                lookup(cls, "__getattribute__") is not object.__getattribute__
                or lookup(cls, "__new__") is not object.__new__
                or type(fallback) is not types.FunctionType
                or not _RETURN_OPCODES.isdisjoint(fallback.__code__.co_code[::2])
            ):
                return _PickleState.OPAQUE
    elif lookup(value, "__getattribute__") is not base.__getattribute__:
        return _PickleState.OPAQUE
    if (newargs := lookup(value, "__getnewargs__", None)) is not None:
        # A generated namedtuple repacks fields; custom constructors may inspect them.
        new = lookup(cls, "__new__")
        fields = lookup(cls, "_fields", None)
        if (
            type(fields) is tuple
            and all(type(field) is str for field in fields)
            and type(newargs) is types.FunctionType
            and newargs.__globals__ is vars(collections)
            and all(cell.cell_contents is tuple for cell in newargs.__closure__ or ())
            and type(new) is staticmethod
            and type(func := new.__func__) is types.FunctionType
            and dict.get(func.__globals__, "_tuple_new") is tuple.__new__
            and lookup(cls, "__iter__", None) is tuple.__iter__
            and lookup(cls, "__len__", None) is tuple.__len__
        ):
            new_code, args_code = _namedtuple_pickle_code(fields)
            if func.__code__ == new_code and newargs.__code__ is args_code:
                return _PickleState.MEMBERS
        return _PickleState.OPAQUE
    return _PickleState.DEFAULT


def _is_shared_constant(value: Any) -> bool:
    """Whether pruning ``value`` by id would poison unrelated references to it.

    Pruning is keyed by ``id()``, and a literal such as ``torch.float32`` or
    ``Ellipsis`` is one object process-wide, so registering an unguarded
    reference as missing would turn EVERY other reference -- the dtype inside
    every tensor's reducer payload, a code object's constant -- into the
    sentinel. FunctionPicklerBase._is_literal names exactly those values (by
    exact type, so an IntEnum member or a str subclass is still pruned). The
    empty tuple is the one container CPython shares the same way (an empty
    frozenset is not); it matters for the module attribute loop, since a pytree
    leaf is never a tuple. A class is one object too (torch.Tensor is the pytype
    of every tensor payload); that matters for the local-scope leaf loop, since
    the module loop skips every callable. A class that pickle cannot find by
    name (a <locals> class) stays prunable: pickling it by reference would fail
    the dump, and the artifact would import its module at load.
    """
    if type(value) is tuple and not value:
        return True
    if inspect.isclass(value) and FunctionPicklerBase._fqn_resolves(value):
        return True
    return FunctionPicklerBase._is_literal(value)


def _can_prune_dict_values(value: object, *, view_only: bool = False) -> bool:
    cls = type(value)
    if cls is dict or cls is collections.defaultdict:
        return cls is dict or cls not in copyreg.dispatch_table
    base = collections.OrderedDict if issubclass(cls, collections.OrderedDict) else dict
    return (
        issubclass(cls, dict)
        and _pickle_state(value, view_only=view_only) is _PickleState.DEFAULT
        and inspect.getattr_static(cls, "__slots__", None) is None
        and inspect.getattr_static(value, "items") is base.items
    )


# What a loaded nn.Module reads on ORDINARY attribute access, so pruning it
# breaks the module itself: __getattr__ indexes the three dicts for every name
# outside __dict__, and __setattr__/__delattr__ index all four on any
# assignment. The hook OrderedDicts are pruned deliberately, unless a guard
# reads them: state_dict()/load_state_dict() on a loaded module then raise, the
# accepted cost of keeping a module with a local-lambda hook serializable.
_NN_MODULE_STATE_ATTRS = frozenset(
    {"_parameters", "_buffers", "_modules", "_non_persistent_buffers_set"}
)


class _DictionaryItemsSnapshot(tuple[tuple[Any, Any], ...]):
    __slots__ = ()

    def __reduce__(self) -> tuple[Any, ...]:
        return dict, (), None, None, iter(self)


class GuardsStatePickler(FunctionPicklerBase):
    _STATE_LEAF_TYPES = (
        type,
        types.ModuleType,
        types.FunctionType,
        types.MethodDescriptorType,
        types.ClassMethodDescriptorType,
        types.WrapperDescriptorType,
        torch.nn.Module,
        torch.Tensor,
    )

    def __init__(
        self,
        guard_tree_values: dict[int, Any],
        empty_values: dict[int, Any],
        missing_values: dict[int, Any],
        value_guarded_containers: dict[int, Any],
        *args: Any,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.guard_tree_values = guard_tree_values
        # The plain tuples an EQUALS_MATCH reads whole, by id; see the Note
        # above _keep. Required, because omitting it would carry no plain
        # tuple verbatim.
        self.value_guarded_containers = value_guarded_containers
        self.empty_values = empty_values
        self.missing_values = missing_values
        self._missing_cache: dict[str, _Missing] = {}
        self._globals_snapshots: dict[int, dict[str, Any]] = {}
        self._pruned_cells: dict[int, types.CellType] = {}
        # Elements of a container carried verbatim (a value-guarded __defaults__
        # tuple, see _keep_container_verbatim) must stay real even when an
        # unguarded attribute is the very same object and registers it mid-dump.
        self._verbatim_elements: set[int] = set()
        stack = list(value_guarded_containers.values())
        while stack:
            for element in stack.pop():
                if id(element) in self._verbatim_elements:
                    continue
                self._verbatim_elements.add(id(element))
                if isinstance(element, (list, tuple, set, frozenset)):
                    stack.append(element)
                elif isinstance(element, dict):
                    stack.append([*element.keys(), *element.values()])
        # Everything reachable from a value a guard compares whole: a constant
        # or opaque value type under EQUALS_MATCH, and what __tensor_unflatten__
        # gets back through a traceable wrapper subclass's ctx under
        # TENSOR_SUBCLASS_METADATA_MATCH. A pruned field anywhere inside would
        # fail the guard after load. Held, not just ids, since
        # __tensor_flatten__ may build the ctx afresh.
        self._whole_compared_values: dict[int, Any] = {}
        self._instance_policies: dict[int, _PickleState] = {}
        self._view_owners: dict[int, dict[Any, Any]] = {}
        self._pruned_dictionary_ids: set[int] = set()
        self._dict_snapshots: dict[int, _DictionaryItemsSnapshot | dict[Any, Any]] = {}
        self._module_dependencies: dict[int, Any] = {}
        self._dropped_state: dict[int, object] = {}
        self._scopes: tuple[dict[str, Any], ...] = ()
        self._constructor_reductions: dict[int, tuple[object, Any]] = {}

    @classmethod
    def _instance_package(cls, value: object) -> str | None:
        typ = type(value)
        if issubclass(typ, cls._STATE_LEAF_TYPES):
            return None
        module = get_type_dict_no_user_code(typ).get("__module__")
        return module.partition(".")[0] if type(module) is str else None

    def _collect_required_state(self) -> None:
        """Retain whole-compared state, custom pickle state and inner tensors."""
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass

        stack = [
            value
            for value in self.guard_tree_values.values()
            if pytree.is_constant_class(type(value))
            or is_opaque_constant_type(type(value))
        ]
        # An arbitrary setter may inspect even a separately guarded child's state.
        for obj in self.guard_tree_values.values():
            package = self._instance_package(obj)
            if type(obj) is collections.defaultdict or package in (None, "torch"):
                continue
            policy = _pickle_state(obj)
            self._instance_policies[id(obj)] = policy
            if policy is _PickleState.OPAQUE and not self._scopes:
                stack.append(obj)
            elif policy is _PickleState.MEMBERS:
                # Namedtuple members survive; their unguarded attributes may still be pruned.
                for arg in gc.get_referents(obj):
                    self._verbatim_elements.add(id(arg))
                    if type(arg) is dict:
                        self._verbatim_elements.update(map(id, arg.values()))
        subclasses = [
            value
            for value in self.guard_tree_values.values()
            if issubclass(type(value), torch.Tensor)
            and is_traceable_wrapper_subclass(value)
        ]
        while subclasses:
            subclass = subclasses.pop()
            attrs, ctx = subclass.__tensor_flatten__()
            stack.append(ctx)
            for attr in attrs:
                inner = getattr(subclass, attr)
                if issubclass(type(inner), torch.Tensor):
                    self.guard_tree_values[id(inner)] = inner
                    if is_traceable_wrapper_subclass(inner):
                        subclasses.append(inner)
        self._retain_required_state(stack)

    def dump(self, obj: Any) -> None:
        if not self._scopes:
            self._collect_required_state()
        super().dump(obj)

    def _constructor_referents(self, obj: Any) -> Iterable[Any]:
        """Visit carried attributes and reductions. Cache only reductions that survive pruning."""
        typ = type(obj)
        if typ is types.MappingProxyType:
            # The backing object can carry private fields omitted by copy().
            cached = self._constructor_reductions.get(id(obj))
            return cached[1][1] if cached is not None else ()
        if issubclass(typ, dict_keys):
            owner = gc.get_referents(obj)[0]
            self._view_owners[id(owner)] = owner
            # OrderedDict's linked-order iterator hashes keys.
            return obj if typ is dict_keys else dict.keys(owner)
        function = typ is types.FunctionType
        if function or (issubclass(typ, torch.Tensor) and self._keep(obj)):
            if id(obj) in self.missing_values or id(obj) in self.empty_values:
                return ()
            if not function and obj.device.type == "meta":
                return gc.get_referents(obj)
            reduced = self.reducer_override(obj)
            self._constructor_reductions[id(obj)] = obj, reduced
            return () if reduced is NotImplemented else reduced[1:3]
        if issubclass(typ, torch.nn.Module) and self._keep(obj):
            skipped = set(self._unguarded_attributes(obj))
            if isinstance(obj, torch.nn.parallel.DistributedDataParallel):
                skipped.update(obj._unpicklable_attrs)
            elif type(obj).__setstate__ is not torch.nn.Module.__setstate__:
                return vars(obj).values()
            return (v for k, v in vars(obj).items() if k not in skipped)
        return () if issubclass(typ, self._STATE_LEAF_TYPES) else gc.get_referents(obj)

    def _constructor_state(
        self, values: Iterable[Any], seen: dict[int, Any], skip: Collection[int] = ()
    ) -> Iterator[Any]:
        stack = list(values)
        while stack:
            value = stack.pop()
            if (key := id(value)) not in seen and key not in skip:
                seen[key] = value
                yield value
                stack.extend(self._constructor_referents(value))

    def _retain_required_state(
        self, values: Iterable[Any], *, late_copy: bool = False
    ) -> None:
        for value in self._constructor_state(values, self._whole_compared_values):
            obj_id = id(value)
            if late_copy and obj_id in self._dropped_state:
                paths = (
                    f" at {scope}[{name!r}]"
                    for scope, bindings in zip("LG", self._scopes)
                    for name, obj in bindings.items()
                    if obj is value
                )
                raise torch._dynamo.exc.PackageError(
                    f"A late pickle dependency requires {type(value).__qualname__}"
                    f"{next(paths, '')} after its state was pruned. "
                    "Expose the dependency as a guarded input."
                )
            self.missing_values.pop(obj_id, None)
            self.empty_values.pop(obj_id, None)

    @classmethod
    def _unpickle_module(cls, state: Any) -> torch.nn.Module:
        mod = torch.nn.Module()
        mod.__setstate__(state)
        return mod

    @classmethod
    def _unpickle_tensor(
        cls,
        meta_tensor: torch.Tensor,
        device: torch.device,
        pytype: type,
        dispatch_keys_raw: int,
        grad: torch.Tensor,
    ) -> torch.Tensor:
        fake_mode = torch._subclasses.FakeTensorMode()
        ret = fake_mode.fake_tensor_converter.from_meta_and_device(
            fake_mode,
            meta_tensor,
            device,
            pytype,
            torch._C.DispatchKeySet.from_raw_repr(dispatch_keys_raw),
        )
        # Guard replay reads this metadata after dropping the user's attribute.
        object.__setattr__(ret, "constant", maybe_get_fake_constant(ret))
        # A .grad the guards never read is pruned to the _Missing sentinel on
        # the way in (only a training capture has one to prune at all); it was
        # not guarded on, so the rebuilt tensor does not need it, but assigning
        # the sentinel raises.
        ret.grad = grad if isinstance(grad, torch.Tensor) else None
        return ret

    @classmethod
    def _unpickle_traceable_wrapper_subclass(
        cls,
        meta_tensor: torch.Tensor,
        device: torch.device,
        pytype: type,
        dispatch_keys_raw: int,
        ctx: Any,
        inner_data: list[tuple[str, Any]],
    ) -> torch.Tensor:
        inner_tensors = dict(inner_data)

        outer_size, outer_stride = meta_tensor.shape, meta_tensor.stride()
        # Use the recorded pytype, not type(meta_tensor): a transparent wrapper
        # subclass (e.g. AsyncCollectiveTensor) whose __torch_dispatch__ desugars
        # ops to its inner tensor makes torch.empty_like() return a plain Tensor,
        # so meta_tensor loses the subclass type and Tensor.__tensor_unflatten__
        # does not exist.
        out = pytype.__tensor_unflatten__(  # type: ignore[attr-defined]
            inner_tensors, ctx, outer_size, outer_stride
        )
        out.pytype = pytype
        out.dispatch_keys = torch._C.DispatchKeySet.from_raw_repr(dispatch_keys_raw)
        return out

    @classmethod
    def _unpickle_dispatch_key_set(cls, raw_repr: int) -> torch._C.DispatchKeySet:
        return torch._C.DispatchKeySet.from_raw_repr(raw_repr)

    @classmethod
    def _unpickle_functorch_interpreter(
        cls, json: bytes
    ) -> torch._C._functorch.CInterpreter:
        return torch._C._functorch.CInterpreter.deserialize(json)

    @classmethod
    def _unpickle_mapping_proxy(
        cls, d: dict[Any, Any]
    ) -> types.MappingProxyType[Any, Any]:
        return types.MappingProxyType(d)

    @classmethod
    def _unpickle_type_dict_item(cls, owner: type, name: str) -> object:
        return get_type_dict_no_user_code(owner)[name]

    @classmethod
    def _unpickle_dict_keys(cls, owner: Any, ordered: bool = False) -> Any:
        if type(owner) is list:  # older packages stored a list of keys
            owner = dict.fromkeys(owner)
        if torch._has_frozendict and issubclass(type(owner), torch._frozendict):
            return torch._frozendict.keys(owner)
        return (collections.OrderedDict.keys if ordered else dict.keys)(owner)

    @classmethod
    def _restore_ordered_dict_state(
        cls,
        value: collections.OrderedDict[Any, Any],
        state: tuple[Any, tuple[int, ...], bool],
    ) -> None:
        attrs, order, adopt_attrs = state
        keys = list(dict.keys(value))
        for index in order:
            collections.OrderedDict.move_to_end(value, keys[index])
        if attrs is None:
            return
        try:
            setstate = cast(Any, value).__setstate__
        except AttributeError:
            slots = None
            if isinstance(attrs, tuple) and tuple.__len__(attrs) == 2:
                attrs, slots = tuple.__getitem__(attrs, 0), tuple.__getitem__(attrs, 1)
            # Match CPython's Modules/_pickle.c:load_build, including bad states.
            if attrs is not None:
                if not isinstance(attrs, dict):
                    raise pickle.UnpicklingError("state is not a dictionary") from None
                if adopt_attrs:
                    for name, item in dict.items(value.__dict__):
                        dict.setdefault(attrs, name, item)
                    object.__setattr__(value, "__dict__", attrs)
                else:
                    for name, item in dict.items(attrs):
                        value.__dict__[name] = item
            if slots is not None:
                if not isinstance(slots, dict):
                    raise pickle.UnpicklingError(
                        "slot state is not a dictionary"
                    ) from None
                for name, item in dict.items(slots):
                    setattr(value, name, item)
        else:
            setstate(attrs)

    @staticmethod
    def _unpickle_method_wrapper(
        owner: type, name: str, receiver: object
    ) -> types.MethodWrapperType:
        return inspect.getattr_static(owner, name).__get__(receiver, type(receiver))

    @classmethod
    def _unpickle_count_iter(cls, item: int, step: int) -> itertools.count[int]:
        return itertools.count(item, step)

    @classmethod
    def _unpickle_fsdp_module_type(
        cls, original_type: type[torch.nn.Module]
    ) -> type[torch.nn.Module]:
        return torch.distributed.fsdp._fully_shard._fully_shard.get_cls_to_fsdp_cls()[
            original_type
        ]

    @classmethod
    def _unpickle_ddp_module(
        cls, state: dict[str, Any]
    ) -> torch.nn.parallel.DistributedDataParallel:
        ty = torch.nn.parallel.DistributedDataParallel
        ddp = ty.__new__(ty)
        torch.nn.Module.__setstate__(ddp, state)
        return ddp

    @classmethod
    def _unpickle_c_op(cls, name: str) -> Any:
        return getattr(torch.ops._C, name)

    @classmethod
    def _unpickle_op(cls, namespace: str, opname: str, overloadname: str) -> Any:
        return getattr(getattr(getattr(torch.ops, namespace), opname), overloadname)

    @classmethod
    def _unpickle_custom_op_def(cls, qualname: str) -> Any:
        try:
            return OPDEFS[qualname]
        except KeyError:
            raise RuntimeError(
                f"Custom op {qualname} is not registered; import the module that "
                "defines it before loading"
            ) from None

    @staticmethod
    def _unpickle_sdp_backend(name: str) -> torch.nn.attention.SDPBackend:
        # Reconstruct from the Python-facing enum namespace
        return getattr(torch.nn.attention.SDPBackend, name)

    @classmethod
    def _unpickle_named_tuple_type(
        cls, name: str, fields: tuple[str, ...]
    ) -> type[NamedTuple]:
        # pyrefly: ignore [bad-return]
        return collections.namedtuple(name, fields)

    # Note [Reconstructing a function a guard is rooted at]
    #
    # A function whose qualname does not resolve back to it cannot be pickled by
    # reference, and every functools.wraps decorator produces one: the wrapper
    # copies the wrapped function's __module__ and __qualname__ while living in
    # the decorator's file. Such a function becomes a _Missing sentinel, which is
    # right for one nothing depends on. When a guard's source walks THROUGH it,
    # evaluating that source against the sentinel either raises while the guard
    # manager is still being built, failing the whole load, or -- for a name the
    # sentinel happens to have, like __module__ -- rebakes the guard against the
    # sentinel's value and misses forever with no error. So it is rebuilt from
    # its code object instead (FunctionPicklerBase._reduce_function), carrying
    # __code__, __name__, __qualname__, __module__, __closure__, __defaults__,
    # __kwdefaults__, __dict__, __doc__, __annotations__ and __type_params__.
    #
    # Rebuilding drags along whatever the function holds -- closure cells,
    # defaults, attributes, and the module scope its body reads -- and carrying
    # all of that would let an unpicklable neighbour fail a package that never
    # needed it. So only values some guard tree node references are carried
    # (_keep) and the rest become sentinels. A plain tuple is carried verbatim
    # only when an EQUALS_MATCH reads its values whole (`f.__defaults__ ==
    # (2.0, (1, 2))`): that guard rebakes its comparison constant from the
    # reconstructed function at load, so a pruned element would make it fail
    # forever with no load error. A plain dict is never carried verbatim, since
    # a whole-dict comparison lowers to DICT_KEYS_MATCH plus per-value guards.
    # A container registered by a length or type guard alone -- what bind_args
    # installs on __defaults__ for every called function with a positional
    # default -- is pruned per value, since those guards survive it. Being
    # registered is not what decides this: a whole-tuple EQUALS_MATCH and a
    # per-element guard through the same tuple coexist in ordinary code (a
    # call-site default binding next to `f.__defaults__ == (...)`), and only
    # the value guard says the tuple must stay whole; GuardBuilder.EQUALS_MATCH
    # records those tuples in value_guarded_containers, which the pickler takes
    # as a required argument. A dict/tuple SUBCLASS is verbatim whenever kept,
    # since its type must survive for the guard reading the slot
    # (_keep_container_verbatim).

    def _keep(self, value: object) -> bool:
        """Identity match; an interned value that collides is kept, harmlessly."""
        return id(value) in self.guard_tree_values

    def _missing(self, reason: str) -> _Missing:
        """One sentinel per reason; a snapshot prunes a whole module dict."""
        if reason not in self._missing_cache:
            self._missing_cache[reason] = _Missing(reason)
        return self._missing_cache[reason]

    def _prune(self, value: object, reason: str) -> object:
        if self._is_literal(value) or self._keep(value):
            return value
        return self._missing(reason)

    def prune_scopes(
        self,
        local_scope: dict[str, Any],
        global_scope: dict[str, Any],
        dictionaries: Collection[dict[Any, Any]],
        *,
        modes: collections.abc.Sequence[torch.overrides.TorchFunctionMode] = (),
        annotation: dict[str, Any] | None = None,
    ) -> None:
        """Prepare scope, mode and FX annotation state once, before dumping the guard graph."""
        value: Any
        self._scopes = local_scope, global_scope
        self._collect_required_state()
        tracked = self.guard_tree_values.values()
        self._retain_required_state(
            v for v in tracked if issubclass(type(v), dict_keys)
        )
        for value in itertools.chain(tracked, dictionaries):
            if issubclass(type(value), dict):
                keys = dict.keys(value)
                self._retain_required_state(k for k in keys if type(k) is not str)
        by_id = {id(v): v for v in dictionaries if _can_prune_dict_values(v)}
        self._pruned_dictionary_ids.update(by_id)
        self._verbatim_elements.update(map(id, modes))
        if annotation:
            self._retain_required_state((annotation,))
        self._prune_local_scope(local_scope)
        seen: set[int] = set()
        pruned = by_id or self.missing_values or self.empty_values
        scan = pruned or modes or self._view_owners
        if scan or any(
            issubclass(type(v), torch.nn.Module) or self._can_prune_instance(v)
            for v in tracked
        ):
            roots = itertools.chain(local_scope.values(), global_scope.values(), modes)
            seen = self._retain_dict_aliases(itertools.chain(roots, (annotation,)))
        # A keys view needs its owner, but only an independent reference needs its values.
        for key, owner in self._view_owners.items():
            view_only = key not in self._whole_compared_values
            if key not in seen and _can_prune_dict_values(owner, view_only=view_only):
                self._pruned_dictionary_ids.add(key)
                by_id[key] = owner
            self.missing_values.pop(key, None)
            self.empty_values.pop(key, None)
        self.guard_tree_values.update(self._view_owners)
        for value in by_id.values():
            if type(value) is dict:
                # Freeze slots before other reducers run. Rehash user keys only at load.
                items = _DictionaryItemsSnapshot(self._dictionary_items(value))
                self._dict_snapshots[id(value)] = (
                    dict(items) if all(type(k) is str for k, _ in items) else items
                )

    def _retain_dict_aliases(
        self, roots: Iterable[Any], *, late_copy: bool = False
    ) -> set[int]:
        """Retain constructor dependencies. Reject late copies that need pruned state."""
        opaque: list[Any] = []
        no_proxy: dict[int, Any] = {}
        pending = list(roots)
        pending.reverse()
        seen: set[int] = set()
        while pending:
            value = pending.pop()
            typ = type(value)
            if typ is int or typ is str or (obj_id := id(value)) in seen:
                continue
            if obj_id in self.missing_values or obj_id in self.empty_values:
                continue
            seen.add(obj_id)
            if typ is types.MappingProxyType:
                # A custom copy may reveal a constructor dependency absent from the backing mapping.
                if (cached := self._constructor_reductions.get(obj_id)) is None:
                    reduced = type(self)._unpickle_mapping_proxy, (value.copy(),)
                    cached = self._constructor_reductions[obj_id] = value, reduced
                if obj_id in self._whole_compared_values:
                    self._retain_required_state(cached[1][1], late_copy=late_copy)
                pending.extend(cached[1][1])
            elif issubclass(typ, dict_keys):
                self._retain_required_state((value,), late_copy=late_copy)
            elif obj_id in self._pruned_dictionary_ids:
                pending.extend(filter(self._kept_element, dict.values(value)))
                if typ is collections.defaultdict:
                    pending.append(value.default_factory)
                elif typ is not dict:
                    attrs = vars(value)
                    state = self._dictionary_state(value, attrs, record=False)
                    pending.extend((attrs,) if state is attrs else state.values())
            elif typ is types.FunctionType or issubclass(typ, torch.Tensor):
                pending.extend(self._constructor_referents(value))
            elif typ is dict:
                pending.extend(reversed(gc.get_referents(value)))
            elif issubclass(typ, torch.nn.Module):
                if not self._keep(value):
                    continue
                if not isinstance(value, torch.nn.parallel.DistributedDataParallel):
                    policy = _pickle_state(value, base=torch.nn.Module)
                    if policy is _PickleState.OPAQUE:
                        opaque.extend(gc.get_referents(value))
                        continue
                pending.extend(self._constructor_referents(value))
            elif self._can_prune_instance(value):
                attrs = vars(value)
                pruned = self._unguarded_attributes(value)
                pending.extend(v for k, v in attrs.items() if k not in pruned)
                pending.extend(v for v in gc.get_referents(value) if v is not attrs)
            elif self._instance_package(value) is not None or issubclass(
                typ, torch.overrides.TorchFunctionMode
            ):
                policy = self._instance_policies.get(obj_id) or _pickle_state(value)
                if policy is not _PickleState.OPAQUE:
                    pending.extend(gc.get_referents(value))
                    continue
                if obj_id in self._instance_policies:
                    self._retain_required_state((value,), late_copy=late_copy)
                else:
                    opaque.extend(gc.get_referents(value))
                scanned: dict[int, Any] = {}
                refs = self._constructor_state((value,), scanned, no_proxy)
                if not any(type(v) is types.MappingProxyType for v in refs):
                    no_proxy.update(scanned)
                else:
                    # Only a proxy in the actual reduction may run a copy callback.
                    reduced = self.reducer_override(value)
                    if reduced is NotImplemented:
                        if (reduce := copyreg.dispatch_table.get(typ)) is None:
                            reduced = value.__reduce_ex__(_GUARDS_PROTOCOL)
                        else:
                            reduced = reduce(value)
                    self._constructor_reductions[obj_id] = value, reduced
                    if isinstance(reduced, tuple):
                        self._retain_required_state(reduced[1:3], late_copy=late_copy)
                        pending.extend(reversed(reduced[1:3]))
            elif issubclass(typ, (list, tuple, set, frozenset, dict)) or typ in (
                types.MethodType,
                types.BuiltinMethodType,
                types.MethodWrapperType,
                types.SimpleNamespace,
                types.CellType,
            ):
                pending.extend(gc.get_referents(value))
        dependencies: dict[int, Any] = {} if late_copy else self._module_dependencies
        for value in self._constructor_state(opaque, dependencies):
            key = id(value)
            seen.add(key)
            pruned_value = key in self.missing_values or key in self.empty_values
            if late_copy or pruned_value or key in self._pruned_dictionary_ids:
                self._retain_required_state((value,), late_copy=late_copy)
        return seen

    def _kept_element(self, value: object) -> bool:
        return self._keep(value) or id(value) in self._verbatim_elements

    def _can_prune_value(self, value: object) -> bool:
        return not (
            self._kept_element(value)
            or id(value) in self._whole_compared_values
            or _is_shared_constant(value)
        )

    def _dictionary_state(self, obj: Any, state: Any, *, record: bool = True) -> Any:
        if state is None or id(obj) not in self._pruned_dictionary_ids:
            return state
        if state is vars(obj) and not self._keep(state):
            if pruned := self._unguarded_attributes(obj):
                if record:
                    self._dropped_state[id(obj)] = obj
                missing = self._missing("unguarded attribute")
                return {k: missing if k in pruned else v for k, v in state.items()}
        return state

    def _dictionary_items(self, value: dict[Any, Any]) -> Iterator[tuple[Any, Any]]:
        for key, item in dict.items(value):
            if id(value) in self._pruned_dictionary_ids and self._can_prune_value(item):
                self._dropped_state[id(value)] = value
                item = self._missing("unguarded dictionary value")
            yield key, item

    def _prune_local_scope(self, local_scope: dict[str, Any]) -> None:
        """Prune unused pytree leaves without following discarded dictionary slots."""
        pending: list[Any] = [local_scope]
        seen: set[int] = set()
        while pending:
            leaves = pytree.tree_iter(
                pending.pop(), is_leaf=lambda v: id(v) in self._pruned_dictionary_ids
            )
            for leaf in leaves:
                if id(leaf) in self._pruned_dictionary_ids:
                    if id(leaf) not in seen:
                        seen.add(id(leaf))
                        pending.extend(
                            v for v in dict.values(leaf) if not self._can_prune_value(v)
                        )
                    continue
                if inspect.ismethod(leaf) and hasattr(leaf, "__self__"):
                    base = leaf.__self__
                    if self._can_prune_value(base):
                        try:
                            type(base).__new__(type(base))
                            self.empty_values[id(base)] = base
                        except Exception:
                            pass
                elif self._can_prune_value(leaf):
                    self.missing_values[id(leaf)] = leaf

    def _keep_container_verbatim(self, container: object) -> bool:
        """Whether a function container (__defaults__/__dict__/...) is carried whole
        rather than pruned per value; the rule and its reasons are in the Note
        [Reconstructing a function a guard is rooted at] above."""
        # The tuple case is decided on the recording alone. A recorded tuple is
        # also in guard_tree_values today (EQUALS_MATCH registers the value it
        # reads), but the failure mode of that second invariant breaking would
        # be the silent forever-miss this rule exists to prevent.
        if type(container) is tuple:
            return id(container) in self.value_guarded_containers
        if type(container) is dict:
            return False
        return self._keep(container)

    def _globals_snapshot(self, f_globals: dict[str, Any]) -> dict[str, Any]:
        """Built once per module dict, so every function rebuilt against that
        dict is built over ONE shared scope after load (pickle memoizes it)."""
        snapshot: dict[str, Any] | None = self._globals_snapshots.get(id(f_globals))
        if snapshot is None:
            snapshot = {}
            # Iterate a COPY: a CleanupHook can pop a name Dynamo installed out
            # of this dict from a weakref callback, and iterating it live while
            # pruning raises RuntimeError when that lands mid-loop.
            for name, value in dict(f_globals).items():
                # The live builtins.__dict__ is exempt from the keep contract
                # wherever it is bound, not just under __builtins__: a traced
                # module's own dict also holds it under Dynamo's
                # __builtins_dict___N alias, the SAME object, and that is the
                # dict a saved BUILTIN_MATCH guard registers. Keeping it "as
                # read" would carry all of builtins (~6 KB) per snapshot, so
                # every such slot travels as a reference resolved in the
                # loading process. It stays a dict, since a guard may have
                # walked through the slot and rebakes against whatever is in
                # it; where no guard registered it at all (caching_precompile
                # drops the BUILTIN_MATCH guard, and aot_compile's default
                # filter drops every global one) this hands back the live dict
                # rather than a sentinel, which the same rebake argument
                # covers. The cost: a guard that walked the slot rebakes
                # against the loading process's builtins rather than the
                # binding the compile saw, which is the rule
                # test_snapshot_keeps_the_save_time_value_of_a_guarded_global
                # pins for a guarded global.
                if value is builtins.__dict__:
                    snapshot[name] = _live_builtins
                else:
                    snapshot[name] = self._prune(value, "unguarded function global")
            # FunctionType binds builtins from the scope's __builtins__ at
            # creation, so that entry can never be a sentinel: a pruned one
            # becomes the real module. A dict without the key stays without it,
            # since FunctionType falls back to the loading frame's builtins and
            # a guard on the dict's shape must see the same keys. The key set is
            # the module dict's at save time, names Dynamo installed into it
            # included; a guard on the dict's shape compares against the live
            # dict at run time and is only as portable as those names (see the
            # commit message).
            if isinstance(snapshot.get("__builtins__"), _Missing):
                snapshot["__builtins__"] = builtins
            self._globals_snapshots[id(f_globals)] = snapshot
        return snapshot

    def _prune_cell(self, cell: types.CellType) -> types.CellType:
        # The contents decide: any guard that reads them registers them. A cell
        # with kept (or empty) contents passes through UNCHANGED so pickle
        # memoizes it and two functions closing over one variable still share it
        # after reload.
        try:
            contents = cell.cell_contents
        except ValueError:
            return cell
        if self._is_literal(contents) or self._keep(contents):
            return cell
        # Memoize by the ORIGINAL cell's identity so two functions sharing one
        # unguarded cell still share a single pruned cell after reload, rather
        # than each getting a distinct _Missing-filled one.
        pruned = self._pruned_cells.get(id(cell))
        if pruned is None:
            pruned = types.CellType(self._missing("unguarded function closure"))
            self._pruned_cells[id(cell)] = pruned
        return pruned

    def _reduce_function_by_value(self, obj: types.FunctionType) -> tuple[Any, ...]:
        """Pickle a function by value, pruned to what some guard reads.

        See Note [Reconstructing a function a guard is rooted at].
        """
        snapshot = None
        if self._keep(obj.__globals__):
            snapshot = self._globals_snapshot(obj.__globals__)
        # A container (__defaults__/__kwdefaults__/__dict__/__annotations__) is
        # carried whole or pruned per value; see _keep_container_verbatim.
        defaults = obj.__defaults__
        if defaults is not None and not self._keep_container_verbatim(defaults):
            reason = "unguarded function default"
            defaults = tuple(self._prune(v, reason) for v in defaults)

        kwdefaults = obj.__kwdefaults__
        if kwdefaults is not None and not self._keep_container_verbatim(kwdefaults):
            reason = "unguarded function kwdefault"
            kwdefaults = {k: self._prune(v, reason) for k, v in kwdefaults.items()}

        closure = obj.__closure__
        if closure is not None:
            # No _keep_container_verbatim gate like the other containers: a
            # guard through __closure__ always ends at cell_contents, which
            # registers the contents _prune_cell keys on, so per-cell pruning
            # already keeps what is read, and _prune_cell is length-preserving.
            closure = tuple(self._prune_cell(cell) for cell in closure)
        if self._keep_container_verbatim(obj.__dict__):
            attributes = obj.__dict__
        else:
            attributes = {
                name: self._prune(value, "unguarded function attribute")
                for name, value in obj.__dict__.items()
            }
        # An unguarded annotation/type param may be an unpicklable local class;
        # prune it. An exact dict is never carried whole, so the keep below only
        # fires for a dict SUBCLASS assigned onto __annotations__ that a guard
        # registered, and not even for that on 3.14, where the read copies. The
        # 3.14 FORWARDREF read reruns the annotate function with only NAME
        # lookups proxied, so it absorbs a missing name, a raising attribute or a
        # raising call, but the rest of the expression still runs for real:
        # formatting a proxy in an f-string (_Stringifier refuses __format__) or
        # a sub-expression that never touches a name (`()[0]`) raises out of it;
        # that would fail the dump for a slot the prune exists to make optional,
        # so drop the whole set instead.
        # Safe for those: FORWARDREF hands back the cached __annotations__ when
        # the function has one, so reaching the handler means the whole
        # __annotate__ call was unreadable, and a guard rooted at
        # fn.__annotations__ read them at trace time.
        try:
            raw_annotations = self._read_raw_annotations(obj)
        except RecursionError:
            # Not expression-shaped: an overflow drops a set that reads fine at
            # any other depth, cached and guarded ones included. It is the dump's
            # own limit, which pickle_guards_state reports as a bypass.
            raise
        except Exception as e:
            code = obj.__code__
            log.debug(
                "dropping the annotations of %s (%s:%d): %s",
                code.co_qualname,
                code.co_filename,
                code.co_firstlineno,
                e,
            )
            raw_annotations: dict[str, Any] = {}
        if self._keep_container_verbatim(raw_annotations):
            annotations = raw_annotations
        else:
            annotations = {
                name: self._prune(value, "unguarded function annotation")
                for name, value in raw_annotations.items()
            }
        type_params = getattr(obj, "__type_params__", None)
        if type_params is not None and not self._keep_container_verbatim(type_params):
            type_params = tuple(
                self._prune(t, "unguarded function type param") for t in type_params
            )
        return self._reduce_function(
            obj,
            defaults=defaults,
            kwdefaults=kwdefaults,
            closure=closure,
            attributes=attributes,
            doc=self._prune(obj.__doc__, "unguarded function doc"),
            annotations=annotations,
            type_params=type_params,
            globals_snapshot=snapshot,
        )

    # The C pickler saves an exact builtin container by type, before it ever
    # consults reducer_override, so a pruned ``self.its = [generator]`` was
    # still walked and still failed. persistent_id is asked about every object
    # first, so it is the one hook that can substitute those. Only the MUTABLE
    # exact containers: the compiler folds a constant tuple or frozenset into
    # one object shared across a module, so an unguarded ``self.dims = (0, 1)``
    # can be the very object in another function's co_consts or in a guarded
    # __defaults__, and substituting it by id would put the sentinel there.
    # Everything else in missing_values stays on the reducer_override path, and
    # so does a container that is also in empty_values: reducer_override checks
    # empty_values first, so a bound method's receiver is rebuilt empty rather
    # than as the sentinel, and this hook keeps that precedence.
    _PRUNED_CONTAINER_TYPES = frozenset({list, dict, set, bytearray})

    def persistent_id(
        self, obj: object
    ) -> _DictionaryItemsSnapshot | dict[Any, Any] | str | None:
        # CPython bypasses reducer_override for an exact dict. All references
        # use the same snapshot, including back-references in its own items.
        if (
            type(obj) is dict
            and (snapshot := self._dict_snapshots.get(id(obj))) is not None
        ):
            return snapshot
        if (
            type(obj) in self._PRUNED_CONTAINER_TYPES
            and id(obj) in self.missing_values
            and id(obj) not in self.empty_values
            and id(obj) not in self._verbatim_elements
        ):
            self._dropped_state[id(obj)] = obj
            return _PRUNED_VALUE_PID
        return None

    # pyrefly: ignore [bad-override]
    def reducer_override(
        self, obj: Any
    ) -> tuple[Callable[..., Any], tuple[Any, ...]] | Any:
        import sympy

        if id(obj) in self.empty_values:
            self._dropped_state[id(obj)] = obj
            return type(obj).__new__, (type(obj),)

        if obj is dict_keys:
            return type, (dict[Any, Any]().keys(),)

        if inspect.iscode(obj):
            return type(self)._unpickle_code, (SerializedCode.from_code_object(obj),)

        if id(obj) in self.missing_values:
            self._dropped_state[id(obj)] = obj
            return _Missing, ("missing values",)

        if (cached := self._constructor_reductions.get(id(obj))) is not None:
            return cached[1]
        if type(obj) is types.MethodWrapperType:
            # Pickle's getattr(receiver, name) can select a different subclass slot.
            args = (obj.__objclass__, obj.__name__, obj.__self__)
            return type(self)._unpickle_method_wrapper, args

        if (
            issubclass(type(obj), collections.OrderedDict)
            and type(obj) not in copyreg.dispatch_table
            and inspect.getattr_static(obj, "__reduce__")
            is collections.OrderedDict.__reduce__
            and inspect.getattr_static(obj, "__reduce_ex__")
            is collections.OrderedDict.__reduce_ex__
        ):
            if type(obj).__qualname__ != type(obj).__name__:
                raise_local_type_error(type(obj))
            # Native pickle normalizes storage to linked order, invalidating
            # storage-position sources and ORDERED_DICT_ORDER_MATCH on load.
            # Custom constructors/items/setitem must retain native callback order.
            # Allocate pruned view owners without rerunning an initializer that could insert keys.
            prune = id(obj) in self._pruned_dictionary_ids
            preserve_storage = type(type(obj)).__call__ is type.__call__ and all(
                getattr(type(obj), name) is getattr(collections.OrderedDict, name)
                for name in ("__new__", "__init__", "__setitem__", "items")
                if name != "__init__" or not prune
            )
            order = _ordered_dict_order(obj)
            if order is None:
                # Native pickle may accept raw dict writes on an unguarded value.
                return NotImplemented
            if not preserve_storage and order != tuple(range(dict.__len__(obj))):
                if id(obj) not in self.guard_tree_values:
                    return NotImplemented
                raise torch._dynamo.exc.PackageError(
                    "Cannot preserve OrderedDict storage order with custom "
                    "construction or item methods"
                )
            reduced = obj.__reduce__()
            state = vars(obj) if type(obj) is collections.OrderedDict else reduced[2]
            actual_attrs = vars(obj)
            state = self._dictionary_state(obj, state)
            adopt_attrs = state is actual_attrs or (
                isinstance(state, tuple)
                and tuple.__len__(state) == 2
                and tuple.__getitem__(state, 0) is actual_attrs
            )
            return (
                dict.__new__ if prune else reduced[0],
                (type(obj),) if prune else reduced[1],
                (state, order if preserve_storage else (), adopt_attrs),
                reduced[3],
                self._dictionary_items(obj) if preserve_storage else reduced[4],
                type(self)._restore_ordered_dict_state,
            )

        if id(obj) in self._pruned_dictionary_ids:
            reduced = obj.__reduce_ex__(_GUARDS_PROTOCOL)
            state = self._dictionary_state(obj, reduced[2])
            return (*reduced[:2], state, reduced[3], self._dictionary_items(obj))

        if isinstance(obj, torch.Tensor) and obj.device.type != "meta":
            from torch.utils._python_dispatch import is_traceable_wrapper_subclass

            if id(obj) not in self.guard_tree_values:
                return _Missing, ("tensor guard tree",)

            if is_traceable_wrapper_subclass(obj):
                # inner_data is a list of tuples of:
                #   (inner attr name, unpickle func, tuple of func inputs)
                # This supports traceable wrapper subclass inner tensors.
                inner_data = []
                attrs, ctx = obj.__tensor_flatten__()
                # recursively call for inner tensor components
                for attr in attrs:
                    inner = getattr(obj, attr)
                    if isinstance(inner, torch.Tensor):
                        self.guard_tree_values[id(inner)] = inner
                    inner_data.append((attr, inner))

                return type(self)._unpickle_traceable_wrapper_subclass, (
                    torch.empty_like(obj, device="meta"),
                    obj.device,
                    type(obj),
                    torch._C._dispatch_keys(obj).raw_repr(),
                    ctx,
                    inner_data,
                )

            # _dispatch_keys() on a fake reports the fake's own keys: besides
            # the fake device's backend, Python and PythonTLSSnapshot for a
            # Python FakeTensor and Fake for a C++ fake. A fake may instead
            # have recorded the real tensor's keys, e.g. a fake of an mkldnn
            # tensor (see Note [C++ fake dispatch keys] for a C++ fake).
            dispatch_keys = maybe_get_fake_dispatch_keys(obj)
            if dispatch_keys is None:
                dispatch_keys = torch._C._dispatch_keys(obj)
            is_fake = is_fake_tensor(obj)
            # For FakeTensors, record the real tensor's type. This is important
            # for cross-compilation where we compile with fake tensors but run
            # with real tensors. Only from_meta_and_device sets pytype; a fake
            # Parameter without one carries the Parameter marker. Guards on a
            # live fake (TENSOR_MATCH, TYPE_MATCH) must not use this fallback.
            pytype = type(obj)
            is_param = isinstance(obj, torch.nn.Parameter)
            if isinstance(  # noqa: ISINSTANCE_FAKE_TENSOR
                obj, torch._subclasses.FakeTensor
            ):
                pytype = torch.nn.Parameter if is_param else torch.Tensor
            elif is_fake and is_param and pytype is torch.Tensor:
                # A C++ fake's own type is the real type, but a C++ fake
                # Parameter can be a plain Tensor carrying the marker.
                pytype = torch.nn.Parameter
            pytype = maybe_get_fake_pytype(obj) or pytype
            # A fake answers empty_like with another fake (a Python fake through
            # its own __torch_dispatch__, whether or not its FakeTensorMode is
            # active), and that fake would drag the mode and its converters into
            # the pickle; no_dispatch, which also excludes the Fake dispatch key,
            # makes the template a plain meta tensor.
            with no_dispatch() if is_fake else contextlib.nullcontext():
                meta = torch.empty_like(
                    obj, device="meta", requires_grad=obj.requires_grad
                )

            return (
                type(self)._unpickle_tensor,
                (
                    meta,
                    obj.device,
                    pytype,
                    dispatch_keys.raw_repr(),
                    # Whatever .grad holds, without the non-leaf warning: a plain
                    # non-leaf has None, a retained-grad non-leaf (torch.optim
                    # permits one as a param) or a fake mirroring one has a real
                    # tensor.
                    safe_grad(obj),
                ),
                # The state slot, not a constructor argument: pickle memoizes the
                # tensor before saving state, so an attribute referring back to
                # the tensor round-trips instead of recursing.
                self._carried_tensor_attributes(obj, is_fake),
                None,
                None,
                type(self)._restore_tensor_attributes,
            )

        elif isinstance(obj, torch.nn.Module):
            if id(obj) not in self.guard_tree_values:
                return _Missing, ("module guard tree",)

            # A module with its own __setstate__ (RNNBase indexes _all_weights)
            # would read a pruned attribute at load, so it is pickled whole. DDP
            # is rebuilt through nn.Module.__setstate__ below, so it stays pruned.
            is_ddp = isinstance(obj, torch.nn.parallel.DistributedDataParallel)
            if is_ddp or type(obj).__setstate__ is torch.nn.Module.__setstate__:
                self._prune_unguarded_attributes(obj)

            # DDP module is a special case because it tries to restore unneeded
            # data in custom __setstate__. We cannot skip ddp module because it
            # is often a toplevel module.
            if is_ddp:
                # Not DDP.__getstate__: its default-process-group check only
                # protects DDP.__setstate__, which _unpickle_ddp_module never
                # calls. A guard on a dropped attribute could not be rebuilt
                # at load, so refuse here, a bypass, rather than save it.
                for name in obj._unpicklable_attrs:
                    attr = obj.__dict__.get(name)
                    if attr is not None and id(attr) in self.guard_tree_values:
                        raise torch._dynamo.exc.PackageError(
                            f"a guard reads DistributedDataParallel.{name}, which does not pickle"
                        )
                return type(self)._unpickle_ddp_module, (obj._picklable_state(),)

            if type(obj).__qualname__ == type(obj).__name__:
                return NotImplemented
            if obj.__class__.__getstate__ is torch.nn.Module.__getstate__:
                return type(self)._unpickle_module, (obj.__getstate__(),)

        elif inspect.ismodule(obj):
            return type(self)._unpickle_python_module, (obj.__name__,)

        elif isinstance(obj, torch._C.DispatchKeySet):
            return type(self)._unpickle_dispatch_key_set, (obj.raw_repr(),)

        elif isinstance(obj, torch._C._functorch.CInterpreter):
            return type(self)._unpickle_functorch_interpreter, (obj.serialize(),)

        elif (
            inspect.isclass(obj)
            and issubclass(obj, sympy.Function)
            and hasattr(obj, "_torch_handler_name")
        ):
            if not hasattr(obj, "_torch_unpickler"):
                # A reducer invariant, not a third-party value we cannot carry:
                # raise PackageError so pickle_guards_state's broad catch, which
                # rewraps everything else as a bypass, stays honest.
                raise torch._dynamo.exc.PackageError(
                    f"sympy Function subclass {obj} must have _torch_unpickler attribute"
                )
            return obj._torch_unpickler, (obj._torch_handler_name,)

        elif _is_nested_named_tuple_type(obj):
            if id(obj) in self.guard_tree_values and _resolves_by_reference(obj):
                return NotImplemented
            return type(self)._unpickle_named_tuple_type, (obj.__name__, obj._fields)

        elif isinstance(obj, (torch.SymInt, torch.SymFloat, torch.SymBool)):
            # Unconditional on purpose. A bystander in a PRUNABLE position (a
            # local_scope leaf, a direct nn.Module attribute) is registered in
            # missing_values and pruned by the branch above before this one is
            # reached. Anything that does arrive here -- the sizes of a guarded
            # dynamic-shaped tensor's payload, or a scalar nested in a container
            # carried verbatim -- is refused, because no position reached here
            # can hold a sentinel safely.
            raise torch._dynamo.exc.PackageError(
                f"Cannot serialize {type(obj).__name__} {obj} (node: {obj.node})"
            )

        elif type(obj) is types.MappingProxyType:
            self._retain_dict_aliases((obj,), late_copy=True)
            return self._constructor_reductions[id(obj)][1]

        elif isinstance(
            obj, (types.MethodDescriptorType, types.ClassMethodDescriptorType)
        ):
            from .variables.object_protocol import type_is_immutable

            owner = obj.__objclass__
            if not type_is_immutable(owner):
                raise torch._dynamo.exc.PackageError(
                    f"Cannot serialize {type(obj).__name__} with a mutable owner"
                )
            for name, value in get_type_dict_no_user_code(owner).items():
                if value is obj:
                    return type(self)._unpickle_type_dict_item, (owner, name)
            raise torch._dynamo.exc.PackageError(
                f"Cannot locate {obj!r} in {owner!r}.__dict__"
            )

        elif type(obj) is _COUNT_ITERATOR_TYPE:
            item, step = normalize_count_iter(obj)
            if item is not NotImplemented and step is not NotImplemented:
                return type(self)._unpickle_count_iter, (item, step)

        elif isinstance(obj, dict_keys):
            owner = gc.get_referents(obj)[0]
            # A custom reducer may first expose the view after pruning its owner.
            if id(owner) in self.missing_values or id(owner) in self.empty_values:
                self._retain_required_state((owner,), late_copy=True)
            self.guard_tree_values[id(owner)] = owner
            self._retain_required_state((obj,), late_copy=True)
            return type(self)._unpickle_dict_keys, (owner, type(obj) is not dict_keys)

        elif isinstance(
            obj, torch._ops.OpOverloadPacket
        ) and obj._qualified_op_name.startswith("_C::"):
            return type(self)._unpickle_c_op, (obj.__name__,)

        elif isinstance(obj, torch._ops.OpOverload):
            return type(self)._unpickle_op, (
                obj.namespace,
                obj._opname,
                obj._overloadname,
            )

        elif _is_registered_custom_op_def(obj):
            # Its Library holds a _DispatchModule, which cannot be pickled.
            return type(self)._unpickle_custom_op_def, (obj._qualname,)

        elif (
            obj.__class__.__module__ == "builtins"
            and obj.__class__.__name__ == "PyCapsule"
        ):
            # Skipping PyCapsule since there isn't much to be guarded about them.
            return _Missing, ("capsule",)

        elif isinstance(obj, _get_unsupported_types()):
            # Only when no guard reads it: a guarded one (a TYPE_MATCH on a
            # stream local, a FAKE_SCRIPT_TYPE_MATCH on a process-group local)
            # would otherwise load as a sentinel the rebuilt guard can never
            # match, so it is refused by name.
            if id(obj) in self.guard_tree_values:
                raise torch._dynamo.exc.PackageError(
                    f"a guard reads a {type(obj).__name__}, which cannot be serialized"
                )
            return _Missing, ("unsupported",)

        elif inspect.isfunction(obj):
            if "<locals>" in obj.__qualname__.split("."):
                # Rebuilt whether or not a guard is rooted at it, as before this
                # change: it can never be found by name, and unlike a wraps
                # wrapper it has no module-level neighbourhood to drag along.
                return self._reduce_function_by_value(obj)
            if not self._fqn_resolves(obj):
                # See Note [Reconstructing a function a guard is rooted at].
                # A module absent from sys.modules (an exec-created function, or
                # __module__ is None) is an fqn mismatch too: pickling by
                # reference imports __module__ and re-reads the qualname, which
                # would not round back to this object -- it fails to resolve, or
                # resolves to a different one -- so rebuild a guarded function by
                # value and prune an unguarded one, rather than fall through and
                # fail the dump with pickle's PicklingError (a bypass).
                if id(obj) not in self.guard_tree_values:
                    return _Missing, ("fqn mismatch",)
                return self._reduce_function_by_value(obj)
        elif inspect.ismethod(obj):
            reduced = self._reduce_bound_method(obj)
            if reduced is not None:
                return reduced

        elif isinstance(obj, types.CellType):
            return self._reduce_cell(obj)

        if hasattr(torch.distributed, "distributed_c10d") and isinstance(
            obj, torch.distributed.distributed_c10d.Work
        ):
            if id(obj) not in self.guard_tree_values:
                return _Missing, ("distributed_c10d.Work",)

        if isinstance(obj, torch.nn.attention.SDPBackend):
            return type(self)._unpickle_sdp_backend, (obj.name,)

        if isinstance(obj, enum.Enum) and _resolves_by_reference(obj):
            # Enum's own __reduce_ex__ passes _value_ to the class, which may
            # not round-trip, and a nested enum would hit the check below.
            return getattr, (type(obj), obj.name)

        if type(obj).__qualname__ != type(obj).__name__ and not isinstance(obj, tuple):
            raise_local_type_error(type(obj))

        if (
            inspect.isclass(obj)
            and hasattr(torch.distributed, "fsdp")
            and issubclass(obj, torch.distributed.fsdp._fully_shard.FSDPModule)
        ):
            if obj is not torch.distributed.fsdp._fully_shard.FSDPModule:
                original_type = obj.__mro__[2]
                if not issubclass(original_type, torch.nn.Module):
                    raise torch._dynamo.exc.PackageError(
                        f"Expected nn.Module subclass, got {original_type}"
                    )
                if (
                    original_type
                    not in torch.distributed.fsdp._fully_shard._fully_shard.get_cls_to_fsdp_cls()
                ):
                    raise torch._dynamo.exc.PackageError(
                        f"{original_type} not found in FSDP cls-to-fsdp-cls mapping"
                    )
                return type(self)._unpickle_fsdp_module_type, (original_type,)

        if self._can_prune_instance(obj):
            # A guarded user object (a train pipeline, a wrapper holding a
            # dataloader) would otherwise be pickled whole, so one unguarded
            # unpicklable attribute takes the frame down. Last, so the specific
            # reducers above get first refusal. Nothing a guard compares whole
            # is pruned (_whole_compared_values); skipping torch's own types on
            # top of that is only a conservative filter, so they stay whole.
            # The sentinel goes into this object's state only, not into
            # missing_values: another object pickled whole may hold the same
            # attribute and need it at load.
            pruned = self._unguarded_attributes(obj)
            if pruned:
                self._dropped_state[id(obj)] = obj
                missing = self._missing("unguarded attribute")
                state = {k: missing if k in pruned else v for k, v in vars(obj).items()}
                # Swap only the state: a dict or list subclass's default reduce
                # also carries its items. Every protocol >= 2 reduces alike.
                rv = obj.__reduce_ex__(2)
                return (*rv[:2], state, *rv[3:])

        return NotImplemented

    @classmethod
    def _restore_tensor_attributes(
        cls, tensor: torch.Tensor, state: dict[str, Any]
    ) -> None:
        for name, value in state.items():
            object.__setattr__(tensor, name, value)

    @staticmethod
    def _warn_dropped_tensor_attribute(name: str, value: object) -> None:
        message = (
            f"a tensor's {name!r} attribute holds {value!r}, which a guard may "
            f"read; the rebuilt FakeTensor keeps its own {name!r}, so such a "
            f"guard fails after load"
        )
        log.warning(message)
        torch._logging.trace_structured(
            "artifact",
            metadata_fn=lambda: {
                "name": "guard_state_dropped_tensor_attribute",
                "encoding": "string",
            },
            payload_fn=lambda: message,
        )

    def _carried_tensor_attributes(
        self, obj: torch.Tensor, is_fake: bool
    ) -> dict[str, Any] | None:
        """The Python attributes of ``obj``, pruned to what a guard reaches.

        A tensor is rebuilt from metadata, so a guard whose source traverses an
        attribute assigned onto it cannot be rebuilt unless the attribute is
        carried. An unguarded value becomes the _Missing sentinel, since it may
        not pickle; its name stays, as a HASATTR guard reads only presence.
        """
        state = getattr(obj, "__dict__", None)
        if not state:
            return None
        carried: dict[str, Any] = {}
        for name, value in state.items():
            if name in _FAKE_TENSOR_OWNED_ATTRIBUTES:
                if not is_fake and self._keep(value):
                    if not self._is_literal(value):
                        raise torch._dynamo.exc.PackageError(
                            f"a guard reads {name!r} off a tensor, but a rebuilt "
                            f"tensor is a FakeTensor, which stores its own state there"
                        )
                    # A literal can match an unrelated guard's interned value by
                    # id, so this may not be a guard read. If it is, the loaded
                    # guard sees the FakeTensor's own value and never passes.
                    self._warn_dropped_tensor_attribute(name, value)
                continue
            if name.startswith("_dynamo_") and not self._keep(value):
                # Rebuilding TENSOR_MATCH reads Dynamo's markings off the loaded
                # tensor, and its check cannot take a _Missing in place of one.
                continue
            carried[name] = self._prune(value, "unguarded tensor attribute")
        return carried or None

    def _can_prune_instance(self, obj: Any) -> bool:
        return (
            self._instance_policies.get(id(obj)) is _PickleState.DEFAULT
            and id(obj) not in self._whole_compared_values
            and id(obj) not in self._module_dependencies
            and inspect.getattr_static(type(obj), "__slots__", None) is None
            and hasattr(obj, "__dict__")
        )

    def _prune_unguarded_attributes(self, obj: Any) -> None:
        for attr in self._unguarded_attributes(obj).values():
            if id(attr) not in self._module_dependencies:
                self.missing_values[id(attr)] = attr

    def _unguarded_attributes(self, obj: Any) -> dict[str, Any]:
        """The ``__dict__`` values nothing guards, which are prunable.

        Reaching an object through the guard tree does not mean its whole state
        is needed, only the attributes a guard actually reads. The rest becomes
        the _Missing sentinel, which is what keeps an unpicklable bystander (a
        generator, a live iterator, a C handle) from taking the frame down.
        What an nn.Module itself reads back at load stays: the containers in
        _NN_MODULE_STATE_ATTRS. Precondition: the caller has checked that
        unpickling obj reads nothing but its ``__dict__`` back (nn.Module's
        __setstate__, or the default pickle protocol), since any other hook may read
        anything.
        """
        unguarded = {}
        for name, attr in obj.__dict__.items():
            if isinstance(attr, (torch.Tensor, torch.nn.Module)):
                continue
            if name in _NN_MODULE_STATE_ATTRS:
                continue
            if callable(attr):
                continue
            if not self._can_prune_value(attr):
                continue
            unguarded[name] = attr
        return unguarded


_PORTABLE_IDENTITY_GUARD_TYPES = frozenset(
    ("ID_MATCH", "CLASS_MATCH", "FUNCTION_MATCH", "MODULE_MATCH")
)


def _is_nested_named_tuple_type(obj: object) -> bool:
    return (
        inspect.isclass(obj)
        and issubclass(obj, tuple)
        and hasattr(obj, "_fields")
        and obj.__qualname__ != obj.__name__
    )


def _is_registered_custom_op_def(value: object) -> bool:
    return isinstance(value, CustomOpDef) and OPDEFS.get(value._qualname) is value


def _resolves_by_reference(value: object) -> bool:
    """Whether unpickling ``value`` in another process yields that process's
    canonical object, so an identity guard rebuilt at load checks the right id.
    """
    if isinstance(value, types.ModuleType):
        return sys.modules.get(value.__name__) is value
    if isinstance(value, enum.Enum):
        owner = type(value)
        # Not owner.__dict__: a member named like an Enum attribute (name,
        # value) is stored behind a descriptor there. A composite Flag member
        # has no name on Python 3.10.
        return (
            _resolves_by_reference(owner)
            and isinstance(value.name, str)
            and getattr(owner, value.name, None) is value
        )
    if _is_nested_named_tuple_type(value):
        return type(value) is type and FunctionPicklerBase._fqn_resolves(value)
    if isinstance(value, type) and type(value).__qualname__ != type(value).__name__:
        # GuardsStatePickler.reducer_override refuses a nested or local metaclass.
        return False
    if isinstance(value, (type, types.FunctionType, types.BuiltinFunctionType)):
        return FunctionPicklerBase._fqn_resolves(value)  # type: ignore[arg-type]
    return _is_registered_custom_op_def(value) or _pickles_as_its_own_global(value)


def _pickles_as_its_own_global(value: object) -> bool:
    """Whether ``value``, one of its ``__module__``'s globals, is saved by
    pickle's default lookup (``copyreg.dispatch_table``, then ``__reduce_ex__``)
    as a reference to the module global that is ``value`` itself, as for
    ``typing.List``, which reduces to ``"List"``. Any other value is refused
    without running its reduction. User objects can raise anywhere in here,
    which just means no."""
    if isinstance(value, (torch.Tensor, torch.nn.Module)):
        return False
    try:
        cls = type(value)
        if cls.__qualname__ != cls.__name__:
            # GuardsStatePickler.reducer_override, which pickle tries first,
            # refuses an instance of a nested or local class unless it is a
            # tuple; this refuses those tuples too, which only drops a guard.
            return False
        reduce = copyreg.dispatch_table.get(cls)
        if (
            reduce is None
            and cls.__reduce_ex__ is object.__reduce_ex__
            and cls.__reduce__ is object.__reduce__
        ):
            return False
        module_name = getattr(value, "__module__", None)
        module = sys.modules.get(module_name) if isinstance(module_name, str) else None
        # The reduction is user code, possibly O(size), and this runs per guard:
        # only reduce a value that is one of its module's own globals. list()
        # snapshots the dict, which another thread may grow mid-scan.
        if module is None or not any(v is value for v in list(vars(module).values())):
            return False
        name = reduce(value) if reduce else value.__reduce_ex__(_GUARDS_PROTOCOL)
        return (
            isinstance(name, str)
            and FunctionPicklerBase._lookup(module_name, name) is value
        )
    except Exception:
        return False


def is_portable_identity_guard(
    guard_type: str, derived_guard_types: Sequence[str], value: object
) -> bool:
    """An identity guard on an object pickled by reference survives
    serialization: the load rebuilds it against the loading process's object.
    """
    return (
        guard_type in _PORTABLE_IDENTITY_GUARD_TYPES
        and all(
            d in _PORTABLE_IDENTITY_GUARD_TYPES
            or d not in CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
            for d in derived_guard_types
        )
        and _resolves_by_reference(value)
    )


def _guard_value(builder: GuardBuilder, guard: Guard) -> object:
    try:
        return builder.get(guard)
    except Exception:
        # A value the guard cannot read is never portable.
        return None


_PORTABLE_FUNCTION_GUARD_TYPES = ("BUILTIN_MATCH", "CLOSURE_MATCH", "ID_MATCH")


def _portable_function_metadata(
    guard_type: str, value: object
) -> tuple[Callable[..., None], NamedTuple] | None:
    if guard_type == "CLOSURE_MATCH":
        if (code := _function_code_metadata(value)) is not None:
            return GuardBuilder.FUNCTION_CODE_MATCH, code
    if guard_type in _PORTABLE_FUNCTION_GUARD_TYPES:
        if (method := _native_method_metadata(value)) is not None:
            return GuardBuilder.NATIVE_METHOD_MATCH, method
    return None


def is_portable_function_guard(guard_type: str, value: object) -> bool:
    """An identity guard on a function, or on a builtin bound to a class, that
    ``to_portable_function_guard`` rewrites into a by-value check for
    serialization."""
    return _portable_function_metadata(guard_type, value) is not None


def to_portable_function_guard(guard: Guard, builder: GuardBuilder) -> Guard:
    guard_type = guard.create_fn_name()
    if guard_type not in _PORTABLE_FUNCTION_GUARD_TYPES:
        return guard
    portable = _portable_function_metadata(guard_type, _guard_value(builder, guard))
    if portable is None:
        return guard
    create_fn, expected = portable
    return guard.with_source(
        guard.originating_source,
        create_fn=functools.partial(create_fn, expected=expected),
    )


def make_guard_filter_entry(guard: Guard, builder: GuardBuilder) -> GuardFilterEntry:
    MISSING = object()
    name = strip_local_scope(guard.name)
    if name == "":
        has_value = False
        value = MISSING
    else:
        try:
            # Guard evaluation is expected to fail when we guard on
            # things like "not hasattr(x, 'foo')". In cases like this,
            # we don't have a well defined value because such thing
            # doesn't exist.
            value = builder.get(guard)
            has_value = True
        except:  # noqa: E722
            value = MISSING
            has_value = False
    is_global = get_global_source_name(guard.originating_source) is not None
    return GuardFilterEntry(
        name=name,
        has_value=has_value,
        value=value,
        guard_type=guard.create_fn_name(),
        derived_guard_types=(tuple(guard.guard_types) if guard.guard_types else ()),
        is_global=is_global,
        orig_guard=guard,
        code_parts=tuple(guard.code_list or ()),
    )


# _pickles_as_its_own_global predicts GuardsStatePickler's reduction with this
# protocol and the global copyreg.dispatch_table (the pickler sets none).
_GUARDS_PROTOCOL = pickle.DEFAULT_PROTOCOL


def pickle_guards_state(
    state: GuardsState,
    builder: GuardBuilder,
) -> bytes:
    buf = io.BytesIO()
    empty_values = {}
    missing_values = {}
    guard_tree_values = dict(builder.guard_tree_values)

    # Anything raised while walking or dumping the state means a guarded value
    # cannot be serialized, which is a bypass (an error under
    # strict_precompile), never a compiler crash. A PackageError raised inside
    # reducer_override already carries its message. tree_iter is inside the
    # try too: it recurses into the local values, so a deep pytree in a local
    # overflows there rather than in dump.
    try:
        pickler = GuardsStatePickler(
            guard_tree_values,
            empty_values,
            missing_values,
            builder.value_guarded_containers,
            buf,
            protocol=_GUARDS_PROTOCOL,
        )

        if all(
            torch.compiler._portable_guard_flags(
                make_guard_filter_entry(g, builder) for g in state.output_graph.guards
            )
        ):
            # Prune more values in AOT precompile when complex pickling
            # structure is not needed.
            state.output_graph.guard_on_key_order = set()
            state.output_graph.global_scope = {}
        required_dicts: dict[int, dict[Any, Any]] = {}
        for source in state.output_graph.guard_on_key_order:
            value = builder.get(source)
            if isinstance(value, dict):
                required_dicts[id(value)] = value
            while True:
                guard_tree_values[id(value)] = value
                if not isinstance(source, ChainedSource):
                    break
                source = source.base
                value = builder.get(source)
        for value in state.output_graph.local_scope.values():
            if issubclass(type(value), dict):
                required_dicts[id(value)] = cast(dict[Any, Any], value)
        pickler.prune_scopes(
            state.output_graph.local_scope,
            state.output_graph.global_scope,
            required_dicts.values(),
            modes=state.output_graph.torch_function_mode_stack,
            annotation=state.output_graph.fx_annotation,
        )

        pickler.dump(state)
    except torch._dynamo.exc.PackageError:
        raise
    except RecursionError as e:
        # A deep (but finite) guarded object graph, or a __reduce__ that never
        # memoizes, overflows the recursion limit inside dump: a serialization
        # limit, not a compiler bug. Reporting WHERE it overflowed is skipped
        # deliberately, since walking the object graph would recurse again off
        # an already exhausted stack.
        raise torch._dynamo.exc.PackageError(
            "exceeded the recursion limit while pickling guard state"
        ) from e
    except Exception as e:
        # Deliberately broad, AssertionError included: GradScaler.__getstate__
        # asserts mid-iteration, subclasses assert in __tensor_flatten__, users
        # assert in __reduce__ and properties. Each is a legitimate limit of
        # what a package can carry, reported as a bypass rather than failing
        # the compile.
        raise torch._dynamo.exc.PackageError(f"{type(e).__name__}: {e}") from e
    return buf.getvalue()


# NB: Naively, you'd expect this to only be a function that produces
# the callable that constitutes the guard.  However, there is some
# delicate handling for invalidating this check function when the
# locals/globals get invalidated, so there's some extra state
# we have to hold in this manager class.
class CheckFunctionManager:
    def __init__(
        self,
        f_code: types.CodeType,
        output_graph: OutputGraphCommon,
        cache_entries: list[CacheEntry] | None = None,
        guard_fail_fn: Callable[[GuardFail], None] | None = None,
        guard_filter_fn: Callable[[Sequence[GuardFilterEntry]], Sequence[bool]]
        | None = None,
        shape_code_parts: ShapeCodeParts | None = None,
        runtime_global_scope: dict[str, Any] | None = None,
        save_guards: bool = False,
        strict_error: bool = False,
        guard_build_local_state: Any | None = None,
    ) -> None:
        guards = output_graph.guards if output_graph else None
        self._weakrefs: dict[int, ReferenceType[object]] = {}

        existing_diff_guard_sources = (
            update_diff_guard_managers_for_existing_cache_entries(cache_entries or [])
        )
        self.output_graph: OutputGraphCommon | None = output_graph
        if self.output_graph is None:
            raise AssertionError("output_graph must not be None")

        # Only used for serialization.
        self.shape_code_parts = shape_code_parts

        # NB: Until we trace device contexts, we need to use the stack recorded at the beginning of tracing
        # in case a set default device call was made in the graph.
        self.torch_function_mode_stack = (
            output_graph.torch_function_mode_stack if output_graph else None
        )
        self.used_builtin_vars: OrderedSet[str] = OrderedSet()
        self.additional_used_local_vars: OrderedSet[str] = OrderedSet()
        self.additional_used_global_vars: OrderedSet[str] = OrderedSet()
        self.runtime_global_scope = runtime_global_scope
        self.guard_build_local_state = guard_build_local_state
        self.global_state: torch._C._dynamo.guards.GlobalStateGuard | None = None
        self.torch_function_mode_stack_check_fn: Callable[[], bool] | None = None

        if not justknobs_check("pytorch/compiler:guard_nn_modules"):
            log.warning("guard_nn_modules is turned off using justknobs killswitch")

        # TODO Be more explicit about the behavior for the users.
        if torch._dynamo.config.caching_precompile:
            _guard_filter_fn = guard_filter_fn or (lambda gs: [True for g in gs])

            def guard_filter_fn(guards: Sequence[GuardFilterEntry]) -> Sequence[bool]:
                ret = []
                for keep, g in zip(_guard_filter_fn(guards), guards):
                    if not keep:
                        ret.append(False)
                    elif g.guard_type == "CLOSURE_MATCH":
                        # Saving rewrites this guard or bypasses packaging.
                        ret.append(True)
                    elif g.guard_type not in (
                        "TYPE_MATCH",
                        "BUILTIN_MATCH",
                    ) and (
                        g.guard_type
                        in (
                            "ID_MATCH",
                            "WEAKREF_ALIVE",
                            "DICT_VERSION",
                        )
                        or "ID_MATCH" in g.derived_guard_types
                        or "DICT_VERSION" in g.derived_guard_types
                    ):
                        log.warning(
                            "%s guard on %s is dropped with caching_precompile=True.",
                            g.guard_type,
                            g.orig_guard.name,
                        )
                        ret.append(False)
                    else:
                        ret.append(True)
                return ret

        sorted_guards = sorted(guards or (), key=Guard.sort_key)

        # Disable __torch_function__ dispatch during guard construction so
        # modes with mutable state aren't triggered.  We exit the context
        # before the guard sanity check so GlobalStateGuard.check() sees
        # the true runtime state.
        with torch._C.DisableTorchFunction():
            builder: GuardBuilder | None = None
            if guard_filter_fn:
                # If we're filtering guards, we need to build it an extra time first
                # because filtering depends on the builder/guard_manager results
                builder, guard_manager = self.build_guards(
                    sorted_guards,
                    existing_diff_guard_sources,
                    f_code,
                    output_graph,
                    False,
                )

                filter_results = guard_filter_fn(
                    [make_guard_filter_entry(guard, builder) for guard in sorted_guards]
                )
                if len(filter_results) != len(sorted_guards):
                    raise AssertionError(
                        f"filter_results length ({len(filter_results)}) != "
                        f"sorted_guards length ({len(sorted_guards)})"
                    )
                if not all(type(x) is bool for x in filter_results):
                    raise AssertionError("All filter_results entries must be bool")
                if any(
                    not keep and guard.create_fn_name() == "TENSOR_STORAGE_DISJOINT"
                    for keep, guard in zip(filter_results, sorted_guards)
                ):
                    from .exc import unimplemented_identity

                    unimplemented_identity(
                        "Guard filtering removed the required guard for nonoverlapping tensor storage"
                    )
                sorted_guards = [
                    guard for i, guard in enumerate(sorted_guards) if filter_results[i]
                ]
            if save_guards and any(
                guard.create_fn_name() in _PORTABLE_FUNCTION_GUARD_TYPES
                for guard in sorted_guards
            ):
                if builder is None:
                    # The rewrite only reads guarded values from the scope,
                    # so a builder with no guards built is enough.
                    builder, _ = self.build_guards(
                        [],
                        existing_diff_guard_sources,
                        f_code,
                        output_graph,
                        False,
                    )
                sorted_guards = [
                    to_portable_function_guard(guard, builder)
                    for guard in sorted_guards
                ]

            # Redo the guards because filtering relies on the results from the last guard builder.
            builder, guard_manager = self.build_guards(
                sorted_guards,
                existing_diff_guard_sources,
                f_code,
                output_graph,
                save_guards,
                guard_filter_fn=guard_filter_fn,
            )

            self.guard_manager = guard_manager
            self.compile_check_fn(builder, sorted_guards, guard_fail_fn)

        # Keep track of weak references of objects with ID_MATCH guard. This
        # info is stored alongside optimized_code and guard_manager and is used to
        # limit the number of cache entries with same ID_MATCH'd object.
        # TODO(anijain2305) - Currently this information is stored as an attr on
        # the guard_manager itself to avoid changing CacheEntry data structure in
        # eval_frame.c. In future, we should probably replace guard_manager with a
        # queryable data structure such that this information is already present
        # in some form.
        self.guard_manager.id_matched_objs = builder.id_matched_objs

        guards_log.debug("%s", self.guard_manager)
        self.guard_manager.id_matched_objs = builder.id_matched_objs

        # Check that the guard returns True. False means that we will always
        # recompile.
        # TODO(anijain2305, ydwu4) - Skipping export because of following test
        # python -s test/dynamo/test_export.py -k test_export_with_symbool_inputs
        latency = 0.0

        # Non-strict tracing can compile with fake inputs whose unbacked sizes
        # cannot be used to evaluate guards eagerly. Keep the runtime guards,
        # but skip this same-frame sanity check in that tracing context.
        if (
            not output_graph.skip_guards_check
            and not output_graph.export
            and not torch.compiler._is_non_strict_tracing()
        ):
            if not self.guard_manager.check(output_graph.local_scope):
                reasons = get_guard_fail_reason_helper(
                    self.guard_manager,
                    output_graph.local_scope,
                    CompileContext.current_compile_id(),
                    backend=None,  # no need to set this because we are trying to find the offending guard entry
                )
                raise AssertionError(
                    "Guard failed on the same frame it was created. This is a bug - please create an issue."
                    f"Guard fail reason: {reasons}"
                )

            if guard_manager_testing_hook_fn is not None:
                guard_manager_testing_hook_fn(
                    self.guard_manager, output_graph.local_scope, builder
                )

            # NB for developers: n_iters is chosen to be 1 to prevent excessive
            # increase in compile time. We first do a cache flush to measure the
            # guard latency more accurately. This cache flush is expensive.
            # Note  - If you are working on a guard optimization, it might be a
            # good idea to increase this number for more stability during
            # development.
            latency = profile_guard_manager(
                self.guard_manager.root, output_graph.local_scope, 1
            )
            guards_log.debug("Guard eval latency = %s us", f"{latency:.2f}")
            # Note: We use `increment_toplevel` instead of `compilation_metric`
            # here.  This is because, in scenarios where `torch._dynamo.reset`
            # is invoked, the same frame ID and compile ID may be reused during
            # a new compilation cycle.  This behavior causes issues with
            # `compilation_metric`, as it expects the metric field to be empty.
            # Ideally, we would overwrite the existing entry in such cases, but
            # we currently lack an API to support overwriting metrics.  However,
            # since these situations are rare and typically impractical to
            # account for, we simply increment at the toplevel instead.
            CompileEventLogger.increment_toplevel("guard_latency_us", int(latency))

        self.guards_state: bytes | None = None
        if save_guards:
            from torch._dynamo.output_graph import OutputGraphCommon

            if not isinstance(self.output_graph, OutputGraphCommon):
                raise AssertionError(
                    f"Expected OutputGraphCommon, got {type(self.output_graph)}"
                )
            try:
                self.guards_state = self.serialize_guards(
                    builder, sorted_guards, self.output_graph
                )
            except exc.PackageError as e:
                if torch._dynamo.config.strict_precompile or strict_error:
                    raise e
                self.output_graph.bypass_package(
                    f"Guard evaluation failed: {str(e)}",
                    traceback=traceback.format_exc().split("\n"),
                )

        # TODO: don't do the string rep, do something more structured here
        torch._logging.trace_structured(
            "dynamo_cpp_guards_str",
            payload_fn=lambda: f"{self.guard_manager}\nGuard latency = {latency:.2f} us",
        )
        # NB - We have to very careful of cleaning up here. Because of the
        # invalidate function, we can create a weakref finalizer that keeps
        # `self` alive for very long. Sometimes by mistake, we can run
        # invalidate for a type/object (check id_ref method) that Python can
        # leak by design, preventing us from calling the finalizer. In that
        # case, the `self` will be alive even though the cache entry will be
        # deleted (check invalidate method), which can cause a memory leak,
        # e.g., not setting output_graph = None can keep hold of nn_modules.
        self._weakrefs.clear()
        self.output_graph = None

    # serialize_guards still accepts an ID_MATCH, FUNCTION_MATCH, CLASS_MATCH or
    # MODULE_MATCH that is_portable_identity_guard accepts.
    UNSUPPORTED_SERIALIZATION_GUARD_TYPES: tuple[LiteralString, ...] = (
        "DICT_VERSION",
        "NN_MODULE",
        "ID_MATCH",
        "FUNCTION_MATCH",
        "CLASS_MATCH",
        "MODULE_MATCH",
        "CLOSURE_MATCH",
        "WEAKREF_ALIVE",
    )

    def serialize_guards(
        self,
        builder: GuardBuilder,
        sorted_guards: list[Guard],
        output_graph: OutputGraphCommon,
    ) -> bytes:
        # We check whether our list of guards are serializable here
        for guard in sorted_guards:
            guard_type = guard.create_fn_name()
            derived_guard_types = tuple(guard.guard_types) if guard.guard_types else ()
            # BUILTIN_MATCH calls TYPE_MATCH sometimes, so we need to check both for
            # a chance that the guard is unserializable
            if guard_type in ("TYPE_MATCH", "BUILTIN_MATCH"):
                if guard._unserializable is not None:
                    raise_local_type_error(guard._unserializable)
            elif guard_type in _PORTABLE_IDENTITY_GUARD_TYPES and (
                is_portable_identity_guard(
                    guard_type, derived_guard_types, _guard_value(builder, guard)
                )
            ):
                continue
            elif (
                guard_type == "DEEPCOPY_MEMO_CONTAINS_ID"
                or guard_type
                in CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
            ):
                raise torch._dynamo.exc.PackageError(
                    f"{guard_type} guard cannot be serialized."
                )
            elif failed := next(
                (
                    i
                    for i in derived_guard_types
                    if i in CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
                ),
                None,
            ):
                # Just raise the first failed guard name
                raise torch._dynamo.exc.PackageError(
                    f"{failed} guard cannot be serialized."
                )

        builtins_dict_name = output_graph.name_of_builtins_dict_key_in_fglobals or ""
        used_global_vars = set()
        used_local_vars = set()

        def prune_variable(source: Source) -> None:
            if name := get_global_source_name(source):
                if not isinstance(name, str):
                    raise AssertionError(f"Expected str, got {type(name)}")
                # The builtins dict is carried only for the keys a guard reads
                # (used_builtin_vars): guarded code rarely uses the whole dict.
                if name != builtins_dict_name:
                    used_global_vars.add(name)
                else:
                    while isinstance(source, ChainedSource):
                        if (
                            isinstance(source, DictGetItemSource)
                            and isinstance(source.base, GlobalSource)
                            and isinstance(source.index, str)
                        ):
                            self.used_builtin_vars.add(source.index)
                        source = source.base
            elif name := get_local_source_name(source):
                if not isinstance(name, str):
                    raise AssertionError(f"Expected str, got {type(name)}")
                used_local_vars.add(name)

        output_graph_guards_state = output_graph.dump_guards_state()
        # Retain sources whose object has a kept manager, including aliased bases.
        retained_order_sources = {
            source
            for source in output_graph_guards_state.guard_on_key_order
            if id(builder.get(source)) in builder.dict_guard_manager_ids
        }

        def tuple_example(value: tuple[Any, ...]) -> tuple[Any, ...]:
            # Keep the shape and the guarded paths without pickling unread members.
            if id(value) in builder.value_guarded_containers:
                return value
            items = []
            for item in value:
                if id(item) not in builder.guard_tree_values:
                    item = None
                elif type(item) is tuple:
                    item = tuple_example(item)
                items.append(item)
            return tuple(items)

        mro_guard_values: dict[Source, object] = {}
        for guard in sorted_guards:
            source = guard.originating_source
            if (
                guard.create_fn is GuardBuilder.CLASS_MATCH
                and isinstance(source, GetItemSource)
                and isinstance(source.base, TypeMROSource)
            ):
                mro_guard_values[source] = builder.get(guard)
            elif isinstance(source, DictGetItemSource) and isinstance(
                source.base, TypeDictSource
            ):
                # A direct owner has no intervening TypeMROSource. The class is
                # loaded by reference, so its dictionary can have changed at load.
                value = builder.get(guard)
                if type(value) is tuple and guard.create_fn in (
                    GuardBuilder.SEQUENCE_LENGTH,
                    GuardBuilder.CONSTANT_MATCH,
                    GuardBuilder.EQUALS_MATCH,
                ):
                    mro_guard_values[source] = tuple_example(value)
                elif (
                    guard.create_fn is GuardBuilder.CONSTANT_MATCH
                    and FunctionPicklerBase._is_literal(value)
                    or guard.create_fn is GuardBuilder.ID_MATCH
                    and isinstance(value, enum.Enum)
                    or guard.create_fn is GuardBuilder.BUILTIN_MATCH
                    and isinstance(value, types.MethodDescriptorType)
                ):
                    mro_guard_values[source] = value
            if isinstance(guard.originating_source, ShapeEnvSource):
                if not self.shape_code_parts:
                    raise AssertionError(
                        "shape_code_parts must be set for ShapeEnvSource guards"
                    )
                for source in self.shape_code_parts.shape_env_sources:
                    prune_variable(source)
            else:
                prune_variable(guard.originating_source)

        for source in retained_order_sources:
            prune_variable(source)

        def normalize_create_fn(x: Callable[..., None]) -> Callable[..., None]:
            if isinstance(x, functools.partial):

                def _ref(x: Any) -> Any:
                    if isinstance(x, (TensorWeakRef, weakref.ref)):
                        return x()
                    return x

                new_args = tuple(_ref(a) for a in x.args)
                new_keywords = {k: _ref(v) for k, v in x.keywords.items()}
                return functools.partial(x.func, *new_args, **new_keywords)

            return x

        def portable_create_fn(guard: Guard) -> Callable[..., None]:
            x: Callable[..., None] = guard.create_fn
            source = guard.originating_source
            if x is GuardBuilder.SEQUENCE_LENGTH and isinstance(source, TypeMROSource):
                return functools.partial(x, length=len(builder.get(guard)))
            if x is GuardBuilder.AUTOGRAD_SAVED_TENSORS_HOOKS:
                fingerprint = builder.saved_tensors_hooks_fingerprint
                if fingerprint is _LIVE_SAVED_TENSORS_HOOKS:
                    raise AssertionError(
                        "AUTOGRAD_SAVED_TENSORS_HOOKS was serialized without being built"
                    )
                return functools.partial(x, hooks_fingerprint=fingerprint)
            return normalize_create_fn(x)

        # Only serialize the global variables that are actually used in guards.
        global_scope_state = {
            k: v
            for k, v in output_graph_guards_state.global_scope.items()
            if k in used_global_vars or k in self.additional_used_global_vars
        }
        global_scope_state[builtins_dict_name] = {
            k: v
            # pyrefly: ignore [missing-attribute]
            for k, v in output_graph_guards_state.global_scope[
                builtins_dict_name
            ].items()  # type: ignore[attr-defined]
            if k in self.used_builtin_vars
        }
        output_graph_guards_state = dataclasses.replace(
            output_graph_guards_state,
            local_scope={
                k: v
                for k, v in output_graph_guards_state.local_scope.items()
                if k in used_local_vars or k in self.additional_used_local_vars
            },
            global_scope=global_scope_state,
            mro_guard_values=mro_guard_values,
            constant_result_names=(
                output_graph_guards_state.constant_result_names
                & global_scope_state.keys()
            ),
            _guards=torch._guards.GuardsSet(
                OrderedSet(
                    dataclasses.replace(
                        guard,
                        obj_weakref=None,
                        guarded_class_weakref=None,
                        create_fn=portable_create_fn(guard),
                    )
                    for guard in sorted_guards
                )
            ),
            guard_on_key_order=retained_order_sources,
            input_source_to_sizes_strides=pytree.tree_map(
                convert_int_to_concrete_values,
                output_graph_guards_state.input_source_to_sizes_strides,
            ),
            skip_guards_check=True,
        )
        guards_state = GuardsState(
            output_graph=output_graph_guards_state,
            shape_code_parts=self.shape_code_parts,
            local_state=self.guard_manager.root.get_local_state(),
        )

        return pickle_guards_state(guards_state, builder)

    def build_guards(
        self,
        sorted_guards: list[Guard],
        existing_diff_guard_sources: OrderedSet[str],
        f_code: types.CodeType,
        output_graph: OutputGraphGuardsState,
        save_guards: bool,
        guard_filter_fn: Callable[[Sequence[GuardFilterEntry]], Sequence[bool]]
        | None = None,
    ) -> tuple[GuardBuilder, GuardManagerWrapper]:
        guard_manager = GuardManagerWrapper(local_state=self.guard_build_local_state)
        guard_manager.diff_guard_sources = existing_diff_guard_sources
        # The recursive-dict-tag fast path snapshots tensor metadata of its own
        # accord, so it has to know to snapshot the relative form too; otherwise an
        # unchanged tag accepts a tensor the TENSOR_MATCH leaf would reject.
        guard_manager.root.set_compile_on_one_rank(output_graph.compile_on_one_rank)

        w_builder = None

        def source_ref(source: Source) -> str:
            guard_source = source.guard_source
            if guard_source is GuardSource.CONSTANT:
                # No need to track constants
                return source.name
            if not w_builder:
                raise AssertionError("w_builder must be set before calling source_ref")
            r_builder = w_builder()
            if r_builder is None:
                raise AssertionError("GuardBuilder has been garbage collected")
            return r_builder.arg_ref(source.name)

        builder = GuardBuilder(
            f_code,
            self.id_ref,
            source_ref,
            self.lookup_weakrefs,
            output_graph.local_scope,
            output_graph.global_scope,
            guard_manager,
            self,
            save_guards,
            runtime_global_scope=self.runtime_global_scope,
            guard_filter_fn=guard_filter_fn,
        )

        # Descendant sources must also rebuild their guards against the capture-time
        # example. Their runtime accessors still read the live class and its attributes.
        if output_graph.mro_guard_values:
            builder.src_get_value_cache.update(output_graph.mro_guard_values)

        # Break retain cycle. See test_release_scope_memory
        def cleanup_builder(weak_b: weakref.ref[GuardBuilder]) -> None:
            b = weak_b()
            if b:
                b.scope = None  # type: ignore[assignment]

        # Break retain cycle. See test_release_input_memory
        w_builder = weakref.ref(builder, cleanup_builder)

        guard_on_nn_modules = config.guard_nn_modules and justknobs_check(
            "pytorch/compiler:guard_nn_modules"
        )

        for guard in sorted_guards:
            # guard_types/code_list are per-build export info, but they
            # accumulate on the shared Guard objects across builds. Reset them
            # so results from a previous build (e.g. the pre-filtering build or
            # an earlier non-save CheckFunctionManager) don't leak into this
            # build; serialize_guards relies on them to detect unserializable
            # guards, and a non-save build may derive different guards (e.g.
            # DICT_VERSION for SUPPORTED_NODES) than a save build.
            guard.guard_types = None
            guard.code_list = None

            if (
                not guard_on_nn_modules
                and guard.is_specialized_nn_module()
                # Default func args must be guarded on.
                # TODO: we could make use of 'DefaultsSource' and offer a .guard.is_defaults() API
                and "__defaults__" not in guard.name
                and "__kwdefaults__" not in guard.name
                and (config.skip_nnmodule_hook_guards or "hooks" not in guard.name)
            ):
                continue

            guard.create(builder)
        if builder._distinct_inputs:
            builder.install_distinct_input_guards()
        return builder, guard_manager

    def compile_check_fn(
        self,
        builder: GuardBuilder,
        guards_out: list[Guard],
        guard_fail_fn: Callable[[GuardFail], None] | None,
    ) -> None:
        # see parallel handling of ".0" / "___implicit0" in _eval_frame.c
        largs = builder.argnames
        largs += ["**___kwargs_ignored"]

        guards_log.debug("GUARDS:")

        # pyrefly: ignore [implicit-any]
        code_parts = []
        verbose_code_parts = []
        structured_guard_fns: list[Callable[[], dict[str, Any]]] = []

        # Add compile id info in the guard manager for debugging purpose
        self.guard_manager.root.attach_compile_id(
            str(CompileContext.current_compile_id())
        )

        # Clear references to torch_function modes held in the list
        self.torch_function_mode_stack = None

        def add_code_part(
            code_part: str, guard: Guard | None, log_only: bool = False
        ) -> None:
            verbose_code_part = get_verbose_code_part(code_part, guard)
            guards_log.debug("%s", verbose_code_part)

            structured_guard_fns.append(
                lambda: {
                    "code": code_part,
                    "stack": (
                        structured.from_traceback(guard.stack.summary())
                        if guard and guard.stack
                        else None
                    ),
                    "user_stack": (
                        structured.from_traceback(guard.user_stack)
                        if guard and guard.user_stack
                        else None
                    ),
                }
            )

            if verbose_guards_log.isEnabledFor(logging.DEBUG):
                maybe_stack = ""
                maybe_user_stack = ""
                if guard is not None:
                    if guard.stack:
                        maybe_stack = f"\nStack:\n{''.join(guard.stack.format())}"
                    if guard.user_stack:
                        maybe_user_stack = (
                            f"\nUser stack:\n{''.join(guard.user_stack.format())}"
                        )
                verbose_guards_log.debug(
                    "Guard: %s%s%s",
                    code_part,
                    maybe_stack,
                    maybe_user_stack,
                )

            if not log_only:
                code_parts.append(code_part)
                verbose_code_parts.append(verbose_code_part)

        seen = set()
        for gcl in builder.code:
            for code in gcl.code_list:
                if code not in seen:
                    # If Cpp guard manager is enabled, we don't need to add to
                    # code_parts.
                    add_code_part(code, gcl.guard, True)
                    seen.add(code)

        no_tensor_aliasing_names = builder.no_tensor_aliasing_names
        check_tensors_fn = None
        check_tensors_verbose_fn = None

        aliases = ()
        if builder.has_metadata_only_tensor:
            # A metadata-only source can share an input without VariableBuilder deduplication.
            tensors = map(builder.get, builder.no_tensor_aliasing_sources)
            aliases = _receiver_alias_pattern(tuple(tensors))
        if aliases and len(set(aliases)) != len(aliases):
            code = (
                f"check tensor alias pattern {aliases} for {no_tensor_aliasing_names}"
            )
            install_object_alias_pattern_guard(
                builder.no_tensor_aliasing_guard_managers, aliases, [code], None
            )
        elif len(no_tensor_aliasing_names) > 1:
            # Install tensor aliasing guard. TENSOR_MATCH guards are already
            # installed for cpp guard manager.
            install_no_tensor_aliasing_guard(
                builder.no_tensor_aliasing_guard_managers,
                no_tensor_aliasing_names,
                ["check_no_aliasing(" + ", ".join(no_tensor_aliasing_names) + ")"],
                None,
            )

        # Note - On Lambda guarding of object aliasing
        # We previously installed object-aliasing guards as relational guards,
        # but that undermined the recursive-dict guard optimization: placing the
        # aliasing guard at a leaf prevented the parent dict node from
        # qualifying as a recursive-dict guard root. Because aliasing guards are
        # rare, we now emit them as epilogue guards via a small Python lambda.
        # This repeats the access in Python—adding a bit of work—but the
        # overhead is outweighed by the gains from enabling recursive-dict guard
        # optimization.
        if (
            config.use_lamba_guard_for_object_aliasing
            and builder.object_aliasing_guard_codes
        ):
            aliasing_code_parts, aliasing_verbose_code_parts = map(
                list, zip(*builder.object_aliasing_guard_codes)
            )
            builder.add_python_lambda_leaf_guard_to_root(
                aliasing_code_parts, aliasing_verbose_code_parts
            )

        aotautograd_guards: list[GuardEnvExpr] = (
            self.output_graph.aotautograd_guards if self.output_graph else []
        )

        # serialize_guards keeps only the scope roots of the filtered guards,
        # which doesn't include these, so save the roots they read as well.
        if builder.save_guards:
            for guard in aotautograd_guards:
                if isinstance(guard, DuplicateInputs):
                    sources = [guard.input_source_a, guard.input_source_b]
                elif isinstance(guard, StorageOverlap):
                    sources = guard.overlapping_sources + guard.non_overlapping_sources
                elif isinstance(guard, StorageOverlapPartition):
                    sources = guard.input_sources
                else:
                    continue
                for source in sources:
                    if name := get_local_source_name(source):
                        self.additional_used_local_vars.add(name)
                    if name := get_global_source_name(source):
                        self.additional_used_global_vars.add(name)

        # TODO(anijain2305) - There is a duplicate logic in Dynamo to find
        # aliased input tensors. So most probably we don't need this here.
        # Revisit.
        for guard in aotautograd_guards:
            if isinstance(guard, DuplicateInputs):
                source_a = guard.input_source_a
                source_b = guard.input_source_b
                code_part = f"{source_a.name} is {source_b.name}"
                install_object_aliasing_guard(
                    builder.get_guard_manager_from_source(source_a),
                    builder.get_guard_manager_from_source(source_b),
                    [code_part],
                    None,
                )
                add_code_part(code_part, None, True)
            elif isinstance(guard, StorageOverlap):
                overlapping_guard_managers = [
                    builder.get_guard_manager_from_source(s)
                    for s in guard.overlapping_sources
                ]
                non_overlapping_guard_managers = [
                    builder.get_guard_manager_from_source(s)
                    for s in guard.non_overlapping_sources
                ]
                code_part = (
                    """check_overlapping("""
                    f"""overlapping=[{", ".join(s.name for s in guard.overlapping_sources)}], """
                    f"""non_overlapping=[{", ".join(s.name for s in guard.non_overlapping_sources)}])"""
                )
                install_storage_overlapping_guard(
                    overlapping_guard_managers,
                    non_overlapping_guard_managers,
                    [code_part],
                    None,
                )
                add_code_part(code_part, None, True)
            elif isinstance(guard, StorageOverlapPartition):
                partition_guard_managers = [
                    builder.get_guard_manager_from_source(s)
                    for s in guard.input_sources
                ]
                code_part = (
                    "___check_storage_overlap_partition("
                    f"[{', '.join(source.name for source in guard.input_sources)}], "
                    f"{guard.overlapping_indices}, {guard.storage_groups})"
                )
                install_storage_overlap_partition_guard(
                    partition_guard_managers,
                    guard.overlapping_indices,
                    guard.storage_groups,
                    [code_part],
                    None,
                )
                add_code_part(code_part, None, True)
            else:
                raise RuntimeError(f"Unknown GuardEnvExpr: {guard}")

        # TODO: the "guard" here is actually just the top level SHAPE_ENV
        # which is useless.  Get ShapeEnv to pass in more provenance.
        for gcl in builder.shape_env_code:
            for code in gcl.code_list:
                # Shape env guards are already added for CPP guard manager in
                # SHAPE_ENV implementation.
                add_code_part(code, gcl.guard, True)

        # OK, all done generating guards
        if structured_guard_fns:
            torch._logging.trace_structured(
                "dynamo_guards", payload_fn=lambda: [f() for f in structured_guard_fns]
            )

        if convert_frame.initial_global_state is None:
            # we should only hit this case in NopTests()
            check_global_state = convert_frame.GlobalStateGuard().check
        else:
            check_global_state = getattr(self.global_state, "check", None)
        closure_vars = {
            "___check_tensors": check_tensors_fn,
            "___check_tensors_verbose": check_tensors_verbose_fn,
            "___check_global_state": check_global_state,
            "___check_torch_function_mode_stack": self.torch_function_mode_stack_check_fn,
            **SYMPY_INTERP,
            **_get_closure_vars(),
        }

        self.guard_manager.finalize()

        # The dict the guards are rooted at, so a fail reason evaluated here reads
        # what the guards read; on the eager path this is the frame's globals.
        globals_for_guard_fn = {"G": builder.runtime_global_scope}
        # Guard manager construction is complete. Ensure we did not miss to
        # insert a guard in cpp guard manager.
        if len(code_parts) != 0:
            raise AssertionError(
                f"Expected all code_parts to be consumed, but {len(code_parts)} remain"
            )

        self.guard_manager.closure_vars = closure_vars
        self.guard_manager.args = largs
        self.guard_manager.populate_code_parts_for_debugging()
        self.guard_manager.verbose_code_parts = verbose_code_parts
        # Grab only G, but preserve "G" because guards access it as "G"
        self.guard_manager.global_scope = globals_for_guard_fn
        self.guard_manager.guard_fail_fn = guard_fail_fn
        self.guard_manager.no_tensor_aliasing_sources = (
            builder.no_tensor_aliasing_sources
        )

    def invalidate(self, obj_str: str) -> None:
        # Some tests reveal that CheckFunctionManager has no attribute
        # guard_manager, but this case should not be of any concern.
        # This case doesn't seem easy to repro.
        if hasattr(self, "guard_manager") and not isinstance(
            self.guard_manager, DeletedGuardManagerWrapper
        ):
            reason = f"Cache line invalidated because {obj_str} got deallocated"
            deleted_guard_manager = DeletedGuardManagerWrapper(reason)
            if _invalidate_cache_entry(self.guard_manager, deleted_guard_manager):
                self.guard_manager = deleted_guard_manager

    def id_ref(self, obj: object, obj_str: str) -> int:
        """add a weakref, return the id"""
        try:
            if id(obj) not in self._weakrefs:
                # We will clear the _weakrefs dict at the end of __init__
                # function, which will delete the callbacks as well. Therefore,
                # we are using a finalizer which is kept alive.
                self._weakrefs[id(obj)] = weakref.ref(obj)
                weakref.finalize(
                    obj, functools.partial(self.invalidate, obj_str=obj_str)
                )
        except TypeError:
            pass  # cannot weakref bool object
        return id(obj)

    def lookup_weakrefs(self, obj: object) -> weakref.ref[object] | None:
        """Lookup the _weakrefs created in id_ref function for ID_MATCH'd objects"""
        if id(obj) in self._weakrefs:
            return self._weakrefs[id(obj)]
        return None


def build_guard_function(code_parts: list[str], closure_args: str) -> tuple[str, str]:
    from torch.utils._indented_buffer import IndentedBuffer

    csepass = PyExprCSEPass()
    try:
        csepass.count(code_parts)

        def replace(expr: str) -> tuple[list[str], str]:
            return csepass.replace(expr)

    except RecursionError:
        # If we hit recursion limits during CSE analysis, fall back to a no-op replace function
        # This can happen with extremely complex guard expressions
        def replace(expr: str) -> tuple[list[str], str]:
            return [], expr

    # Generate the inner body of the guard function.
    # i.e. if-chain of the guard expressions.
    guard_body = IndentedBuffer()
    for expr in code_parts:
        preface, expr = replace(expr)
        guard_body.writelines(preface)
        guard_body.writeline(f"if not ({expr}):")
        with guard_body.indent():
            guard_body.writeline("return False")

    # Wrap the inner body into the actual guard function.
    guard = IndentedBuffer()
    guard.writeline("def guard(L):")
    with guard.indent():
        guard.splice(guard_body)
        guard.writeline("return True")

    # Wrap the whole guard function into another function
    # with the closure variables.
    make_guard_fn = IndentedBuffer()
    make_guard_fn.writeline(f"def ___make_guard_fn({closure_args}):")
    with make_guard_fn.indent():
        make_guard_fn.splice(guard)
        make_guard_fn.writeline("return guard")

    return guard_body.getvalue(), make_guard_fn.getvalue()


@functools.lru_cache(32)
def _compile_guard(parts: tuple[str, ...], args: str) -> tuple[str, types.CodeType]:
    _, source = build_guard_function(list(parts), args)
    return source, compile(source, "<string>", "exec")


def is_recompiles_enabled() -> bool:
    return torch._logging._internal.log_state.is_artifact_enabled("recompiles")


def is_recompiles_verbose_enabled() -> bool:
    return torch._logging._internal.log_state.is_artifact_enabled("recompiles_verbose")


# this will only be used if cpp guards are disabled
def make_torch_function_mode_stack_guard(
    initial_stack: list[torch.overrides.TorchFunctionMode],
) -> Callable[[], bool]:
    types = [type(x) for x in initial_stack]

    def check_torch_function_mode_stack() -> bool:
        cur_stack = get_torch_function_mode_stack()

        if len(cur_stack) != len(types):
            return False

        for ty, mode in zip(types, cur_stack):
            if ty is not type(mode):
                return False

        return True

    return check_torch_function_mode_stack


Scope = TypeAliasType("Scope", dict[str, object])
_MISSING_SOURCE_MEMBER = object()
_BUILTIN_GETITEM_METHODS = (
    bytearray.__getitem__,
    bytes.__getitem__,
    collections.deque.__getitem__,
    collections.OrderedDict.__getitem__,
    dict.__getitem__,
    list.__getitem__,
    range.__getitem__,
    str.__getitem__,
    tuple.__getitem__,
)
_TUPLE_ITERATOR_TYPE = type(iter(()))


class _GuardSourceLookupError(Exception):
    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _has_builtin_getitem(value: Any) -> bool:
    getitem = inspect.getattr_static(type(value), "__getitem__", None)
    if not any(getitem is method for method in _BUILTIN_GETITEM_METHODS):
        return False
    return not (
        isinstance(value, dict)
        and inspect.getattr_static(type(value), "__missing__", None) is not None
    )


def _is_unavailable_getitem_error(value: Any, error: Exception) -> bool:
    return isinstance(error, (LookupError, TypeError)) and (
        _has_builtin_getitem(value)
        or (
            isinstance(error, TypeError)
            and inspect.getattr_static(type(value), "__getitem__", None) is None
        )
    )


def _is_statically_missing_attribute(value: Any, member: str) -> bool:
    return (
        inspect.getattr_static(value, member, _MISSING_SOURCE_MEMBER)
        is _MISSING_SOURCE_MEMBER
        and inspect.getattr_static(type(value), "__getattr__", None) is None
        and inspect.getattr_static(
            type(value), "__getattribute__", object.__getattribute__
        )
        is object.__getattribute__
    )


def _raise_if_unavailable_guard_source(
    source: Source,
    base_value: Any,
    error: Exception,
) -> None:
    unavailable = False
    if isinstance(source, (GlobalSource, LocalSource)) and isinstance(error, KeyError):
        unavailable = True
    elif isinstance(source, AttrSource) and isinstance(error, AttributeError):
        unavailable = _is_statically_missing_attribute(base_value, source.member)
    elif isinstance(source, DefaultsSource):
        if isinstance(error, AttributeError):
            unavailable = _is_statically_missing_attribute(base_value, source.field)
        else:
            unavailable = isinstance(error, (LookupError, TypeError)) and (
                base_value is None or _has_builtin_getitem(base_value)
            )
    elif isinstance(source, (ConstDictKeySource, ListGetItemSource)):
        unavailable = isinstance(error, (LookupError, TypeError))
    elif isinstance(source, NonSerializableSetGetItemSource):
        unavailable = isinstance(error, (LookupError, TypeError)) and (
            isinstance(base_value, (frozenset, set))
            or (
                isinstance(error, TypeError)
                and inspect.getattr_static(type(base_value), "__iter__", None) is None
            )
        )
    elif isinstance(source, TupleIteratorGetItemSource):
        unavailable = isinstance(error, (LookupError, TypeError)) and isinstance(
            base_value, _TUPLE_ITERATOR_TYPE
        )
    elif isinstance(source, DictSubclassGetItemSource):
        if isinstance(source.index, Source):
            unavailable = isinstance(error, TypeError) and not isinstance(
                base_value, dict
            )
        else:
            unavailable = _is_unavailable_getitem_error(base_value, error)
    elif isinstance(source, DictGetItemSource):
        if isinstance(source.index, Source):
            unavailable = (
                isinstance(error, TypeError)
                and inspect.getattr_static(type(base_value), "__getitem__", None)
                is None
            )
        else:
            unavailable = _is_unavailable_getitem_error(base_value, error)
    elif isinstance(source, GetItemSource):
        unavailable = _is_unavailable_getitem_error(base_value, error)

    if unavailable:
        raise _GuardSourceLookupError(error) from error


def recompilation_reason_for_no_tensor_aliasing_guard(
    guard_manager: GuardManagerWrapper, scope: Scope
) -> list[str]:
    if guard_manager.global_scope is None:
        raise AssertionError("guard_manager.global_scope must not be None")
    global_scope = dict(guard_manager.global_scope)
    ids_to_source = collections.defaultdict(list)
    source_eval_failures: list[str] = []
    cache: dict[Source, Any] = {}
    for tensor_source in guard_manager.no_tensor_aliasing_sources:
        tensor_source_name = tensor_source.name
        global_scope["__compile_source__"] = tensor_source_name
        try:
            tensor = tensor_source.get_value(
                global_scope,
                dict(scope),
                cache,
                on_error=_raise_if_unavailable_guard_source,
            )
        except _GuardSourceLookupError as e:
            # The compiled source path may no longer exist after container
            # structure or object type changes; keep explaining other sources.
            error = e.error
            source_eval_failures.append(
                f"{tensor_source_name} ({type(error).__name__}: {error})"
            )
            continue
        tensor_id = id(tensor)
        ids_to_source[tensor_id].append(tensor_source_name)

    duplicate_tensors = [
        f"{ids_to_source[key]}" for key in ids_to_source if len(ids_to_source[key]) > 1
    ]

    reasons: list[str] = []
    if duplicate_tensors:
        reason = ", ".join(duplicate_tensors)
        reasons.append(f"Duplicate tensors found: {reason}")
    if source_eval_failures:
        reason = ", ".join(source_eval_failures)
        reasons.append(
            "NO_TENSOR_ALIASING guard source(s) no longer evaluate: " + reason
        )
    if not reasons:
        reasons.append("NO_TENSOR_ALIASING guard failed")
    return reasons


def strip_local_scope(s: str) -> str:
    """
    Replace occurrences of L[...] with just the inner content.
    Handles both single and double quotes.

    This is to generate user friendly recompilation messages.
    """
    import re

    pattern = r"L\[\s*['\"](.*?)['\"]\s*\]"
    return re.sub(pattern, r"\1", s)


def format_user_stack_trace(
    user_stack: traceback.StackSummary | None,
) -> str:
    """
    Format the user stack trace for display in guard failure messages.

    Returns a formatted string representation of the stack trace,
    or an empty string if no user stack is available.
    """
    if user_stack is None or len(user_stack) == 0:
        return ""

    lines: list[str] = []
    for frame in user_stack:
        filename = frame.filename
        lineno = frame.lineno
        name = frame.name
        source_line = frame.line.strip() if frame.line else ""
        lines.append(f'  File "{filename}", line {lineno}, in {name}')
        if source_line:
            lines.append(f"    {source_line}")
    return "\n".join(lines)


def describe_backend(backend: Callable[..., object] | None) -> str:
    """Return a human-readable string describing a backend callable for debugging."""
    if backend is None:
        return "None"

    # _TorchCompileWrapper is the internal wrapper created by torch.compile().
    # It has structured fields that are more informative than generic introspection.
    from torch import _TorchCompileWrapper

    if isinstance(backend, _TorchCompileWrapper):
        details = f"compiler={backend.compiler_name!r}, dynamic={backend.dynamic!r}"
        if backend.kwargs:
            details += f", kwargs={backend.kwargs!r}"
        return f"_TorchCompileWrapper({details}) (id={id(backend):#x})"

    actual = backend
    prefix = ""
    if isinstance(actual, functools.partial):
        prefix = "functools.partial wrapping "
        actual = actual.func

    qualname = getattr(actual, "__qualname__", None)
    module = getattr(actual, "__module__", None)

    if qualname and module:
        name = f"{module}.{qualname}"
    elif qualname:
        name = qualname
    elif hasattr(actual, "__name__"):
        name = actual.__name__
    else:
        name = type(actual).__name__

    code = getattr(actual, "__code__", None)
    location = (
        f" defined at {code.co_filename}:{code.co_firstlineno}"
        if code is not None
        else ""
    )

    return f"{prefix}{name}{location} (id={id(backend):#x})"


def get_guard_fail_reason_helper(
    guard_manager: GuardManagerWrapper,
    f_locals: dict[str, object],
    compile_id: CompileId | None,
    backend: Callable[..., object] | None,
    cache_entry_backend: Callable[..., object] | None = None,
) -> str:
    """
    Return the reason why `guard_manager` failed.
    Updates `guard_failures` with the generated reason.
    Only the first failed check of guard_manager is reported.
    """

    if guard_manager.global_scope is None:
        raise AssertionError("guard_manager.global_scope must not be None")
    if guard_manager.closure_vars is None:
        raise AssertionError("guard_manager.closure_vars must not be None")
    scope = {"L": f_locals, "G": guard_manager.global_scope["G"]}
    scope.update(guard_manager.closure_vars)
    reasons: list[str] = []

    no_tensor_aliasing_check_failed = False

    verbose_code_parts: list[str] = []
    guard_debug_info = guard_manager.check_verbose(f_locals)
    user_stack_str = ""

    # For test_export_with_map_cond, the check_verbose fail even without the
    # C++ guard manager. We need to fix the issue to remove the comment.
    # assert not guard_debug_info.result
    if not guard_debug_info.result:
        verbose_code_parts = guard_debug_info.verbose_code_parts
        # verbose_code_parts is either the actual reason (e.g. in case of
        # TENSOR_MATCH) or it could be a list of verbose_code_part that we
        # passed to the leaf guard at construction time. If its a list, we
        # walk through this list and find the guard that failed. This is
        # very important for symbolic shape guards which are currently
        # installed as a lambda guard and can encompass a long list of code_parts.

        if len(verbose_code_parts) == 1:
            if "Duplicate tensor found" in verbose_code_parts[0]:
                no_tensor_aliasing_check_failed = True
            else:
                reasons = verbose_code_parts
                verbose_code_parts = []

        # Format user stack trace if available and recompile logging is enabled
        if guard_debug_info.user_stack:
            user_stack_str = format_user_stack_trace(guard_debug_info.user_stack)
    elif cache_entry_backend != backend:
        # None of the guard entries failed - a backend match issue
        cached_desc = describe_backend(cache_entry_backend)
        new_desc = describe_backend(backend)
        reason = (
            f"BACKEND_MATCH failure: torch.compile detected different backend callables."
            f" Cached backend: {cached_desc}."
            f" New backend: {new_desc}."
            " If this is unexpected, wrap your backend in functools.partial (or reuse the"
            " same cached backend) to avoid creating a new backend function each time."
            " More details: https://github.com/pytorch/pytorch/issues/168373"
        )
        reasons.append(reason)
    else:
        # Unexpected recompilation - points to a bug
        reason = (
            "Unexpected recompilation: runtime guards failed even though they passed"
            " during recompilation-reason analysis."
            " Please open an issue with a minimal repro:"
            " https://github.com/pytorch/pytorch"
        )
        reasons.append(reason)

    if no_tensor_aliasing_check_failed:
        reasons = recompilation_reason_for_no_tensor_aliasing_guard(
            guard_manager, scope
        )
    else:
        for part in verbose_code_parts:
            global_scope = dict(guard_manager.global_scope)
            global_scope["__compile_source__"] = part
            with report_compile_source_on_error():
                try:
                    fail_reason = eval(part, global_scope, scope)
                except Exception:
                    if is_recompiles_verbose_enabled():
                        continue
                    else:
                        raise
            # Only ___check_tensors knows how to return a fancy fail reason;
            # for everything else we just report the code that failed

            if isinstance(fail_reason, bool) and not fail_reason:
                fail_reason = part
            if isinstance(fail_reason, str):
                reasons.append(fail_reason)
                if not is_recompiles_verbose_enabled():
                    break

    # Build reason string - simple format for normal logging
    # Use singular "reason" when there's only one, plural "reasons" for multiple
    if len(reasons) == 1:
        reason_str = f"{compile_id}: {reasons[0]}"
    else:
        reason_str = f"{compile_id}: " + "; ".join(reasons)
    if user_stack_str:
        reason_str += f"\nUser stack trace:\n{user_stack_str}"
    return strip_local_scope(reason_str)


def get_guard_fail_reason(
    guard_manager: GuardManagerWrapper,
    code: types.CodeType,
    f_locals: dict[str, object],
    compile_id: CompileId,
    backend: Callable[..., object],
    skip_logging: bool = False,
    cache_entry_backend: Callable[..., object] | None = None,
) -> str:
    if isinstance(guard_manager, DeletedGuardManagerWrapper):
        return f"{compile_id}: {guard_manager.invalidation_reason}"
    reason_str = get_guard_fail_reason_helper(
        guard_manager, f_locals, compile_id, backend, cache_entry_backend
    )
    # A reset clears orig_code_map, and can run after a compile but before its
    # entry is cached, leaving the entry with nothing to attribute it to.
    orig_code = orig_code_map.get(code)
    if skip_logging or orig_code is None:
        return reason_str
    guard_failures[orig_code].append(reason_str)

    try:
        if guard_manager.guard_fail_fn is not None:
            guard_manager.guard_fail_fn(
                GuardFail(reason_str or "unknown reason", orig_code)
            )
    except Exception:
        log.exception(
            "Failure in guard_fail_fn callback - raising here will cause a NULL Error on guard eval",
        )

    return reason_str


def get_and_maybe_log_recompilation_reasons(
    cache_entries: list[CacheEntry],
    frame: DynamoFrameType,
    backend: Callable[..., object],
    skip_logging: bool = False,
) -> list[str]:
    """
    Return the list of guard failure reasons using cache entries.
    Logs the recompilation reason if `recompiles` logging is enabled.
    Raises a RecompileError if `config.error_on_recompile` is enabled.
    """
    # pyrefly: ignore [implicit-any]
    reasons = []
    for cache_entry in cache_entries:
        reason = get_guard_fail_reason(
            cache_entry.guard_manager,
            cache_entry.code,
            frame.f_locals,
            cache_entry.compile_id,
            backend,
            skip_logging,
            cache_entry.backend,
        )
        if reason:
            reasons.append(reason)

    code = frame.f_code

    if skip_logging:
        return reasons
    # at least one of "recompiles" or "recompiles_verbose" is enabled
    do_recompiles_log = is_recompiles_enabled() or is_recompiles_verbose_enabled()

    if do_recompiles_log or config.error_on_recompile:
        if is_recompiles_verbose_enabled():
            failures = "\n\n".join(
                f"guard {i} failures:\n" + textwrap.indent(reason, "- ")
                for i, reason in enumerate(reasons)
            )
        else:
            failures = textwrap.indent("\n".join(reasons), "- ")
        guard_failure_details = (
            f"triggered by the following guard failure(s):\n{failures}"
        )
        message = (
            f"Recompiling function {code.co_name} in {code.co_filename}:{code.co_firstlineno}\n"
            f"{textwrap.indent(guard_failure_details, '    ')}"
        )
        if do_recompiles_log:
            if is_recompiles_verbose_enabled():
                recompiles_verbose_log.debug(message)
            else:
                recompiles_log.debug(message)
        if config.error_on_recompile:
            raise exc.RecompileError(message)

    torch._logging.trace_structured(
        "artifact",
        metadata_fn=lambda: {
            "name": "recompile_reasons",
            "encoding": "json",
        },
        payload_fn=lambda: reasons[0] if len(reasons) == 1 else reasons,
    )

    return reasons


def update_diff_guard_managers_for_existing_cache_entries(
    cache_entries: list[CacheEntry],
) -> OrderedSet[str]:
    # On the first pass, go through the cache entries and accumulate the diff
    # guard sources. Different guard managers can fail with different sources.
    # So, we collect all of them first.
    acc_diff_guard_sources: OrderedSet[str] = OrderedSet()
    for cache_entry in cache_entries:
        acc_diff_guard_sources.update(
            cache_entry.guard_manager.collect_diff_guard_sources()
        )

    # A source imported from another cache entry can add relational partners.
    # Close the shared set before cloning any tree, including transitive groups.
    while True:
        previous_size = len(acc_diff_guard_sources)
        for cache_entry in cache_entries:
            cache_entry.guard_manager.diff_guard_sources = acc_diff_guard_sources
            cache_entry.guard_manager.collect_diff_guard_sources()
        if len(acc_diff_guard_sources) == previous_size:
            break

    # Rebuild each cache line using the complete shared source set.
    for cache_entry in cache_entries:
        cache_entry.guard_manager.diff_guard_sources = acc_diff_guard_sources
        cache_entry.guard_manager.populate_diff_guard_manager()

    # return the accumulated sources to set up the new cache line.
    return acc_diff_guard_sources


def guard_error_hook(
    guard_manager: GuardFn,
    code: types.CodeType,
    f_locals: dict[str, object],
    index: int,
    last: bool,
) -> None:
    print(
        f"ERROR RUNNING GUARDS {code.co_name} {code.co_filename}:{code.co_firstlineno}"
    )
    print("lambda " + ", ".join(guard_manager.args) + ":")
    print(" ", " and\n  ".join(guard_manager.code_parts))

    print(guard_manager)

    local_scope = {"L": f_locals, **guard_manager.closure_vars}
    for guard in guard_manager.code_parts:
        try:
            eval(guard, guard_manager.global_scope, local_scope)
        except:  # noqa: E722
            print(f"Malformed guard:\n{guard}")


set_guard_error_hook(guard_error_hook)


def unique(seq: Sequence[T]) -> Generator[T, None, None]:
    seen = set()
    for x in seq:
        if x not in seen:
            yield x
            seen.add(x)


def guard_mixed_scope_alias(left: Source, right: Source) -> None:
    # make_dupe_guard skips mixed scopes. Nested reuse needs the alias to replay
    # attribute guards against the canonical source of an already loaded object.
    if is_from_local_source(left) != is_from_local_source(right):
        check = functools.partial(GuardBuilder.DUPLICATE_INPUT, source_b=right)
        install_guard(left.make_guard(check))


def record_lexical_alias(
    reads: set[tuple[Source, int]], source: Source | None, canonical: Source | None
) -> None:
    if source is None or canonical is None or source == canonical:
        return
    guard_mixed_scope_alias(source, canonical)
    for read, scope in reads.copy():
        if is_from_source(source, read) or is_from_source(canonical, read):
            reads.update(((source, scope), (canonical, scope)))


def make_dupe_guard(
    obj_source: Source, dupe_source: Source | None
) -> functools.partial[Any] | None:
    # Note - we may end up in a situation where we invoke something like
    # def fn(x, y)
    # with fn(x, x)
    # Prior to the addition of tracking to all relevant objects, we would handle this just fine by
    # eagerly re-entering VB and rewrapping inputs, correctly creating graphargs and placeholders. However,
    # with tracking on inputs, duplicate inputs or aliased relationships may end up getting erased here -
    # In the fn(x, x) example call above look like a graph with a single input.
    # In order to ensure that we do not reuse fn(x, x) for fn(x, y), we create a duplicate input guard.

    # Note - we may not have a source, that is fine, it just means we had an object that is safe to have
    # leave unsourced - like a local list created and discharged entirely within a local scope.
    if dupe_source and dupe_source != obj_source:
        ser_source_is_local = is_from_local_source(dupe_source)
        source_is_local = is_from_local_source(obj_source)
        if is_from_flatten_script_object_source(
            dupe_source
        ) or is_from_flatten_script_object_source(obj_source):
            raise exc.UnsafeScriptObjectError(
                f"{obj_source.name} is aliasing {dupe_source.name}. This is not supported."
                f" Please do a clone for corresponding input."
            )

        # Note - both must be local, or global, or we will run afoul of a lack of merging in how we currently
        # reconcile guards builder scopes in compile_check_fn. This technically means we miss a guard here,
        # so maybe we should do this refactor before we land this...
        # TODO(voz): Combine local and global guard builders.
        if ser_source_is_local == source_is_local:
            # Note - this is a little aggressive - these being duplicate input does not always matter.
            # However, this should always be a sound guard to add here.
            return functools.partial(GuardBuilder.DUPLICATE_INPUT, source_b=dupe_source)
    return None


def install_not_in_instance_dict_guard(source: Source, name: str) -> None:
    """
    Guard that `name` stays absent from the instance __dict__ of the object at
    `source`. Python reads the instance __dict__ before nn.Module.__getattr__
    (or a user __getattr__), so a value resolved from the registries or through
    such a hook is only valid while the dict lacks `name`.
    """
    install_guard(
        source.make_guard(
            functools.partial(GuardBuilder.NOT_PRESENT_IN_GENERIC_DICT, attr=name)
        )
    )


def install_guard(
    *guards: Guard, skip: int = 0, recompile_hint: str | None = None
) -> None:
    """
    Add dynamo guards to the current tracing context.

    Args:
        guards: guard(s) to add
        skip: number of stack frames to ignore for debug stack trace
        recompile_hint: explanation to display when this guard fails
    """
    from torch._guards import TracingContext

    guards_context = TracingContext.get().guards_context
    if guards_context.skip_install:
        return

    collect_debug_stack = guards_log.isEnabledFor(
        logging.DEBUG
    ) or verbose_guards_log.isEnabledFor(logging.DEBUG)
    add = guards_context.dynamo_guards.add
    for guard in guards:
        if not isinstance(guard, Guard):
            raise AssertionError(f"Expected Guard, got {type(guard)}")
        if is_from_skip_guard_source(guard.originating_source):
            continue
        if recompile_hint is not None:
            guard.recompile_hint = recompile_hint
        add(guard, collect_debug_stack=collect_debug_stack, skip=skip + 1)


# ---------------------------------------------------------------------------
# Guard check spec dispatch table — built by scanning GuardBuilder methods
# for the guard_check_spec attribute set by the decorators above.
GUARD_VALUE_DISPATCH: dict[str, GuardCheckSpec | object] = {
    name: handler
    for name in dir(GuardBuilder)
    if (handler := getattr(getattr(GuardBuilder, name), "guard_check_spec", None))
    is not None
}

# Validate that every guard method has an explicit guard_check_spec.
# Guard methods are identified by: uppercase name, callable, and first
# non-self parameter is 'guard'.
MISSING_GUARD_SPECS = [
    _name
    for _name in dir(GuardBuilder)
    if _name[0].isupper()
    and not _name.startswith("_")
    and callable(_method := getattr(GuardBuilder, _name, None))
    and len(_params := list(inspect.signature(_method).parameters)) >= 2
    and _params[1] == "guard"
    and not hasattr(_method, "guard_check_spec")
]
if MISSING_GUARD_SPECS:
    raise RuntimeError(
        f"GuardBuilder methods missing guard_check_spec decorator: "
        f"{', '.join(MISSING_GUARD_SPECS)}. Use @register_guard_check_spec, "
        f"@skip_guard_check_spec, or @unsupported_guard_check_spec."
    )
