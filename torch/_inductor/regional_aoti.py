# mypy: allow-untyped-defs
"""Experimental regional AOTInductor marking and discovery API."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import itertools
import math
import typing
from enum import Enum
from typing import Any, NoReturn, overload, TYPE_CHECKING, TypeVar

import torch
import torch.nn as nn
import torch.utils._pytree as pytree
from torch._inductor.utils import GPU_ALIGN_BYTES, is_gpu, tensor_is_aligned
from torch._prims_common import (
    make_channels_last_strides_for,
    make_contiguous_strides_for,
)
from torch.export.dynamic_shapes import _tree_map_with_path
from torch.fx.immutable_collections import immutable_dict, immutable_list
from torch.jit import ScriptModule
from torch.utils._ordered_set import OrderedSet


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


_REGION_CONFIG_ATTR = "_torch_aoti_region_config"

__all__ = [
    "AOTIRegionDiscoveryError",
    "AOTIRegionError",
    "capture_region_inputs",
    "RegionConfig",
    "RegionFailureStage",
    "RegionResult",
    "RegionStatus",
    "mark_region",
]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------
class RegionStatus(str, Enum):
    """Outcome reported for a region; ``failure_stage`` says why it fell back."""

    FALLBACK = "fallback"
    NOT_REACHED = "not_reached"


class RegionFailureStage(str, Enum):
    """Stage at which a region fell back to eager."""

    CAPTURE = "capture"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class AOTIRegionError(RuntimeError):
    """Base class for all regional AOTI errors."""


class AOTIRegionDiscoveryError(AOTIRegionError):
    """Raised when selected regions cannot be represented safely."""


class AOTIRegionCaptureError(AOTIRegionError):
    """Raised when example execution cannot establish one region contract."""


class AOTIRegionExportError(AOTIRegionError):
    """Raised when a region cannot be exported from its captured calls."""


class AOTIRegionCompileError(AOTIRegionError):
    """Raised when AOTInductor fails to compile a region."""


class AOTIRegionLoadError(AOTIRegionError):
    """Raised when a region's compiled package cannot be loaded."""


class AOTIRegionRuntimeError(AOTIRegionError):
    """Raised when a region's compiled package fails during a call."""


# ---------------------------------------------------------------------------
# Config / info dataclasses
# ---------------------------------------------------------------------------
class _UnsetType(Enum):
    UNSET = "unset"

    def __repr__(self) -> str:
        return "_UNSET"


_UNSET = _UnsetType.UNSET


def _convert_containers(value: Any, dict_type: type, list_type: type) -> Any:
    """Copy nested dicts, lists and tuples; leaves (e.g. ``Dim`` objects) stay shared."""
    if isinstance(value, dict):
        return dict_type(
            {
                key: _convert_containers(item, dict_type, list_type)
                for key, item in value.items()
            }
        )
    if isinstance(value, list):
        return list_type(
            _convert_containers(item, dict_type, list_type) for item in value
        )
    if isinstance(value, tuple):
        items = [_convert_containers(item, dict_type, list_type) for item in value]
        return type(value)(*items) if hasattr(value, "_fields") else type(value)(items)
    return value


def _freeze(value: Any) -> Any:
    """Copy nested dicts and lists into ``immutable_dict`` and ``immutable_list``."""
    return _convert_containers(value, immutable_dict, immutable_list)


def _thaw(value: Any) -> Any:
    """Copy a frozen ``RegionConfig`` value back into plain dicts and lists.

    Use it before handing ``dynamic_shapes`` to ``torch.export`` (which matches
    container types against the inputs) or ``inductor_configs`` to
    ``aoti_compile_and_package`` (which writes into the dict it receives).
    """
    return _convert_containers(value, dict, list)


@dataclasses.dataclass(kw_only=True, frozen=True)
class RegionConfig:
    """Artifact-related configuration for one selected region.

    Every field is keyword-only and starts unset. When marks are merged, an
    unset field falls back to the class mark and then to its default; an
    explicit ``None`` is a value and overrides the class mark. Values are
    validated at construction. The config is frozen all the way down: dicts and
    lists in its values are stored as ``immutable_dict`` and ``immutable_list``
    copies (leaves such as ``Dim`` objects stay shared), so neither later
    changes to the caller's dicts nor edits through the config affect it, and
    the config is hashable when its leaves are. ``torch.export`` and
    ``aoti_compile_and_package`` need plain containers, so the compile path
    hands them plain copies made by ``_thaw``.

    Attributes:
        dynamic_shapes: Dynamic-shape specs keyed by ``forward`` argument name,
            as in the dict form of ``torch.export.export(dynamic_shapes=...)``.
            Defaults to ``None``.
        inductor_configs: Inductor config overrides passed to
            ``aoti_compile_and_package``, which resolves the keys when the
            region is compiled; an unknown key fails that region's compile.
            Defaults to ``None``.
        rtol: Relative tolerance for the compiled-versus-eager accuracy check.
            Defaults to ``1e-3``.
        atol: Absolute tolerance for the compiled-versus-eager accuracy check.
            Defaults to ``1e-3``.
    """

    dynamic_shapes: dict[str, Any] | None | _UnsetType = _UNSET
    inductor_configs: dict[str, Any] | None | _UnsetType = _UNSET
    rtol: float | None | _UnsetType = _UNSET
    atol: float | None | _UnsetType = _UNSET

    def __post_init__(self) -> None:
        dynamic_shapes = self.dynamic_shapes
        if dynamic_shapes is not _UNSET and dynamic_shapes is not None:
            if not isinstance(dynamic_shapes, dict) or not all(
                isinstance(key, str) for key in dynamic_shapes
            ):
                raise TypeError(
                    "RegionConfig.dynamic_shapes must be a dict keyed by forward "
                    f"argument name, got {dynamic_shapes!r}"
                )
            object.__setattr__(self, "dynamic_shapes", _freeze(dynamic_shapes))
        inductor_configs = self.inductor_configs
        if inductor_configs is not _UNSET and inductor_configs is not None:
            if not isinstance(inductor_configs, dict) or not all(
                isinstance(key, str) for key in inductor_configs
            ):
                raise TypeError(
                    "RegionConfig.inductor_configs must be a dict keyed by config "
                    f"name, got {inductor_configs!r}"
                )
            object.__setattr__(self, "inductor_configs", _freeze(inductor_configs))
        for name in ("rtol", "atol"):
            value = getattr(self, name)
            if value is _UNSET or value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"RegionConfig.{name} must be a number, got {type(value).__name__}"
                )
            if math.isnan(value) or value < 0:
                raise ValueError(f"RegionConfig.{name} must be >= 0, got {value!r}")


@dataclasses.dataclass
class RegionResult:
    """One marked region and everything recorded about it.

    Attributes:
        name: Path of the module in the model (``""`` for the root).
        module: The marked ``nn.Module`` instance.
        config: Effective ``RegionConfig`` (class mark, instance mark, defaults).
        aliases: Every path at which the same module instance appears.
        status: ``NOT_REACHED`` until capture sees a call, then ``None``;
            ``FALLBACK`` when the captured calls cannot share one artifact.
        failure_stage: Why the region fell back, when ``status`` is ``FALLBACK``.
        error: Exception behind the fallback.
        artifact_path: AOTInductor package compiled for the region.
        captured_calls: ``(args, kwargs)`` of every captured invocation.
    """

    name: str
    module: nn.Module = dataclasses.field(repr=False)
    config: RegionConfig = dataclasses.field(repr=False)
    aliases: list[str] = dataclasses.field(default_factory=list)
    status: RegionStatus | None = RegionStatus.NOT_REACHED
    failure_stage: RegionFailureStage | None = None
    error: Exception | None = dataclasses.field(default=None, repr=False)
    artifact_path: str | None = None
    captured_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = dataclasses.field(
        default_factory=list, repr=False
    )

    @property
    def fqn(self) -> str:
        return self.name or "__root__"

    @property
    def captured_args(self) -> tuple[Any, ...] | None:
        return self.captured_calls[0][0] if self.captured_calls else None

    @property
    def captured_kwargs(self) -> dict[str, Any] | None:
        return self.captured_calls[0][1] if self.captured_calls else None


# ---------------------------------------------------------------------------
# Marking / discovery
# ---------------------------------------------------------------------------
_CONFIG_DEFAULTS = {
    "dynamic_shapes": None,
    "inductor_configs": None,
    "rtol": 1e-3,
    "atol": 1e-3,
}


def _validate_config(config: object) -> RegionConfig:
    if config is None:
        return RegionConfig()
    if not isinstance(config, RegionConfig):
        raise TypeError(f"config must be RegionConfig, got {type(config)!r}")
    return config


_Marked = TypeVar("_Marked", bound="nn.Module | type[nn.Module]")


def _reject_script_module(cls: type) -> None:
    if issubclass(cls, ScriptModule):
        raise TypeError(
            f"mark_region does not support TorchScript modules, got {cls.__name__}; "
            "torch.export cannot export them, so mark the eager module instead"
        )


def _class_forward(cls: type) -> Any:
    """The raw ``forward`` entry in ``cls``'s MRO, without running descriptors."""
    return inspect.getattr_static(cls, "forward", None)


@overload
def mark_region(
    module: _Marked, /, *, config: RegionConfig | None = None
) -> _Marked: ...


@overload
def mark_region(
    *, config: RegionConfig | None = None
) -> Callable[[_Marked], _Marked]: ...


def mark_region(module: Any = _UNSET, /, *, config: RegionConfig | None = None) -> Any:
    """Mark an ``nn.Module`` instance or an ``nn.Module`` class as a region.

    Call it directly, ``mark_region(module_or_class, config=...)``, or use it
    as a class decorator, bare (``@mark_region``) or with arguments
    (``@mark_region(config=...)``).

    Args:
        module: The ``nn.Module`` instance or subclass to mark.
        config: Settings for the region. Unset fields fall back to the class
            mark, then to the ``RegionConfig`` defaults.

    Returns:
        The marked instance or class, or a decorator when ``module`` is
        omitted.

    Marking the same instance or class again replaces its earlier config. An
    instance mark affects only that instance. A class mark is process-wide: it
    applies to every existing and future instance and cannot be removed, so
    ``mark_region(nn.Linear)`` makes every ``nn.Linear`` a region.

    A class mark applies to every class whose ``forward`` is the marked
    class's ``forward``: the class itself, subclasses that inherit that
    ``forward``, and the classes swapped in by ``fully_shard``, ``replicate``
    and parametrizations. Marks on such classes merge field by field, nearest
    class first. A subclass that defines its own ``forward`` (even one that
    only calls ``super().forward()``) is a region only if it is marked, and a
    mark on a mixin that does not supply the resolved ``forward`` never
    applies, whatever the base order. Marking a class without a ``forward``
    raises, and so does marking an instance whose class has no ``forward``
    (such as ``nn.ModuleList``; mark its elements instead). TorchScript modules,
    scripted or traced, cannot be marked either, because ``torch.export``
    cannot export them.

    A marked module nested inside another marked module is not a separate
    region: the outermost mark wins, so marking the root makes the whole model
    one region.

    An instance mark is stored on the instance, so it travels with the module
    through ``copy.deepcopy`` and pickling. A module whose mark holds a derived
    dim such as ``2 * Dim("b")`` therefore cannot be pickled, because derived
    dims cannot.
    """
    config = _validate_config(config)

    def decorate(obj: _Marked) -> _Marked:
        if isinstance(obj, type):
            if not issubclass(obj, nn.Module):
                raise TypeError("mark_region can decorate only nn.Module classes")
            _reject_script_module(obj)
            if _class_forward(obj) is nn.Module.forward:
                raise TypeError(
                    f"mark_region needs a module with a forward, got {obj.__name__}"
                )
            setattr(obj, _REGION_CONFIG_ATTR, config)
            return obj
        if not isinstance(obj, nn.Module):
            raise TypeError(f"mark_region expects an nn.Module, got {type(obj)!r}")
        instance: nn.Module = obj
        cls = type(instance)
        _reject_script_module(cls)
        if (
            "forward" not in instance.__dict__
            and _class_forward(cls) is nn.Module.forward
        ):
            raise TypeError(
                f"mark_region needs a module with a forward, got {cls.__name__}"
            )
        # Instance marks bypass nn.Module.__setattr__ and never touch the class.
        obj.__dict__[_REGION_CONFIG_ATTR] = config
        return obj

    return decorate if module is _UNSET else decorate(module)


def _first_set_values(*configs: RegionConfig | None) -> dict[str, Any]:
    """Per field, the first value that is set across ``configs``, else unset."""
    values = {}
    for field in dataclasses.fields(RegionConfig):
        values[field.name] = next(
            (
                getattr(config, field.name)
                for config in configs
                if config is not None and getattr(config, field.name) is not _UNSET
            ),
            _UNSET,
        )
    return values


def _merge_configs(
    class_config: RegionConfig | None, instance_config: RegionConfig | None
) -> RegionConfig:
    values = _first_set_values(instance_config, class_config)
    for name, value in values.items():
        if value is _UNSET:
            values[name] = _CONFIG_DEFAULTS[name]
    return RegionConfig(**values)


def _class_region_config(cls: type) -> RegionConfig | None:
    """Class marks that apply to instances of ``cls``, merged nearest first.

    A mark applies when the marked class resolves to the same ``forward`` as
    ``cls``. Class swaps by ``fully_shard``, ``replicate`` and parametrizations
    add no ``forward``, so the original class's mark still applies.
    """
    marked: list[tuple[type, RegionConfig]] = []
    for klass in cls.__mro__:
        config = klass.__dict__.get(_REGION_CONFIG_ATTR)
        if isinstance(config, RegionConfig):
            marked.append((klass, config))
    if not marked:
        return None
    forward = _class_forward(cls)
    configs = [config for klass, config in marked if _class_forward(klass) is forward]
    if not configs:
        return None
    return RegionConfig(**_first_set_values(*configs))


def _get_region_config(module: nn.Module) -> RegionConfig | None:
    instance_config = module.__dict__.get(_REGION_CONFIG_ATTR)
    class_config = _class_region_config(type(module))
    if not isinstance(instance_config, RegionConfig):
        instance_config = None
    if instance_config is None and class_config is None:
        return None
    return _merge_configs(class_config, instance_config)


def _module_graph(
    model: nn.Module,
) -> tuple[
    dict[int, nn.Module],
    dict[int, list[tuple[str, nn.Module]]],
    dict[int, RegionConfig],
]:
    """Every module reachable from ``model``, its children, and the marked ones.

    Each module is visited once, so shared submodules and cycles are handled
    as ``named_modules()`` handles them.
    """
    modules: dict[int, nn.Module] = {}
    children: dict[int, list[tuple[str, nn.Module]]] = {}
    configs: dict[int, RegionConfig] = {}
    stack = [model]
    while stack:
        mod = stack.pop()
        if id(mod) in modules:
            continue
        modules[id(mod)] = mod
        children[id(mod)] = [
            (name, child) for name, child in mod._modules.items() if child is not None
        ]
        cfg = _get_region_config(mod)
        if cfg is not None:
            configs[id(mod)] = cfg
        stack.extend(child for _, child in reversed(children[id(mod)]))
    return modules, children, configs


def _nested_in_other_region(
    children: dict[int, list[tuple[str, nn.Module]]],
    configs: dict[int, RegionConfig],
) -> OrderedSet[int]:
    """Marked modules reachable from a marked module other than themselves."""
    # Two distinct containing regions per module are enough to tell whether one
    # differs from the module itself, and the cap keeps the walk linear.
    owners: dict[int, list[int]] = {}
    stack = [(child, owner) for owner in configs for _, child in children[owner]]
    while stack:
        mod, owner = stack.pop()
        seen = owners.setdefault(id(mod), [])
        if owner in seen or len(seen) == 2:
            continue
        seen.append(owner)
        stack.extend((child, owner) for _, child in children[id(mod)])
    return OrderedSet(
        marked
        for marked in configs
        if any(owner != marked for owner in owners.get(marked, ()))
    )


def _top_level_paths(
    model: nn.Module,
    children: dict[int, list[tuple[str, nn.Module]]],
    configs: dict[int, RegionConfig],
) -> dict[int, list[str]]:
    """Paths from ``model`` to each marked module that pass no other marked module.

    Only modules with a marked descendant are entered, so the walk costs the
    number of these paths rather than the number of paths in the whole model.
    """
    parents: dict[int, list[int]] = {}
    for parent, kids in children.items():
        for _, child in kids:
            parents.setdefault(id(child), []).append(parent)
    leads_to_marked = OrderedSet(configs)
    pending = list(configs)
    while pending:
        for parent in parents.get(pending.pop(), ()):
            if parent not in leads_to_marked:
                leads_to_marked.add(parent)
                pending.append(parent)

    paths: dict[int, list[str]] = {}
    stack: list[tuple[str, nn.Module, tuple[int, ...]]] = [("", model, ())]
    while stack:
        name, mod, on_path = stack.pop()
        if id(mod) in configs:
            paths.setdefault(id(mod), []).append(name)
            continue
        on_path = (*on_path, id(mod))
        stack.extend(
            (f"{name}.{child_name}" if name else child_name, child, on_path)
            for child_name, child in reversed(children[id(mod)])
            if id(child) in leads_to_marked and id(child) not in on_path
        )
    return paths


def _find_marked_regions(model: nn.Module) -> list[RegionResult]:
    """Return the top-level marked regions of ``model``.

    Nested marked regions are skipped in favor of their marked ancestor. A
    marked module that is both nested in another region and a top-level region
    through an alias is rejected. Sharing between regions is not otherwise
    tracked: a submodule, marked or not, that is reachable from two regions is
    part of both.

    Each module is visited once; beyond that, the walk costs the alias paths of
    the marked modules.
    """
    modules, children, configs = _module_graph(model)
    nested = _nested_in_other_region(children, configs)
    regions: list[RegionResult] = []
    for owner, aliases in _top_level_paths(model, children, configs).items():
        if owner in nested:
            paths = ", ".join(repr(name or "__root__") for name in aliases)
            raise AOTIRegionDiscoveryError(
                "Aliased selected module crosses a selected-region boundary: it is "
                f"a top-level region at {paths} and also nested in another region"
            )
        regions.append(
            RegionResult(
                name=aliases[0],
                module=modules[owner],
                config=configs[owner],
                aliases=aliases,
            )
        )
    return regions


# ---------------------------------------------------------------------------
# Input capture
# ---------------------------------------------------------------------------
_PRIMITIVE_INPUT_TYPES = (
    type(None),
    bool,
    int,
    float,
    str,
    torch.dtype,
    torch.device,
    torch.Size,
)

_MemoryRange = tuple[torch.device, int, int]


def _is_input_leaf(value) -> bool:
    return type(value) is torch.Size or pytree.tree_is_leaf(value)


def _pytree_nodes(tree) -> Iterator[tuple[tuple[Any, ...], Any, bool, Any]]:
    """Yield ``(key_path, value, is_leaf, context)`` for ``tree`` and everything under it.

    ``context`` is the pytree context of a container node and ``None`` for leaves.
    """
    seen: OrderedSet[int] = OrderedSet()
    stack: list[tuple[tuple[Any, ...], Any]] = [((), tree)]
    while stack:
        path, node = stack.pop()
        if _is_input_leaf(node):
            yield path, node, True, None
            continue
        node_def = pytree.SUPPORTED_NODES[pytree._get_node_type(node)]
        children, context = node_def.flatten_fn(node)
        yield path, node, False, context
        if id(node) in seen:
            continue
        seen.add(id(node))
        if node_def.flatten_with_keys_fn is not None:
            keys = [key for key, _ in node_def.flatten_with_keys_fn(node)[0]]
        else:
            keys = [pytree.SequenceKey(i) for i in range(len(children))]
        stack.extend(
            (path + (key,), child)
            for key, child in reversed(list(zip(keys, children, strict=True)))
        )


def _memory_range(t: torch.Tensor) -> _MemoryRange | None:
    """``(device, first byte, end byte)`` spanned by ``t``; ``None`` if it has no data."""
    if t.numel() == 0 or t.device.type == "meta":
        return None
    span = 1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    start = t.data_ptr()
    return (t.device, start, start + span * t.element_size())


def _overlaps(a: _MemoryRange, b: _MemoryRange) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


class _RegionState(typing.NamedTuple):
    container_ids: OrderedSet[int]
    ranges: list[_MemoryRange]
    # Keeps the recorded objects alive so their ids and addresses stay unique.
    objects: list[Any]


def _region_state(module: nn.Module) -> _RegionState:
    """Mutable containers and tensor memory ranges held by ``module``.

    Region state is every parameter and buffer of the module and its
    submodules, plus attribute values reachable as pytrees.
    """
    container_ids: OrderedSet[int] = OrderedSet()
    ranges: list[_MemoryRange] = []
    objects: list[Any] = []
    for m in module.modules():
        state = [*m._parameters.values(), *m._buffers.values()]
        state += [
            value
            for name, value in vars(m).items()
            if name not in ("_parameters", "_buffers", "_modules")
        ]
        for _, value, is_leaf, _ in _pytree_nodes(state):
            if isinstance(value, torch.Tensor):
                try:
                    memory = _memory_range(value)
                except RuntimeError:
                    continue
                if memory is not None:
                    ranges.append(memory)
                    objects.append(value)
            elif not is_leaf and not isinstance(value, tuple):
                container_ids.add(id(value))
                objects.append(value)
    return _RegionState(container_ids, ranges, objects)


def _check_region_inputs(
    module: nn.Module,
    args,
    kwargs,
    state: _RegionState,
) -> None:
    """Raise ``AOTIRegionCaptureError`` unless one call's inputs meet the contract."""
    name = type(module).__name__
    state_ids, state_ranges = state.container_ids, state.ranges
    seen_tensors: list[tuple[_MemoryRange, int, str]] = []

    def fail(where: str, reason: str) -> NoReturn:
        raise AOTIRegionCaptureError(f"Region {name} input {where}: {reason}")

    nodes = [
        (prefix + pytree.keystr(key_path), value, is_leaf, context)
        for prefix, tree in (("args", args), ("kwargs", kwargs))
        for key_path, value, is_leaf, context in _pytree_nodes(tree)
    ]
    for where, value, is_leaf, context in nodes:
        if not is_leaf:
            if not isinstance(value, tuple) and id(value) in state_ids:
                fail(where, "must not be region state")
            if any(
                isinstance(leaf, torch.Tensor) for leaf in pytree.tree_leaves(context)
            ):
                fail(where, "tensors in container keys or metadata are not supported")
            continue
        if type(value) in _PRIMITIVE_INPUT_TYPES:
            continue
        if not isinstance(value, torch.Tensor):
            fail(
                where,
                f"unsupported type {type(value).__qualname__}; inputs must be "
                "pytrees of tensors and primitives (register custom containers "
                "with torch.utils._pytree or torch.export.register_dataclass)",
            )
        if type(value) not in (torch.Tensor, nn.Parameter):
            fail(where, f"tensor subclass {type(value).__name__} is not supported")
        if value.layout != torch.strided or value.is_nested:
            fail(where, "only strided, non-nested tensors are supported")
        if value.is_quantized:
            fail(where, "quantized tensors are not supported")
        if value.is_conj() or value.is_neg():
            fail(where, "conjugate or negative views are not supported")
        try:
            memory = _memory_range(value)
        except RuntimeError:
            fail(where, "tensors without data pointers are not supported")
        if memory is None:
            continue
        if any(_overlaps(memory, other) for other in state_ranges):
            fail(where, "must not overlap memory with region state")
        for other, other_id, other_where in seen_tensors:
            if other_id != id(value) and _overlaps(memory, other):
                fail(
                    where,
                    f"overlaps memory with {other_where}; pass the same tensor "
                    "object or tensors whose memory ranges do not overlap "
                    "(e.g. call .contiguous() on column slices)",
                )
        seen_tensors.append((memory, id(value), where))


def _clone_preserving_layout(x: torch.Tensor) -> torch.Tensor:
    """Copy a strided tensor into its own storage, keeping its size, stride and alignment."""
    # Inductor decides from the example's storage offset whether it may assume
    # an aligned input, so keep the offset modulo the alignment.
    offset = x.storage_offset() % max(1, GPU_ALIGN_BYTES // x.element_size())
    # Strides are never negative, so this many elements covers all of x.
    span = 0
    if x.numel() != 0:
        span = 1 + sum(
            (size - 1) * stride
            for size, stride in zip(x.shape, x.stride(), strict=True)
        )
    buffer = torch.empty(offset + span, dtype=x.dtype, device=x.device)
    if span:
        buffer[offset:].copy_(x.detach().as_strided((span,), (1,), x.storage_offset()))
    return buffer.as_strided(x.size(), x.stride(), offset)


def _snapshot_inputs(tree, clone: bool):
    """Rebuild ``tree`` with each tensor detached (or cloned) once and copied containers."""
    snapshots: dict[int, torch.Tensor] = {}

    def snapshot(x):
        if not isinstance(x, torch.Tensor):
            return x
        if id(x) not in snapshots:
            y = _clone_preserving_layout(x) if clone else x.detach()
            if isinstance(x, nn.Parameter):
                y = nn.Parameter(y, requires_grad=x.requires_grad)
            elif x.requires_grad:
                y.requires_grad_(True)
            snapshots[id(x)] = y
        return snapshots[id(x)]

    leaves, spec = pytree.tree_flatten(tree, is_leaf=_is_input_leaf)
    # Copy the containers in the spec but keep metadata objects (dict keys,
    # types, factories) as they are: keys may hash by identity.
    memo = {
        id(leaf): leaf
        for _, _, is_leaf, context in _pytree_nodes(tree)
        if not is_leaf
        for leaf in pytree.tree_leaves(context)
    }
    try:
        spec = copy.deepcopy(spec, memo)
    except Exception as e:
        raise AOTIRegionCaptureError("Could not copy input container metadata") from e
    return pytree.tree_unflatten([snapshot(leaf) for leaf in leaves], spec)


def capture_region_inputs(
    model: nn.Module,
    regions: list[RegionResult],
    example_inputs,
    example_kwargs=None,
    *,
    clone_inputs: bool = True,
) -> list[RegionResult]:
    """Run one eager forward, capturing (args, kwargs) into each reached region.

    This only observes inputs via forward pre-hooks; the forward runs under
    ``torch.no_grad()``, so code that branches on grad mode may take a
    different path than in training. Inputs are recorded before the region's
    own forward pre-hooks run, so replaying them through the module applies
    those hooks once. Every invocation of a region is recorded. Reached
    regions are left pending (``status is None``); regions that never ran are
    NOT_REACHED.

    All captured calls of a region must be able to share one artifact, which
    is compiled from the first call. Calls are compared as ``forward`` binds
    them: defaults filled in, an argument passed by position or by keyword
    counts the same, and keyword-only arguments may come in any order.
    Arguments collected by ``**kwargs`` keep their call order, which
    ``forward`` can observe, so it must be the same in every call. Each later
    call must have the same pytree structure, the same tensors repeated at
    the same positions, and for each tensor the same dtype, device,
    ``requires_grad``, rank and strides: the canonical strides of the same
    memory format for its sizes (contiguous or channels-last, including the
    strides of size-1 dims), or else exactly the strides of call 1. On GPU it
    must be 16-byte aligned if the first call is. Sizes
    and non-tensor values are left to ``torch.export``'s input guards when the
    region is exported. A region that breaks this falls back (``status`` FALLBACK,
    ``failure_stage`` CAPTURE, ``error`` says which call and input differ)
    without affecting other regions.

    Input contract, checked on every region call (a violation raises
    ``AOTIRegionCaptureError`` naming the input):

    * ``(args, kwargs)`` must be a pytree (``torch.utils._pytree``, including
      registered dataclasses). Leaves must be ``torch.Tensor`` or
      ``nn.Parameter`` objects that are strided (any strides), not nested,
      not quantized and without conjugate or negative bits, or values whose
      exact type is ``None``, ``bool``, ``int``, ``float``, ``str``,
      ``torch.dtype``, ``torch.device`` or ``torch.Size`` (so subclasses
      such as ``IntEnum`` or numpy scalars are rejected). Non-tensor leaves
      are recorded as values; a later compile treats them as constants.
    * Container keys and metadata (the pytree context, such as dict keys or
      a custom node's context) must not contain tensors.
    * Distinct tensor leaves must not overlap in memory. The check compares
      the byte range each tensor spans, so views whose elements interleave,
      such as ``x[::2]`` and ``x[1::2]`` or column slices of one matrix, are
      rejected too; pass ``.contiguous()`` copies instead. Splits along the
      first dimension are accepted. The same tensor object may appear more
      than once and stays one object in the capture.
    * No tensor input may overlap memory with region state, and no mutable
      container input may be region state. Region state is the region's
      parameters and buffers (including submodules) and its attribute values
      reachable as pytrees, read once before the forward runs. Tensors a
      region keeps elsewhere (plain objects, closures, class attributes) are
      not checked.

    Captures are values: containers are rebuilt, so their identity is not
    preserved; dict keys and other container metadata objects are kept as is.

    If the model catches an ``AOTIRegionCaptureError`` itself, the forward
    continues and the region is reported as NOT_REACHED.

    Args:
        example_inputs: positional arguments for ``model``, as a sequence (a
            tensor is iterated, not wrapped).
        example_kwargs: keyword arguments for ``model``.
        clone_inputs: copy each captured tensor into its own storage, keeping
            size and stride (the default). With ``False``, captured tensors
            only detach and share memory with the live inputs, so an in-place
            update to an input, including one made by the region's own
            forward, changes the captured values.
    """
    example_inputs = tuple(example_inputs) if example_inputs is not None else ()
    example_kwargs = dict(example_kwargs) if example_kwargs else {}

    captures: dict[int, list[tuple[tuple[Any, ...], dict[str, Any]]]] = {}
    handles = []

    for r in regions:
        r.captured_calls = []
        r.status = RegionStatus.NOT_REACHED
        r.failure_stage = None
        r.error = None
        r.artifact_path = None

    states = {id(r.module): _region_state(r.module) for r in regions}

    def hook(module, args, kwargs):
        _check_region_inputs(module, args, kwargs, states[id(module)])
        captured_args, captured_kwargs = _snapshot_inputs((args, kwargs), clone_inputs)
        captures.setdefault(id(module), []).append(
            (tuple(captured_args), dict(captured_kwargs))
        )

    hooked_module_ids: OrderedSet[int] = OrderedSet()
    for r in regions:
        module_id = id(r.module)
        if module_id in hooked_module_ids:
            continue
        hooked_module_ids.add(module_id)
        handles.append(
            r.module.register_forward_pre_hook(hook, prepend=True, with_kwargs=True)
        )

    try:
        with torch.no_grad():
            model(*example_inputs, **example_kwargs)
    finally:
        for h in handles:
            h.remove()

    for r in regions:
        if id(r.module) not in captures:
            continue
        r.captured_calls = list(captures[id(r.module)])
        try:
            _validate_captured_calls(r)
        except AOTIRegionCaptureError as error:
            r.error = error
        except Exception as error:
            r.error = AOTIRegionCaptureError(
                f"Region {r.fqn!r} failed input contract validation: {error}"
            )
            r.error.__cause__ = error
        if r.error is None:
            r.status = None
        else:
            r.status = RegionStatus.FALLBACK
            r.failure_stage = RegionFailureStage.CAPTURE
    return regions


# ---------------------------------------------------------------------------
# Input contract across captured calls
# ---------------------------------------------------------------------------
def _bind_call(module: nn.Module, args, kwargs) -> inspect.BoundArguments:
    """Bind one call to ``module.forward``, filling in default values."""
    bound = inspect.signature(module.forward).bind(*args, **kwargs)
    bound.apply_defaults()
    return bound


def _call_inputs(
    module: nn.Module, args, kwargs
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """``(args, kwargs)`` of one call in a canonical form.

    Defaults are filled in, arguments passed by keyword to positional
    parameters move to ``args``, keyword-only arguments are in signature
    order, and arguments collected by ``**kwargs`` keep their call order,
    which ``forward`` can observe. Calls that ``forward`` sees the same way
    get the same form.
    """
    bound = _bind_call(module, args, kwargs)
    return bound.args, bound.kwargs


def _leaves_with_paths(args, kwargs) -> list[tuple[str, Any]]:
    """``(path, leaf)`` pairs of ``(args, kwargs)`` in pytree flatten order."""
    pairs: list[tuple[str, Any]] = []

    def visit(path: str, node) -> None:
        if _is_input_leaf(node):
            pairs.append((path, node))
            return
        node_def = pytree.SUPPORTED_NODES[pytree._get_node_type(node)]
        children, _ = node_def.flatten_fn(node)
        if node_def.flatten_with_keys_fn is not None:
            keys = [key for key, _ in node_def.flatten_with_keys_fn(node)[0]]
        else:
            keys = [pytree.SequenceKey(i) for i in range(len(children))]
        for key, child in zip(keys, children, strict=True):
            # Same text as pytree.keystr, one key at a time.
            visit(path + str(key), child)

    visit("args", args)
    visit("kwargs", kwargs)
    return pairs


def _layout(tensor: torch.Tensor) -> str | tuple[int, ...]:
    """Memory format whose canonical strides ``tensor`` has, or its exact strides.

    Unlike ``is_contiguous``, this compares the strides of size-1 dims too:
    ``forward`` can read them.
    """
    shape, strides = tensor.shape, tuple(tensor.stride())
    if strides == tuple(make_contiguous_strides_for(shape)):
        return "contiguous"
    # pyrefly: ignore [bad-specialization]
    if tensor.dim() == 4 and strides == tuple(make_channels_last_strides_for(shape)):
        return "channels_last"
    # pyrefly: ignore [bad-specialization]
    if tensor.dim() == 5 and strides == tuple(make_channels_last_strides_for(shape)):
        return "channels_last_3d"
    return strides


def _tensor_mismatch(expected: torch.Tensor, actual: torch.Tensor) -> str | None:
    """Why ``actual`` cannot use an artifact compiled for ``expected``, if it can't."""
    for attr in ("dtype", "device", "requires_grad"):
        if getattr(expected, attr) != getattr(actual, attr):
            return (
                f"{attr} is {getattr(actual, attr)}; call 1 has "
                f"{getattr(expected, attr)}"
            )
    if expected.dim() != actual.dim():
        return f"rank is {actual.dim()}; call 1 has {expected.dim()}"
    if _layout(expected) != _layout(actual):
        return (
            f"strides {actual.stride()} do not match the layout of call 1 "
            f"(strides {expected.stride()})"
        )
    if (
        is_gpu(actual.device.type)
        and tensor_is_aligned(expected)
        and not tensor_is_aligned(actual)
    ):
        return (
            f"is not {GPU_ALIGN_BYTES}-byte aligned, but call 1 is "
            "(the artifact may assume aligned inputs)"
        )
    return None


def _tensor_identity_pattern(leaves: list[Any]) -> tuple[int, ...]:
    """For each tensor leaf, the index of the first leaf that is the same tensor."""
    groups: dict[int, int] = {}
    return tuple(
        groups.setdefault(id(leaf), len(groups))
        for leaf in leaves
        if isinstance(leaf, torch.Tensor)
    )


def _validate_captured_calls(region: RegionResult) -> None:
    """Raise ``AOTIRegionCaptureError`` unless every captured call matches the first.

    Calls are compared in the form ``_call_inputs`` gives them. Sizes and
    non-tensor values are not compared: ``torch.export``'s input guards check
    them when the region is exported.
    """

    def fail(call_index: int, reason: str) -> NoReturn:
        raise AOTIRegionCaptureError(
            f"Region {region.fqn!r} call {call_index} {reason}"
        )

    def flatten(args, kwargs):
        args, kwargs = _call_inputs(region.module, args, kwargs)
        _, spec = pytree.tree_flatten((args, kwargs), is_leaf=_is_input_leaf)
        return spec, _leaves_with_paths(args, kwargs)

    def variadic_keywords(args, kwargs) -> list[str]:
        bound = _bind_call(region.module, args, kwargs)
        return [
            name
            for param in bound.signature.parameters.values()
            if param.kind is param.VAR_KEYWORD
            for name in bound.arguments.get(param.name, {})
        ]

    first_spec, first_pairs = flatten(*region.captured_calls[0])
    first_identities = _tensor_identity_pattern([leaf for _, leaf in first_pairs])
    first_keywords = variadic_keywords(*region.captured_calls[0])
    for call_index, (args, kwargs) in enumerate(region.captured_calls[1:], 2):
        keywords = variadic_keywords(args, kwargs)
        if keywords != first_keywords and sorted(keywords) == sorted(first_keywords):
            fail(
                call_index,
                f"passes **kwargs in the order {keywords}, but call 1 passes "
                f"{first_keywords} (forward can observe the order)",
            )
        spec, pairs = flatten(args, kwargs)
        if spec != first_spec:
            fail(call_index, "has a different argument pytree from call 1")
        for (where, expected), (_, actual) in zip(first_pairs, pairs, strict=True):
            if isinstance(expected, torch.Tensor) != isinstance(actual, torch.Tensor):
                fail(
                    call_index, f"input {where}: changes between tensor and non-tensor"
                )
            if isinstance(expected, torch.Tensor):
                reason = _tensor_mismatch(expected, actual)
                if reason is not None:
                    fail(call_index, f"input {where}: {reason}")
        if _tensor_identity_pattern([leaf for _, leaf in pairs]) != first_identities:
            fail(
                call_index,
                "has different tensor identity relationships (which inputs are "
                "the same tensor) from call 1",
            )


# ---------------------------------------------------------------------------
# Export and compile
# ---------------------------------------------------------------------------
class _FunctionalRegion(nn.Module):
    """Run a region with its parameters and buffers passed in as inputs.

    Exporting this instead of the region makes the artifact take the region's
    state at run time rather than embed a copy of it, and apply in-place
    updates of that state to the module's own tensors. The region is held in a
    list so it is not registered as a submodule, whose state export would lift
    again.
    """

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self._region = [module]

    def forward(self, params, buffers, args, kwargs):
        return torch.func.functional_call(
            self._region[0], (params, buffers), tuple(args), dict(kwargs)
        )


def _functional_inputs(module: nn.Module, args, kwargs) -> dict[str, Any]:
    """Keyword inputs of ``_FunctionalRegion`` for one call of ``module``."""
    args, kwargs = _call_inputs(module, args, kwargs)
    return {
        "params": {n: p.detach() for n, p in module.named_parameters()},
        "buffers": {n: b.detach() for n, b in module.named_buffers()},
        "args": args,
        "kwargs": kwargs,
    }


def _functional_dynamic_shapes(
    region: RegionResult, bound: inspect.BoundArguments
) -> dict[str, Any]:
    """Lay ``RegionConfig.dynamic_shapes`` out for ``_FunctionalRegion``.

    The config is keyed by ``forward`` argument name. Region state and inputs
    without a spec are static.
    """

    def static(value):
        # export takes a registered class's spec as a list over its children,
        # and rejects a bare ``None`` for it.
        return _tree_map_with_path(lambda *_: None, value)

    user = dict(_thaw(region.config.dynamic_shapes) or {})
    args_spec: list[Any] = []
    kwargs_spec: dict[str, Any] = {}
    for name, param in inspect.signature(region.module.forward).parameters.items():
        value = bound.arguments[name]
        spec = user.pop(name, None)
        if spec is None:
            spec = static(value)
        if param.kind == param.VAR_POSITIONAL:
            args_spec.extend(spec)
        elif param.kind == param.VAR_KEYWORD:
            kwargs_spec.update(spec)
        elif param.kind == param.KEYWORD_ONLY:
            kwargs_spec[name] = spec
        else:
            args_spec.append(spec)
    if user:
        raise AOTIRegionExportError(
            f"Region {region.fqn!r} has dynamic_shapes for {sorted(user)!r}, "
            "which are not arguments of its forward"
        )
    return {
        "params": dict.fromkeys(n for n, _ in region.module.named_parameters()),
        "buffers": dict.fromkeys(n for n, _ in region.module.named_buffers()),
        "args": tuple(args_spec),
        "kwargs": kwargs_spec,
    }


def _export_region(region: RegionResult) -> torch.export.ExportedProgram:
    """Export a region from its first captured call.

    Every other captured call is then checked against the exported program's
    input guards, which cover sizes (static, or in a dynamic dimension's
    range, with dimensions that share a ``Dim`` equal) and non-tensor values.
    The region is exported in eval mode, the only mode in which its package
    runs; the mode of every submodule is restored afterwards. Raises
    ``AOTIRegionExportError`` if export fails or a captured call breaks a
    guard.
    """
    module = region.module
    first_args, first_kwargs = region.captured_calls[0]
    inputs = _functional_inputs(module, first_args, first_kwargs)
    dynamic_shapes = _functional_dynamic_shapes(
        region, _bind_call(module, first_args, first_kwargs)
    )
    modes = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        ep = torch.export.export(
            _FunctionalRegion(module),
            (),
            inputs,
            dynamic_shapes=dynamic_shapes,
            strict=False,
        )
    except Exception as e:
        raise AOTIRegionExportError(
            f"Region {region.fqn!r} failed to export: {e}"
        ) from e
    finally:
        for m, training in modes:
            m.training = training

    for call_index, call in enumerate(region.captured_calls[1:], 2):
        inputs = _functional_inputs(module, *call)
        try:
            if pytree.tree_structure(((), inputs)) != ep.call_spec.in_spec:
                raise ValueError("the argument pytree differs from call 1")
            ep._get_flat_args_with_check((), inputs)
        except Exception as e:
            raise AOTIRegionExportError(
                f"Region {region.fqn!r} call {call_index} does not satisfy the "
                f"exported program's input guards: {e}"
            ) from e
    return ep


def _compile_region(
    region: RegionResult, ep: torch.export.ExportedProgram, package_path: str
) -> str:
    """AOTI-compile ``ep`` into ``package_path`` and record it as the region's artifact."""
    try:
        path = torch._inductor.aoti_compile_and_package(
            ep,
            package_path=package_path,
            inductor_configs=_thaw(region.config.inductor_configs),
        )
    except Exception as e:
        raise AOTIRegionCompileError(
            f"Region {region.fqn!r} failed to compile: {e}"
        ) from e
    region.artifact_path = path
    return path


# ---------------------------------------------------------------------------
# Compiled regions
# ---------------------------------------------------------------------------
class _AOTIPackage:
    """A loaded AOTInductor package; copies of a compiled module share it."""

    def __init__(self, path: str, fqn: str) -> None:
        try:
            self.runner = torch._inductor.aoti_load_package(path)
        except Exception as e:
            raise AOTIRegionLoadError(
                f"Region {fqn!r} failed to load {path!r}: {e}"
            ) from e
        self.in_spec = pytree.treespec_loads(self.runner.loader.get_call_spec()[0])
        self.path = path
        self.fqn = fqn

    def __deepcopy__(self, memo) -> _AOTIPackage:
        return self


class _CompiledRegion(nn.Module):
    """Base that ``_install_package`` mixes into a region's class."""

    _aoti_package: _AOTIPackage

    def __call__(self, *args, **kwargs):
        if self.training or _needs_autograd(self, args, kwargs):
            return super().__call__(*args, **kwargs)
        inputs = _functional_inputs(self, args, kwargs)
        package = self._aoti_package
        if pytree.tree_structure(((), inputs)) != package.in_spec:
            # The package maps inputs by position, not by name.
            return super().__call__(*args, **kwargs)
        try:
            return package.runner(**inputs)
        except Exception as e:
            raise AOTIRegionRuntimeError(
                f"Region {package.fqn!r} failed in its compiled package: {e}"
            ) from e

    def __getstate__(self):
        raise RuntimeError(
            "A module running a compiled region package cannot be pickled; "
            "save its state_dict() instead"
        )


def _needs_autograd(module: nn.Module, args, kwargs) -> bool:
    """Whether a call must record autograd, which the package does not do."""
    if not torch.is_grad_enabled():
        return False
    inputs = pytree.tree_leaves((args, kwargs))
    return any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in itertools.chain(module.parameters(), inputs)
    )


def _deepcopy_module(self, memo):
    # The default deepcopy goes through __getstate__, which _CompiledRegion
    # rejects to block pickling.
    replica = self.__new__(type(self))
    memo[id(self)] = replica
    replica.__dict__ = copy.deepcopy(self.__dict__, memo)
    return replica


def _install_package(module: nn.Module, package_path: str, *, name: str = "") -> None:
    """Make calls of ``module`` run its compiled package.

    As ``torch.nn.utils.parametrize`` does, ``module``'s class becomes a
    subclass of it and ``_CompiledRegion``. The module keeps its place in the
    model, its parameter and buffer names, its ``state_dict`` and its
    ``isinstance`` checks, and every path at which it appears runs the
    package. ``_remove_package`` undoes this.

    A call runs the package when the module is in eval mode and does not need
    autograd: grad mode is off, or no parameter or tensor input requires
    grad, and its argument pytree is the one the package was exported with
    (for example, ``**kwargs`` in the same order). Other calls run the module
    eagerly. The package was exported
    through the module's ``__call__``, so it includes the forward hooks the
    module had then; package calls do not run hooks again, including hooks
    registered later. Inputs must match what the region was compiled for.
    They are not checked unless the process runs with
    ``AOTI_RUNTIME_CHECK_INPUTS=1``, which makes the package check each
    tensor's dtype and sizes (including dynamic-dimension bounds). A compiled
    module can be copied with ``copy.deepcopy`` (the copy shares the package)
    but not pickled.

    Raises ``AOTIRegionLoadError``, leaving ``module`` unchanged, if the
    package cannot be loaded.
    """
    package = _AOTIPackage(package_path, name or "__root__")
    cls = type(module)
    if not issubclass(cls, _CompiledRegion):
        attrs = (
            {} if hasattr(cls, "__deepcopy__") else {"__deepcopy__": _deepcopy_module}
        )
        module.__class__ = type(
            f"Compiled{cls.__name__}", (_CompiledRegion, cls), attrs
        )
    object.__setattr__(module, "_aoti_package", package)


def _remove_package(module: nn.Module) -> None:
    """Undo ``_install_package``, so calls of ``module`` run it eagerly again."""
    cls = type(module)
    if not issubclass(cls, _CompiledRegion):
        raise ValueError(f"{cls.__name__} is not running a compiled package")
    del module._aoti_package
    module.__class__ = cls.__bases__[1]
