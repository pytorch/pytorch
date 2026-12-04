# mypy: allow-untyped-defs
"""Experimental regional AOTInductor marking and discovery API."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import math
import struct
import typing
from enum import Enum
from typing import Any, NoReturn, overload, TYPE_CHECKING, TypeVar

import torch
import torch.nn as nn
import torch.utils._pytree as pytree
from torch._inductor.utils import GPU_ALIGN_BYTES, is_gpu, tensor_is_aligned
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
        captured_calls: ``(args, kwargs)`` of every captured invocation.
    """

    name: str
    module: nn.Module = dataclasses.field(repr=False)
    config: RegionConfig = dataclasses.field(repr=False)
    aliases: list[str] = dataclasses.field(default_factory=list)
    status: RegionStatus | None = RegionStatus.NOT_REACHED
    failure_stage: RegionFailureStage | None = None
    error: Exception | None = dataclasses.field(default=None, repr=False)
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
    is compiled from the first call. Each later call must match it: the same
    pytree structure (dict key order included; keyword arguments named in
    ``forward`` are compared by name), the same tensors repeated at the same
    positions, equal non-tensor values of the same exact type (floats compared
    bit for bit), and for each tensor the same dtype, device, rank, stride
    layout and ``requires_grad``. Sizes must be equal unless the region's
    ``RegionConfig.dynamic_shapes`` makes the dimension dynamic, in which case
    every call, the first included, must satisfy its bounds, shared names and
    derived relations. On GPU, a later call must be 16-byte aligned if the
    first is. A region that breaks this falls back (``status`` FALLBACK,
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
def _contract_kwargs(module: nn.Module, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Order kwargs named in ``forward`` by name; keep ``**kwargs`` in call order."""
    parameters = inspect.signature(module.forward).parameters
    explicit_names = {
        name
        for name, parameter in parameters.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    ordered = {name: kwargs[name] for name in sorted(kwargs) if name in explicit_names}
    ordered.update(
        (name, value) for name, value in kwargs.items() if name not in explicit_names
    )
    return ordered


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


def _dynamic_dim_items(spec) -> list[tuple[int, Any]]:
    if isinstance(spec, dict):
        items = spec.items()
    elif isinstance(spec, (tuple, list)):
        items = enumerate(spec)
    else:
        return []
    return [
        (index, dim)
        for index, dim in items
        if dim is torch.export.Dim.AUTO
        or dim is torch.export.Dim.DYNAMIC
        or type(dim) is int
        or (hasattr(dim, "min") and hasattr(dim, "max"))
    ]


def _positional_user_specs(fn, args, user) -> list[Any]:
    specs = []
    arg_index = 0
    for param in inspect.signature(fn).parameters.values():
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            if arg_index < len(args):
                specs.append(user.get(param.name))
                arg_index += 1
        elif param.kind == param.VAR_POSITIONAL:
            variadic = user.get(param.name)
            variadic_specs = variadic if isinstance(variadic, (tuple, list)) else ()
            for variadic_index in range(len(args) - arg_index):
                specs.append(
                    variadic_specs[variadic_index]
                    if variadic_index < len(variadic_specs)
                    else None
                )
            arg_index = len(args)
    specs.extend([None] * (len(args) - len(specs)))
    return specs


def _keyword_user_specs(fn, args, kwargs, user) -> dict[str, Any]:
    signature = inspect.signature(fn)
    bound = signature.bind_partial(*args, **kwargs)
    non_variadic_names = {
        param.name
        for param in signature.parameters.values()
        if param.kind != param.VAR_KEYWORD
    }
    specs: dict[str, Any] = {}
    for param in signature.parameters.values():
        if param.kind == param.VAR_KEYWORD:
            values = bound.arguments.get(param.name, {})
            variadic = user.get(param.name)
            variadic_specs = (
                variadic
                if isinstance(variadic, dict)
                and all(isinstance(name, str) for name in variadic)
                else {}
            )
            for name in values:
                if name in variadic_specs:
                    specs[name] = variadic_specs[name]
                elif name not in non_variadic_names:
                    specs[name] = user.get(name)
                else:
                    specs[name] = None
        elif param.name in kwargs:
            specs[param.name] = user.get(param.name)
    return {name: specs.get(name) for name in kwargs}


def _mapping_children(value) -> list[tuple[Any, Any]]:
    node_def = pytree.SUPPORTED_NODES[pytree._get_node_type(value)]
    flatten_with_keys = node_def.flatten_with_keys_fn
    if flatten_with_keys is None:
        raise AOTIRegionCaptureError(
            "Registered mapping dynamic-shape specs require key-aware pytree flattening"
        )
    keyed_children, _ = flatten_with_keys(value)
    children = []
    for key_entry, child in keyed_children:
        if not isinstance(key_entry, pytree.MappingKey):
            raise AOTIRegionCaptureError(
                "Registered mapping dynamic-shape specs require mapping keys"
            )
        children.append((key_entry.key, child))
    return children


def _value_dynamic_specs(value, user_spec) -> list[dict[int, Any]]:
    """Dynamic dims of each tensor leaf of ``value`` under its user spec."""
    if user_spec is None:
        return [{} for _ in pytree.tree_leaves(value, is_leaf=_is_input_leaf)]
    if isinstance(value, torch.Tensor):
        return [dict(_dynamic_dim_items(user_spec))]
    if _is_input_leaf(value):
        return [{}]
    if isinstance(value, dict):
        spec = user_spec if isinstance(user_spec, dict) else {}
        return [
            leaf_spec
            for key, child in _mapping_children(value)
            for leaf_spec in _value_dynamic_specs(child, spec.get(key))
        ]
    if type(value) in (tuple, list):
        spec = user_spec if isinstance(user_spec, (tuple, list)) else ()
        return [
            leaf_spec
            for index, child in enumerate(value)
            for leaf_spec in _value_dynamic_specs(
                child, spec[index] if index < len(spec) else None
            )
        ]

    # Other pytree nodes (namedtuples, registered classes): torch.export takes
    # their specs as a list over the node's children.
    node_def = pytree.SUPPORTED_NODES[pytree._get_node_type(value)]
    children, _ = node_def.flatten_fn(value)
    if isinstance(user_spec, (tuple, list)):
        child_specs = list(user_spec)
    else:
        child_specs, child_spec_tree = pytree.tree_flatten(
            user_spec, is_leaf=lambda child: child is not user_spec
        )
        if child_spec_tree.is_leaf():
            child_specs = []
    if len(child_specs) != len(children):
        raise AOTIRegionCaptureError(
            "Custom-pytree dynamic-shape spec does not match its input structure"
        )
    return [
        leaf_spec
        for child, child_spec in zip(children, child_specs, strict=True)
        for leaf_spec in _value_dynamic_specs(child, child_spec)
    ]


def _leaf_dynamic_specs(
    module: nn.Module,
    config: RegionConfig,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> list[dict[int, Any]]:
    user = config.dynamic_shapes
    if user is _UNSET or user is None:
        user = {}
    arg_specs = _positional_user_specs(module.forward, args, user)
    keyword_specs = _keyword_user_specs(module.forward, args, kwargs, user)
    return [
        leaf_spec
        for value, spec in zip(args, arg_specs)
        for leaf_spec in _value_dynamic_specs(value, spec)
    ] + [
        leaf_spec
        for name, value in _contract_kwargs(module, kwargs).items()
        for leaf_spec in _value_dynamic_specs(value, keyword_specs[name])
    ]


class _CallChecker:
    """Checks one captured call against the first; errors name call and input."""

    def __init__(self, region: RegionResult, call_index: int) -> None:
        self.region = region
        self.call_index = call_index
        self.symbolic_values: dict[Any, int] = {}
        self.derived: list[tuple[Any, int, str, int]] = []

    def fail(self, where: str, reason: str) -> NoReturn:
        raise AOTIRegionCaptureError(
            f"Region {self.region.fqn!r} call {self.call_index} input {where}: {reason}"
        )

    def check_bound(self, where: str, dim: int, size: int, dim_spec) -> None:
        minimum = getattr(dim_spec, "min", None)
        maximum = getattr(dim_spec, "max", None)
        if isinstance(minimum, int) and size < minimum:
            self.fail(where, f"dimension {dim} is {size}; minimum is {minimum}")
        if isinstance(maximum, int) and size > maximum:
            self.fail(where, f"dimension {dim} is {size}; maximum is {maximum}")

    def record_symbol(self, where: str, dim: int, size: int, dim_spec) -> None:
        name = getattr(dim_spec, "__name__", None)
        if name is None:
            self.fail(
                where,
                f"dimension {dim} has an unsupported dynamic dimension "
                f"specification {dim_spec!r}",
            )
        previous = self.symbolic_values.get(name)
        if previous is not None and previous != size:
            self.fail(
                where,
                f"dimension {dim} is {size}; shared dynamic dimension {name} "
                f"requires {previous}",
            )
        self.symbolic_values[name] = size
        if hasattr(dim_spec, "root") and hasattr(dim_spec, "fn"):
            self.derived.append((dim_spec, size, where, dim))

    def check_derived(self) -> None:
        # Solve each affine derived dim (root * a + b) for its root first, so
        # a root that is never passed directly still gets bounds and sharing.
        for dim_spec, size, where, dim in self.derived:
            offset = int(dim_spec.fn(0))
            coefficient = int(dim_spec.fn(1)) - offset
            if int(dim_spec.fn(2)) - int(dim_spec.fn(1)) != coefficient:
                self.fail(
                    where,
                    f"dimension {dim} uses unsupported non-affine derived dynamic "
                    f"dimension {dim_spec.__name__}",
                )
            delta = size - offset
            if coefficient <= 0 or delta % coefficient:
                self.fail(
                    where,
                    f"dimension {dim} cannot satisfy derived dynamic dimension "
                    f"{dim_spec.__name__}",
                )
            root_value = delta // coefficient
            self.check_bound(where, dim, root_value, dim_spec.root)
            root_name = getattr(dim_spec.root, "__name__", dim_spec.root)
            previous = self.symbolic_values.get(root_name)
            if previous is not None and previous != root_value:
                self.fail(
                    where,
                    f"dimension {dim} implies root value {root_value}; shared "
                    f"dynamic dimension {root_name} requires {previous}",
                )
            self.symbolic_values[root_name] = root_value
        for dim_spec, size, where, dim in self.derived:
            root_name = getattr(dim_spec.root, "__name__", dim_spec.root)
            root_value = self.symbolic_values.get(root_name)
            if root_value is None or dim_spec.fn(root_value) != size:
                self.fail(
                    where,
                    f"dimension {dim} violates derived dynamic dimension "
                    f"{dim_spec.__name__}",
                )

    def check_tensor(
        self,
        where: str,
        expected: torch.Tensor,
        actual: torch.Tensor,
        dynamic: dict[int, Any],
    ) -> None:
        for attr in ("dtype", "device", "requires_grad"):
            if getattr(expected, attr) != getattr(actual, attr):
                self.fail(
                    where,
                    f"{attr} is {getattr(actual, attr)}; call 1 has "
                    f"{getattr(expected, attr)}",
                )
        if expected.dim() != actual.dim():
            self.fail(where, f"rank is {actual.dim()}; call 1 has {expected.dim()}")
        if _stride_contract(expected) != _stride_contract(
            actual
        ) or _contiguous_stride_specializations(
            expected
        ) != _contiguous_stride_specializations(actual):
            self.fail(
                where,
                f"strides {actual.stride()} do not match the layout of call 1 "
                f"(strides {expected.stride()})",
            )
        if (
            is_gpu(actual.device.type)
            and tensor_is_aligned(expected)
            and not tensor_is_aligned(actual)
        ):
            self.fail(
                where,
                f"is not {GPU_ALIGN_BYTES}-byte aligned, but call 1 is "
                "(the artifact may assume aligned inputs)",
            )
        for dim, (expected_size, actual_size) in enumerate(
            zip(expected.shape, actual.shape)
        ):
            self.check_dim(where, dim, expected_size, actual_size, dynamic.get(dim))

    def check_dim(
        self, where: str, dim: int, expected_size: int, actual_size: int, dim_spec
    ) -> None:
        if dim_spec is None:
            if actual_size != expected_size:
                self.fail(
                    where,
                    f"dimension {dim} is {actual_size}; expected static size "
                    f"{expected_size}",
                )
            return
        if type(dim_spec) is int:
            if actual_size != dim_spec:
                self.fail(
                    where,
                    f"dimension {dim} is {actual_size}; expected configured size "
                    f"{dim_spec}",
                )
            return
        self.check_bound(where, dim, actual_size, dim_spec)
        hint = getattr(getattr(dim_spec, "type", None), "name", None)
        if hint == "STATIC":
            if actual_size != expected_size:
                self.fail(
                    where,
                    f"dimension {dim} is {actual_size}; expected static size "
                    f"{expected_size}",
                )
        elif hint not in ("AUTO", "DYNAMIC"):
            self.record_symbol(where, dim, actual_size, dim_spec)


def _stride_contract(tensor: torch.Tensor) -> str | tuple[int, ...]:
    if tensor.is_contiguous():
        return "contiguous"
    if tensor.dim() == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
        return "channels_last"
    if tensor.dim() == 5 and tensor.is_contiguous(memory_format=torch.channels_last_3d):
        return "channels_last_3d"
    return tuple(tensor.stride())


def _contiguous_stride_specializations(
    tensor: torch.Tensor,
) -> tuple[tuple[int, int], ...]:
    """Strides of size-1 (or empty) dims that differ from the canonical layout.

    ``is_contiguous`` ignores strides of size-1 dims, but export records them.
    """
    if tensor.is_contiguous():
        order = tuple(reversed(range(tensor.dim())))
    elif tensor.dim() == 4 and tensor.is_contiguous(memory_format=torch.channels_last):
        order = (1, 3, 2, 0)
    elif tensor.dim() == 5 and tensor.is_contiguous(
        memory_format=torch.channels_last_3d
    ):
        order = (1, 4, 3, 2, 0)
    else:
        return ()

    canonical = [0] * tensor.dim()
    running = 1
    for dim in order:
        canonical[dim] = running
        running *= max(tensor.shape[dim], 1)
    preserve_all = tensor.numel() == 0
    return tuple(
        (dim, stride)
        for dim, (size, stride, expected) in enumerate(
            zip(tensor.shape, tensor.stride(), canonical, strict=True)
        )
        if (preserve_all or size <= 1) and stride != expected
    )


def _same_constant(expected, actual) -> bool:
    if type(expected) is not type(actual):
        return False
    if type(expected) is float:
        # Bit for bit, so 0.0 and -0.0 differ and a NaN matches itself.
        return struct.pack("!d", expected) == struct.pack("!d", actual)
    return expected == actual


def _tensor_identity_pattern(leaves: list[Any]) -> tuple[int, ...]:
    """For each tensor leaf, the index of the first leaf that is the same tensor."""
    groups: dict[int, int] = {}
    return tuple(
        groups.setdefault(id(leaf), len(groups))
        for leaf in leaves
        if isinstance(leaf, torch.Tensor)
    )


def _validate_captured_calls(region: RegionResult) -> None:
    """Raise ``AOTIRegionCaptureError`` unless every captured call matches the first."""
    first_args, first_kwargs = region.captured_calls[0]
    first_contract_kwargs = _contract_kwargs(region.module, first_kwargs)
    first_pairs = _leaves_with_paths(first_args, first_contract_kwargs)
    first_leaves = [leaf for _, leaf in first_pairs]
    _, first_spec = pytree.tree_flatten(
        (first_args, first_contract_kwargs), is_leaf=_is_input_leaf
    )
    first_identities = _tensor_identity_pattern(first_leaves)
    dynamic_specs = _leaf_dynamic_specs(
        region.module, region.config, first_args, first_kwargs
    )
    for call_index, (args, kwargs) in enumerate(region.captured_calls, 1):
        contract_kwargs = _contract_kwargs(region.module, kwargs)
        checker = _CallChecker(region, call_index)
        leaves, spec = pytree.tree_flatten(
            (args, contract_kwargs), is_leaf=_is_input_leaf
        )
        if spec != first_spec:
            raise AOTIRegionCaptureError(
                f"Region {region.fqn!r} call {call_index} has a different argument "
                "pytree (structure, container types or dict keys) from call 1"
            )
        for (where, expected), actual, dynamic in zip(
            first_pairs, leaves, dynamic_specs, strict=True
        ):
            if isinstance(expected, torch.Tensor) != isinstance(actual, torch.Tensor):
                checker.fail(where, "changes between tensor and non-tensor")
            if isinstance(expected, torch.Tensor):
                checker.check_tensor(where, expected, actual, dynamic)
            elif not _same_constant(expected, actual):
                checker.fail(
                    where,
                    f"is {actual!r}; call 1 has {expected!r} (non-tensor inputs "
                    "are specialized as constants)",
                )
        if _tensor_identity_pattern(leaves) != first_identities:
            raise AOTIRegionCaptureError(
                f"Region {region.fqn!r} call {call_index} has different tensor "
                "identity relationships (which inputs are the same tensor) from "
                "call 1"
            )
        checker.check_derived()
