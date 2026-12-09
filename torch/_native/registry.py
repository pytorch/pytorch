import logging
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import cache
from typing import Any, ParamSpec, TypeVar

import torch.library


__all__ = [
    "UserOrderingFn",
    "register_op_override",
    "reorder_graphs_from_user_function",
    "reenable_op_overrides",
    "deregister_op_overrides",
    "get_dsl_operations",
    "native_decomp_table",
]

log = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

_OpCondFn = Callable[P, bool]
_OpImplFn = Callable[P, R]
_OpRuntimeInitFn = Callable[[], bool]


def _unconditional_is_masked() -> bool:
    """Whether unconditional overrides are currently masked.

    The flag itself lives on the C++ Context, where the generated AOT gates read it,
    so overrides and AOT kernels cannot disagree about whether the exemption is
    lifted. A getter, so a caller can read it before mutating anything and restore it
    even if a later step of its setup raises. Flipped only by
    torch._native._unconditional_masked(), for reference computations.
    """
    return torch._C._get_native_aot_unconditional_masked()


def _set_mask_unconditional(masked: bool) -> bool:
    """Set the mask and rebuild every router, returning the previous value, which the
    caller must restore.

    The rebuild is required because check_enabled runs at graph registration, not per
    call: flipping the flag alone leaves the installed routers untouched."""
    previous = _unconditional_is_masked()
    torch._C._set_native_aot_unconditional_masked(masked)
    for (lib_symbol, op_symbol, dispatch_key), graph in _graphs.items():
        _cleanup_and_reregister_graph(
            lib_symbol, op_symbol, dispatch_key, graph, filter_state=_filter_state
        )
    return previous


@dataclass
class _OverrideNode:
    """Track function override data."""

    dsl_name: str
    lib_symbol: str
    op_symbol: str
    dispatch_key: str
    cond_fn: _OpCondFn
    impl_fn: _OpImplFn
    # Identifier of the opaque `_native::<node_id>` op that carries this
    # override's impl. Assigned once at registration time and never reused --
    # reorder / deregister / reenable do not change it, so the cached
    # `_defined_native_ops` entry remains valid.
    node_id: str
    unconditional_override: bool = False
    active: bool = True
    try_initialize_runtime: _OpRuntimeInitFn | None = None
    dtypes: frozenset[torch.dtype] | None = None


# (op_symbol, dispatch_key, graph) -> graph. The namespace is deliberately not
# an argument: adding one would break every existing user ordering function.
# Read `node.lib_symbol` when a graph has to be distinguished by namespace.
UserOrderingFn = Callable[[str, str, list[_OverrideNode]], list[_OverrideNode]]


@dataclass
class _FilterState:
    """Manages filtering state for override nodes."""

    _dsl_names: set[str] = field(default_factory=set)
    _op_symbols: set[str] = field(default_factory=set)
    _dispatch_keys: set[str] = field(default_factory=set)

    def check_enabled(self, node: _OverrideNode) -> bool:
        """
        Check if a node is enabled based on current filter state.

        Args:
            node: The override node to check

        Returns:
            bool: True if the node should be enabled, False if filtered out

        An unconditional override is exempt from every filter: its impl is
        the op's implementation, not an accelerated route to the same
        answer, so disabling by DSL name / op / dispatch key must not
        silently change what the op computes. The private mask read by
        _unconditional_is_masked() is the sole exception, and exists only so
        tests can obtain stock aten reference values.
        """
        if node.unconditional_override and not _unconditional_is_masked():
            return True

        if node.dsl_name in self._dsl_names:
            return False

        if node.op_symbol in self._op_symbols:
            return False

        if node.dispatch_key in self._dispatch_keys:
            return False

        return True

    def update(
        self,
        dsl_names: str | Iterable[str] | None,
        op_symbols: str | Iterable[str] | None,
        dispatch_keys: str | Iterable[str] | None,
        remove_keys: bool = False,
    ) -> None:
        """
        Update filter sets as (current | new) or (current ~ new).

        Args:
            dsl_names: DSL names to add/remove from filter
            op_symbols: Operation symbols to add/remove from filter
            dispatch_keys: Dispatch keys to add/remove from filter
            remove_keys: If True, remove keys from filter; if False, add them

        Note:
            Uses set.discard as it doesn't raise an exception if the element
            wasn't in the set to begin with.
        """
        if remove_keys:
            self._dsl_names -= set(_resolve_iterable(dsl_names))
            self._op_symbols -= set(_resolve_iterable(op_symbols))
            self._dispatch_keys -= set(_resolve_iterable(dispatch_keys))
        else:
            self._dsl_names |= set(_resolve_iterable(dsl_names))
            self._op_symbols |= set(_resolve_iterable(op_symbols))
            self._dispatch_keys |= set(_resolve_iterable(dispatch_keys))

    def build_disable_key_set(self) -> set[tuple[str, str, str]]:
        """
        Build a set of dictionary keys based on the current filter state.

        Returns:
            set[tuple[str, str, str]]: (lib_symbol, op_symbol, dispatch_key)
        """
        return _build_key_set(
            self._dsl_names,
            self._op_symbols,
            self._dispatch_keys,
        )

    def __str__(self) -> str:
        """Return string representation of filter state."""
        s = ""
        s += "Filter State:\n"
        s += "  === DSL: ===\n"
        for i, dsl in enumerate(self._dsl_names):
            s += f"    {i}: {dsl}\n"
        s += "  === OP SYMBOL: ===\n"
        for i, op in enumerate(self._op_symbols):
            s += f"    {i}: {op}\n"
        s += "  === DISPATCH KEYS: ===\n"
        for i, key in enumerate(self._dispatch_keys):
            s += f"    {i}: {key}\n"

        return s


# Store the global override filtering state
_filter_state: _FilterState = _FilterState()

# Store torch.library.Library instances
_libs: dict[tuple[str, str], torch.library.Library] = {}

# Decomposition-style routers for the compile / export path, keyed by the
# overridden op's OpOverload and dispatch key. Built in `_register_overrides_from_graph`
# alongside the eager `Library.impl` routers.
#
# This dict is *not* written into any global compile/export decomp table (in
# particular, not into torch._inductor.decomposition.decompositions). Users
# opt into the overrides explicitly by passing `native_decomp_table()` to
# `ExportedProgram.run_decompositions(...)`, or by threading it through
# Dynamo/Inductor config for `torch.compile`. Reasons:
#
#   1. torch._inductor.decomposition.decompositions is an Inductor internal
#      with no stability guarantee; writing to it couples us to Inductor's
#      refactors.
#   2. Global writes would affect *every* consumer of that table (tests,
#      third-party backends, etc.), with no scoping.
#   3. Import-time writes would force `import torch._native` to also pull in
#      inductor → dynamo → triton, breaking
#      `test_no_dsl_imports_after_import_torch`.
#
# Keeping the table registry-local means `import torch._native` stays cheap
# and consumers control exactly when and where overrides take effect.
_native_decomp_overrides: dict[tuple[object, str], Callable] = {}


class _DispatchKeyRouter:
    """Select a compile router without losing another backend's registration."""

    def __init__(self, routers: dict[str, Callable]) -> None:
        self.routers: dict[torch._C.DispatchKey, Callable] = {
            getattr(torch._C.DispatchKey, key): router
            for key, router in routers.items()
        }
        self.keys: torch._C.DispatchKeySet = torch._C._dispatch_keyset_full_after(
            torch._C.DispatchKey.BackendSelect
        ).remove(torch._C.DispatchKey.PythonDispatcher)
        for key in self.routers:
            self.keys = self.keys.add(key)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        keys = torch._C.DispatchKeySet(torch._C.DispatchKey.Undefined)
        has_tensors = False

        def include(value: Any) -> None:
            nonlocal keys, has_tensors
            if isinstance(value, torch.Tensor):
                keys = keys | torch._C._dispatch_keys(value)
                has_tensors = True
            elif isinstance(value, (tuple, list)):
                for item in value:
                    include(item)
            elif isinstance(value, dict):
                for item in value.values():
                    include(item)

        include(args)
        include(kwargs)
        if has_tensors:
            keys = keys | torch._C._dispatch_tls_local_include_set()
            keys = keys - torch._C._dispatch_tls_local_exclude_set()
            key = (keys & self.keys).highestPriorityTypeId()
            router = self.routers.get(key)
            return NotImplemented if router is None else router(*args, **kwargs)
        for key in sorted(self.routers, key=lambda key: key.value, reverse=True):
            result = self.routers[key](*args, **kwargs)
            if result is not NotImplemented:
                return result
        return NotImplemented


# Re-entrancy guard for the Dynamo shortcut in `eager_router` (see the
# comment at its use site). Thread-local because compile sessions on one
# thread must not mask the shortcut on another.
_router_active = threading.local()


def _has_cow_tensor(*args: Any, **kwargs: Any) -> bool:
    def is_cow_tensor(arg: Any) -> bool:
        if isinstance(arg, torch.Tensor):
            return torch._C._is_cow_tensor(arg)  # pyrefly: ignore[missing-attribute]
        if isinstance(arg, (list, tuple)):
            return any(is_cow_tensor(item) for item in arg)
        if isinstance(arg, dict):
            return any(is_cow_tensor(item) for item in arg.values())
        return False

    return any(is_cow_tensor(arg) for arg in args) or any(
        is_cow_tensor(arg) for arg in kwargs.values()
    )


# store graph structures, keyed on (lib_symbol, op_symbol, dispatch_key). The
# namespace is part of the key because the same op name can exist in more than
# one library (e.g. `aten::foo` and `torch_nn::foo` are unrelated ops).
_GraphsType = dict[tuple[str, str, str], list[_OverrideNode]]
_graphs: _GraphsType = {}

_MappingType = dict[str, list[tuple[str, str, str]]]

# map a {dsl, op, dispatch_key} to keys to all graphs that contain it
_dsl_name_to_lib_graph: _MappingType = {}
_dispatch_key_to_lib_graph: _MappingType = {}
_op_symbol_to_lib_graph: _MappingType = {}

# Monotonic counter used to mint stable, unique `_native::<id>` op names.
# Must never decrease across the process, since `_defined_native_ops`
# pins a fake kernel for each minted id.
_node_id_counter: int = 0

# Dispatch keys where installing an override would break the registry's
# assumptions. The eager router is wired at a backend key so the overridden
# op's higher-priority Autograd/Autocast kernels handle those layers, and the
# fake kernel for `_native::<id>` redispatches to that op's meta -- if
# the override lived at Meta or CompositeImplicitAutograd, that
# redispatch would loop back into the router.
_DISALLOWED_DISPATCH_KEYS: frozenset[str] = frozenset(
    {"Meta", "CompositeImplicitAutograd", "CompositeExplicitAutograd"}
)

# Namespaces the registry may install overrides on. Opt-in per namespace rather
# than open-ended, so every extension is a deliberate and tested change. An
# entry needs ops that carry a capturable backend kernel to fall back to
# (`static_runtime`, for one, has none), and namespaces that only hold metadata
# or plumbing (`profiler`, `streams`, `mempool`, `export`) have nothing a kernel
# could accelerate.
#
# `_native` must never appear here: it holds the opaque `_native::<node_id>` ops
# that carry the override impls, so a router installed there would route into
# itself.
_ALLOWED_LIB_SYMBOLS: frozenset[str] = frozenset({"aten", "torch_nn"})


def _build_key_set(
    dsl_names: str | Iterable[str] | None,
    op_symbols: str | Iterable[str] | None,
    dispatch_keys: str | Iterable[str] | None,
) -> set[tuple[str, str, str]]:
    """
    Build a set of dictionary keys based on filter criteria.

    Args:
        dsl_names: DSL names to include in key set
        op_symbols: Operation symbols to include in key set
        dispatch_keys: Dispatch keys to include in key set

    Returns:
        set[tuple[str, str, str]]: (lib_symbol, op_symbol, dispatch_key)
    """
    key_set: set[tuple[str, str, str]] = set()

    def _append_to_set(
        entries: str | Iterable[str] | None, graph_lib_dict: _MappingType
    ) -> None:
        """Helper to add matching keys from graph_lib_dict to key_set."""
        resolved_entries = _resolve_iterable(entries)

        for entry in resolved_entries:
            if entry in graph_lib_dict:
                for key in graph_lib_dict[entry]:
                    key_set.add(key)

    _append_to_set(dsl_names, _dsl_name_to_lib_graph)
    _append_to_set(op_symbols, _op_symbol_to_lib_graph)
    _append_to_set(dispatch_keys, _dispatch_key_to_lib_graph)

    return key_set


def _print_override_graphs(*, print_inactive: bool = False) -> None:
    """
    Print all override graphs for debugging purposes.

    Args:
        print_inactive: Whether to print inactive nodes
    """
    for (lib, op, key), node_list in _graphs.items():
        print(f"{lib=}, {op=}, {key=}")

        for i, node in enumerate(node_list):
            if node.active or print_inactive:
                s: str = f"    {i}: {node.dsl_name=}, {node.unconditional_override=}"
                if print_inactive:
                    s += f" {node.active=}"

                print(s)


# One DEF/FRAGMENT library per namespace -- only one is allowed per process.
_def_libs: dict[str, torch.library.Library] = {}
# Ops that have already been `define`d on the _native namespace.
_defined_native_ops: set[str] = set()
# IMPL libraries on the overridden namespace, keyed by
# (lib_symbol, op_symbol, dispatch_key).
# One library per op/key pair so we can call `_destroy()` on it to tear down
# just that one override without affecting other ops at the same dispatch
# key. Torch's Library has no per-kernel removal API -- `_destroy` on the
# library is the only teardown mechanism.
_override_libs: dict[tuple[str, str, str], torch.library.Library] = {}


def _get_def_library(namespace: str) -> torch.library.Library:
    if namespace not in _def_libs:
        _def_libs[namespace] = torch.library.Library(namespace, "FRAGMENT")
    return _def_libs[namespace]


def _get_or_create_library(dispatch_key: str) -> torch.library.Library:
    """
    Get or create the _native IMPL library for a given dispatch key.

    One library per dispatch key is shared across all overridden ops.
    """
    global _libs

    key = ("_native", dispatch_key)
    if key not in _libs:
        _libs[key] = torch.library.Library("_native", "IMPL", dispatch_key)

    return _libs[key]


def _install_override(
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    kernel: Callable,
    fallback: "torch._C._SafeKernelFunction",
    dtypes: frozenset[torch.dtype] | None,
) -> None:
    """
    Install (or replace) a kernel at (lib_symbol, op_symbol, dispatch_key).

    Creates a fresh Library per (lib, op, key) so we can tear down just this
    one override via `_destroy_override` without affecting any other
    override at the same dispatch key. With `dtypes`, calls without a Tensor
    argument of those dtypes run `fallback` in C++ and never enter `kernel`.
    """
    key = (lib_symbol, op_symbol, dispatch_key)
    # Destroy any existing library so its kernel is fully removed before
    # we install the new one. `_destroy` calls into the dispatcher to
    # unregister all kernels on the library.
    existing = _override_libs.pop(key, None)
    if existing is not None:
        existing._destroy()

    lib = torch.library.Library(lib_symbol, "IMPL", dispatch_key)
    if dtypes is None:
        lib.impl(op_symbol, kernel, dispatch_key, with_keyset=True)
    else:
        lib._impl_with_dtype_gate(op_symbol, kernel, dispatch_key, fallback, dtypes)
    _override_libs[key] = lib


def _destroy_override(lib_symbol: str, op_symbol: str, dispatch_key: str) -> None:
    """Tear down the override at (lib_symbol, op_symbol, dispatch_key), if any."""
    lib = _override_libs.pop((lib_symbol, op_symbol, dispatch_key), None)
    if lib is not None:
        lib._destroy()


def _resolve_overload(
    lib_symbol: str, op_symbol: str
) -> "torch._ops.OpOverload | None":
    """
    Resolve `op_symbol` to a concrete OpOverload on `torch.ops.<lib_symbol>`.

    Accepts bare names ("bmm" → aten.bmm.default) and overload-qualified
    names ("add_.Tensor" → aten.add_.Tensor). Returns None if the op is not
    registered (e.g. a test-only op_symbol that never hit the C++ dispatcher,
    or a namespace whose defining module has not been imported).
    """
    name, _, overload_name = op_symbol.partition(".")
    overload_name = overload_name or "default"
    try:
        packet = getattr(getattr(torch.ops, lib_symbol), name)
        return getattr(packet, overload_name)
    except AttributeError:
        return None


def _schema_tail(lib_symbol: str, op_symbol: str) -> str:
    """Return the schema of <lib_symbol>::<op_symbol> with the
    `<lib_symbol>::<name>` prefix stripped.

    Accepts bare names ("bmm" → aten.bmm.default) and overload-qualified
    names ("add_.Tensor" → aten.add_.Tensor).
    """
    overload = _resolve_overload(lib_symbol, op_symbol)
    if overload is None:
        raise AttributeError(
            f"{lib_symbol}::{op_symbol} not found; is the namespace correct and "
            "the module that defines the op imported?"
        )
    s = str(overload._schema)
    # "aten::bmm(Tensor self, Tensor mat2) -> Tensor" -> "(Tensor self, Tensor mat2) -> Tensor"
    _, rest = s.split("::", 1)
    _, args = rest.split("(", 1)
    return f"({args}"


def _same_dtype_kind(a: torch.dtype, b: torch.dtype) -> bool:
    def kind(d: torch.dtype) -> int:
        if d == torch.bool:
            return 0
        if d.is_complex:
            return 3
        return 2 if d.is_floating_point else 1

    return kind(a) == kind(b)


_ScalarResult = TypeVar("_ScalarResult")


def _cast_to_weak_dtype(
    out: _ScalarResult, cast_dtype: torch.dtype | None
) -> _ScalarResult | torch.Tensor:
    r"""Restore weak promotion without changing the output's numeric kind."""
    if (
        cast_dtype is not None
        and isinstance(out, torch.Tensor)
        and out.dtype != cast_dtype
        and _same_dtype_kind(out.dtype, cast_dtype)
    ):
        return out.to(cast_dtype)
    return out


# Cache dtype compatibility to avoid repeated tensor allocations.
@cache
def _promotes_with(a: torch.dtype, b: torch.dtype) -> bool:
    try:
        torch.result_type(torch.empty((), dtype=a), torch.empty((), dtype=b))
    except RuntimeError:
        return False
    return True


_NATURAL_SCALAR_DTYPE: dict[type, torch.dtype] = {
    bool: torch.bool,
    int: torch.int64,
    float: torch.float64,
    complex: torch.complex128,
}


def _weak_wrap(
    num: bool | int | float | complex,
    tensor_dtypes: list[torch.dtype],
    cast_dtype: torch.dtype,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Preserve scalar values, using an explicit floating computation dtype when needed."""
    dtype = _NATURAL_SCALAR_DTYPE[type(num)]
    if isinstance(num, int) and num > 2**63 - 1:
        dtype = torch.uint64
    if compute_dtype is not None and isinstance(num, (float, complex)):
        if _same_dtype_kind(dtype, compute_dtype):
            dtype = compute_dtype
    nat = torch.as_tensor(num, dtype=dtype, device="cpu")
    if all(_promotes_with(nat.dtype, dt) for dt in tensor_dtypes):
        return nat
    narrowed = nat.to(cast_dtype)
    return narrowed if narrowed.to(nat.dtype).equal(nat) else nat


_WEAK_SCALAR_OPS: frozenset[str] = frozenset(
    f"aten::{name}"
    for name in [
        "add",
        "sub",
        "rsub",
        "mul",
        "div",
        "remainder",
        "fmod",
        "pow",
        "maximum",
        "minimum",
        "fmax",
        "fmin",
        "clamp_min",
        "clamp_max",
        "atan2",
        "copysign",
        "hypot",
        "logaddexp",
        "xlogy",
        "eq",
        "ne",
        "gt",
        "ge",
        "lt",
        "le",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "bitwise_left_shift",
        "bitwise_right_shift",
        "logical_and",
        "logical_or",
        "logical_xor",
    ]
)
_CoercedScalars = tuple[tuple[Any, ...], torch.dtype | None] | None


def _scalar_arg_coercer(
    overload: "torch._ops.OpOverload | None",
) -> Callable[[tuple[Any, ...]], _CoercedScalars] | None:
    r"""Wrap known pointwise scalars; unknown promotion policies require native dispatch."""
    if overload is None:
        return None
    tensor_slots = [
        i
        for i, a in enumerate(overload._schema.arguments)
        if str(a.type) in ("Tensor", "Tensor?")
    ]
    if not tensor_slots:
        return None
    weak_scalars = overload._schema.name.removesuffix("_") in _WEAK_SCALAR_OPS
    is_division = overload._schema.name in ("aten::div", "aten::div_")
    from torch._prims_common import (
        elementwise_dtypes,
        ELEMENTWISE_TYPE_PROMOTION_KIND,
        get_computation_dtype,
    )

    def coerce(args: tuple[Any, ...]) -> _CoercedScalars:
        scalar_slots = [
            i
            for i in tensor_slots
            if i < len(args) and isinstance(args[i], (bool, int, float, complex))
        ]
        if not scalar_slots:
            return args, None
        if not weak_scalars or all(
            not isinstance(arg, torch.Tensor) or arg.dim() == 0 for arg in args
        ):
            return None
        operands = [
            a for a in args if isinstance(a, (torch.Tensor, bool, int, float, complex))
        ]
        _, cast_dtype = elementwise_dtypes(
            *operands, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
        )
        tensor_dtypes = [a.dtype for a in operands if isinstance(a, torch.Tensor)]
        compute_dtype = None if is_division else get_computation_dtype(cast_dtype)
        if compute_dtype is not None and compute_dtype != cast_dtype:
            if cast_dtype not in tensor_dtypes:
                return None
        out = list(args)
        for i in scalar_slots:
            out[i] = _weak_wrap(args[i], tensor_dtypes, cast_dtype, compute_dtype)
        if compute_dtype is None:
            _, wrapped_dtype = elementwise_dtypes(
                *(
                    a
                    for a in out
                    if isinstance(a, (torch.Tensor, bool, int, float, complex))
                ),
                type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
            )
            if wrapped_dtype != cast_dtype:
                return None
        return tuple(out), cast_dtype

    return coerce


def _define_native_op_once(name: str, lib_symbol: str, op_symbol: str) -> None:
    # Invariant: callers must only install the eager router at a real backend
    # dispatch key (CPU, CUDA, XPU, ...). The fake kernel below redispatches
    # to the overridden op, and if the router were installed at Meta /
    # CompositeImplicitAutograd that redispatch would re-enter the router.
    # `register_op_override` enforces this via `_DISALLOWED_DISPATCH_KEYS`.
    if name in _defined_native_ops:
        return
    _get_def_library("_native").define(f"{name}{_schema_tail(lib_symbol, op_symbol)}")
    # Fake/meta kernel: required so export / dynamo / AOTAutograd can shape-infer
    # through the opaque _native op. Reusing the overridden op's meta is safe
    # because the schema (and therefore shape rules) is cloned from it.
    orig_overload = _resolve_overload(lib_symbol, op_symbol)
    torch.library.register_fake(f"_native::{name}")(
        lambda *args, _orig_overload=orig_overload, **kwargs: _orig_overload(
            *args, **kwargs
        )
    )
    # No autograd or autocast kernels are registered on _native::<id>. Because
    # the router is registered at the backend dispatch key (e.g. CUDA), the
    # overridden op's own higher-priority kernels handle both:
    #   - Autograd: AutogradCUDA sees <lib>::<op> in the autograd graph and
    #     uses its built-in derivative formula.
    #   - Autocast: AutocastCUDA casts inputs to the autocast dtype before
    #     redispatching down to our CUDA-level router.
    _defined_native_ops.add(name)


def _register_node_impl(
    lib: torch.library.Library, node: _OverrideNode, dispatch_key: str
) -> None:
    """
    Register a single node implementation with the library.

    Args:
        lib: The torch.library.Library instance
        node: The override node to register
        dispatch_key: The dispatch key for registration
    """
    if not node.node_id:
        raise ValueError(
            f"_OverrideNode must have a non-empty node_id before registration "
            f"(dsl_name={node.dsl_name!r}, op_symbol={node.op_symbol!r})"
        )
    _define_native_op_once(node.node_id, node.lib_symbol, node.op_symbol)
    lib.impl(
        node.node_id,
        node.impl_fn,
        dispatch_key,
        with_keyset=False,
        allow_override=True,
    )


def _resolve_iterable(iterable: str | Iterable[str] | None) -> Iterable[str]:
    """
    Resolve various input types to a consistent iterable of strings.

    Args:
        iterable: String, iterable of strings, or None

    Returns:
        Iterable[str]: Consistent iterable output
    """
    if iterable is None:
        return []

    if not isinstance(iterable, Iterable) or isinstance(iterable, str):
        return (iterable,)

    return iterable


def reenable_op_overrides(
    *,
    enable_dsl_names: str | list[str] | None = None,
    enable_op_symbols: str | list[str] | None = None,
    enable_dispatch_keys: str | list[str] | None = None,
) -> None:
    """
    Re-enable overrides by removing them from filter state and reregistering.

    Args:
        enable_dsl_names: DSL names to re-enable
        enable_op_symbols: Operation symbols to re-enable. Matched as bare op
            symbols against every namespace, so ``"scatter_add"`` re-enables
            it wherever it is registered; a qualified ``"ns::op"`` string
            matches nothing.
        enable_dispatch_keys: Dispatch keys to re-enable

    Note:
        This function uses reverse filter state management (removing from
        filters to enable).
    """
    log.info(
        "Re-registering ops by dsl: %s, op_symbol: %s, dispatch_key: %s",
        enable_dsl_names,
        enable_op_symbols,
        enable_dispatch_keys,
    )

    # Update the filters - note `remove_keys=True` because
    # we are removing keys from the filters (vs. adding them)
    _filter_state.update(
        enable_dsl_names,
        enable_op_symbols,
        enable_dispatch_keys,
        remove_keys=True,
    )

    # Get the set of keys that need to be reprocessed
    key_set: set[tuple[str, str, str]] = _build_key_set(
        enable_dsl_names,
        enable_op_symbols,
        enable_dispatch_keys,
    )

    # Process each affected graph with updated filter state
    for key in key_set:
        lib_symbol, op_symbol, dispatch_key = key

        if key in _graphs:
            # Note: We don't need to cleanup and recreate the library here
            # since we're just updating the registration with new filter state
            _register_overrides_from_graph(
                lib_symbol,
                op_symbol,
                dispatch_key,
                _graphs[key],
                filter_state=_filter_state,
            )


def deregister_op_overrides(
    *,
    disable_dsl_names: str | list[str] | None = None,
    disable_op_symbols: str | list[str] | None = None,
    disable_dispatch_keys: str | list[str] | None = None,
) -> None:
    """
    De-register overrides by updating filter state and reregistering graphs.

    Args:
        disable_dsl_names: DSL names to disable
        disable_op_symbols: Operation symbols to disable. Matched as bare op
            symbols against every namespace, so ``"scatter_add"`` disables it
            wherever it is registered; a qualified ``"ns::op"`` string matches
            nothing.
        disable_dispatch_keys: Dispatch keys to disable

    Note:
        This function uses filter state management to selectively disable
        operations.
    """
    log.info(
        "De-registering ops by dsl: %s, op_symbol: %s, dispatch_key: %s",
        disable_dsl_names,
        disable_op_symbols,
        disable_dispatch_keys,
    )

    # Update filter state to disable specified entries
    _filter_state.update(disable_dsl_names, disable_op_symbols, disable_dispatch_keys)

    # Get the set of keys that need to be reprocessed
    key_set: set[tuple[str, str, str]] = _filter_state.build_disable_key_set()

    # Process each affected graph with filter state
    for key in key_set:
        lib_symbol, op_symbol, dispatch_key = key

        if key in _graphs:
            _cleanup_and_reregister_graph(
                lib_symbol,
                op_symbol,
                dispatch_key,
                _graphs[key],
                filter_state=_filter_state,
            )


def get_dsl_operations(dsl_name: str, lib_symbol: str = "aten") -> list[str]:
    """Get list of operations registered by a specific DSL in one namespace.

    Args:
        dsl_name: Name of the DSL to query.
        lib_symbol: Namespace to report on. One namespace per call: op symbols
            are unique within a namespace but not across them, so merging
            would produce a list whose entries cannot be resolved back to an
            op.

    Returns:
        Sorted list of op symbols the DSL has registered on `lib_symbol`.
    """
    operations = set()
    for (lib, op_symbol, _), nodes in _graphs.items():
        if lib != lib_symbol:
            continue
        for node in nodes:
            if node.dsl_name == dsl_name:
                operations.add(op_symbol)
                break
    return sorted(operations)


def _update_registration_maps(
    dsl_name: str,
    op_symbol: str,
    dispatch_key: str,
    key: tuple[str, str, str],
) -> None:
    """
    Update the registration mapping dictionaries.

    Args:
        dsl_name: The DSL name
        op_symbol: The operation symbol
        dispatch_key: The dispatch key
        key: The dictionary key tuple
    """
    global _dsl_name_to_lib_graph
    global _op_symbol_to_lib_graph
    global _dispatch_key_to_lib_graph

    def _get_new_entry_or_append(
        registration: dict[str, list[tuple[str, str, str]]],
        symbol: str,
        key: tuple[str, str, str],
    ) -> None:
        """Helper to add key to registration list or create new entry."""
        entry_list = registration.get(symbol)

        if entry_list is None:
            entry_list = [key]
            registration[symbol] = entry_list
        else:
            entry_list.append(key)

    _get_new_entry_or_append(_dsl_name_to_lib_graph, dsl_name, key)
    _get_new_entry_or_append(_op_symbol_to_lib_graph, op_symbol, key)
    _get_new_entry_or_append(_dispatch_key_to_lib_graph, dispatch_key, key)


def _always_true(*args: object, **kwargs: object) -> bool:
    return True


def register_op_override(
    backend: str,
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    cond: _OpCondFn | None,
    impl: _OpImplFn,
    *,
    try_initialize_runtime: _OpRuntimeInitFn | None = None,
    allow_multiple_override: bool = False,
    unconditional_override: bool = False,
    dtypes: Iterable[torch.dtype] | None = None,
) -> None:
    """
    Register a passed override function to the dispatcher.

    Actually a graph-building operation; real registration happens later.

    Args:
        backend: The backend name (DSL name)
        lib_symbol: Namespace of the op you're overriding. Must be listed in
            `_ALLOWED_LIB_SYMBOLS`; see the comment there before adding one.
            The op must already be defined in the dispatcher when overrides
            are installed, so a namespace defined by a lazily-imported module
            has to be imported by the caller first.
        op_symbol: Name of the operation you're overriding
        dispatch_key: Dispatch key to override
        cond: Predicate choosing whether `impl` applies to a given call. May
            be None if `unconditional_override=True`.
        impl: Implementation function for the override
        try_initialize_runtime: Optional initialization hook run after `cond`
            matches and immediately before `impl`. A false result continues
            routing; the hook is not run during compile/export routing.
        allow_multiple_override: Allow overriding an existing override
        unconditional_override: This impl IS the op's implementation, not a
            faster route to the same answer. It doesn't have a fallback and
            doesn't require torch.DispatchKeySet as the first argument. When
            True, a trivially-True predicate is supplied for the router if
            `cond` is None, AND the override becomes exempt from the
            user-facing filters -- deregister_op_overrides() and
            python_native.<dsl>.disabled() leave it installed, because
            masking it would change results rather than just performance.
        dtypes: Optional promise that `cond` is False unless some Tensor
            argument has one of these dtypes. When every active override of
            the (op, key) gives one, calls without such a Tensor skip the
            Python router and run the original kernel from C++, which keeps
            a narrow override from slowing down every other call of the op.
            The gate sees arguments as the dispatcher passes them, so a Python
            number in a Tensor slot counts as a float64, int64 or bool tensor.

    Raises:
        ValueError: If lib_symbol is not in _ALLOWED_LIB_SYMBOLS, if
            dispatch_key is in _DISALLOWED_DISPATCH_KEYS (Meta /
            CompositeImplicitAutograd / CompositeExplicitAutograd), or if cond
            is None without unconditional_override=True, or if
            try_initialize_runtime is provided with unconditional_override=True.
    """
    if lib_symbol not in _ALLOWED_LIB_SYMBOLS:
        raise ValueError(
            f"lib_symbol={lib_symbol!r} is not overridable; expected one of "
            f"{sorted(_ALLOWED_LIB_SYMBOLS)}. Namespace support is opt-in -- "
            f"see the comment on _ALLOWED_LIB_SYMBOLS."
        )

    if dispatch_key in _DISALLOWED_DISPATCH_KEYS:
        raise ValueError(
            f"dispatch_key={dispatch_key!r} is not supported. Overrides must be "
            f"installed at a backend key (e.g. CPU, CUDA, XPU); the router's fake "
            f"kernel redispatches to the overridden op and would recurse "
            f"otherwise."
        )

    if dtypes is not None:
        dtypes = frozenset(dtypes)
        if not dtypes:
            raise ValueError("dtypes must be None or non-empty")

    if unconditional_override and try_initialize_runtime is not None:
        raise ValueError(
            "try_initialize_runtime cannot be provided with unconditional_override=True"
        )

    if cond is None:
        if not unconditional_override:
            raise ValueError("cond must be provided unless unconditional_override=True")
        cond = _always_true

    key = (lib_symbol, op_symbol, dispatch_key)

    global _graphs, _node_id_counter
    op_graph = _graphs.get(key, [])

    # Mint a stable id for the opaque `_native::<node_id>` op. `_sanitized`
    # strips dots from overload-qualified names so the result is a valid op
    # name. The monotonic counter guarantees uniqueness even if the same
    # (op_symbol, dsl_name) is registered, deregistered, and re-registered.
    _sanitized = op_symbol.replace(".", "_")
    node_id = f"{_sanitized}_{backend}_{_node_id_counter}"
    _node_id_counter += 1

    op_graph.append(
        _OverrideNode(
            dsl_name=backend,
            lib_symbol=lib_symbol,
            op_symbol=op_symbol,
            dispatch_key=dispatch_key,
            cond_fn=cond,
            impl_fn=impl,
            try_initialize_runtime=try_initialize_runtime,
            unconditional_override=unconditional_override,
            node_id=node_id,
            dtypes=dtypes,
        )
    )
    _graphs[key] = op_graph
    # Build additional maps helpful for de-registration
    _update_registration_maps(backend, op_symbol, dispatch_key, key=key)


def _should_reregister_graph(
    original_graph: list[_OverrideNode],
    new_graph: list[_OverrideNode],
    *,
    force_reregister: bool = False,
) -> bool:
    """
    Determine if a graph needs reregistration based on changes.

    Args:
        original_graph: The original graph before modification
        new_graph: The graph after modification
        force_reregister: If True, always reregister regardless of changes

    Returns:
        bool: True if reregistration is needed
    """
    if force_reregister:
        return True

    # Check if the graph structure has changed
    return original_graph != new_graph


def _cleanup_and_reregister_graph(
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    graph: list[_OverrideNode],
    *,
    filter_state: _FilterState | None = None,
) -> None:
    """
    Reregister a graph's routes from scratch.

    Used by reorder / deregister / reenable. Libraries are intentionally
    long-lived singletons; we rebuild the per-op router closure here.

    Args:
        lib_symbol: The namespace of the overridden op
        op_symbol: The operation symbol
        dispatch_key: The dispatch key
        graph: The graph to register
        filter_state: Optional filter state for conditional registration
    """
    _register_overrides_from_graph(
        lib_symbol,
        op_symbol,
        dispatch_key,
        graph,
        filter_state=filter_state,
    )


def _apply_graph_transformation(
    transformation_fn: UserOrderingFn,
    *,
    keys_to_process: set[tuple[str, str, str]] | None = None,
    reregister_overrides: bool = False,
    filter_state: _FilterState | None = None,
) -> None:
    """
    Apply a transformation function to graphs and optionally reregister.

    This is the core pattern used by reorder_graphs_from_user_function and
    can be reused for other graph transformation operations.

    Args:
        transformation_fn: Function to transform each graph
        keys_to_process: Keys to process, or None for all graphs
        reregister_overrides: Whether to reregister changed graphs
        filter_state: Optional filter state for conditional registration

    Note:
        If transformation_fn raises an exception for a specific graph, that graph
        will be skipped and processing will continue with remaining graphs.
    """
    global _graphs

    # Determine which graphs to process
    target_keys = (
        keys_to_process if keys_to_process is not None else set(_graphs.keys())
    )

    # Process each graph
    for lib_symbol, op_symbol, dispatch_key in list(target_keys):
        if (lib_symbol, op_symbol, dispatch_key) not in _graphs:
            continue  # Skip if graph doesn't exist

        original_graph = list(_graphs[(lib_symbol, op_symbol, dispatch_key)])

        # Apply the transformation with error handling
        try:
            new_graph = transformation_fn(op_symbol, dispatch_key, original_graph)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            log.warning(
                "Graph transformation failed for %s/%s. Preserving original graph.",
                op_symbol,
                dispatch_key,
                exc_info=True,
            )
            continue
        except Exception:
            log.exception(
                "Unexpected error in graph transformation for %s/%s. Preserving original graph.",
                op_symbol,
                dispatch_key,
            )
            continue

        # Validate that the transformation returned a valid result
        if not isinstance(new_graph, list):
            log.warning(
                "Graph transformation returned invalid type %s for %s/%s. Expected list. Preserving original graph.",
                type(new_graph).__name__,
                op_symbol,
                dispatch_key,
            )
            continue

        # Update the graph
        _graphs[(lib_symbol, op_symbol, dispatch_key)] = new_graph

        # Reregister if needed
        if reregister_overrides and _should_reregister_graph(
            original_graph, new_graph, force_reregister=False
        ):
            _cleanup_and_reregister_graph(
                lib_symbol,
                op_symbol,
                dispatch_key,
                new_graph,
                filter_state=filter_state,
            )


def native_decomp_table(
    overrides_only: bool = False,
) -> dict[object, Callable]:
    """
    Return a decomposition table suitable for passing to
    ``ExportedProgram.run_decompositions`` or to Inductor / Dynamo as a
    decomposition set for ``torch.compile``.

    This is the canonical way to apply native overrides outside of eager.
    Callers opt in explicitly -- the registry does **not** install into any
    global compile/export decomp table on its own. This preserves three
    properties:

      * ``import torch._native`` doesn't transitively import inductor /
        dynamo / triton.
      * No other consumer (ONNX, tests, third-party backends) accidentally
        picks up our overrides.
      * Scoping is up to the caller: pass the table only where routing is
        desired.

    By default, the returned table contains
    ``torch.export.default_decompositions()`` with native-registered
    overrides layered on top -- matching typical "run the usual
    decompositions, plus my overrides" intent. The override entries win
    over any same-op default, because they're merged last.

    Example:

        ep = torch.export.export(model, args)
        ep = ep.run_decompositions(
            torch._native.registry.native_decomp_table()
        )

    Args:
        overrides_only: If True, return only the native-registered overrides
            and no default aten decompositions. Useful for inspection /
            debugging, or when composing tables manually.

    Returns:
        A dict mapping ``OpOverload`` to decomposition callable.
    """
    if overrides_only:
        table: dict[object, Callable] = {}
    else:
        # Local import: keeps `import torch._native` from pulling in
        # torch.export (and its transitive imports) at module load time.
        from torch.export import default_decompositions

        table = dict(default_decompositions())
    # Merge overrides last so they win on conflicts.
    routers: dict[object, dict[str, Callable]] = {}
    for (overload, key), router in _native_decomp_overrides.items():
        routers.setdefault(overload, {})[key] = router
    table.update(
        {overload: _DispatchKeyRouter(routes) for overload, routes in routers.items()}
    )
    return table


def _register_overrides_from_graph(
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    graph: list[_OverrideNode],
    *,
    filter_state: _FilterState | None = None,
) -> None:
    r"""Install enabled override nodes for one namespace, operator and backend graph."""
    lib = _get_or_create_library(dispatch_key)

    cond_impl: list[tuple[_OpCondFn, str, _OpRuntimeInitFn | None]] = []
    # The C++ dtype gate applies only if every active override declares dtypes.
    gate_dtypes: frozenset[torch.dtype] | None = frozenset()

    # node.node_id is minted once at `register_op_override` time and is
    # stable across reorder / deregister / reenable -- never regenerate it
    # here, since `_defined_native_ops` pins a fake kernel against each id.
    for node in graph:
        enable = True
        if filter_state:
            enable = filter_state.check_enabled(node)

        if enable:
            _register_node_impl(lib, node, dispatch_key)
            cond_impl.append((node.cond_fn, node.node_id, node.try_initialize_runtime))
            node.active = True
            if gate_dtypes is not None:
                gate_dtypes = (
                    gate_dtypes | node.dtypes if node.dtypes is not None else None
                )
        else:
            node.active = False

    overload = _resolve_overload(lib_symbol, op_symbol)

    # Remove stale routers before capturing the original backend kernel.
    _destroy_override(lib_symbol, op_symbol, dispatch_key)

    # If no active conds remain for this (op, key), leave the native op
    # behavior intact and drop any decomp table entry.
    if not cond_impl:
        if overload is not None:
            _native_decomp_overrides.pop((overload, dispatch_key), None)
        return

    # Capture the backend handle so fallback calls bypass this router.
    fallback_kernel = torch.library.get_kernel(
        f"{lib_symbol}::{op_symbol}", dispatch_key
    )
    # Candidate overrides receive ordinary CPU tensors for Python scalar inputs.
    _coerce_scalars = _scalar_arg_coercer(overload)

    # Eager routing propagates predicate errors and initializes matching runtimes.
    # Compile routing skips predicate errors and eager runtime initialization.
    _NO_MATCH = object()  # None can be a valid kernel result.

    # Decline JIT when the captured backend kernel can serve native AOT.
    from . import aot_manifest

    coverage = aot_manifest.get_coverage(op_symbol, dispatch_key)

    def _dispatch(
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        swallow_cond_exceptions: bool,
        initialize_runtime: bool,
    ) -> Any:
        # covers() degrades exceptions to "uncovered", so this is safe on FakeTensors.
        if coverage is not None and coverage.covers(args, kwargs, op_symbol=op_symbol):
            return _NO_MATCH
        for cond, impl_name, try_initialize_runtime in cond_impl:
            try:
                matched = cond(*args, **kwargs)
            except Exception:
                if not swallow_cond_exceptions:
                    raise
                continue
            if matched:
                if (
                    initialize_runtime
                    and try_initialize_runtime is not None
                    and not try_initialize_runtime()
                ):
                    continue
                native_impl = getattr(torch.ops._native, impl_name)
                return native_impl(*args, **kwargs)
        return _NO_MATCH

    def eager_router(
        keyset: "torch._C.DispatchKeySet",
        *args: Any,
        _fallback: "torch._C._SafeKernelFunction" = fallback_kernel,
        _orig_overload: "torch._ops.OpOverload | None" = overload,
        **kwargs: Any,
    ) -> Any:
        r"""Redispatch to ATen while Dynamo traces; otherwise select an eager override.
        Preserve COW inputs and bypass the shortcut on re-entrant calls."""
        if (
            torch.compiler.is_dynamo_compiling()
            and _orig_overload is not None
            and not getattr(_router_active, "on", False)
            and not _has_cow_tensor(*args, **kwargs)
        ):
            _router_active.on = True
            try:
                return _orig_overload(*args, **kwargs)
            finally:
                _router_active.on = False

        # Box Tensor-slot numbers while retaining weak result promotion.
        original_args = args
        cast_dtype = None
        if _coerce_scalars is not None:
            coerced = _coerce_scalars(args)
            if coerced is None:
                return _fallback._call_boxed_from_python_kernel(
                    keyset, *original_args, **kwargs
                )
            args, cast_dtype = coerced
        result = _dispatch(
            args,
            kwargs,
            swallow_cond_exceptions=False,
            initialize_runtime=True,
        )
        if result is _NO_MATCH:
            return _fallback._call_boxed_from_python_kernel(
                keyset, *original_args, **kwargs
            )
        if _orig_overload is not None and _orig_overload._schema.is_mutable:
            return result
        return _cast_to_weak_dtype(result, cast_dtype)

    def compile_router(*args: Any, **kwargs: Any) -> Any:
        cast_dtype = None
        if _coerce_scalars is not None:
            coerced = _coerce_scalars(args)
            if coerced is None:
                return NotImplemented
            args, cast_dtype = coerced
        result = _dispatch(
            args,
            kwargs,
            swallow_cond_exceptions=True,
            initialize_runtime=False,
        )
        if result is _NO_MATCH:
            return NotImplemented
        if overload is not None and overload._schema.is_mutable:
            return result
        return _cast_to_weak_dtype(result, cast_dtype)

    # Eager path: install a fresh override for this (lib, op, key).
    _install_override(
        lib_symbol, op_symbol, dispatch_key, eager_router, fallback_kernel, gate_dtypes
    )

    # Only callers using native_decomp_table() opt into this compile router.
    if overload is not None:
        _native_decomp_overrides[(overload, dispatch_key)] = compile_router


def _register_all_overrides() -> None:
    """
    Perform all registration calls from previously-built override graphs.
    """
    for key, graph in _graphs.items():
        lib_symbol, op_symbol, dispatch_key = key

        _register_overrides_from_graph(
            lib_symbol,
            op_symbol,
            dispatch_key,
            graph,
        )


def reorder_graphs_from_user_function(
    fn: UserOrderingFn,
    *,
    reregister_overrides: bool = False,
) -> None:
    """
    Reorder override graphs using a user-provided ordering function.

    Args:
        fn: User-provided function that takes (op_symbol, dispatch_key, graph)
            and returns a reordered graph
        reregister_overrides: Whether to reregister graphs that have changed

    Note:
        This function uses the common graph transformation pattern and can serve
        as an example for other graph manipulation operations.
    """
    _apply_graph_transformation(
        transformation_fn=fn,
        reregister_overrides=reregister_overrides,
    )


def _apply_graph_filter(
    filter_fn: Callable[[str, str, _OverrideNode], bool],
    *,
    reregister_overrides: bool = False,
) -> None:
    """
    Apply a filter function to remove nodes from graphs.

    This is a convenience function that uses the graph transformation pattern
    to filter out unwanted nodes.

    Args:
        filter_fn: Function that takes (op_symbol, dispatch_key, node) and
            returns True to keep the node, False to remove it
        reregister_overrides: Whether to reregister modified graphs

    Example:
        # Remove all nodes with "deprecated" in the DSL name
        _apply_graph_filter(
            lambda op, dk, node: "deprecated" not in node.dsl_name,
            reregister_overrides=True
        )

    Note:
        If filter_fn raises an exception for a specific graph, the original
        graph will be preserved and processing will continue.
    """

    def filtering_transformation(
        op_symbol: str, dispatch_key: str, graph: list[_OverrideNode]
    ) -> list[_OverrideNode]:
        """Apply filter_fn to graph with error handling."""
        try:
            return [node for node in graph if filter_fn(op_symbol, dispatch_key, node)]
        except (TypeError, ValueError, AttributeError, RuntimeError):
            log.warning(
                "Graph transformation failed for %s/%s. Preserving original graph.",
                op_symbol,
                dispatch_key,
                exc_info=True,
            )
            return graph
        except Exception:
            log.exception(
                "Unexpected error in graph transformation for %s/%s. Preserving original graph.",
                op_symbol,
                dispatch_key,
            )
            return graph

    _apply_graph_transformation(
        transformation_fn=filtering_transformation,
        reregister_overrides=reregister_overrides,
    )


def _apply_selective_reordering(
    condition_fn: Callable[[str, str], bool],
    ordering_fn: UserOrderingFn,
    *,
    reregister_overrides: bool = False,
) -> None:
    """
    Apply reordering only to graphs that match a condition.

    This allows for more targeted reordering operations.

    Args:
        condition_fn: Function that takes (op_symbol, dispatch_key) and
            returns True if the graph should be reordered
        ordering_fn: Ordering function to apply to matching graphs
        reregister_overrides: Whether to reregister modified graphs

    Example:
        # Only reorder CUDA operations
        _apply_selective_reordering(
            condition_fn=lambda op, dk: dk == "CUDA",
            ordering_fn=lambda op, dk, g: sorted(g, key=lambda n: n.dsl_name),
            reregister_overrides=True
        )

    Note:
        If condition_fn or ordering_fn raises an exception for a specific graph,
        the original graph will be preserved and processing will continue.
    """

    def conditional_transformation(
        op_symbol: str, dispatch_key: str, graph: list[_OverrideNode]
    ) -> list[_OverrideNode]:
        """Apply ordering_fn conditionally based on condition_fn result."""
        try:
            should_reorder = condition_fn(op_symbol, dispatch_key)
        except (TypeError, ValueError, AttributeError, RuntimeError):
            log.warning(
                "Graph transformation failed for %s/%s. Preserving original graph.",
                op_symbol,
                dispatch_key,
                exc_info=True,
            )
            return graph
        except Exception:
            log.exception(
                "Unexpected error in graph transformation for %s/%s. Preserving original graph.",
                op_symbol,
                dispatch_key,
            )
            return graph

        if should_reorder:
            try:
                return ordering_fn(op_symbol, dispatch_key, graph)
            except (TypeError, ValueError, AttributeError, RuntimeError):
                log.warning(
                    "Graph transformation failed for %s/%s. Preserving original graph.",
                    op_symbol,
                    dispatch_key,
                    exc_info=True,
                )
                return graph
            except Exception:
                log.exception(
                    "Unexpected error in graph transformation for %s/%s. Preserving original graph.",
                    op_symbol,
                    dispatch_key,
                )
                return graph

        return graph  # Return unchanged if condition doesn't match

    _apply_graph_transformation(
        transformation_fn=conditional_transformation,
        reregister_overrides=reregister_overrides,
    )
