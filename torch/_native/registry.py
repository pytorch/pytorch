import logging
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import auto, Enum
from functools import wraps
from typing import Any, ParamSpec, TypeVar

import torch.library


__all__ = [
    "UserOrderingFn",
    "DeferredInstallation",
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
_Route = tuple[_OpCondFn, str, _OpRuntimeInitFn | None]
_Routes = list[_Route]
_registration_lock = threading.RLock()


class _InstallationState(Enum):
    PENDING = auto()
    SCHEDULED = auto()
    RESOLVING = auto()
    READY = auto()
    UNAVAILABLE = auto()
    FAILED = auto()


class _ActivationContext(threading.local):
    def __init__(self) -> None:
        self.depth = 0
        self.running = False
        self.pending: set[DeferredInstallation] = set()
        self.rebuild: set[tuple[str, str, str]] = set()


_activation_context = _ActivationContext()


@contextmanager
def _activation_batch() -> Iterator[None]:
    context = _activation_context
    context.depth += 1
    try:
        yield
    except Exception:
        if context.depth == 1:
            context.pending.clear()
            if not context.running:
                _repair_activation_failures()
        raise
    finally:
        context.depth -= 1
    if context.depth == 0:
        try:
            _flush_activation()
        except Exception:
            context.pending.clear()
            _repair_activation_failures()
            raise


def _flush_activation() -> None:
    context = _activation_context
    if context.running:
        return
    context.running = True
    attempted: set[tuple[str, str, str]] = set()
    try:
        while context.rebuild - attempted or context.pending:
            keys = context.rebuild - attempted
            attempted.update(keys)
            _repair_activation_failures(keys)
            groups = tuple(context.pending)
            context.pending.clear()
            for group in groups:
                group._start()
    finally:
        context.running = False


def _repair_activation_failures(
    keys: set[tuple[str, str, str]] | None = None,
) -> None:
    context = _activation_context
    if keys is None:
        keys = set(context.rebuild)
    context.rebuild.difference_update(keys)
    was_running = context.running
    context.running = True
    try:
        for key in keys:
            try:
                with _registration_lock:
                    graph = _graphs.get(key)
                    if graph is None:
                        continue
                    previous = _snapshot_routes(key)
                    try:
                        _register_graph(*key, graph, filter_state=_filter_state)
                    except Exception:
                        _restore_routes(key, previous)
                        raise
            except Exception:
                context.rebuild.add(key)
                log.warning(
                    "Failed to rebuild deferred override routes for %s",
                    key,
                    exc_info=True,
                )
    finally:
        context.running = was_running


class DeferredInstallation:
    """Declare routes now; install them when schedule invokes its callback.
    resolve returns (supported, optional eager guard); omit it for required readiness.
    """

    def __init__(
        self,
        *,
        schedule: Callable[[Callable[[], None]], None],
        resolve: Callable[[], tuple[bool, _OpCondFn | None]] | None = None,
    ) -> None:
        self._schedule = schedule
        self._resolve = resolve
        self._state = _InstallationState.PENDING
        self._guard: _OpCondFn | None = None
        self._error: Exception | None = None
        self._keys: set[tuple[str, str, str]] = set()

    def _fail(self, error: Exception, *, rebuild: bool = True) -> None:
        self._state = _InstallationState.FAILED
        self._error = error
        if rebuild:
            _activation_context.rebuild.update(self._keys)

    def _condition(self, cond: _OpCondFn) -> _OpCondFn:
        inactive = (_InstallationState.FAILED, _InstallationState.UNAVAILABLE)

        def eligible(*args: Any, **kwargs: Any) -> bool:
            return self._state not in inactive and cond(*args, **kwargs)

        return eligible

    def _require(self, eager: bool, symbol: str) -> None:
        if self._state in (
            _InstallationState.FAILED,
            _InstallationState.UNAVAILABLE,
        ) or (eager and self._state is not _InstallationState.READY):
            raise RuntimeError(
                f"Required deferred installation is unavailable for {symbol}"
            ) from self._error

    @_activation_batch()
    def _start(self) -> None:
        with _registration_lock:
            if self._state is not _InstallationState.PENDING:
                return
            self._state = _InstallationState.SCHEDULED
        try:
            self._schedule(self._activate)
        except Exception as error:
            with _registration_lock:
                self._fail(error)
            log.warning(
                "Deferred override scheduling failed",
                exc_info=True,
            )

    def _activate(self) -> None:
        try:
            with _activation_batch():
                self._activate_ready()
        except Exception as error:
            with _registration_lock:
                self._fail(self._error if self._error is not None else error)
            _repair_activation_failures()
            log.warning("Deferred override activation failed", exc_info=True)

    def _activate_ready(self) -> None:
        with _registration_lock:
            if self._state is not _InstallationState.SCHEDULED:
                return
            self._state = _InstallationState.RESOLVING
        try:
            supported, guard = (
                (True, None) if self._resolve is None else self._resolve()
            )
            if not isinstance(supported, bool) or (
                guard is not None and not callable(guard)
            ):
                raise TypeError("resolve must return (bool, optional callable)")
        except Exception as error:
            with _registration_lock:
                self._fail(error, rebuild=False)
            log.warning(
                "Deferred override support check failed",
                exc_info=True,
            )
            return
        with _registration_lock:
            if self._state is not _InstallationState.RESOLVING:
                return
            self._state = (
                _InstallationState.READY
                if supported
                else _InstallationState.UNAVAILABLE
            )
            self._guard = guard
            if not supported:
                return
            keys = [
                key
                for key in sorted(self._keys)
                if any(node.installation is self for node in _graphs.get(key, ()))
            ]
            previous = {key: _snapshot_routes(key) for key in keys}
            try:
                for key in keys:
                    _register_graph(*key, _graphs[key], filter_state=_filter_state)
                    if self._state is _InstallationState.FAILED:
                        raise RuntimeError("Deferred override preparation failed")
            except Exception as error:
                for key, snapshot in previous.items():
                    _restore_routes(key, snapshot)
                if isinstance(error, _PreparationFailure):
                    owner = error.node.installation
                    if owner is not None and owner is not self:
                        owner._fail(error.error)
                    error = error.error
                self._fail(
                    self._error if self._error is not None else error, rebuild=False
                )
                log.warning(
                    "Deferred override installation failed; retaining previous routes",
                    exc_info=True,
                )


def _locked(fn: Callable[P, R]) -> Callable[P, R]:
    @wraps(fn)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        with _activation_batch():
            with _registration_lock:
                return fn(*args, **kwargs)

    return wrapped


def _unconditional_is_masked() -> bool:
    """Whether unconditional overrides are currently masked.

    The flag itself lives on the C++ Context, where the generated AOT gates read it,
    so overrides and AOT kernels cannot disagree about whether the exemption is
    lifted. A getter, so a caller can read it before mutating anything and restore it
    even if a later step of its setup raises. Flipped only by
    torch._native._unconditional_masked(), for reference computations.
    """
    return torch._C._get_native_aot_unconditional_masked()


@_locked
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
    # Reject incompatible eager calls before coverage and operator predicates.
    eager_guard: _OpCondFn | None = None
    installation: DeferredInstallation | None = None


class _PreparationFailure(Exception):
    def __init__(self, node: _OverrideNode, error: Exception) -> None:
        self.node = node
        self.error = error
        super().__init__(str(error))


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

# Compile/export routers keyed by (OpOverload, dispatch key), built alongside
# the eager Library.impl routers.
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
        self.ordered = tuple(
            self.routers[key]
            for key in sorted(self.routers, key=lambda key: key.value, reverse=True)
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        tensors = torch._ops._get_tensors(args, kwargs)
        if tensors:
            key = torch._ops.key_extractor(tensors, self.keys).highestPriorityTypeId()
            router = self.routers.get(key)
            return NotImplemented if router is None else router(*args, **kwargs)
        for router in self.ordered:
            result = router(*args, **kwargs)
            if result is not NotImplemented:
                return result
        return NotImplemented


# Avoid Dynamo graph breaks (#186354); its folded flag can persist in eager frames.
# Track re-entry to prevent recursion; COW inputs must retain eager fallback.
_router_active = threading.local()


def _has_cow_tensor(*args, **kwargs) -> bool:
    def is_cow_tensor(arg) -> bool:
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
_eager_overrides: dict[tuple[str, str, str], Callable] = {}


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


@contextmanager
def _suppress_override_warning() -> Iterator[None]:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Warning only once for all operators,  other operators may also be overridden\.",
            category=UserWarning,
        )
        yield


def _install_override(
    lib_symbol: str, op_symbol: str, dispatch_key: str, kernel: Callable
) -> None:
    """
    Install (or replace) a kernel at (lib_symbol, op_symbol, dispatch_key).

    Creates a fresh Library per (lib, op, key) so we can tear down just this
    one override via `_destroy_override` without affecting any other
    override at the same dispatch key.
    """
    key = (lib_symbol, op_symbol, dispatch_key)
    # Destroy any existing library so its kernel is fully removed before
    # we install the new one. `_destroy` calls into the dispatcher to
    # unregister all kernels on the library.
    existing = _override_libs.pop(key, None)
    if existing is not None:
        existing._destroy()

    lib = torch.library.Library(lib_symbol, "IMPL", dispatch_key)
    try:
        with _suppress_override_warning():
            lib.impl(op_symbol, kernel, dispatch_key, with_keyset=True)
    except Exception:
        lib._destroy()
        raise
    _override_libs[key] = lib
    _eager_overrides[key] = kernel


def _destroy_override(lib_symbol: str, op_symbol: str, dispatch_key: str) -> None:
    """Tear down the override at (lib_symbol, op_symbol, dispatch_key), if any."""
    key = (lib_symbol, op_symbol, dispatch_key)
    _eager_overrides.pop(key, None)
    lib = _override_libs.pop(key, None)
    if lib is not None:
        lib._destroy()


def _snapshot_routes(
    key: tuple[str, str, str],
) -> tuple[Callable | None, Callable | None]:
    overload = _resolve_overload(key[0], key[1])
    return _eager_overrides.get(key), _native_decomp_overrides.get((overload, key[2]))


def _restore_routes(
    key: tuple[str, str, str], snapshot: tuple[Callable | None, Callable | None]
) -> None:
    eager, compile = snapshot
    try:
        _destroy_override(*key)
        if eager is not None:
            _install_override(*key, eager)
    except Exception:
        log.warning(
            "Failed to restore override for %s; retaining underlying dispatch",
            key,
            exc_info=True,
        )
    overload = _resolve_overload(key[0], key[1])
    if overload is not None:
        if compile is None:
            _native_decomp_overrides.pop((overload, key[2]), None)
        else:
            _native_decomp_overrides[(overload, key[2])] = compile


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
    with _suppress_override_warning():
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


@_locked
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


@_locked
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


@_locked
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


@_locked
def register_op_override(
    backend: str,
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    cond: _OpCondFn | None,
    impl: _OpImplFn,
    *,
    try_initialize_runtime: _OpRuntimeInitFn | None = None,
    eager_guard: _OpCondFn | None = None,
    installation: DeferredInstallation | None = None,
    allow_multiple_override: bool = False,
    unconditional_override: bool = False,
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
        eager_guard: Cheap compatibility check on original eager arguments.
            False skips these overrides; True continues normal routing.
            Compile/export ignores it; cond must retain the full restrictions.
        installation: Shared readiness policy whose resolver supplies the eager
            guard. Pending nodes already participate in compile/export routing.
        allow_multiple_override: Allow overriding an existing override
        unconditional_override: This impl IS the op's implementation, not a
            faster route to the same answer. It doesn't have a fallback and
            doesn't require torch.DispatchKeySet as the first argument. When
            True, a trivially-True predicate is supplied for the router if
            `cond` is None, AND the override becomes exempt from the
            user-facing filters -- deregister_op_overrides() and
            python_native.<dsl>.disabled() leave it installed, because
            masking it would change results rather than just performance.

    Raises:
        ValueError: If lib_symbol is not in _ALLOWED_LIB_SYMBOLS, if
            dispatch_key is in _DISALLOWED_DISPATCH_KEYS (Meta /
            CompositeImplicitAutograd / CompositeExplicitAutograd), or if cond
            is None without unconditional_override=True, or if
            try_initialize_runtime is provided with unconditional_override=True.
            Also raised when installation and eager_guard are combined, or an
            unconditional override uses an eager guard or support resolver.
    """
    if unconditional_override and (
        eager_guard is not None
        or (installation is not None and installation._resolve is not None)
    ):
        raise ValueError(
            "Unconditional overrides cannot use eager guards or a support resolver"
        )
    if installation is not None and eager_guard is not None:
        raise ValueError("Deferred installation supplies its own eager guard")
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
            eager_guard=eager_guard,
            installation=installation,
        )
    )
    _graphs[key] = op_graph
    if installation is not None:
        installation._keys.add(key)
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
    with _registration_lock:
        target_keys = keys_to_process if keys_to_process is not None else set(_graphs)

    # Process each graph
    for lib_symbol, op_symbol, dispatch_key in list(target_keys):
        key = (lib_symbol, op_symbol, dispatch_key)
        with _registration_lock:
            if key not in _graphs:
                continue
            baseline = tuple(_graphs[key])
            original_graph = list(baseline)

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
        if not isinstance(new_graph, list) or not all(
            isinstance(node, _OverrideNode) for node in new_graph
        ):
            log.warning(
                "Graph transformation returned %s for %s/%s; expected a list of "
                "_OverrideNode instances. Preserving original graph.",
                type(new_graph).__name__,
                op_symbol,
                dispatch_key,
            )
            continue

        with _registration_lock:
            if tuple(_graphs.get(key, ())) != baseline:
                log.warning(
                    "Graph changed during ordering for %s; preserving current graph",
                    key,
                )
                continue
            # Update the graph
            _graphs[(lib_symbol, op_symbol, dispatch_key)] = new_graph

            # Reregister if needed
            if reregister_overrides and _should_reregister_graph(
                list(baseline), new_graph, force_reregister=False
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
    with _registration_lock:
        entries = list(_native_decomp_overrides.items())
    for (overload, key), router in entries:
        routers.setdefault(overload, {})[key] = router
    table.update(
        {overload: _DispatchKeyRouter(routes) for overload, routes in routers.items()}
    )
    return table


@_activation_batch()
def _register_overrides_from_graph(
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    graph: list[_OverrideNode],
    *,
    filter_state: _FilterState | None = None,
) -> None:
    with _registration_lock:
        key = (lib_symbol, op_symbol, dispatch_key)
        previous = _snapshot_routes(key)
        try:
            _register_graph(*key, graph, filter_state=filter_state or _filter_state)
        except Exception as error:
            _restore_routes(key, previous)
            if isinstance(error, _PreparationFailure):
                raise error.error from error
            raise
        _activation_context.pending.update(
            node.installation for node in graph if node.installation is not None
        )


def _register_graph(
    lib_symbol: str,
    op_symbol: str,
    dispatch_key: str,
    graph: list[_OverrideNode],
    *,
    filter_state: _FilterState | None = None,
) -> None:
    r"""Install enabled override nodes for one namespace, operator and backend graph."""
    lib = _get_or_create_library(dispatch_key)

    cond_impl: _Routes = []
    eager_records: list[tuple[int, _Route]] = []
    guards_by_id: dict[int, tuple[_OpCondFn | None, DeferredInstallation | None]] = {}
    required: set[DeferredInstallation] = set()

    # node.node_id is minted once at `register_op_override` time and is
    # stable across reorder / deregister / reenable -- never regenerate it
    # here, since `_defined_native_ops` pins a fake kernel against each id.
    for node in graph:
        installation = node.installation
        node.active = filter_state is None or filter_state.check_enabled(node)
        if node.active and (
            installation is None or installation._state is not _InstallationState.FAILED
        ):
            try:
                _register_node_impl(lib, node, dispatch_key)
            except Exception as error:
                if installation is None or node.unconditional_override:
                    if installation is not None:
                        installation._fail(error)
                    raise _PreparationFailure(node, error) from error
                installation._fail(error)
                log.warning("Deferred node preparation failed", exc_info=True)

    for node in graph:
        installation = node.installation
        if (
            installation is not None
            and installation._state is _InstallationState.FAILED
        ):
            node.active = node.active and node.unconditional_override
        if node.active:
            cond = node.cond_fn
            if installation is not None:
                if node.unconditional_override:
                    required.add(installation)
                else:
                    cond = installation._condition(cond)
            route = (
                cond,
                node.node_id,
                node.try_initialize_runtime,
            )
            cond_impl.append(route)
            if (
                installation is None
                or installation._state is _InstallationState.READY
                or node.unconditional_override
            ):
                guard = (
                    node.eager_guard if installation is None else installation._guard
                )
                ident = id(installation) if installation is not None else id(guard)
                eager_records.append((ident, route))
                guards_by_id[ident] = guard, installation
        else:
            node.active = False

    overload = _resolve_overload(lib_symbol, op_symbol)

    # Tear down any existing override so either (a) the op cleanly reverts to
    # its original kernel (empty cond_impl), or (b) the subsequent `get_kernel`
    # call returns that kernel rather than a stale previously-installed
    # router.
    _destroy_override(lib_symbol, op_symbol, dispatch_key)

    # If no active conds remain for this (op, key), leave the native op
    # behavior intact and drop any decomp table entry.
    if not cond_impl:
        if overload is not None:
            _native_decomp_overrides.pop((overload, dispatch_key), None)
        return

    # Capture the prior kernel at this (op, dispatch_key) *before* we install
    # our override. The fallback path calls it via `call_boxed`, which
    # re-enters the dispatcher with the original kernel handle -- bypassing
    # our just-registered router and avoiding the recursion that would
    # otherwise appear in aten's backward formulas (e.g. bmm's backward
    # calls bmm, which would route back to us).
    #
    # An op missing from the dispatcher has already failed by this point:
    # `_register_node_impl` above needs its schema. That is what a namespace
    # whose defining module was never imported trips on.
    fallback_kernel = torch.library.get_kernel(
        f"{lib_symbol}::{op_symbol}", dispatch_key
    )

    # Build the router closures. Both share a first-match-wins loop over
    # `cond_impl`; they differ in
    #   (a) whether cond exceptions fail loudly or silently,
    #   (b) whether a matching candidate initializes its runtime, and
    #   (c) what to do when no candidate matches.
    #
    # Eager routers run on real tensors where cond exceptions indicate a
    # genuine bug. A failed runtime initialization declines that candidate so
    # routing can continue; no match falls back to the captured original kernel.
    #
    # Compile/export routers run under FakeTensor where some predicates are
    # undefined (e.g. _is_cow_tensor), so we swallow cond exceptions and treat
    # them as non-matches. They skip eager runtime initialization, and on no
    # match return NotImplemented so Inductor can use its default lowering
    # rather than recursing.
    _NO_MATCH = object()  # sentinel; impl return values of None would be valid outputs

    # Calls served by an AOT kernel embedded in the aten implementation must decline
    # the JIT route, because the router's no-match fallback lands in that kernel.
    # Checked here, once per call, rather than per cond; applies to unconditional
    # overrides too. None when the op has no AOT declaration, so those pay nothing.
    from . import aot_manifest

    coverage = aot_manifest.get_coverage(op_symbol, dispatch_key)
    eager_routes = [route for _, route in eager_records]
    guards = tuple(guards_by_id.items())
    guarded = any(guard is not None for guard, _ in guards_by_id.values())
    inactive = (_InstallationState.FAILED, _InstallationState.UNAVAILABLE)

    def eager_candidates(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> _Routes | None:
        if len(guards) == 1:
            _, (guard, installation) = guards[0]
            if (
                guard is not None
                and installation is not None
                and installation._state in inactive
            ):
                return None
            return eager_routes if guard is None or guard(*args, **kwargs) else None
        allowed = {
            ident
            for ident, (guard, installation) in guards
            if guard is None
            or (
                (installation is None or installation._state not in inactive)
                and guard(*args, **kwargs)
            )
        }
        routes = [route for guard, route in eager_records if guard in allowed]
        return routes or None

    def _dispatch(
        args,
        kwargs,
        *,
        swallow_cond_exceptions: bool,
        initialize_runtime: bool,
        candidates: _Routes = eager_routes,
    ) -> Any:
        # covers() degrades exceptions to "uncovered", so this is safe on FakeTensors.
        if coverage is not None and coverage.covers(args, kwargs):
            return _NO_MATCH
        for cond, impl_name, try_initialize_runtime in candidates:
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

    dispatch: Callable[..., Any] = _dispatch
    if required:
        requirements = tuple(required)

        symbol = f"{lib_symbol}::{op_symbol}"

        def required_dispatch(*args: Any, **kwargs: Any) -> Any:
            for installation in requirements:
                installation._require(kwargs["initialize_runtime"], symbol)
            return _dispatch(*args, **kwargs)

        dispatch = required_dispatch

    eager_dispatch = dispatch
    if guarded:

        def guarded_dispatch(
            args: tuple[Any, ...], kwargs: dict[str, Any], **options: Any
        ) -> Any:
            candidates = eager_routes
            tracing = torch.compiler.is_dynamo_compiling()
            if tracing:
                from .utils.capability import is_traced

                tensors = torch._ops._get_tensors(args, kwargs)
                tracing = not tensors or any(is_traced(tensor) for tensor in tensors)
            if not tracing:
                candidates = eager_candidates(args, kwargs)
                if candidates is None:
                    return _NO_MATCH
            return dispatch(args, kwargs, candidates=candidates, **options)

        eager_dispatch = guarded_dispatch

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

        result = eager_dispatch(
            args,
            kwargs,
            swallow_cond_exceptions=False,
            initialize_runtime=True,
        )
        if result is _NO_MATCH:
            return _fallback.call_boxed(keyset, *args, **kwargs)
        return result

    def compile_router(*args, **kwargs):
        result = dispatch(
            args,
            kwargs,
            swallow_cond_exceptions=True,
            initialize_runtime=False,
            candidates=cond_impl,
        )
        if result is _NO_MATCH:
            return NotImplemented
        return result

    # Eager path: install a fresh override for this (lib, op, key).
    if eager_routes:
        _install_override(lib_symbol, op_symbol, dispatch_key, eager_router)

    # Compile / export path: record the router in our own decomp table.
    # Callers opt in via `native_decomp_table()` -- we deliberately do NOT
    # write into torch._inductor.decomposition.decompositions (see the
    # comment on `_native_decomp_overrides` for why).
    if overload is not None:
        _native_decomp_overrides[(overload, dispatch_key)] = compile_router


@_activation_batch()
def _register_all_overrides() -> None:
    """Prepare declared graphs, then schedule deferred installation outside the lock."""
    with _registration_lock:
        for key in list(_graphs):
            graph = _graphs.get(key)
            if graph is not None:
                _register_overrides_from_graph(*key, graph, filter_state=_filter_state)


@_activation_batch()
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
