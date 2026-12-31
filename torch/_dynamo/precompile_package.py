"""
Helpers behind the multi-graph precompile: the capture of a callable into one
artifact holding every frame Dynamo produces while the caller's calls run --
the entry frame, the ``torch_dynamo_resume_in_*`` continuations graph breaks
create, and the recompiled variants of each -- stored through CompilePackage
(``torch/_dynamo/package.py``), a low-level component not meant to be used
directly. It is not ``torch.compiler.precompile``, the ahead-of-time capture
API this repository already has (``torch/_precompile.py``), which does not call
into this module; nor ``torch._dynamo.config.caching_precompile``, which caches
``torch.compile`` artifacts transparently without an explicit capture and, when
set, wraps every guard filter, this module's included (see
``default_guard_filter_fn``).

``default_guard_filter_fn`` is the guard filter a capture's serialized guards
are written under, and ``PrecompileSession`` at the end of the module is the
multi-graph capture itself. The guard tooling that reports what that filter
dropped, and the configuration a capture runs under, live in private sibling
modules: ``_capture_patches`` holds that configuration, ``_capture_summary``
records what the filter kept and dropped and turns it into the
``PrecompileSummary``, ``_guard_facts`` renders each guard the filter saw so a
frame's variants can be compared, and ``_risky_drops`` judges whether a
dropped guard can change dispatch, on top of ``_library_modules``, which tells
code torch or the stdlib ships from everything else. The filter lives here
rather than beside the serializer's pre-check in ``guards.py``: it is the
capture's policy over that pre-check, not part of it. Everything here is
internal; the filter alone is unprefixed because the capture session passes it
as the default a caller may name.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import sys
import types
from typing import Generic, ParamSpec, TYPE_CHECKING, TypeVar

import torch

from ._capture_patches import (
    _capture_config,
    _check_capture_options,
    _graph_capture_available,
    _inductor_setting,
    _tunes_at_replay,
)
from ._capture_summary import (
    _check_complete,
    _check_no_risky_drops,
    _GuardLedger,
    _is_variantless_entry_fallback,
    _variantless_entry_fallback_message,
)
from ._guard_facts import _frame_key
from .exc import PackageError
from .graph_utils import _graph_device_types
from .guards import (
    CheckFunctionManager,
    is_portable_function_guard,
    is_portable_identity_guard,
)
from .package import CompilePackage


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from typing import Any

    from torch.compiler._precompile_types import PrecompileSummary

    from .package import _BackendId, _DynamoCacheEntry
    from .precompile_context import BackendCacheArtifact
    from .types import GuardFilterEntry


def default_guard_filter_fn(guard_entries: Sequence[GuardFilterEntry]) -> list[bool]:
    """
    Drop every guard ``CheckFunctionManager.serialize_guards`` would refuse for
    its type or a derived type, and keep everything else.

    The refused types are ``UNSUPPORTED_SERIALIZATION_GUARD_TYPES``: the
    identity guards ID_MATCH, FUNCTION_MATCH, MODULE_MATCH, NN_MODULE,
    CLASS_MATCH and CLOSURE_MATCH (a function by its ``__code__`` id), plus
    DICT_VERSION and WEAKREF_ALIVE. An ID_MATCH, FUNCTION_MATCH, MODULE_MATCH or
    CLASS_MATCH is still kept when ``is_portable_identity_guard`` finds that
    its object unpickles by reference to the loading process's own: a module
    that is its ``sys.modules`` entry, a class or function that its
    ``__module__`` and ``__qualname__`` lead back to, a member of such an
    enum, or a top-level global of its ``__module__`` whose class is neither
    nested nor local and whose reduction (its ``copyreg.dispatch_table``
    entry, else ``__reduce_ex__``) names that global, such as
    ``typing.List``. The filter drops ``<locals>`` classes, modules missing from
    ``sys.modules``, ``functools.wraps`` wrappers, singletons stored as class
    attributes, and classes with a nested or local metaclass. A CLASS_MATCH on a
    namedtuple class (a tuple subclass with ``_fields`` or a generated
    ``__new__``) is kept when its ``__module__`` and ``__qualname__`` lead back
    to it, including a nested class or a class in ``__main__``; the metaclass
    may be a custom one such as ``abc.ABCMeta``. For other objects pickled by
    reference from ``__main__``, unpickling requires the serving script to
    define the object and raises ``AttributeError`` when the name is missing.
    A CLOSURE_MATCH on a plain function is kept when
    ``is_portable_function_guard`` finds that an importable module owns the
    function's globals, or that it is a namedtuple's generated ``__new__``: the
    save rewrites it into a FUNCTION_CODE_MATCH, which the loaded artifact
    checks by value against the function's code and that module (or, for
    ``__new__``, its private namespace). An ID_MATCH or CLOSURE_MATCH on a
    builtin bound to a class that unpickles by reference, like an autograd
    Function's ``apply``, is kept too: the save rewrites it into a
    NATIVE_METHOD_MATCH, which compares the value with that class's attribute by
    equality. Dropping a guard gives up on
    noticing that the guarded object was rebound, mutated or collected: rebind
    a global function whose globals no importable module owns between capture
    and load, and the artifact serves the graph traced against the old one,
    with no error (``test_default_guard_filter_through_serialize_guards``).
    Every dropped slot is reported in ``PrecompileSummary.dropped_guards``,
    once however many variants dropped it.

    The criterion is the pre-check's own: apart from those portable identity
    and function guards, a guard is dropped if its type is refused or a
    derived type is (a CONSTANT_MATCH on a code object runs through ID_MATCH),
    and TYPE_MATCH and BUILTIN_MATCH are kept whatever they derive, as the
    pre-check accepts them before it looks at derived types.
    That keeps BUILTIN_MATCH, an ``id_match_unchecked`` deriving ID_MATCH that
    the loaded artifact still checks against the loading process's builtins.

    A DICT_VERSION derived by a DICT_KEYS_MATCH is ignored. That compensates
    for a ``CheckFunctionManager`` artifact, not a property of the serializer:
    a filter sees the derived types of the pre-filter build, which runs with
    ``save_guards=False`` and so promotes the DICT_KEYS_MATCH on
    ``torch.utils._pytree.SUPPORTED_NODES`` to DICT_VERSION, while the save
    build keeps the DICT_KEYS_MATCH the pre-check accepts
    (``test_default_guard_filter_keeps_the_pytree_registry_keys_match``). A
    ``guards.py`` fix giving both builds one verdict would delete the two
    lines below. A DICT_KEYS_MATCH deriving another refused type, and any other
    type deriving DICT_VERSION, are dropped. Neither this keep nor the
    accepted-by-type branch holds under
    ``torch._dynamo.config.caching_precompile``: its wrapper around every guard
    filter trips over the same artifact and drops, with a warning, any guard
    of type ID_MATCH, WEAKREF_ALIVE or DICT_VERSION or deriving ID_MATCH or
    DICT_VERSION. It keeps direct TYPE_MATCH, BUILTIN_MATCH, CLOSURE_MATCH and
    CLASS_MATCH on namedtuple classes reachable by name when the caller's filter
    keeps them.
    The serializer accepts the first two by their own type. In particular,
    BUILTIN_MATCH normally derives ID_MATCH but still has a serializable guard.

    Passing this filter does not mean the artifact serializes: the pre-check
    also refuses a kept TYPE_MATCH on a local-scope type, which cannot be
    pickled by name. The filter keeps such a guard on purpose, so serialization
    fails loudly; dropping the TYPE_MATCH on an ``nn.Module`` of a local class
    would ship an artifact that serves a module of any class whose guarded
    attributes match
    (``test_default_guard_filter_keeps_local_type_guards_for_a_loud_refusal``).
    """
    unsupported = CheckFunctionManager.UNSUPPORTED_SERIALIZATION_GUARD_TYPES
    keep = []
    for g in guard_entries:
        derived = g.derived_guard_types
        if g.guard_type == "DICT_KEYS_MATCH":
            derived = tuple(d for d in derived if d != "DICT_VERSION")
        keep.append(
            # The pre-check's accepted-by-type pair, a literal in serialize_guards,
            # in test_aot_compile.py's keep_builtin_guards and in
            # test_precompile_package.py's _pre_check_accepts too; a type added
            # to one is not seen by the others. _pre_check_accepts leaves out the
            # portable identity branch on purpose.
            g.guard_type in ("TYPE_MATCH", "BUILTIN_MATCH")
            or (
                g.has_value
                and is_portable_identity_guard(g.guard_type, derived, g.value)
            )
            or (g.has_value and is_portable_function_guard(g.guard_type, g.value))
            or (
                g.guard_type not in unsupported
                and not any(d in unsupported for d in derived)
            )
        )
    return keep


@dataclasses.dataclass
class _CompileGraphBreakOps:
    """The graph-break ops one compile of ``code`` ran eagerly, with the device
    type of each of their inputs. _CapturePackage keeps them only if the
    compile records a guarded code or falls back to eager, so a bypassed
    compile's ops are dropped like its backend graphs."""

    code: types.CodeType | None = None
    names: set[tuple[str, str]] = dataclasses.field(default_factory=set)
    devices: set[tuple[tuple[str, str], str]] = dataclasses.field(default_factory=set)

    def record(
        self, op: object, failed_op: object, device_types: frozenset[str]
    ) -> None:
        """Record the ops a graph break on ``op`` runs eagerly on ``device_types``
        (see CompilePackage.add_graph_break_op)."""
        from torch._precompile import _overload_names

        names = _overload_names(op)
        has_kernel = torch._C._dispatch_has_kernel_for_dispatch_key
        backend_keys = [torch._C._dispatch_key_for_device(t) for t in device_types]

        def runs_own_kernel(qualname: str) -> bool:
            if has_kernel(qualname, "CompositeExplicitAutograd"):
                return True
            return bool(backend_keys) and all(
                has_kernel(qualname, k) for k in backend_keys
            )

        # Eagerly, op calls failed_op only if it decomposes into it; otherwise
        # only op's fake impl does.
        qualnames = [f"{n}.{o}" if o else n for n, o in names]
        if not qualnames or not all(map(runs_own_kernel, qualnames)):
            names |= _overload_names(failed_op)
        self.names |= names
        self.devices |= set(itertools.product(names, device_types))


class _CapturePackage(CompilePackage):
    """A CompilePackage that remembers which frames compiled any compute.

    A frame is recorded once any compile of it registers a backend graph or a
    graph-break continuation, or traces a graph that output_graph bypasses before
    registering it, whether or not that compile is later bypassed.
    """

    records_graph_break_ops = True

    def __init__(self, fn: Callable[..., Any]) -> None:
        super().__init__(fn)
        self.computing_frames: set[tuple[str, str, int]] = set()
        # The operators each backend graph calls, by backend id, and those Dynamo
        # graph-breaks on and runs eagerly, for any reason.
        # Not recorded: the ops of a torch._dynamo.disable'd function; in a frame Dynamo
        # falls back on or cannot resume (a graph break in a loop or a try block), every
        # op but the one it graph-broke on; under the eager backend the ops of a custom
        # op's backward formula, which no graph holds; under cpp_wrapper the ops only
        # Inductor's code calls (inserted by a post-grad pass, or in the backward),
        # which it names in C++ strings; and those of a bypassed compile, whose frame
        # serving re-traces under allow_serve_time_compiles=True. The artifact adds the
        # ops Inductor's Python code calls.
        self.op_names: dict[str, set[tuple[str, str]]] = {}
        # The device types each backend graph runs on, by backend id.
        self.device_types: dict[str, frozenset[str]] = {}
        self.graph_break_op_names: set[tuple[str, str]] = set()
        # Each graph-break op's name with the device type of each of its inputs.
        self.graph_break_op_devices: set[tuple[tuple[str, str], str]] = set()
        self._compile_ops = _CompileGraphBreakOps()

    def note_compute(self) -> None:
        if self._current_entry is not None:
            self.computing_frames.add(_frame_key(self._current_entry.python_code))

    def _add_backend_id(
        self, backend_id: _BackendId, backend: Any | None = None
    ) -> None:
        self.note_compute()
        super()._add_backend_id(backend_id, backend)

    def add_backend_graph(self, backend_id: str, gm: torch.fx.GraphModule) -> None:
        from torch._precompile import _op_names

        self.op_names[backend_id] = _op_names(gm)
        self.device_types[backend_id] = _graph_device_types(gm.graph)

    def add_graph_break_op(
        self,
        op: object,
        failed_op: object = None,
        device_types: frozenset[str] = frozenset(),
    ) -> None:
        self._compile_ops.record(op, failed_op, device_types)

    def _keep_compile_ops(self) -> None:
        self.graph_break_op_names |= self._compile_ops.names
        self.graph_break_op_devices |= self._compile_ops.devices

    @contextlib.contextmanager
    def code_context(
        self, code: types.CodeType, global_scope: dict[str, object] | None = None
    ) -> Iterator[None]:
        self._compile_ops = _CompileGraphBreakOps(code)
        with super().code_context(code, global_scope):
            yield

    def add_guarded_code(
        self,
        guards_state: bytes,
        dynamo_code: types.CodeType,
        compile_on_one_rank: bool = False,
    ) -> None:
        super().add_guarded_code(guards_state, dynamo_code, compile_on_one_rank)
        self._keep_compile_ops()

    def record_eager_fallback(self, code: types.CodeType) -> None:
        super().record_eager_fallback(code)
        # Only the ops of the compile that gave up on this frame, not those a
        # bypassed compile of another frame left behind.
        if code is self._compile_ops.code:
            self._keep_compile_ops()
        self._compile_ops = _CompileGraphBreakOps()

    def add_resume_function(
        self,
        python_code: types.CodeType,
        python_module: str,
        function_name: str,
    ) -> None:
        self.note_compute()
        super().add_resume_function(python_code, python_module, function_name)

    def op_devices(
        self, backends: dict[str, BackendCacheArtifact[Any]]
    ) -> dict[tuple[str, str], set[str]]:
        """Each op the captured frames run, with the device types it runs on.

        A graph-break op runs eagerly on its inputs' devices, or on those of any
        compiled frame, and a graph's ops on the graph's devices.
        """
        from torch._functorch._aot_autograd.aot_autograd_result import (
            BundledAOTAutogradCacheArtifact,
        )
        from torch._inductor.output_code import CompiledFxGraph
        from torch._precompile import _called_op_names

        op_devices: dict[tuple[str, str], set[str]] = {
            n: set(self._device_types) for n in self.graph_break_op_names
        }
        for n, t in self.graph_break_op_devices:
            op_devices.setdefault(n, set()).add(t)
        for backend_id, artifact in backends.items():
            # Unlike a make_fx capture, the graph's ops stay even if Inductor
            # decomposed them, since the frame's guards can name them.
            names = set(self.op_names.get(backend_id, ()))
            if isinstance(artifact, BundledAOTAutogradCacheArtifact):
                # Inductor's code also calls the ops a post-grad pass inserted,
                # and those of the backward.
                compiled = (artifact.content.compiled_fw, artifact.content.compiled_bw)
                for result in (c.result for c in compiled if c is not None):
                    if isinstance(result, CompiledFxGraph):
                        names |= _called_op_names(result.source_code)
            for n in names:
                op_devices.setdefault(n, set()).update(
                    self.device_types.get(backend_id, ())
                )
        return op_devices


@dataclasses.dataclass(frozen=True)
class _CustomOpSections:
    """The custom op sections of a multigraph artifact."""

    # The modules the driver imports before it checks the ops.
    modules: tuple[str, ...]
    # The custom ops the captured frames run.
    ops: tuple[tuple[str, str], ...]
    # The kernel keys checked for each op in ``ops``.
    keys: dict[tuple[str, str], tuple[str, ...]]


class _CapturedBackends:
    """The backend artifacts a capture's calls compiled, by backend id."""

    def __init__(self, package: _CapturePackage, backend_name: str) -> None:
        self._package = package
        self._backend_name = backend_name
        self._artifacts: dict[_BackendId, BackendCacheArtifact[Any]] = {}

    def take(self) -> None:
        """Move this capture's backend artifacts out of the process-global list.

        The AOTAutograd cache records a bundled entry under each graph's backend
        id as the graph compiles; taking them after every call keeps another
        capture's ``PrecompileContext.clear()`` between calls from losing them.
        """
        from torch._dynamo.precompile_context import PrecompileContext

        for backend_id in self._package.cache_entry().backend_ids:
            if backend_id not in self._artifacts:
                artifact = PrecompileContext.take_artifact(backend_id)
                if artifact is not None:
                    self._artifacts[backend_id] = artifact

    def collect(self) -> dict[str, BackendCacheArtifact[Any]]:
        """The compiled subgraphs this capture produced, keyed by backend id."""
        from torch._dynamo.aot_compile_types import (
            BundledAOTAutogradSerializableCallable,
            SerializableCallable,
        )
        from torch._dynamo.eval_frame import innermost_fn
        from torch._dynamo.output_graph import noop_graph_call
        from torch._dynamo.precompile_context import (
            EagerCacheArtifact,
            SerializableCallableCacheArtifact,
        )
        from torch._functorch._aot_autograd.aot_autograd_result import (
            BundledAOTAutogradCacheArtifact,
        )
        from torch._functorch.aot_autograd import (
            _backend_id_of_returned as aot_backend_ids,
        )
        from torch._inductor.output_code import CompiledFxGraph

        self.take()
        entry = self._package.cache_entry()
        collected: dict[str, BackendCacheArtifact[Any]] = {}
        missing: list[_BackendId] = []
        for backend_id in sorted(entry.backend_ids):
            artifact = self._artifacts.get(backend_id)
            backend = self._package.cached_backends.get(backend_id)
            if isinstance(backend, SerializableCallable):
                # What the backend returned, over a graph AOTAutograd filed
                # while the backend compiled.
                artifact = SerializableCallableCacheArtifact(backend_id, backend)
            elif artifact is None and backend is not None:
                # An eager "backend" is an fx graph with no compiled artifact of
                # its own, and output_graph short-circuits an empty graph to
                # noop_graph_call without filing anything under its id, which
                # the bytecode still names; both are carried as-is.
                if self._backend_name == "eager" or backend is noop_graph_call:
                    artifact = EagerCacheArtifact(key=backend_id, content=backend)
            if artifact is None:
                missing.append(backend_id)
            else:
                collected[str(backend_id)] = artifact
        if missing:
            hint = "Check TORCH_LOGS=+aot for the bypass reason."
            if self._backend_name not in ("inductor", "eager"):
                hint += (
                    " A custom backend has to compile through AOTAutograd, with "
                    "compilers that return an OutputCode that pickles, or return "
                    "a torch._dynamo.aot_compile_types.SerializableCallable. A "
                    "registered backend is given by its name."
                )
            raise PackageError(
                f"precompile captured {len(entry.backend_ids)} backend graph(s) but "
                f"{len(missing)} of them recorded no serializable artifact: "
                f"{missing}. A graph reaches the artifact through the AOTAutograd "
                "cache (bundled_autograd_cache) or as the SerializableCallable its "
                f"backend returned; one with neither cannot be served. {hint}"
            )
        if self._backend_name != "inductor":
            for backend_id in entry.backend_ids:
                artifact = collected[str(backend_id)]
                returned = self._package.cached_backends.get(backend_id)
                if isinstance(artifact, BundledAOTAutogradCacheArtifact):
                    # The artifact holds what AOTAutograd returned alone, not a
                    # wrapper a backend put around it.
                    inner = None if returned is None else innermost_fn(returned)
                    if (
                        not isinstance(inner, types.FunctionType)
                        or aot_backend_ids.get(inner) != backend_id
                    ):
                        raise PackageError(
                            f"the {self._backend_name!r} backend compiled graph "
                            f"{backend_id} through AOTAutograd but returned another "
                            "callable, which the artifact would leave out. Return "
                            "the callable the AOTAutograd backend returns."
                        )
                # What AOTAutograd compiled: the entry it filed under the graph's
                # id and, for a backend that compiled a copy of the graph, the
                # one in the BundledAOTAutogradSerializableCallable it returned.
                filed = self._artifacts.get(backend_id)
                entries = []
                if isinstance(filed, BundledAOTAutogradCacheArtifact):
                    entries.append(filed.content)
                if isinstance(returned, BundledAOTAutogradSerializableCallable):
                    entries.append(returned.compiled_fn.serialize())
                compiled = [c for e in entries for c in (e.compiled_fw, e.compiled_bw)]
                if any(isinstance(c.result, CompiledFxGraph) for c in compiled if c):
                    # Freezing and loading Inductor's kernels is set up from the
                    # capture's backend, before anything compiles.
                    raise PackageError(
                        f"the {self._backend_name!r} backend compiled graph "
                        f"{backend_id} with Inductor, which precompile saves only "
                        "for backend='inductor'. Capture with backend='inductor', "
                        "and give Inductor's settings as mode= or options=."
                    )
        return collected


_P = ParamSpec("_P")
_R = TypeVar("_R")


class PrecompileSession(Generic[_P, _R]):
    """A caller-driven multi-graph capture in progress.

    Enter it to get the callable to exercise, call that with real inputs inside
    the block, and :meth:`snapshot_artifact` renders everything captured so far as
    a ``(python_code, cache)`` pair. The calls run under ``_capture_config``, so
    every AOTAutograd graph reaches the artifact as a bundled cache entry, and
    under the package's guard filter, which this session wraps to record what it
    kept and dropped for the :class:`PrecompileSummary`.

    The artifact is STANDALONE: it rebuilds each captured frame from its code
    object and guard trees (see ``torch._precompile_driver._build_multigraph_forward``)
    and installs nothing, unless the entry cannot reach a frame through a
    graph-break continuation -- one entered by an ordinary call, such as a child
    module's forward that graph-breaks. That artifact is rendered installed-mode
    instead (see ``torch._precompile_driver._build_installed_forward``).
    """

    def __init__(
        self,
        fn: Callable[_P, _R],
        *,
        backend: str | Callable[..., Any] = "inductor",
        options: dict[str, Any] | None = None,
        guard_filter_fn: Callable[[Sequence[GuardFilterEntry]], Sequence[bool]]
        | None = None,
        recompile_limit: int = 256,
        dynamic: bool | None = None,
    ) -> None:
        self._fn = fn
        self._backend = backend
        # The options of a capture given mode= or options=.
        self._options = options
        if options:
            # The backend takes them as it does under torch.compile.
            self._backend = torch._TorchCompileWrapper(backend, None, options, dynamic)
        if isinstance(backend, str):
            self._backend_name = backend
        elif isinstance(backend, torch._TorchCompileInductorWrapper):
            self._backend_name = backend.compiler_name
            self._options = backend.config
            _check_capture_options(backend.config)
        else:
            # Qualified, so a callable is never taken for a registered backend.
            named = backend if hasattr(backend, "__qualname__") else type(backend)
            self._backend_name = f"{named.__module__}.{named.__qualname__}"
        # What every captured call holds torch._inductor.config to, read here (the
        # options over the ambient config). cudagraph_trees decides whether a graph
        # can compile for CUDA graphs and, at load, how it is wrapped, so one value
        # holds for the whole capture and is recorded.
        self._inductor_pins: dict[str, bool] = {}
        # The capture's CUDA graph settings, resolved here like the pins: the
        # artifact records them beside its options, for a serve-time compile.
        self._cudagraph_options: dict[str, bool] = {}
        self.tunes_at_replay = False
        if self._backend_name == "inductor":
            options = self._options or {}
            # Decided once, from incremental_autotune as the compiles see it. An
            # ambient value is held too, so every kernel gets the plugin (or
            # not) that the decision assumed.
            self.tunes_at_replay = _tunes_at_replay(options)
            if "incremental_autotune" not in options:
                incremental = _inductor_setting(options, "incremental_autotune")
                self._inductor_pins["incremental_autotune"] = bool(incremental)
            trees = _inductor_setting(options, "triton.cudagraph_trees")
            self._inductor_pins["triton.cudagraph_trees"] = bool(trees)
            # Dynamo reads triton.cudagraphs too: under it a Python float argument
            # is specialized rather than passed as a CPU scalar tensor. A
            # partitioned graph copies that scalar to the device outside its CUDA
            # graph, but it keeps an unpartitioned graph out of CUDA graphs, so
            # only an unpartitioned CUDA graph capture is traced under the flag
            # (mode and options reach Inductor alone, as under torch.compile),
            # and stays unpartitioned. A process that can run no CUDA graph has
            # nothing to specialize the floats for.
            cudagraphs = _inductor_setting(options, "triton.cudagraphs")
            unpartitioned = not _inductor_setting(options, "graph_partition")
            if cudagraphs and unpartitioned and _graph_capture_available():
                self._inductor_pins["triton.cudagraphs"] = True
                self._inductor_pins["graph_partition"] = False
            elif "triton.cudagraphs" not in options:
                # Read from the ambient config, so held like cudagraph_trees (an
                # option reaches every compile by itself): the captured calls
                # compile with the setting the artifact records.
                self._inductor_pins["triton.cudagraphs"] = bool(cudagraphs)
            self._cudagraph_options = {
                "triton.cudagraphs": bool(cudagraphs),
                "triton.cudagraph_trees": bool(trees),
            }
        self._recompile_limit = recompile_limit
        self._dynamic = dynamic
        self._custom_guard_filter = guard_filter_fn is not None
        self._guards = _GuardLedger()
        self._capture_errors: list[str] = []
        self._package = _CapturePackage(fn)
        self._backends = _CapturedBackends(self._package, self._backend_name)
        self._guard_filter_fn = self._recording_filter(
            default_guard_filter_fn if guard_filter_fn is None else guard_filter_fn
        )
        self._compiled: Callable[_P, _R] | None = None
        self._entered = False
        self._finished = False
        # What earlier snapshots warned about, so a save() warns only when it is new.
        self._warned_ops: set[tuple[str, object]] = set()

    def _recording_filter(
        self,
        inner: Callable[[Sequence[GuardFilterEntry]], Sequence[bool]],
    ) -> Callable[[Sequence[GuardFilterEntry]], Sequence[bool]]:
        """Record what the filter kept and dropped, per compilation, in the
        guard ledger. One filter call is one compilation, and the package knows
        which frame is being compiled.
        """

        def filter_fn(entries: Sequence[GuardFilterEntry]) -> Sequence[bool]:
            decisions = list(inner(entries))
            # A drop the default filter would not have made is risky by
            # construction: nothing here can say what the caller gave up.
            default_kept = (
                default_guard_filter_fn(entries)
                if self._custom_guard_filter
                else decisions
            )
            current = self._package.current_entry
            key = (
                _frame_key(current.python_code)
                if current is not None
                else ("<unknown>", "<unknown>", 0)
            )
            self._guards.record(key, entries, decisions, default_kept)
            return decisions

        return filter_fn

    def __enter__(self) -> Callable[_P, _R]:
        if self._entered:
            raise PackageError(
                "PrecompileSession cannot be re-entered; start a new capture."
            )
        self._entered = True
        # Its own cache region: a function captured (or compiled) earlier in
        # this process would otherwise serve its existing cache entries, and
        # this package would record nothing.
        self._compiled = torch._dynamo.optimize(
            self._backend,
            package=self._package,
            guard_filter_fn=self._guard_filter_fn,
            dynamic=self._dynamic,
            recompile_limit=self._recompile_limit,
            isolate_recompiles=True,
        )(self._fn)
        return self._call

    def _call(self, *args: _P.args, **kwargs: _P.kwargs) -> _R:
        if self._compiled is None or self._finished:
            raise PackageError("PrecompileSession is not active")
        # The compiler configuration is per call, not per block: user code
        # between calls (optimizer.step, data loading, save()) runs in the
        # ambient configuration. The ambient accumulated limit is raised so the
        # explicit per-frame limit is the effective one.
        limit = max(
            self._recompile_limit, torch._dynamo.config.accumulated_recompile_limit
        )
        lowers_kernels = self._backend_name == "inductor"
        try:
            with (
                _capture_config(
                    lowers_kernels=lowers_kernels,
                    inductor_pins=self._inductor_pins,
                    tunes_at_replay=self.tunes_at_replay,
                    custom_backend=self._backend_name not in ("inductor", "eager"),
                ),
                torch._dynamo.config.patch(accumulated_recompile_limit=limit),
            ):
                return self._compiled(*args, **kwargs)
        except Exception as e:
            message = f"{type(e).__name__}: {e}"
            if message not in self._capture_errors:
                self._capture_errors.append(message)
            raise
        finally:
            self._backends.take()

    def __exit__(self, *exc: object) -> None:
        self._finished = True
        self._compiled = None

    def _served_entry(
        self,
    ) -> tuple[_DynamoCacheEntry, frozenset[tuple[str, str, int]]]:
        """The entry to render, and the frames it serves eagerly.

        A frame Dynamo compiled on its own can hold no graph at all. Dynamo
        skips most frames that trace no ops, under a capture as under
        torch.compile, and those are eager fallbacks with no variant; it still
        compiles one whose locals hold an nn.Module class, for example. Such a
        frame's variants fold what they read into constants behind guards,
        so one that lost a guard to the filter, or whose guards could not be
        serialized at all (a bypass), could serve a stale answer or none.
        Running its original bytecode instead is always correct and gives up
        no compiled code, which is how torch.compile treats a frame that traced
        no ops. Such a frame is rendered with no variants and not bypassed:
        install() skips it and everything it calls (its variants inlined its
        Python callees, which have no entries of their own to serve), and the
        standalone driver runs it as plain Python. The entry frame is left alone, since the artifact serves it.
        """
        entry = self._package.cache_entry()
        lossy = self._guards.lossy_frames()
        computing = self._package.computing_frames
        eager: set[tuple[str, str, int]] = set()
        codes = list(entry.codes)
        for i, code in enumerate(codes[1:], start=1):
            key = _frame_key(code.python_code)
            if (
                code.has_compile_id
                and key not in computing
                and (code.bypassed or (code.guarded_codes and key in lossy))
            ):
                codes[i] = dataclasses.replace(
                    code,
                    guarded_codes=[],
                    bypassed=False,
                    skip_recursive=True,
                    eager_fallback=False,
                )
                eager.add(key)
        return dataclasses.replace(entry, codes=codes), frozenset(eager)

    def summary(self) -> PrecompileSummary:
        """Coverage and guard information for everything captured so far."""
        return self._guards.summarize(*self._served_entry(), self._capture_errors)

    def _gated_summary(
        self,
        *,
        require_complete: bool,
        require_no_risky_drops: bool,
    ) -> PrecompileSummary:
        """Run the coverage and guard gates, or raise saying which one failed."""
        entry, eager = self._served_entry()
        summary = self._guards.summarize(entry, eager, self._capture_errors)
        if _is_variantless_entry_fallback(entry):
            # The artifact build refuses this too, so no flag is a way out; say
            # so rather than suggest one. Checked before every other gate and
            # whatever require_complete says: the entry did run, and the later
            # gates either suggest a flag or say it never ran.
            name = entry.codes[0].python_code.co_name
            raise PackageError(
                f"{_variantless_entry_fallback_message(name)} The artifact build "
                f"refuses this whatever require_complete says."
            )
        if require_no_risky_drops:
            _check_no_risky_drops(summary)
        if require_complete:
            _check_complete(summary)
        return summary

    def snapshot_artifact(
        self,
        *,
        require_complete: bool = True,
        require_no_risky_drops: bool = True,
    ) -> tuple[str, bytes]:
        """Render everything captured SO FAR as ``(python_code, cache)``.

        Leaves the session able to capture more, which is what lets a capture
        checkpoint mid-block. The gates run first, so a refusal renders nothing.
        Under inductor the cache half bundles whatever ``CacheArtifactManager``
        recorded, so run the session under ``with_fresh_cache()`` (``capture()``
        does) to keep it to this session's compiles.
        """
        from torch._precompile import _build_multigraph_artifact

        summary = self._gated_summary(
            require_complete=require_complete,
            require_no_risky_drops=require_no_risky_drops,
        )
        backends = self._backends.collect()
        op_devices = self._package.op_devices(backends)
        entry = self._served_entry()[0]
        sections = self._custom_op_sections(entry, op_devices)
        options = self._options
        if self._cudagraph_options:
            options = {**self._cudagraph_options, **(options or {})}
        return _build_multigraph_artifact(
            entry,
            backends,
            summary,
            self._backend_name,
            self._fn,
            custom_op_modules=sections.modules,
            custom_ops=sections.ops,
            custom_op_keys=sections.keys,
            cudagraph_config=self._cudagraph_config(backends),
            options=options,
        )

    def _cudagraph_config(
        self, backends: dict[str, BackendCacheArtifact[Any]]
    ) -> dict[str, dict[str, bool]]:
        """Per Inductor backend, the config load post-compiles it under.

        CUDA graphs are on if one of the backend's graphs compiled with them asked
        for. Such a graph then runs as one, or is reported as skipped again if it
        cannot, and a graph that did not ask is not counted as skipped. Each
        record also holds the cudagraph_trees the capture's compiles were held to.
        """
        from torch._functorch._aot_autograd.aot_autograd_result import (
            BundledAOTAutogradCacheArtifact,
        )
        from torch._inductor.output_code import CompiledFxGraph

        config: dict[str, dict[str, bool]] = {}
        for backend_id, artifact in backends.items():
            if not isinstance(artifact, BundledAOTAutogradCacheArtifact):
                continue
            compiled = (artifact.content.compiled_fw, artifact.content.compiled_bw)
            graphs = [c.result for c in compiled if c is not None]
            flags = [
                g.cudagraphs_requested for g in graphs if isinstance(g, CompiledFxGraph)
            ]
            if flags:
                trees = self._inductor_pins["triton.cudagraph_trees"]
                config[backend_id] = {
                    "triton.cudagraphs": any(flags),
                    "triton.cudagraph_trees": trees,
                }
        return config

    def _custom_op_sections(
        self,
        entry: _DynamoCacheEntry,
        op_devices: dict[tuple[str, str], set[str]],
    ) -> _CustomOpSections:
        """The artifact's custom op sections for the ops in ``op_devices``.

        Warns about unregistered ops, but only those no earlier snapshot of this
        session warned about.
        """
        from torch._precompile import (
            _custom_op_modules,
            _custom_ops,
            _device_kernel_keys,
            _KERNEL_KEYS,
            _multigraph_frames,
            _served_modules,
            _warn_unregistered_ops,
        )

        ops = _custom_ops(op_devices)
        # An op no compiled graph names a device for is checked on every key.
        keys = {
            n: _device_kernel_keys(op_devices[n]) if op_devices[n] else _KERNEL_KEYS
            for n in ops
        }
        found = _custom_op_modules(keys)
        served: set[str] = set()
        mapped = any(m.partition(".")[0] != "torch" for m in found.modules)
        if found.unrecorded or found.unrecorded_kernels or mapped:
            # A module the frames run in, which the driver imports only after the ops
            # are checked, may register a kernel over an override's, or an op or kernel
            # with no known module (one registered from __main__, a C++ extension).
            # Torch's own ops skip this.
            served = _served_modules(_multigraph_frames(entry)) - {"__main__"}
        wanted = {*found.modules, *served}
        modules = tuple(m for m in sys.modules if m in wanted)
        fields = ("lazy", "unrecorded", "untracked_kernels")
        warned = {(f, x) for f in fields for x in getattr(found, f)}
        if not warned <= self._warned_ops:
            self._warned_ops |= warned
            _warn_unregistered_ops(found, tuple(sorted(served - set(found.modules))))
        return _CustomOpSections(modules, ops, keys)


def precompile_capture(
    fn: Callable[_P, _R],
    *,
    backend: str | Callable[..., Any] = "inductor",
    options: dict[str, Any] | None = None,
    guard_filter_fn: Callable[[Sequence[GuardFilterEntry]], Sequence[bool]]
    | None = None,
    recompile_limit: int = 256,
    dynamic: bool | None = None,
) -> PrecompileSession[_P, _R]:
    """Begin capturing ``fn`` into a multi-graph artifact.

    ``recompile_limit`` defaults well above Dynamo's usual 8 because a precompile
    deliberately wants one compiled variant per condition, whereas the normal
    limit exists to catch runaway recompilation. ``guard_filter_fn`` applies to
    the runtime guards as well as the serialized ones, so a dropped guard never
    triggers a recompile during capture, just as it cannot pick a graph at serve
    time.
    """
    if isinstance(fn, functools.partial):
        raise PackageError(
            "precompile cannot capture a partial. Pass the underlying function "
            "and give its bound arguments as call arguments."
        )
    if isinstance(fn, torch.nn.Module):
        # Dynamo compiles the module through its own wrapper frame, whose graphs
        # close over the module; a standalone artifact cannot rebuild that.
        raise PackageError(
            "precompile cannot capture an nn.Module directly: capture the function "
            "that CALLS the model, e.g. a module-level 'def step(model, x): return "
            "model(x)'."
        )
    if isinstance(fn, types.MethodType):
        # The artifact rebuilds fn from its code object, which takes the
        # receiver as its first argument: served, it would not take fn's calls.
        raise PackageError(
            "precompile cannot capture a bound method: capture a module-level "
            "function that takes the receiver as an argument, e.g. 'def step(model, "
            "x): return model(x)'."
        )
    return PrecompileSession(
        fn,
        backend=backend,
        options=options,
        guard_filter_fn=guard_filter_fn,
        recompile_limit=recompile_limit,
        dynamic=dynamic,
    )
