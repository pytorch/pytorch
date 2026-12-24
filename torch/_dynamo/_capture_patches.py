"""
The compiler configuration a precompile capture runs under: ``_capture_config``
for the calls of a multi-graph capture, the Triton pins both precompile
tracers lower under (``_frozen_kernel_config``, ``FROZEN_KERNEL_PINS``) and the
checks that refuse capture options overriding them, and the frame converter
that compiles a package's frames with ``allow_empty_graphs``.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING

import torch
import torch._functorch.config as functorch_config

from .convert_frame import ConvertFrame
from .exc import PackageError


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from typing import NoReturn

    from .convert_frame import ConvertFrameReturn
    from .hooks import Hooks
    from .repro.after_dynamo import WrapBackendDebug
    from .types import CacheEntry, DynamoFrameType
    from .variables.builder import FrameStateSizeEntry


log = logging.getLogger(__name__)

# Built once: config.patch() allocates a class and a ContextVar each time it is
# called, and this runs on every frame Dynamo compiles for a package.
_ALLOW_EMPTY_GRAPHS = torch._dynamo.config._make_closure_patcher(
    allow_empty_graphs=True
)


# The Triton settings _frozen_kernel_config pins. A capture's options apply
# inside that patch, so both tracers refuse any that override them.
FROZEN_KERNEL_PINS = {"triton.autotune_at_compile_time": True, "triton.multi_kernel": 0}


def _tunes_at_replay(options: Mapping[str, object]) -> bool:
    """Whether a DynamoTracer capture compiling with ``options`` leaves kernel
    tuning to the replay.

    Under incremental autotuning the artifact ships every candidate config of
    a kernel that is not tuned down to one, and the replay times them on its
    own launches. ``incremental_autotune`` is read as the capture's compiles
    see it (see _inductor_setting): that is what gives a kernel the plugin.
    """
    from torch._inductor.runtime.triton_heuristics import incremental_autotune_plugin

    incremental = _inductor_setting(options, "incremental_autotune")
    return bool(incremental) and incremental_autotune_plugin() is not None


def _frozen_kernel_config(*, tunes_at_replay: bool = False) -> dict[str, object]:
    """The Triton config both precompile tracers lower under.

    A frozen DynamoTracer artifact replays each kernel with one recorded
    config, so every kernel is tuned before replay, unless ``tunes_at_replay``
    (see _tunes_at_replay). A nonzero
    ``triton.multi_kernel`` is turned off: a multi-kernel picks its sub-kernel
    when the loaded module runs, by benchmarking at first launch or from the
    serving process's ``triton.multi_kernel``, which a frozen artifact cannot
    record. Warns once for each user value overridden.
    """
    import torch._inductor.config as inductor_config

    frozen: dict[str, object] = {}
    if not tunes_at_replay:
        if inductor_config.triton.autotune_at_compile_time is False:
            torch._logging.warning_once(
                log,
                "precompile capture overrides triton.autotune_at_compile_time=False: "
                "every kernel is tuned during capture, before the artifact is written",
            )
        frozen["triton.autotune_at_compile_time"] = True
    if multi_kernel := inductor_config.triton.multi_kernel:
        torch._logging.warning_once(
            log,
            f"precompile capture overrides triton.multi_kernel={multi_kernel} to 0: "
            "a frozen artifact cannot record which sub-kernel a multi-kernel "
            "picks when it first runs",
        )
        frozen["triton.multi_kernel"] = 0
    return frozen


# The Inductor settings _capture_config pins. The options of a session's
# Inductor wrapper apply inside this patch, so the session refuses any that
# override them.
CAPTURE_INDUCTOR_PATCH = {"bundled_autotune_remote_cache": False}

# Options under which a compile saves no cache entry. A DynamoTracer artifact
# ships the cache entries each graph's compile saves, so a capture refuses them.
UNCACHED_INDUCTOR_OPTIONS = ("freezing", "force_disable_caches", "fx_wrapper")


def _check_capture_options(options: Mapping[str, object]) -> None:
    uncached = [k for k in UNCACHED_INDUCTOR_OPTIONS if options.get(k)]
    if uncached:
        raise PackageError(
            f"a DynamoTracer capture cannot compile with {uncached} on: such a "
            "compile saves no cache entry, and the artifact is built from the "
            "cache entries each graph's compile saves."
        )
    pinned = CAPTURE_INDUCTOR_PATCH.items()
    overridden = {k: v for k, v in pinned if options.get(k, v) != v}
    if overridden:
        raise PackageError(
            f"a DynamoTracer capture always compiles with {overridden}: an "
            "eager backward lowering fails on a remote autotune cache miss."
        )
    pins = dict(FROZEN_KERNEL_PINS)
    if _tunes_at_replay(options):
        del pins["triton.autotune_at_compile_time"]
    frozen = {k: v for k, v in pins.items() if options.get(k, v) != v}
    if frozen:
        raise PackageError(
            f"a DynamoTracer capture always compiles with {frozen}: the artifact "
            "replays each kernel with the one config tuned during the capture."
        )


def _inductor_setting(options: Mapping[str, object], key: str) -> object:
    # An Inductor setting as a capture's compiles see it: the capture's options
    # over the ambient config.
    import torch._inductor.config as inductor_config

    return options.get(key, getattr(inductor_config, key))


def _graph_capture_available() -> bool:
    # Whether this process has an accelerator Inductor can capture graphs on
    # (CUDA, or one with a registered Graph Trees backend): without one, no
    # graph compiled here runs as a CUDA graph.
    from torch._inductor.graph_tree_backend import is_graph_tree_backend_available

    return torch.accelerator.is_available() and is_graph_tree_backend_available()


@contextlib.contextmanager
def _capture_config(
    *,
    lowers_kernels: bool,
    inductor_pins: Mapping[str, bool] | None = None,
    tunes_at_replay: bool = False,
    custom_backend: bool = False,
) -> Iterator[None]:
    """The compiler configuration a multi-graph capture's calls run under.

    Backends serialize into the artifact (``bundled_autograd_cache``) rather
    than the process-local inductor cache. The backward lowers eagerly:
    AOTAutograd otherwise defers it to the first ``.backward()``, and a graph
    compiled with grad enabled whose backward was never lowered is never saved,
    so a capture that never makes one -- a training step, or an inference call
    made outside ``torch.no_grad()`` -- would record no backend at all. Such an
    inference call therefore compiles a backward too, and a backward the
    backend cannot compile fails the capture; capturing under
    ``torch.no_grad()`` avoids both.
    Triton kernels autotune while their graph lowers, on generated example
    inputs, as standalone_compile does: a backward no captured call runs would
    otherwise keep every candidate config, and the artifact can only freeze a
    kernel tuned down to one. This covers forward kernels too, which tune on
    synthetic inputs at capture rather than on first launch: replay runs
    frozen configs, so every kernel's config must be chosen before replay
    anyway. Each kernel's synthetic arguments are allocated while the captured
    forward's tensors are still live, so peak device memory during capture
    grows by roughly the backward's working set. With ``tunes_at_replay``
    kernels tune on their launches instead (see _tunes_at_replay), and a
    kernel incremental autotuning does not cover that no captured call
    launches keeps its first candidate config.
    ``triton.multi_kernel`` is off (see _frozen_kernel_config). These Triton
    overrides, and their warnings, apply only when ``lowers_kernels``: an
    eager-backend capture lowers no kernels.
    Under ``cpp_wrapper`` the forced flag also turns off
    ``triton.autotune_cublasLt`` (``get_cpp_wrapper_config``). Captured graphs
    keep ``aten.repeat_interleave.Tensor`` as an aten fallback rather than
    decomposing it, since its output depends on the data in ``repeat``.
    The bundled autotune remote cache stays off: AutotuneCacheBundler keeps one
    bundle per compile context, left open on a remote-cache miss until the
    first compiled call, but eager lowering compiles the forward and the
    backward in one context before either runs, so on a miss the backward
    fails opening its own. Every eager backward lowering can hit this, not only
    capture's; CompilePackage.install() turns it off for the same reason.
    ``allow_empty_graphs`` keeps an empty graph as a compiled frame so its
    guards reach the artifact; it also extends the lifetime of objects the frame
    holds -- with it on, a weakref callback on a value the frame captured does
    not fire when the caller drops its reference (test/dynamo/test_repros.py
    ReproTests.test_weakref_callback).
    ``inductor_pins`` are the Inductor settings a session reads once, when it
    is created, and holds every captured call to; ``tunes_at_replay`` is
    decided then too.
    A ``custom_backend`` (neither Inductor nor eager) saves through the
    AOTAutograd cache whatever its compilers are (``force_autograd_cache``), as
    under ``torch._dynamo.aot_compile``: AOTAutograd otherwise consults the
    cache only for Inductor's compilers.

    Every scope patches and restores for itself: ``config.patch`` is re-entrant
    and per-thread, so nested scopes unwind in order and a worker thread sees
    only its own.
    """
    if torch.compiler.config.force_disable_caches:
        raise PackageError(
            "Cannot precompile with torch.compiler.config.force_disable_caches=True: "
            "compiled backends reach the artifact through the AOTAutograd cache, "
            "which that setting turns off, so the capture would record no graphs"
        )
    functorch_patch = {
        "bundled_autograd_cache": True,
        "force_non_lazy_backward_lowering": True,
        # AOTAutogradCache refuses to KEY a graph it cannot address soundly -- a
        # graph calling anything outside its allowlist -- and a refusal means it
        # never saves, so the bundled artifact precompile needs is never
        # recorded and the capture ends with nothing to serialize. That gate
        # asks whether the key tells this graph's behaviour apart from
        # another's, which a precompile artifact does not depend on: it is
        # addressed by backend id and pinned to one torch build, so fall back to
        # a nonce key rather than declining, as torch._dynamo.aot_compile and
        # aot_compile_joint_with_descriptors already do.
        "bypass_autograd_cache_key": True,
    }
    # AOTAutogradCache honours strict_precompile when it loads but not when it
    # saves: a bundled entry that fails to pickle is dropped with a warning and
    # the capture is short one backend, so raise where the pickle fails instead.
    if torch._dynamo.config.strict_precompile:
        functorch_patch["strict_autograd_cache"] = True
    if custom_backend:
        functorch_patch["force_autograd_cache"] = True
    import torch._inductor.config as inductor_config

    # TODO: drop the bundled_autotune_remote_cache patch once
    # AutotuneCacheBundler keeps one bundle per compiled module rather than one
    # per CompileContext, which fixes every eager-backward caller.
    with (
        functorch_config.patch(functorch_patch),
        inductor_config.patch(
            {
                **CAPTURE_INDUCTOR_PATCH,
                **(
                    _frozen_kernel_config(tunes_at_replay=tunes_at_replay)
                    if lowers_kernels
                    else {}
                ),
                **(inductor_pins or {}),
            }
        ),
        torch._dynamo.config.patch(allow_empty_graphs=True),
    ):
        yield


class _AllowEmptyGraphsConvertFrame(ConvertFrame):
    """The package's frame converter, compiling its frames with allow_empty_graphs.

    An uncovered no-op branch must become a guarded variant rather than Dynamo's
    ordinary eager-only SkipFrame: a skip applies to the code object, so one
    fallback call permanently skips that frame and no later call can capture
    its other variants. Applied here as well as in _capture_config so the
    package's frames get it -- with the object-lifetime side effect noted there
    -- whenever this converter compiles them, including recompiles of a loaded
    artifact outside any capture-config scope. Beneath CatchErrorsWrapper
    rather than replacing it: frames its skipfile checks reject never pay the
    patch, and this frame stays out of the user stack dynamo_start reports.
    A frame under DistributedDataParallel with optimize_ddp="ddp_optimizer" is
    refused by name when a package is attached; _clone_with_backend below, the
    hook CatchErrorsWrapper calls only for that frame, says why. Without a
    package the DDP clone keeps this subclass, so the flag survives it.
    """

    @property
    def _clone_with_backend(self) -> Callable[[WrapBackendDebug], ConvertFrame]:
        # CatchErrorsWrapper asks for this clone only for a frame under an
        # active DDP module in ddp_optimizer mode (the default, optimize_ddp=True);
        # the other optimize_ddp modes never reach it. DDPOptimizer compiles the
        # graph one bucket at a time and no bucket carries the backend id the
        # package records, so the artifact could never be completed; the base
        # clone would drop the package silently instead. The wrapper probes the
        # attribute with hasattr before calling it, and hasattr swallows only
        # AttributeError, so a getter that raised would raise PackageError out of
        # the probe itself; raising from the returned callable puts the error at
        # the call the wrapper actually makes. A package-less converter is what
        # the tests build, and what a capture session may build before it
        # attaches a package; its clone keeps the subclass, hooks and limit. The
        # stance path (eval_frame._create_wrapped_callback, behind set_stance)
        # rebuilds a plain ConvertFrame with no package and is outside a capture
        # session's contract.
        if self._inner_convert._package is None:
            return lambda backend: type(self)(
                backend, self._hooks, recompile_limit=self._recompile_limit
            )

        def refuse(backend: WrapBackendDebug) -> NoReturn:
            raise PackageError(
                "Cannot precompile a DistributedDataParallel forward with "
                f"torch._dynamo.config.optimize_ddp={torch._dynamo.config.optimize_ddp!r}: "
                "DDPOptimizer compiles the graph one bucket at a time and no bucket "
                "records a backend under the id the package saves. Set "
                'torch._dynamo.config.optimize_ddp="no_optimization" to precompile '
                "a DDP forward (this disables DDPOptimizer's comm/compute overlap); "
                'the "python_reducer" and "python_reducer_without_compiled_forward" '
                "modes bypass DDPOptimizer as well"
            )

        return refuse

    def __call__(
        self,
        frame: DynamoFrameType,
        cache_entry: CacheEntry | None,
        hooks: Hooks,
        frame_state: dict[str, int | FrameStateSizeEntry],
        skip: int = 0,
    ) -> ConvertFrameReturn:
        revert = _ALLOW_EMPTY_GRAPHS()
        try:
            return super().__call__(
                frame, cache_entry, hooks, frame_state, skip=skip + 1
            )
        finally:
            revert()
