# mypy: allow-untyped-defs
from __future__ import annotations

import gzip
import json
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import Any, Self, TYPE_CHECKING, TypeVar
from typing_extensions import deprecated
from warnings import warn

import torch
import torch.autograd.profiler as prof
from torch._C import _get_privateuse1_backend_name
from torch._C._profiler import (
    _add_execution_trace_observer,
    _disable_execution_trace_observer,
    _enable_execution_trace_observer,
    _ExperimentalConfig,
    _remove_execution_trace_observer,
)
from torch._environment import is_fbcode
from torch._utils_internal import profiler_allow_cudagraph_cupti_lazy_reinit_cuda12
from torch.autograd import kineto_available, ProfilerActivity
from torch.monitor import _WaitCounter
from torch.profiler._memory_profiler import MemoryProfile, MemoryProfileTimeline
from torch.profiler._trace_compression import _get_trace_file_opener


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping


__all__ = [
    "supported_activities",
    "ProfilerAction",
    "schedule",
    "tensorboard_trace_handler",
    "profile",
    "CuspyConfig",
    "ExecutionTraceObserver",
    "PerformanceMetricsConfig",
    "ProfilerActivityConfig",
]
PROFILER_STEP_NAME = "ProfilerStep"

_WARNINGS_SHOWN = set()


def _warn_once(msg, category=UserWarning, stacklevel=2):
    if msg not in _WARNINGS_SHOWN:
        _WARNINGS_SHOWN.add(msg)
        warn(msg, category=category, stacklevel=stacklevel)


def _parse_custom_profiler_config(
    experimental_config: _ExperimentalConfig | None,
) -> dict[str, Any]:
    if experimental_config is None:
        return {}
    raw = getattr(experimental_config, "custom_profiler_config", None)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"backend": raw}
    return parsed if isinstance(parsed, dict) else {}


class _NumpyEncoder(json.JSONEncoder):
    """
    Json encoder for numpy types (np.int, np.float, np.array etc.)
    Returns default encoder if numpy is not available
    """

    def default(self, obj):
        """Encode NumPy types to JSON"""
        try:
            import numpy as np
        except ImportError:
            return json.JSONEncoder.default(self, obj)
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return json.JSONEncoder.default(self, obj)


def supported_activities():
    """
    Returns a set of supported profiler tracing activities.

    Note: profiler uses CUPTI library to trace on-device CUDA kernels.
    In case when CUDA is enabled but CUPTI is not available, passing
    ``ProfilerActivity.CUDA`` to profiler results in using the legacy CUDA
    profiling code (same as in the legacy ``torch.autograd.profiler``).
    This, in turn, results in including CUDA time in the profiler table output,
    but not in the JSON trace.
    """
    return torch.autograd._supported_activities()


class _ITraceObserver(ABC):
    """Abstract interface for a Trace observer.
    This satisfies 3 methods: start, stop and cleanup"""

    @abstractmethod
    def start(self):
        pass

    @abstractmethod
    def stop(self):
        pass

    @abstractmethod
    def cleanup(self):
        pass


class _ProfilerExtensionConfig(ABC):
    """Additional profiler configuration serialized as key-value entries."""

    @abstractmethod
    def _to_config_entries(self) -> dict[str, str]:
        pass


_ProfilerConfigT = TypeVar("_ProfilerConfigT", bound=_ProfilerExtensionConfig)


@dataclass(frozen=True)
class CuspyConfig(_ProfilerExtensionConfig):
    """Configure Cuspy CUDA activity collection.

    CPU activity is currently required because Cuspy merges its trace with the
    CPU trace.

    .. versionchanged:: 2.16
        Graph event-node spans use ``enable_cuda_sync_events``; the separate
        ``enable_event_node_ids`` option has been removed.

    Args:
        enable_cuda_sync_events (bool, optional): Collect CUDA synchronization
            activities and graph event-record node spans. Graph-event spans and
            annotations require CUDA driver support for 13.5; older drivers omit them.
        enable_environment_counters (bool, optional): Collect GPU environment
            counters.
        enable_graph_dependencies (bool, optional): Record CUDA graph
            dependency edges.
    """

    enable_cuda_sync_events: bool = False
    enable_environment_counters: bool = False
    enable_graph_dependencies: bool = False

    def _to_config_entries(self) -> dict[str, str]:
        return {}


@dataclass
class PerformanceMetricsConfig(_ProfilerExtensionConfig):
    """Configure hardware performance-counter metric collection.

    This configuration collects hardware counters.

    .. versionchanged:: 2.17
        Metrics are sampled on the traced device backend instead of always on
        CUDA.

    Args:
        metric_names (list[str]): Backend-specific hardware metric names to collect.
        sampling_interval_ms (float, optional): CUDA PM-sampling interval in
            milliseconds. Defaults to 1 millisecond.
        lookback_window_ms (float, optional): CUDA PM-sampling look-back window
            in milliseconds. This bounds the recent sample history retained for
            decoding; the capacity is the look-back window divided by the
            sampling interval. Defaults to 10 seconds.

    Metrics are sampled on the current device of the device backend the trace
    profiles, which is the first of CUDA, XPU, MTIA, HPU and PrivateUse1 among
    the activities. Attach the config to that backend's group or to the CPU
    group. The in-tree sampler is CUPTI's, on CUDA; for another backend the
    config is passed on to Kineto. A warning is issued when:

    * the config is in more than one group; their entries are merged, the
      last group's values winning,
    * no in-tree sampler serves the backend,
    * only CPU activity is profiled,
    * the backend is not available, or
    * the config is in the group of a backend that is not traced.

    With a ``CuspyConfig``, only the CUDA group's config is used.
    """

    metric_names: list[str]
    sampling_interval_ms: float | None = None
    lookback_window_ms: float | None = None

    def _to_config_entries(self) -> dict[str, str]:
        config = {"PERFORMANCE_METRICS": ",".join(self.metric_names)}
        if self.sampling_interval_ms is not None:
            config["PERFORMANCE_METRICS_SAMPLING_INTERVAL_MS"] = str(
                self.sampling_interval_ms
            )
        if self.lookback_window_ms is not None:
            config["PERFORMANCE_METRICS_LOOKBACK_WINDOW_MS"] = str(
                self.lookback_window_ms
            )
        return config


@dataclass
class ProfilerActivityConfig:
    """Configure collection for an activity group.

    Args:
        activity_types (list[str], optional): Fine-grained activity types to
            collect. ``None`` collects the group's default activity types,
            while an empty list collects none.
        profiler_configs (list): Additional profiler configurations associated
            with this activity group, such as :class:`PerformanceMetricsConfig`
            and :class:`CuspyConfig`.
    """

    activity_types: list[str] | None = None
    profiler_configs: list[_ProfilerExtensionConfig] = field(default_factory=list)

    def _get_profiler_config(
        self, config_type: type[_ProfilerConfigT]
    ) -> _ProfilerConfigT | None:
        return next(
            (
                config
                for config in self.profiler_configs
                if isinstance(config, config_type)
            ),
            None,
        )


# Device types whose in-tree Kineto plugin samples PerformanceMetricsConfig.
_PERFORMANCE_METRICS_DEVICE_TYPES = frozenset({"cuda"})


def _activity_device_type(activity: ProfilerActivity) -> str | None:
    """Return the device type ``activity`` profiles, or None for CPU.

    A function because the PrivateUse1 backend can be renamed at run time.
    """
    if activity == ProfilerActivity.CPU:
        return None
    device_types = {
        ProfilerActivity.CUDA: "cuda",
        ProfilerActivity.XPU: "xpu",
        ProfilerActivity.MTIA: "mtia",
        ProfilerActivity.HPU: "hpu",
        ProfilerActivity.PrivateUse1: _get_privateuse1_backend_name(),
    }
    return device_types[activity]


def _available_device_module(device_type: str) -> Any | None:
    """Return the device module of ``device_type`` unless it has no current
    device.

    An out-of-tree module need not have ``is_available``.
    """
    try:
        device_module = torch.get_device_module(device_type)
    except RuntimeError:
        return None
    if not hasattr(device_module, "current_device"):
        return None
    is_available = getattr(device_module, "is_available", None)
    return device_module if is_available is None or is_available() else None


def _get_profiler_extensions(
    profiler_configs: Iterable[_ProfilerExtensionConfig],
) -> dict[str, str]:
    profiler_extensions = {}
    for profiler_config in profiler_configs:
        profiler_extensions.update(profiler_config._to_config_entries())
    return profiler_extensions


def _parse_activities(
    activities: Iterable[
        ProfilerActivity | dict[ProfilerActivity, list[str] | ProfilerActivityConfig]
    ],
) -> tuple[
    set[ProfilerActivity],
    dict[ProfilerActivity, ProfilerActivityConfig],
]:
    """Parse selected activities and their configurations.

    Each item is either a bare ``ProfilerActivity`` (collect all defaults) or a
    dict containing an activity-type name list or activity configuration. An
    empty activity-type list collects no activity events for that group;
    configured profiler extensions may still collect data.
    """
    parsed_activities: set[ProfilerActivity] = set()
    activity_configs: dict[ProfilerActivity, ProfilerActivityConfig] = {}
    for item in activities:
        if isinstance(item, ProfilerActivity):
            if item in parsed_activities:
                raise ValueError(f"Activity {item} specified more than once")
            parsed_activities.add(item)
        elif isinstance(item, dict):
            for key, val in item.items():
                if key in parsed_activities:
                    raise ValueError(f"Activity {key} specified more than once")
                parsed_activities.add(key)
                if not isinstance(val, ProfilerActivityConfig):
                    val = ProfilerActivityConfig(activity_types=val)
                activity_configs[key] = val
        else:
            raise TypeError(f"Expected ProfilerActivity or dict, got {type(item)}")
    with_metrics = [
        activity
        for activity, config in activity_configs.items()
        if config._get_profiler_config(PerformanceMetricsConfig) is not None
    ]
    if len(with_metrics) > 1:
        _warn_once(
            "PerformanceMetricsConfig given for more than one activity "
            f"({', '.join(str(a) for a in with_metrics)}); their entries are "
            "merged and the last group's values win, so attach it to one group"
        )
    return parsed_activities, activity_configs


class _KinetoProfile:
    """Low-level profiler wrap the autograd profile

    Args:
        activities (iterable): list of activity groups (CPU, CUDA) to use in profiling, supported values:
            ``torch.profiler.ProfilerActivity.CPU``, ``torch.profiler.ProfilerActivity.CUDA``,
            ``torch.profiler.ProfilerActivity.XPU``.
            Default value: ProfilerActivity.CPU and (when available) ProfilerActivity.CUDA
            or (when available) ProfilerActivity.XPU.

            Each item can be a ``ProfilerActivity`` enum (collects all default
            activity types for that group) or a ``dict`` mapping a ``ProfilerActivity``
            to a list of individual activity type names to collect, e.g.
            ``{ProfilerActivity.CUDA: ["GPU_MEMCPY", "CUDA_RUNTIME"]}``.
            An empty list (e.g. ``{ProfilerActivity.CUDA: []}``) means collect
            nothing for that group.
            The same activity group must not appear more than once.
            See :class:`~torch.profiler.ProfilerActivity` for the valid
            activity type names and device-specific behavior.
        record_shapes (bool): save information about operator's input shapes.
        profile_memory (bool): track tensor memory allocation/deallocation (see ``export_memory_timeline``
            for more details).
        with_stack (bool): record source information (file and line number) for the ops.
        with_flops (bool): use formula to estimate the FLOPS of specific operators
            (matrix multiplication and 2D convolution).
        with_modules (bool): record module hierarchy (including function names)
            corresponding to the callstack of the op. e.g. If module A's forward call's
            module B's forward which contains an aten::add op,
            then aten::add's module hierarchy is A.B

            .. deprecated:: 2.15
                ``with_modules`` is deprecated and will be removed in a future version.
                Passing it with any value, including ``False``, warns.
                It only collects data for TorchScript models, which are themselves
                deprecated, and does nothing in eager mode. Use ``with_stack=True``,
                which records ``nn.Module`` events for eager models.
        experimental_config (_ExperimentalConfig) : A set of experimental options
            used by profiler libraries like Kineto. Note, backward compatibility is not guaranteed.
        execution_trace_observer (ExecutionTraceObserver) : A PyTorch Execution Trace Observer object.
            `PyTorch Execution Traces <https://arxiv.org/pdf/2305.14516.pdf>`__ offer a graph based
            representation of AI/ML workloads and enable replay benchmarks, simulators, and emulators.
            When this argument is included the observer start() and stop() will be called for the
            same time window as PyTorch profiler.
        acc_events (bool): Enable the accumulation of FunctionEvents across multiple profiling cycles
        post_processing_timeout_s (float): Optional timeout in seconds for post-processing profiler
            results. In this context, post-processing happens after the profiling itself has finished.
            If specified, event parsing will stop after this duration and return partial results. Useful
            for handling large traces that may take too long to process.


    .. note::
        This API is experimental and subject to change in the future.

        Enabling shape and stack tracing results in additional overhead.
        When record_shapes=True is specified, profiler will temporarily hold references to the tensors;
        that may further prevent certain optimizations that depend on the reference count and introduce
        extra tensor copies.
    """

    def __init__(
        self,
        *,
        activities: Iterable[
            ProfilerActivity
            | dict[ProfilerActivity, list[str] | ProfilerActivityConfig]
        ]
        | None = None,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        with_modules: bool | None = None,
        experimental_config: _ExperimentalConfig | None = None,
        execution_trace_observer: _ITraceObserver | None = None,
        acc_events: bool = False,
        custom_trace_id_callback: Callable[[], str] | None = None,
        post_processing_timeout_s: float | None = None,
    ) -> None:
        if activities is not None:
            self.activities, self.activity_configs = _parse_activities(activities)
        else:
            self.activities = supported_activities()
            self.activity_configs: dict[ProfilerActivity, ProfilerActivityConfig] = {}
        self.record_shapes = record_shapes
        self.with_flops = with_flops
        self.profile_memory = profile_memory
        self.with_stack = with_stack
        if with_modules is not None:
            # stacklevel 3 skips profile.__init__, which calls this through super().
            warn(prof._WITH_MODULES_DEPRECATION_MSG, FutureWarning, stacklevel=3)
        self.with_modules = bool(with_modules)
        if (
            experimental_config is not None
            and experimental_config.trace_only
            and with_stack
        ):
            import copy

            warn(
                "trace_only=True is incompatible with with_stack=True "
                "(stack traces require event post-processing). "
                "Disabling trace_only."
            )
            experimental_config_copy: _ExperimentalConfig = copy.copy(
                experimental_config
            )
            experimental_config_copy.trace_only = False
            experimental_config = experimental_config_copy
        self.experimental_config = experimental_config
        self.execution_trace_observer = execution_trace_observer
        self.acc_events = acc_events
        self.custom_trace_id_callback = custom_trace_id_callback
        self.post_processing_timeout_s = post_processing_timeout_s
        self.profiler: prof.profile | None = None
        self.has_cudagraphs = False
        self.mem_tl: MemoryProfileTimeline | None = None
        # The first device activity profiled, in this order of precedence.
        self.use_device: str | None = next(
            (
                _activity_device_type(activity)
                for activity in (
                    ProfilerActivity.CUDA,
                    ProfilerActivity.XPU,
                    ProfilerActivity.MTIA,
                    ProfilerActivity.HPU,
                    ProfilerActivity.PrivateUse1,
                )
                if activity in self.activities
            ),
            None,
        )

        # user-defined metadata to be amended to the trace
        self.preset_metadata: dict[str, str] = {}
        self._trace_metadata: dict[str, str] = {}
        self._custom_profiler_config = _parse_custom_profiler_config(
            self.experimental_config
        )

        # Handle combinations of legacy _custom_profiler_config/new ProfilerActivityConfig
        # implementations for both cuspy and pm sampling until we have migrated off _custom_profiler_config.
        cuda_config = self.activity_configs.get(ProfilerActivity.CUDA)
        self._cuspy_config: CuspyConfig | None = (
            cuda_config._get_profiler_config(CuspyConfig)
            if cuda_config is not None
            else None
        )
        self._use_cuspy = self._cuspy_config is not None or (
            self._custom_profiler_config.get("backend") == "cuspy"
            or bool(self._custom_profiler_config.get("cuspy"))
        )
        # The ProfilerObserver driving the shared Cuspy singleton this session; window opened
        # at start, closed at stop (_cuspy_window_id), exported by export_chrome_trace.
        self._cuspy_profiler_observer: Any = None
        self._cuspy_window_id: int | None = None
        # cuspy exports synchronously by default (like the stock profiler).
        # {"cuspy_async_export": true} hands the merge+write off-thread, joined by
        # wait_for_exports; cuspy-only, rejected elsewhere.
        self._cuspy_async_export = False
        if self._use_cuspy:
            if self._cuspy_config is None:
                self._cuspy_config = CuspyConfig(
                    enable_cuda_sync_events=bool(
                        self._custom_profiler_config.get("enable_cuda_sync_events")
                    ),
                    enable_environment_counters=bool(
                        self._custom_profiler_config.get("enable_environment_counters")
                    ),
                    enable_graph_dependencies=bool(
                        self._custom_profiler_config.get("enable_graph_dependencies")
                    ),
                )
            if ProfilerActivity.CPU not in self.activities:
                raise ValueError("Cuspy currently requires CPU activity")
            self._cuspy_async_export = bool(
                self._custom_profiler_config.get("cuspy_async_export", False)
            )
            # Arm graph-dependency recording now, at profiler construction -- before the
            # training loop captures its CUDA graphs. The recording hook must observe each
            # graph's one-time instantiate(); the per-window ProfilerObserver registers it
            # too late (at prepare_trace, after warm-up capture) to catch replay-only graphs.
            if self._cuspy_config.enable_graph_dependencies:
                from torch.profiler._cuspy._graph_deps import _GraphDependencyRecorder

                _GraphDependencyRecorder().arm()
        elif "cuspy_async_export" in self._custom_profiler_config:
            raise ValueError(
                "cuspy_async_export is only supported with the cuspy backend"
            )

    def start(self) -> None:
        self.prepare_trace()
        self.start_trace()

    def stop(self) -> None:
        self.stop_trace()

    def _stop_trace_collection(self) -> None:
        if self.profiler is None:
            raise AssertionError(
                "Profiler must be initialized before stopping collection"
            )
        if self._use_cuspy:
            raise ValueError(
                "_stop_collection() is not supported with the cuspy backend"
            )
        if self.execution_trace_observer:
            self.execution_trace_observer.stop()
        self.profiler._stop_collection()

    def prepare_trace(self) -> None:
        if hasattr(torch, "_inductor"):
            import torch._inductor.config as inductor_config

            self.has_cudagraphs = inductor_config.triton.cudagraphs
        if (self.profiler is not None) and (not self.acc_events):
            _warn_once(
                "Warning: Profiler clears events at the end of each cycle. "
                "Only events from the current cycle will be reported. "
                "To keep events across cycles, set acc_events=True."
            )
        if (self.profiler is None) or (not self.acc_events):
            use_device = None if self._use_cuspy else self.use_device
            activity_filters = {}
            profiler_configs = []
            metrics_activity = None
            for activity, config in self.activity_configs.items():
                if config.activity_types is not None:
                    activity_filters[activity] = set(config.activity_types)
                profiler_configs.extend(config.profiler_configs)
                if config._get_profiler_config(PerformanceMetricsConfig) is not None:
                    metrics_activity = activity
            if self._use_cuspy:
                if metrics_activity not in (None, ProfilerActivity.CUDA):
                    _warn_once(
                        "Cuspy ignores the PerformanceMetricsConfig in the "
                        f"{metrics_activity} group; move it to the CUDA group"
                    )
                profiler_configs = [
                    config
                    for config in profiler_configs
                    if not isinstance(config, PerformanceMetricsConfig)
                ]
            profiler_extensions = _get_profiler_extensions(profiler_configs)
            if (
                metrics_activity is not None
                and "PERFORMANCE_METRICS" in profiler_extensions
            ):
                # Kineto traces only this backend next to CPU.
                device_type = self.use_device
                group_device_type = _activity_device_type(metrics_activity)
                device_module = (
                    None
                    if device_type is None
                    else _available_device_module(device_type)
                )
                if group_device_type not in (None, device_type):
                    _warn_once(
                        f"PerformanceMetricsConfig is in the {metrics_activity} "
                        f"group, but only {device_type} is traced, so metrics "
                        f"are sampled on {device_type}; move the config to "
                        "that backend's group or to the CPU group"
                    )
                if device_type is None:
                    _warn_once(
                        "PerformanceMetricsConfig samples nothing when only CPU "
                        "activity is profiled; add a device activity such as "
                        "ProfilerActivity.CUDA"
                    )
                elif device_module is None:
                    _warn_once(
                        f"PerformanceMetricsConfig samples nothing: {device_type} "
                        "is not available"
                    )
                else:
                    if device_type not in _PERFORMANCE_METRICS_DEVICE_TYPES:
                        _warn_once(
                            "PerformanceMetricsConfig: no in-tree Kineto plugin "
                            f"does time-based sampling on {device_type}; the "
                            "config is passed on for an out-of-tree plugin"
                        )
                    profiler_extensions["PERFORMANCE_METRICS_DEVICE_ID"] = str(
                        device_module.current_device()
                    )
            self.profiler = prof.profile(
                use_cpu=(ProfilerActivity.CPU in self.activities),
                use_device=use_device,
                record_shapes=self.record_shapes,
                with_flops=self.with_flops,
                profile_memory=self.profile_memory,
                with_stack=self.with_stack,
                use_kineto=True,
                experimental_config=self.experimental_config,
                acc_events=self.acc_events,
                custom_trace_id_callback=self.custom_trace_id_callback,
                post_processing_timeout_s=self.post_processing_timeout_s,
                activity_filters=activity_filters or None,
                _profiler_extensions=profiler_extensions,
            )
            # Set after construction so the autograd profiler doesn't repeat the
            # with_modules warning that __init__ already issued.
            self.profiler.with_modules = self.with_modules
        if self._cuspy_config is not None:
            from torch.profiler._cuspy.observers.profiler import ProfilerObserver

            cuda_config = self.activity_configs.get(ProfilerActivity.CUDA)
            pm_config = (
                cuda_config._get_profiler_config(PerformanceMetricsConfig)
                if cuda_config is not None
                else None
            )
            pm_config = pm_config or PerformanceMetricsConfig(
                metric_names=self._custom_profiler_config.get("pm_metrics") or []
            )
            self._cuspy_trace_window = None
            # Constructing the observer registers it with the shared Cuspy singleton and
            # collection. cuda_sync events are opt-in via the config, matching kineto's flag.
            self._cuspy_profiler_observer = ProfilerObserver(
                enable_cuda_sync=self._cuspy_config.enable_cuda_sync_events,
                # GPU environment counters (power/clock/thermal/cooling) are periodically
                # sampled; opt-in since the sampling adds overhead.
                enable_environment_counters=(
                    self._cuspy_config.enable_environment_counters
                ),
                # PM sampling (true SM-active % + DRAM-throughput % counters) is a Cuspy
                # feature, opt-in like the env counters. PerformanceMetricsConfig supplies
                # the metrics; custom_profiler_config remains supported during migration.
                enable_pm_sampling=pm_config is not None
                or bool(self._custom_profiler_config.get("enable_pm_sampling")),
                pm_metrics=pm_config.metric_names,
                pm_sampling_interval_ms=pm_config.sampling_interval_ms,
                pm_lookback_window_ms=pm_config.lookback_window_ms,
                # Node->node CUDA-graph dependency arrows are opt-in (extra work at graph
                # instantiate + arrow rendering); off unless the config requests them.
                enable_graph_dependencies=self._cuspy_config.enable_graph_dependencies,
                # gzip level for the native .pftrace encoder (0-9; 1 = fast, the default).
                pftrace_compression_level=int(
                    self._custom_profiler_config.get("pftrace_compression_level", 1)
                ),
                # Synchronous export finalizes on the calling thread, so skip the poll thread.
                defer_export=self._cuspy_async_export,
            )
            # Publish the observer so record_function routes annotations to it. The reference
            # lives in torch.autograd (not the cuspy package), so record_function never
            # imports the cuspy chain on a non-cuspy run.
            prof._set_active_cuspy_profiler_observer(self._cuspy_profiler_observer)
        self.profiler._prepare_trace()

    def start_trace(self) -> None:
        if self.execution_trace_observer:
            self.execution_trace_observer.start()
        if self.profiler is None:
            raise AssertionError("Profiler must be initialized before starting trace")
        self.profiler._start_trace()
        if self._use_cuspy and self._cuspy_profiler_observer is not None:
            # Open the trace window here (stamps the start boundary, native clock, no
            # device sync); records before this are excluded from the window.
            self._cuspy_profiler_observer.open_window()

        if self.profile_memory:
            self.add_metadata_json("profile_memory", "1")
        if self.with_stack:
            self.add_metadata_json("with_stack", "1")
        if self.record_shapes:
            self.add_metadata_json("record_shapes", "1")
        if self.with_modules:
            self.add_metadata_json("with_modules", "1")
        if self.with_flops:
            self.add_metadata_json("with_flops", "1")

        if kineto_available():
            dist_info = self._get_distributed_info()
            if dist_info:
                self.add_metadata_json(
                    "distributedInfo", json.dumps(dist_info, cls=_NumpyEncoder)
                )

            cuda_version = None
            if hasattr(torch, "version"):
                from torch.torch_version import TorchVersion

                cuda_version = TorchVersion(getattr(torch.version, "cuda", "0.0"))

            if self.has_cudagraphs and (
                (cuda_version and cuda_version < "12.6")
                or not profiler_allow_cudagraph_cupti_lazy_reinit_cuda12()
            ):
                os.environ["DISABLE_CUPTI_LAZY_REINIT"] = "1"
                self.add_metadata_json("DISABLE_CUPTI_LAZY_REINIT", "1")
                # FIXME: CUDA Graph does not work well with CUPTI teardown.
                #   1) crashes on 1st lazy CUPTI re-init after teardown (CUDA 11)
                #   2) crashes on 2nd non-lazy CUPTI re-init after teardown (CUDA 12)
                # Workaround: turn off CUPTI teardown when using CUDA Graphs.
                os.environ["TEARDOWN_CUPTI"] = "0"

            # Insert the preset user metadata to the trace
            for k, v in self.preset_metadata.items():
                self.add_metadata_json(k, v)

    def stop_trace(self) -> None:
        if self.execution_trace_observer:
            self.execution_trace_observer.stop()
        if self.profiler is None:
            raise AssertionError("Profiler must be initialized before stopping trace")
        if self._use_cuspy:
            # Unpublish the observer (record_function stops routing here) and close the trace
            # window (end boundary, native clock, no device sync), queuing it for deferred
            # export; the observer is kept alive past stop for the async write.
            prof._set_active_cuspy_profiler_observer(None)
            if self._cuspy_profiler_observer is not None:
                self._cuspy_window_id = self._cuspy_profiler_observer.close_window()
        self.profiler.__exit__(None, None, None)

    def export_chrome_trace(
        self,
        path: str,
        use_python_export: bool = False,
        cuda_graph_annotations: Mapping[int, Any] | None = None,
        graph_lanes: str = "none",
        default_stream: int = 7,
    ):
        r"""
        Exports the collected trace in Chrome JSON format. If kineto is enabled, only
        last cycle in schedule is exported.

        Paths ending in ``.gz`` use gzip compression; paths ending in ``.zst``
        use zstd compression and require the optional ``zstandard`` or ``pyzstd``
        package. Other paths are uncompressed (the ``cuspy`` backend defaults to
        gzip). Zstd is supported for Chrome JSON, not Cuspy's Perfetto format.

        Raises :class:`RuntimeError` if Kineto cannot write the trace. Exports
        that write the file from Python, such as compressed paths and
        ``use_python_export``, raise :class:`OSError` instead, for example
        :class:`FileNotFoundError` when the destination directory does not exist.

        ``cuda_graph_annotations`` bakes CUDA-graph kernel annotations into the trace:
        matching graphed work carries its annotation's fields in ``args``. Pass
        :func:`torch.cuda.graph_annotations.get_kernel_annotations` to use what
        :func:`~torch.cuda.graph_annotations.mark_kernels` recorded, or any mapping in
        that shape -- a filtered or edited copy, or one unpickled from an earlier run.
        An empty mapping is treated as no annotations at all. Passing it implies
        ``use_python_export``, the export path able to inject (the ``cuspy``
        backend does its own injection and ignores this argument).

        ``graph_lanes`` decides whether graphed events are moved onto display lanes.
        ``"none"`` (default) leaves the trace's stream layout alone, reporting a recorded
        lane as ``args["annotated_stream"]`` instead of acting on it. ``"all"`` moves each
        graphed event to the lane its annotation names (as
        :func:`~torch.cuda.graph_annotations.mark_stream` records) and the rest onto
        ``default_stream`` -- what a replay scattered over many hardware streams needs,
        at the cost of piling everything onto one lane when no annotation names a stream.
        A moved event keeps the stream it ran on as ``args["original_stream"]``. ``"all"``
        requires ``cuda_graph_annotations`` and raises without them, since on its own it
        would only do the collapsing half.
        """
        if self.profiler is None:
            raise AssertionError(
                "Profiler must be initialized before exporting chrome trace"
            )
        path = os.fspath(path)
        if self._use_cuspy and path.endswith(".zst") and ".pftrace" in path:
            raise ValueError(
                "Zstd compression is only supported for Chrome JSON traces"
            )
        # Validate compression before Kineto saves and consumes the trace, so a
        # missing zstd dependency leaves it available for a later export.
        trace_file_opener = _get_trace_file_opener(path)
        if self._use_cuspy:
            obs = self._cuspy_profiler_observer
            if obs is None or not obs.available or self._cuspy_window_id is None:
                # Nothing to export this cycle: the per-cycle ProfilerObserver didn't register
                # with Cuspy (available is False -- the intermittent case), or its
                # window wasn't opened/closed (window id None). Skip rather than crash -- a
                # profiler-trace hiccup must not take down a training run -- and clean up below.
                _warn_once("Cuspy observer unavailable; skipping chrome trace export")
                # join() tears down the poll thread + Cuspy registration, which exist only
                # when the observer registered (available). An unavailable observer never
                # started either, so just drop the reference and let it be GC'd.
                if obs is not None and obs.available:
                    obs.join()
                self._cuspy_profiler_observer = None
                self._cuspy_window_id = None
                return
            # Capture the profiler's CPU-side trace (cheap, no device sync) and hand it + the
            # output path to the observer. Async: the poller merges + writes `path` once the
            # GPU records arrive; wait_for_exports() blocks for it.
            fp = tempfile.NamedTemporaryFile(  # noqa: SIM115
                "w+t", suffix=".json", delete=False
            )
            fp.close()
            self.profiler.export_chrome_trace(fp.name, self._trace_metadata)
            self._cuspy_profiler_observer.set_export(
                self._cuspy_window_id, fp.name, path
            )
            if not self._cuspy_async_export:
                # Synchronous: finalize + write now, so `path` exists on return.
                self._cuspy_profiler_observer.join()
                self._cuspy_profiler_observer = None
                self._cuspy_window_id = None
            return
        # graph_lanes moves events on its own (it only needs each event's graph node id,
        # which kineto already reports), so anything but the "none" default has to reach
        # the Python exporter -- including an invalid value, which it rejects.
        if use_python_export or cuda_graph_annotations or graph_lanes != "none":
            self.profiler.export_chrome_trace(
                path,
                self._trace_metadata,
                use_python_export=True,
                cuda_graph_annotations=cuda_graph_annotations,
                graph_lanes=graph_lanes,
                default_stream=default_stream,
            )
        elif path.endswith((".gz", ".zst")):
            output_dir, output_name = os.path.split(path)
            trace_name = os.path.splitext(output_name)[0]
            # Compress next to the destination, then rename into place: a bad path fails before Kineto
            # saves and consumes the trace, and a failed export leaves any existing file untouched.
            partial_path = path + ".tmp"
            try:
                with (
                    trace_file_opener(partial_path, "wb") as fout,
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    trace_path = os.path.join(tmpdir, trace_name)
                    self.profiler.export_chrome_trace(trace_path, self._trace_metadata)
                    with open(trace_path, "rb") as fin:
                        shutil.copyfileobj(fin, fout)
                    # Kineto can write more files next to the JSON; move them out before `tmpdir` goes away.
                    for name in os.listdir(tmpdir):
                        src = os.path.join(tmpdir, name)
                        dst = os.path.join(output_dir, name)
                        # `shutil.move` nests its source inside a destination directory.
                        is_dir = os.path.isdir(src) or os.path.isdir(dst)
                        if name == trace_name or is_dir:
                            continue
                        shutil.move(src, dst)
                os.replace(partial_path, path)
            except BaseException:
                if os.path.exists(partial_path):
                    os.remove(partial_path)
                raise
        else:
            self.profiler.export_chrome_trace(path, self._trace_metadata)

    def export_perfetto_trace(self, path: str) -> None:
        r"""
        Exports the collected trace in Perfetto native protobuf (``.pftrace``)
        format. If kineto is enabled, only the last cycle in schedule is
        exported.

        Paths ending in ``.gz`` use gzip compression; paths ending in ``.zst``
        use zstd compression and require the optional ``zstandard`` or ``pyzstd``
        package. Other paths are written directly by Kineto's Perfetto logger.

        When the experimental Cuspy backend is enabled, ``path`` must include
        ``.pftrace`` in its filename, ``.zst`` is not supported (raises
        :class:`ValueError`), and Cuspy appends ``.gz`` if ``path`` does not
        already end in ``.gz``.

        A collected trace can only be exported once across
        :meth:`export_chrome_trace` and :meth:`export_perfetto_trace`. Raises
        :class:`RuntimeError` if Kineto cannot write the trace or was built
        without Perfetto support. Exports that wrap compression in Python raise
        :class:`OSError` on path errors.
        """
        if self.profiler is None:
            raise AssertionError(
                "Profiler must be initialized before exporting perfetto trace"
            )
        path = os.fspath(path)
        if self._use_cuspy:
            if path.endswith(".zst"):
                raise ValueError(
                    "Zstd compression is not supported for Cuspy Perfetto traces"
                )
            if ".pftrace" not in os.path.basename(path):
                raise ValueError(
                    "Cuspy Perfetto trace output path must include "
                    "'.pftrace' in its filename"
                )
            obs = self._cuspy_profiler_observer
            if obs is None or not obs.available or self._cuspy_window_id is None:
                _warn_once("Cuspy observer unavailable; skipping perfetto trace export")
                if obs is not None and obs.available:
                    obs.join()
                self._cuspy_profiler_observer = None
                self._cuspy_window_id = None
                return
            fp = tempfile.NamedTemporaryFile(  # noqa: SIM115
                "w+t", suffix=".json", delete=False
            )
            fp.close()
            try:
                self.profiler.export_chrome_trace(fp.name, self._trace_metadata)
                obs.set_export(self._cuspy_window_id, fp.name, path)
            except BaseException:
                if os.path.exists(fp.name):
                    os.remove(fp.name)
                raise
            if not self._cuspy_async_export:
                obs.join()
                self._cuspy_profiler_observer = None
                self._cuspy_window_id = None
            return
        # Validate compression before Kineto saves and consumes the trace, so a
        # missing zstd dependency leaves it available for a later export.
        trace_file_opener = _get_trace_file_opener(path)
        if path.endswith((".gz", ".zst")):
            partial_path = path + ".tmp"
            try:
                with (
                    trace_file_opener(partial_path, "wb") as fout,
                    tempfile.TemporaryDirectory() as tmpdir,
                ):
                    trace_path = os.path.join(tmpdir, "trace.pftrace")
                    self.profiler.export_perfetto_trace(trace_path)
                    with open(trace_path, "rb") as fin:
                        shutil.copyfileobj(fin, fout)
                os.replace(partial_path, path)
            except BaseException:
                if os.path.exists(partial_path):
                    os.remove(partial_path)
                raise
        else:
            self.profiler.export_perfetto_trace(path)

    def wait_for_exports(self) -> None:
        """Block until every deferred cuspy export is written, then unregister.
        No-op unless the cuspy backend is active. Call on the training thread when
        you need the file(s) on disk; the finalize force-flushes CUPTI (safe here)."""
        if self._use_cuspy and self._cuspy_profiler_observer is not None:
            self._cuspy_profiler_observer.join()
            self._cuspy_profiler_observer = None
            self._cuspy_window_id = None

    def take_pending_cuspy_export(self) -> Any:
        """Detach this cycle's cuspy ProfilerObserver (with its unwritten window) so
        the deferred export can be finalized OFF the training thread (call
        ``obs.join(force=False)`` on a worker). None for non-cuspy backends."""
        if not self._use_cuspy:
            return None
        obs = self._cuspy_profiler_observer
        self._cuspy_profiler_observer = None
        self._cuspy_window_id = None
        return obs

    def export_stacks(self, path: str, metric: str = "self_cpu_time_total"):
        """Save stack traces to a file

        Args:
            path (str): save stacks file to this location;
            metric (str): metric to use: "self_cpu_time_total" or "self_cuda_time_total"
        """
        if self.profiler is None:
            raise AssertionError("Profiler must be initialized before exporting stacks")
        return self.profiler.export_stacks(path, metric)

    def toggle_collection_dynamic(
        self, enable: bool, activities: Iterable[ProfilerActivity]
    ) -> None:
        """Toggle collection of activities on/off at any point of collection. Currently supports toggling Torch Ops
        (CPU) and CUDA activity supported in Kineto

        Args:
            activities (iterable): list of activity groups to use in profiling, supported values:
                ``torch.profiler.ProfilerActivity.CPU``, ``torch.profiler.ProfilerActivity.CUDA``
        Examples:

        .. code-block:: python

            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            ) as p:
                code_to_profile_0()
                # turn off collection of all CUDA activity
                p.toggle_collection_dynamic(
                    False, [torch.profiler.ProfilerActivity.CUDA]
                )
                code_to_profile_1()
                # turn on collection of all CUDA activity
                p.toggle_collection_dynamic(
                    True, [torch.profiler.ProfilerActivity.CUDA]
                )
                code_to_profile_2()
            print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=-1))
        """
        if self.profiler is None:
            return
        self.profiler.toggle_collection_dynamic(enable, activities)

    def _toggle_stack_collection(self, enable: bool) -> None:
        """Toggle Python stack collection (``with_stack``) in the current profiling session.

        .. warning::
            This is a private, experimental API. It may change or be removed
            without notice.

        CPU op and device activity collection are unaffected. Frames still open when
        collection stops end at that point. Only stopping (``enable=False``) is
        supported so far.
        """
        _warn_once(
            "profile._toggle_stack_collection() is a private, experimental API and "
            "may change or be removed without notice."
        )
        if self.profiler is None:
            return
        torch._C._autograd._toggle_python_collection_dynamic(enable)

    def key_averages(
        self,
        group_by_input_shape: bool = False,
        group_by_stack_n: int = 0,
        group_by_overload_name: bool = False,
        include_python_functions: bool = False,
    ):
        """Averages events, grouping them by operator name and (optionally) input shapes, stack
        and overload name.

        Returns an :class:`~torch.autograd.profiler_util.EventList` of the aggregated events.

        .. note::
            To use shape/stack functionality make sure to set record_shapes/with_stack
            when creating profiler context manager.
        """
        if self.profiler is None:
            raise AssertionError(
                "Profiler must be initialized before getting key averages"
            )
        return self.profiler.key_averages(
            group_by_input_shape,
            group_by_stack_n,
            group_by_overload_name,
            include_python_functions,
        )

    def events(self):
        """
        Return the list of unaggregated :class:`~torch.autograd.profiler_util.FunctionEvent`
        objects, for use in the trace callback or after profiling has finished.
        """
        if self.profiler is None:
            raise AssertionError("Profiler must be initialized before accessing events")
        if self.experimental_config is not None and self.experimental_config.trace_only:
            raise RuntimeError(
                "events() is not available when trace_only=True in "
                "ExperimentalConfig. Use export_chrome_trace() instead."
            )
        return self.profiler.function_events

    def add_metadata(self, key: str, value: str) -> None:
        """
        Adds a user defined metadata with a string key and a string value
        into the trace file
        """
        wrapped_value = '"' + value.replace('"', '\\"') + '"'
        self._trace_metadata[key] = wrapped_value
        torch.autograd._add_metadata_json(key, wrapped_value)

    def add_metadata_json(self, key: str, value: str) -> None:
        """
        Adds a user defined metadata with a string key and a valid json value
        into the trace file
        """
        self._trace_metadata[key] = value
        torch.autograd._add_metadata_json(key, value)

    def preset_metadata_json(self, key: str, value: str) -> None:
        """
        Preset a user defined metadata when the profiler is not started
        and added into the trace file later.
        Metadata is in the format of a string key and a valid json value
        """
        self.preset_metadata[key] = value

    def _get_distributed_info(self):
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return None

        backend = dist.get_backend()
        dist_info = {
            "backend": backend,
            "rank": dist.get_rank(),
            "world_size": dist.get_world_size(),
            "pg_count": dist.get_pg_count(),
            "pg_config": dist.distributed_c10d._get_all_pg_configs(),
        }
        if backend == "nccl":
            nccl_version = torch.cuda.nccl.version()
            # pyrefly: ignore [bad-typed-dict-key, unsupported-operation]
            dist_info["nccl_version"] = ".".join(str(v) for v in nccl_version)
        return dist_info

    def _memory_profile(self) -> MemoryProfile:
        required = ("record_shapes", "profile_memory", "with_stack")
        missing = [f"{i}=True" for i in required if not getattr(self, i)]
        if missing:
            raise ValueError(f"{', '.join(missing)} required for memory profiling.")

        if self.profiler is None or self.profiler.kineto_results is None:
            raise AssertionError(
                "Profiler and kineto_results must be initialized for memory profiling"
            )
        return MemoryProfile(self.profiler.kineto_results)

    @deprecated(
        "`export_memory_timeline` is deprecated and will be removed in a future version. "
        "Please use `torch.cuda.memory._record_memory_history` and `torch.cuda.memory._export_memory_snapshot` instead.",
        category=FutureWarning,
    )
    def export_memory_timeline(self, path: str, device: str | None = None) -> None:
        """Export memory event information from the profiler collected
        tree for a given device, and export a timeline plot. There are 3
        exportable files using ``export_memory_timeline``, each controlled by the
        ``path``'s suffix.

        - For an HTML compatible plot, use the suffix ``.html``, and a memory timeline
          plot will be embedded as a PNG file in the HTML file.

        - For plot points consisting of ``[times, [sizes by category]]``, where
          ``times`` are timestamps and ``sizes`` are memory usage for each category.
          The memory timeline plot will be saved a JSON (``.json``) or gzipped JSON
          (``.json.gz``) depending on the suffix.

        - For raw memory points, use the suffix ``.raw.json.gz``. Each raw memory
          event will consist of ``(timestamp, action, numbytes, category)``, where
          ``action`` is one of ``[PREEXISTING, CREATE, INCREMENT_VERSION, DESTROY]``,
          and ``category`` is one of the enums from
          ``torch.profiler._memory_profiler.Category``.

        Output: Memory timeline written as gzipped JSON, JSON, or HTML.

        .. deprecated::
            ``export_memory_timeline`` is deprecated and will be removed in a future version.
            Please use ``torch.cuda.memory._record_memory_history`` and
            ``torch.cuda.memory._export_memory_snapshot`` instead.
        """
        # Default to device 0, if unset. Fallback on cpu.
        if device is None:
            if self.use_device and self.use_device != "cuda":
                device = self.use_device + ":0"
            else:
                device = "cuda:0" if torch.cuda.is_available() else "cpu"

        # Construct the memory timeline plot data
        self.mem_tl = MemoryProfileTimeline(self._memory_profile())

        # Depending on the file suffix, save the data as json.gz or json.
        # For html, we can embed the image into an HTML file.
        if path.endswith(".html"):
            self.mem_tl.export_memory_timeline_html(path, device)
        elif path.endswith(".gz"):
            with tempfile.NamedTemporaryFile("w+t", suffix=".json") as fp:
                if path.endswith("raw.json.gz"):
                    self.mem_tl.export_memory_timeline_raw(fp.name, device)
                else:
                    self.mem_tl.export_memory_timeline(fp.name, device)
                with open(fp.name) as fin, gzip.open(path, "wt") as fout:
                    fout.writelines(fin)
        else:
            self.mem_tl.export_memory_timeline(path, device)


class ProfilerAction(Enum):
    """
    Profiler actions that can be taken at the specified intervals.

    NONE, WARMUP, RECORD, and RECORD_AND_SAVE are user-facing values that may
    be returned from a user-provided schedule. The profiler sets the others
    internally, and a user-provided schedule must not return them:
    DEVICE_STOPPED when device collection stops early due to errors, and
    PENDING_FINALIZE from ``_stop_collection()`` until the trace is processed.
    """

    NONE = 0
    WARMUP = 1
    RECORD = 2
    RECORD_AND_SAVE = 3
    DEVICE_STOPPED = 4
    PENDING_FINALIZE = 5


_INTERNAL_ACTIONS = (ProfilerAction.DEVICE_STOPPED, ProfilerAction.PENDING_FINALIZE)


def _unreachable_transition(prev: str, current: str) -> None:
    raise RuntimeError(
        f"Profiler internal error: {prev} -> {current} should be unreachable"
    )


def schedule(
    *,
    wait: int,
    warmup: int,
    active: int,
    repeat: int = 0,
    skip_first: int = 0,
    skip_first_wait: int = 0,
) -> Callable:
    """
    Returns a callable that can be used as profiler ``schedule`` argument. The profiler will skip
    the first ``skip_first`` steps, then wait for ``wait`` steps, then do the warmup for the next ``warmup`` steps,
    then do the active recording for the next ``active`` steps and then repeat the cycle starting with ``wait`` steps.
    The optional number of cycles is specified with the ``repeat`` parameter, the zero value means that
    the cycles will continue until the profiling is finished.

    The ``skip_first_wait`` parameter controls whether the first ``wait`` stage should be skipped.
    This can be useful if a user wants to wait longer than ``skip_first`` between cycles, but not
    for the first profile. For example, if ``skip_first`` is 10 and ``wait`` is 20, the first cycle will
    wait 10 + 20 = 30 steps before warmup if ``skip_first_wait`` is zero, but will wait only 10
    steps if ``skip_first_wait`` is non-zero. All subsequent cycles will then wait 20 steps between the
    last active and warmup.
    """

    def schedule_fn(step: int) -> ProfilerAction:
        if step < 0:
            raise AssertionError(f"Step must be non-negative. Got {step}.")
        if step < skip_first:
            return ProfilerAction.NONE
        else:
            step -= skip_first
        # If wait >> skip_first and we want to grab profiling early, shift left by wait if skip_first_wait is True
        if skip_first_wait != 0:
            step += wait
        num_steps = wait + warmup + active
        if repeat > 0 and step / num_steps >= repeat:
            return ProfilerAction.NONE
        mod_step = step % num_steps
        if mod_step < wait:
            return ProfilerAction.NONE
        elif mod_step < wait + warmup:
            return ProfilerAction.WARMUP
        else:
            return (
                ProfilerAction.RECORD
                if mod_step < num_steps - 1
                else ProfilerAction.RECORD_AND_SAVE
            )

    if wait < 0 or warmup < 0 or active <= 0 or repeat < 0 or skip_first < 0:
        raise AssertionError(
            f"Invalid profiler schedule arguments. Got wait={wait} (need >= 0), warmup={warmup} (need >= 0), "
            f"active={active} (need > 0), repeat={repeat} (need >= 0), skip_first={skip_first} (need >= 0)."
        )
    if warmup == 0:
        warn(
            "Profiler won't be using warmup, this can skew profiler results",
            stacklevel=2,
        )
    return schedule_fn


def _default_schedule_fn(_: int) -> ProfilerAction:
    """
    Default profiler behavior - immediately starts recording the events,
    keeps doing it on every profiler step.
    """
    return ProfilerAction.RECORD


def tensorboard_trace_handler(
    dir_name: str,
    worker_name: str | None = None,
    use_gzip: bool = False,
    use_python_export: bool = False,
):
    """
    Outputs tracing files to directory of ``dir_name``, then that directory can be
    directly delivered to tensorboard as logdir.
    ``worker_name`` should be unique for each worker in distributed scenario,
    it will be set to '[hostname]_[pid]' by default.
    """
    import socket
    import time

    def handler_fn(prof) -> None:
        nonlocal worker_name
        if not os.path.isdir(dir_name):
            try:
                os.makedirs(dir_name, exist_ok=True)
            except Exception as e:
                raise RuntimeError("Can't create directory: " + dir_name) from e
        if not worker_name:
            worker_name = f"{socket.gethostname()}_{os.getpid()}"
        # Use nanosecond here to avoid naming clash when exporting the trace
        file_name = f"{worker_name}.{time.time_ns()}.pt.trace.json"
        if use_gzip:
            file_name = file_name + ".gz"
        prof.export_chrome_trace(
            os.path.join(dir_name, file_name),
            use_python_export=use_python_export,
        )

    return handler_fn


class profile(_KinetoProfile):
    """Profiler context manager.

    Args:
        activities (iterable): list of activity groups (CPU, CUDA) to use in profiling, supported values:
            ``torch.profiler.ProfilerActivity.CPU``, ``torch.profiler.ProfilerActivity.CUDA``,
            ``torch.profiler.ProfilerActivity.XPU``.
            Default value: ProfilerActivity.CPU and (when available) ProfilerActivity.CUDA
            or (when available) ProfilerActivity.XPU.

            Each item can be a ``ProfilerActivity`` enum (collects all default
            activity types for that group) or a ``dict`` mapping a ``ProfilerActivity``
            to a list of individual activity type names to collect, e.g.
            ``{ProfilerActivity.CUDA: ["GPU_MEMCPY", "CUDA_RUNTIME"]}``.
            An empty list (e.g. ``{ProfilerActivity.CUDA: []}``) means collect
            nothing for that group.
            The same activity group must not appear more than once.
            See :class:`~torch.profiler.ProfilerActivity` for the valid
            activity type names and device-specific behavior.
        schedule (Callable): callable that takes step (int) as a single parameter and returns
            ``ProfilerAction`` value that specifies the profiler action to perform at each step.
        on_trace_ready (Callable): callable invoked at the end of each profiling cycle
            (when ``schedule`` returns ``ProfilerAction.RECORD_AND_SAVE``). Receives the
            :class:`profile` instance as its only argument, typically used to export the
            trace (e.g. via :meth:`export_chrome_trace`) or print a summary.
        record_shapes (bool): save information about operator's input shapes.
        profile_memory (bool): track tensor memory allocation/deallocation.
        with_stack (bool): record source information (file and line number) for the ops.
        with_flops (bool): use formula to estimate the FLOPs (floating point operations) of specific operators
            (matrix multiplication and 2D convolution).
        with_modules (bool): record module hierarchy (including function names)
            corresponding to the callstack of the op. e.g. If module A's forward call's
            module B's forward which contains an aten::add op,
            then aten::add's module hierarchy is A.B

            .. deprecated:: 2.15
                ``with_modules`` is deprecated and will be removed in a future version.
                Passing it with any value, including ``False``, warns.
                It only collects data for TorchScript models, which are themselves
                deprecated, and does nothing in eager mode. Use ``with_stack=True``,
                which records ``nn.Module`` events for eager models.
        experimental_config (_ExperimentalConfig) : A set of experimental options
            used for Kineto library features. Note, backward compatibility is not guaranteed.
        execution_trace_observer (ExecutionTraceObserver) : A PyTorch Execution Trace Observer object.
            `PyTorch Execution Traces <https://arxiv.org/pdf/2305.14516.pdf>`__ offer a graph based
            representation of AI/ML workloads and enable replay benchmarks, simulators, and emulators.
            When this argument is included the observer start() and stop() will be called for the
            same time window as PyTorch profiler. See the examples section below for a code sample.
        acc_events (bool): Enable the accumulation of FunctionEvents across multiple profiling cycles
        post_processing_timeout_s (float): Optional timeout in seconds for post-processing profiler
            results. If specified, event parsing will stop after this duration and return partial
            results. Useful for handling large traces that may take too long to process.
        custom_trace_id_callback (Callable[[], str], optional): User-supplied trace ID generator,
            invoked once per profiling cycle. Defaults to a random UUID; retrieve via
            :meth:`get_trace_id`.

    .. note::
        Use :func:`~torch.profiler.schedule` to generate the callable schedule.
        Non-default schedules are useful when profiling long training jobs
        and allow the user to obtain multiple traces at the different iterations
        of the training process.
        The default schedule simply records all the events continuously for the
        duration of the context manager.

    .. note::
        Use :func:`~torch.profiler.tensorboard_trace_handler` to generate result files for TensorBoard:

        ``on_trace_ready=torch.profiler.tensorboard_trace_handler(dir_name)``

        After profiling, result files can be found in the specified directory. Use the command:

        ``tensorboard --logdir dir_name``

        to see the results in TensorBoard.
        For more information, see
        `PyTorch Profiler TensorBoard Plugin <https://github.com/pytorch/kineto/tree/master/tb_plugin>`__

    .. note::
        Enabling shape and stack tracing results in additional overhead.
        When record_shapes=True is specified, profiler will temporarily hold references to the tensors;
        that may further prevent certain optimizations that depend on the reference count and introduce
        extra tensor copies.


    Examples:

    .. code-block:: python

        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as p:
            code_to_profile()
        print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=-1))

    Using the profiler's ``schedule``, ``on_trace_ready`` and ``step`` functions:

    .. code-block:: python

        # Non-default profiler schedule allows user to turn profiler on and off
        # on different iterations of the training loop;
        # trace_handler is called every time a new trace becomes available
        def trace_handler(prof):
            print(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=-1)
            )
            # prof.export_chrome_trace("/tmp/test_trace_" + str(prof.step_num) + ".json")


        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            # In this example with wait=1, warmup=1, active=2, repeat=1,
            # profiler will skip the first step/iteration,
            # start warming up on the second, record
            # the third and the fourth iterations,
            # after which the trace will become available
            # and on_trace_ready (when set) is called;
            # the cycle repeats starting with the next step
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1),
            on_trace_ready=trace_handler,
            # on_trace_ready=torch.profiler.tensorboard_trace_handler('./log')
            # used when outputting for tensorboard
        ) as p:
            for iter in range(N):
                code_iteration_to_profile(iter)
                # send a signal to the profiler that the next iteration has started
                p.step()

    The following sample shows how to setup up an Execution Trace Observer (`execution_trace_observer`)

    .. code-block:: python

        with torch.profiler.profile(
            ...
            execution_trace_observer=(
                ExecutionTraceObserver().register_callback("./execution_trace.json")
            ),
        ) as p:
            for iter in range(N):
                code_iteration_to_profile(iter)
                p.step()

    You can also refer to test_execution_trace_with_kineto() in tests/profiler/test_profiler.py.
    Note: One can also pass any object satisfying the _ITraceObserver interface.
    """

    def __init__(
        self,
        *,
        activities: Iterable[
            ProfilerActivity
            | dict[ProfilerActivity, list[str] | ProfilerActivityConfig]
        ]
        | None = None,
        schedule: Callable[[int], ProfilerAction] | None = None,
        on_trace_ready: Callable[..., Any] | None = None,
        record_shapes: bool = False,
        profile_memory: bool = False,
        with_stack: bool = False,
        with_flops: bool = False,
        with_modules: bool | None = None,
        experimental_config: _ExperimentalConfig | None = None,
        execution_trace_observer: _ITraceObserver | None = None,
        acc_events: bool = False,
        custom_trace_id_callback: Callable[[], str] | None = None,
        post_processing_timeout_s: float | None = None,
    ) -> None:
        if activities is not None:
            activities_set, _ = _parse_activities(activities)
        else:
            activities_set = supported_activities()
        if len(activities_set) == 0:
            raise AssertionError("No valid profiler activities found")

        super().__init__(
            activities=activities,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            with_flops=with_flops,
            with_modules=with_modules,
            experimental_config=experimental_config,
            execution_trace_observer=execution_trace_observer
            or ExecutionTraceObserver.build_execution_trace_obs_from_env(),
            acc_events=acc_events,
            custom_trace_id_callback=custom_trace_id_callback,
            post_processing_timeout_s=post_processing_timeout_s,
        )

        if schedule:
            self.schedule = schedule
            # add step markers into the trace and table view
            self.record_steps = True
        else:
            self.schedule = _default_schedule_fn
            self.record_steps = False
        self.on_trace_ready = on_trace_ready
        self.step_num = 0
        self.step_rec_fn: prof.record_function | None = None

        schedule_action = self.schedule(self.step_num)
        if schedule_action in _INTERNAL_ACTIONS:
            raise ValueError(
                f"ProfilerAction.{schedule_action.name} is set internally by the "
                "profiler and must not be returned by a user-provided schedule"
            )
        self.current_action = schedule_action
        # Raw schedule output of the previous step, separate from
        # current_action which step() may override to DEVICE_STOPPED. Used to
        # detect cycle boundaries (RECORD_AND_SAVE -> next) when warmup=0,
        # so DEVICE_STOPPED can exit and resume profiling on the new cycle.
        self._prev_schedule_action = schedule_action

        self.action_map: dict[
            tuple[ProfilerAction, ProfilerAction | None], list[Any]
        ] = {
            # key is (prev_action, current_action), value is action list corresponding to the state pair.
            (ProfilerAction.NONE, ProfilerAction.NONE): [],
            (ProfilerAction.NONE, ProfilerAction.WARMUP): [self.prepare_trace],
            (ProfilerAction.NONE, ProfilerAction.RECORD): [
                self.prepare_trace,
                self.start_trace,
            ],
            (ProfilerAction.NONE, ProfilerAction.RECORD_AND_SAVE): [
                self.prepare_trace,
                self.start_trace,
            ],
            (ProfilerAction.WARMUP, ProfilerAction.NONE): [
                partial(warn, "Incorrect schedule: WARMUP followed by NONE"),
                self.start_trace,
                self.stop_trace,
            ],
            (ProfilerAction.WARMUP, ProfilerAction.WARMUP): [],
            (ProfilerAction.WARMUP, ProfilerAction.RECORD): [self.start_trace],
            (ProfilerAction.WARMUP, ProfilerAction.RECORD_AND_SAVE): [self.start_trace],
            (ProfilerAction.RECORD, ProfilerAction.NONE): [
                partial(warn, "Incorrect schedule: RECORD followed by NONE"),
                self.stop_trace,
            ],
            (ProfilerAction.RECORD, ProfilerAction.WARMUP): [
                partial(warn, "Incorrect schedule: RECORD followed by WARMUP"),
                self.stop_trace,
            ],
            (ProfilerAction.RECORD, ProfilerAction.RECORD): [],
            (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE): [],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.NONE): [
                self._finalize_trace,
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.WARMUP): [
                self._finalize_trace,
                self.prepare_trace,
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.RECORD): [
                self._finalize_trace,
                self.prepare_trace,
                self.start_trace,
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.RECORD_AND_SAVE): [
                self._finalize_trace,
                self.prepare_trace,
                self.start_trace,
            ],
            # DEVICE_STOPPED: entered when device collection stops early (e.g.
            # CUPTI buffer overflow). Absorbs the remainder of the current
            # profiling cycle, then exits at the next cycle boundary.
            #
            # All three entry transitions fire _trace_ready so the user's
            # callback is invoked even when entry happens from WARMUP. This
            # matters for active=1 schedules: the only active step (R&S) gets
            # converted to DEVICE_STOPPED via WARMUP -> R&S override, and
            # without _trace_ready firing here the user would never see a
            # callback for that cycle. The trace will be empty (no recording
            # ran), but the callback firing is the signal that the cycle
            # completed.
            (ProfilerAction.WARMUP, ProfilerAction.DEVICE_STOPPED): [
                self.start_trace,
                self._finalize_trace,
            ],
            (ProfilerAction.RECORD, ProfilerAction.DEVICE_STOPPED): [
                self._finalize_trace,
            ],
            (ProfilerAction.DEVICE_STOPPED, ProfilerAction.DEVICE_STOPPED): [],
            (ProfilerAction.DEVICE_STOPPED, ProfilerAction.WARMUP): [
                self.prepare_trace,
            ],
            (ProfilerAction.DEVICE_STOPPED, ProfilerAction.NONE): [],
            # Cycle boundary recovery: when the schedule has no WARMUP phase
            # (warmup=0), DEVICE_STOPPED exits directly into the next cycle's
            # active phase. Mirrors (NONE, RECORD) / (NONE, RECORD_AND_SAVE).
            (ProfilerAction.DEVICE_STOPPED, ProfilerAction.RECORD): [
                self.prepare_trace,
                self.start_trace,
            ],
            (ProfilerAction.DEVICE_STOPPED, ProfilerAction.RECORD_AND_SAVE): [
                self.prepare_trace,
                self.start_trace,
            ],
            # PENDING_FINALIZE: entered by _stop_collection() while recording.
            # Collection has stopped, steps are absorbed, and stop() or
            # _finalize() processes the trace.
            (ProfilerAction.RECORD, ProfilerAction.PENDING_FINALIZE): [
                self._stop_trace_collection,
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.PENDING_FINALIZE): [
                self._stop_trace_collection,
            ],
            (ProfilerAction.PENDING_FINALIZE, ProfilerAction.PENDING_FINALIZE): [],
            # Unreachable transitions:
            # - prev=NONE: step()'s entry guard excludes it, and start() and
            #   __init__ both reject DEVICE_STOPPED from a user schedule.
            # - prev=RECORD_AND_SAVE: entry guard excludes it because the
            #   natural (R&S, *) transitions already do the right thing to
            #   recover.
            (ProfilerAction.NONE, ProfilerAction.DEVICE_STOPPED): [
                partial(_unreachable_transition, "NONE", "DEVICE_STOPPED"),
            ],
            (ProfilerAction.RECORD_AND_SAVE, ProfilerAction.DEVICE_STOPPED): [
                partial(_unreachable_transition, "RECORD_AND_SAVE", "DEVICE_STOPPED"),
            ],
            # used for exit action
            (ProfilerAction.WARMUP, None): [self.start_trace, self.stop_trace],
            (ProfilerAction.RECORD, None): [self._finalize_trace],
            (ProfilerAction.RECORD_AND_SAVE, None): [
                self._finalize_trace,
            ],
            (ProfilerAction.DEVICE_STOPPED, None): [],
            (ProfilerAction.PENDING_FINALIZE, None): [self._finalize_trace],
        }
        # Start tracking increments to profiler step, this will be used
        # by Kineto
        prof.KinetoStepTracker.init_step_count(PROFILER_STEP_NAME)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()
        prof.KinetoStepTracker.erase_step_count(PROFILER_STEP_NAME)
        if self.execution_trace_observer:
            self.execution_trace_observer.cleanup()

    def start(self) -> None:
        self._transit_action(ProfilerAction.NONE, self.current_action)
        if self.record_steps:
            self.step_rec_fn = prof.record_function(
                "ProfilerStep#" + str(self.step_num)
            )
            self.step_rec_fn.__enter__()

    def stop(self) -> None:
        if self.record_steps and self.step_rec_fn:
            self.step_rec_fn.__exit__(None, None, None)
            self.step_rec_fn = None
        self._transit_action(self.current_action, None)
        # Reset current_action to the schedule's view in case step() had
        # overridden it to DEVICE_STOPPED. Without this, a subsequent start()
        # would transit (NONE, DEVICE_STOPPED) — unreachable by contract —
        # and leave the profiler running with no Kineto session.
        if self._prev_schedule_action == ProfilerAction.DEVICE_STOPPED:
            raise AssertionError(
                "_prev_schedule_action must never be DEVICE_STOPPED here"
            )
        self.current_action = self._prev_schedule_action

    def _stop_collection(self) -> None:
        """Stop collecting and end the trace now, but leave processing it, and
        ``on_trace_ready``, to a later :meth:`_finalize` or :meth:`stop`.

        .. warning::
            This is a private, experimental API. It may change or be removed
            without notice.

        This keeps that work out of a region being timed. Steps until then do
        nothing. Does nothing if the profiler is not recording.
        """
        _warn_once(
            "profile._stop_collection() is a private, experimental API and "
            "may change or be removed without notice."
        )
        if self.current_action in (
            ProfilerAction.RECORD,
            ProfilerAction.RECORD_AND_SAVE,
        ):
            self._transit_action(self.current_action, ProfilerAction.PENDING_FINALIZE)
            self.current_action = ProfilerAction.PENDING_FINALIZE

    def _finalize(self) -> None:
        """Process a trace stopped with :meth:`_stop_collection`.

        .. warning::
            This is a private, experimental API. It may change or be removed
            without notice.

        The trace still ends where collection stopped. Does nothing if no such
        stop is pending.
        """
        if self.current_action == ProfilerAction.PENDING_FINALIZE:
            self.stop()

    def step(self) -> None:
        """
        Signals the profiler that the next profiling step has started.
        """
        if self.record_steps and self.step_rec_fn:
            self.step_rec_fn.__exit__(None, None, None)
            # Drop our reference so a subsequent stop() / step() — e.g. after
            # this step() raises — doesn't double-exit the same instance.
            self.step_rec_fn = None
        prev_action = self.current_action
        prev_schedule_action = self._prev_schedule_action
        next_step = self.step_num + 1
        schedule_action = self.schedule(next_step)

        # Note that we check schedule validity BEFORE changing the profiler's
        # internal state. This prevents the profiler from being in an invalid
        # state.
        if schedule_action in _INTERNAL_ACTIONS:
            raise ValueError(
                f"ProfilerAction.{schedule_action.name} is set internally by the "
                "profiler and must not be returned by a user-provided schedule"
            )

        self.step_num = next_step
        self.current_action = schedule_action
        self._prev_schedule_action = schedule_action

        # DEVICE_STOPPED handling: when Kineto signals that device collection
        # has stopped early (e.g. CUPTI buffer overflow), we enter
        # DEVICE_STOPPED and stay there until the current profiling cycle ends.
        #
        # Once in DEVICE_STOPPED (prev_action == DEVICE_STOPPED):
        # - We exit at the next cycle boundary, defined by either:
        #   - prev_schedule_action == RECORD_AND_SAVE: since active > 0,
        #     every cycle ends with RECORD_AND_SAVE, so the next step starts
        #     a new cycle regardless of warmup/wait shape.
        #   - current_action == NONE: safety hatch for user-defined schedules
        #     that may emit NONE without a preceding RECORD_AND_SAVE. (The
        #     standard schedule() builder always pairs them.)
        # - Otherwise we stay in DEVICE_STOPPED, absorbing the rest of the
        #   cycle.
        #
        # Entering DEVICE_STOPPED (override current_action to DEVICE_STOPPED):
        # - We enter when all of the following hold:
        #   - _is_kineto_stopped() is True: Kineto reports the stop.
        #   - use_device is set: a CPU-only profiler must not react to a
        #     stale stopped flag from a previous device profiler.
        #   - prev_action is WARMUP or RECORD: these have no built-in cleanup
        #     in their natural transitions.
        #   - current_action is not NONE: if the schedule is already stopping
        #     us (e.g. RECORD_AND_SAVE -> NONE), respect that rather than
        #     overriding.
        # - Otherwise we leave current_action as the schedule's output.
        # - prev_action == RECORD_AND_SAVE is excluded: the natural (R&S, *)
        #   transitions already call prepare_trace, so overriding here would
        #   skip the reset and waste the next cycle.

        if prev_action == ProfilerAction.PENDING_FINALIZE:
            self.current_action = ProfilerAction.PENDING_FINALIZE
        elif prev_action == ProfilerAction.DEVICE_STOPPED:
            at_cycle_boundary = (
                prev_schedule_action == ProfilerAction.RECORD_AND_SAVE
                or self.current_action == ProfilerAction.NONE
            )
            if not at_cycle_boundary:
                self.current_action = ProfilerAction.DEVICE_STOPPED
        elif (
            torch.autograd._is_kineto_stopped()
            and self.use_device is not None
            and prev_action in (ProfilerAction.WARMUP, ProfilerAction.RECORD)
            and self.current_action != ProfilerAction.NONE
        ):
            warn(
                "Device profiling activity collection was stopped early "
                f"at step {self.step_num}. Profiler schedule is proceeding "
                "until next cycle without actual profiler activity collection."
            )
            self.current_action = ProfilerAction.DEVICE_STOPPED

        self._transit_action(prev_action, self.current_action)
        if os.environ.get("KINETO_USE_DAEMON", "") or (
            is_fbcode() and os.environ.get("KINETO_FORCE_STEP_HOOK", "")
        ):
            prof.KinetoStepTracker.increment_step(PROFILER_STEP_NAME)

        if self.record_steps:
            self.step_rec_fn = prof.record_function(
                "ProfilerStep#" + str(self.step_num)
            )
            self.step_rec_fn.__enter__()

    def set_custom_trace_id_callback(self, callback) -> None:
        """
        Set the trace ID generator. Called at the start of each cycle, so updating
        it between cycles yields distinct IDs per cycle.
        """
        self.custom_trace_id_callback = callback

    def get_trace_id(self):
        """
        Returns the current trace ID.
        """
        if self.profiler is None:
            return None
        return self.profiler.trace_id

    def _finalize_trace(self) -> None:
        with _WaitCounter("pytorch.wait_counter.profiler.trace_finalization").guard():
            self.stop_trace()
            self._trace_ready()

    def _trace_ready(self) -> None:
        if self.on_trace_ready:
            self.on_trace_ready(self)

    def _transit_action(self, prev_action, current_action) -> None:
        action_list = self.action_map.get((prev_action, current_action))
        if action_list:
            for action in action_list:
                action()

    def _stats(self) -> prof._ProfilerStats | None:
        if self.profiler is None:
            return None
        return self.profiler._stats


class ExecutionTraceObserver(_ITraceObserver):
    """Execution Trace Observer

    Each process can have a single ExecutionTraceObserver instance. The observer
    can be added to record function callbacks via calling register_callback()
    explicitly. Without calling unregister_callback(), repeated calls to
    register_callback() will not add additional observers to record function
    callbacks. Once an ExecutionTraceObserver is created, the start() and stop()
    methods control when the event data is recorded.

    Deleting or calling unregister_callback() will remove the observer from the
    record function callbacks, finalize the output file, and will stop
    incurring any overheads.
    """

    def __init__(self) -> None:
        """
        Initializes the default states.
        """
        self._registered = False
        self._execution_trace_running = False
        self.extra_resources_collection = False
        self.resources_dir: str = ""
        self.output_file_path: str = ""
        self.output_file_path_observer: str = ""

    def __del__(self) -> None:
        """
        Calls unregister_callback() to make sure to finalize outputs.
        """
        self.unregister_callback()

    @staticmethod
    def build_execution_trace_obs_from_env() -> ExecutionTraceObserver | None:
        """
        Returns an ExecutionTraceObserver instance if the environment variable
        ENABLE_PYTORCH_EXECUTION_TRACE is set to 1, otherwise returns None.

        Configures the observer to also collect extra resources if the environment variable
        ``ENABLE_PYTORCH_EXECUTION_TRACE_EXTRAS=1``. These are resources such as generated kernels,
        index tensor data etc. that are required to make the Execution Trace replayable.
        """
        if os.environ.get("ENABLE_PYTORCH_EXECUTION_TRACE", "0") == "1":
            try:
                with tempfile.NamedTemporaryFile(
                    "w+t", suffix=".et.json", delete=False
                ) as fp:
                    filename = fp.name
            except Exception as e:
                warn(
                    f"Execution trace will not be recorded. Exception on creating default temporary file: {e}",
                    stacklevel=2,
                )
                return None
            et = ExecutionTraceObserver()
            et.register_callback(filename)
            # additionally, check if the env requires us to collect extra resources
            if os.environ.get("ENABLE_PYTORCH_EXECUTION_TRACE_EXTRAS", "0") == "1":
                et.set_extra_resource_collection(True)
            else:
                et.set_extra_resource_collection(False)
            return et
        return None

    def set_extra_resource_collection(self, val) -> None:
        """
        Collects extra resources such as generated kernels, index tensor data, and any other
        metadata that is required to complete the Execution Trace content.

        The caller should call this method with val=True after calling register_callback() if they want
        to collect the extra resources.
        """
        self.extra_resources_collection = val
        if self.extra_resources_collection:
            self.get_resources_dir(can_create=True)
        return

    def register_callback(self, output_file_path: str) -> Self:
        """
        Adds ET observer to record function callbacks. The data will be
        written to output_file_path.
        """

        def get_temp_uncompressed_file() -> str:
            with tempfile.NamedTemporaryFile("w+b", suffix=".json", delete=False) as fp:
                return fp.name

        if not self._registered:
            self.output_file_path = output_file_path
            if output_file_path.endswith(".gz"):
                output_file_path = get_temp_uncompressed_file()
            self.output_file_path_observer = output_file_path
            self._registered = _add_execution_trace_observer(output_file_path)
        return self

    def get_resources_dir(self, can_create=False) -> str | None:
        """
        Generates the resources directory for the generated kernels,
        or index tensor data or any other metadata that is required
        to complete the Execution Trace content.

        The directory is created right where the ET file is being output.

        Only works if the observer has called set_extra_resource_collection(val=True).

        Returns None if the observer is not configured with extra resource collection.
        """
        if not self.extra_resources_collection:
            return None
        if self.resources_dir:
            # already created
            return self.resources_dir
        generated_path = ExecutionTraceObserver.get_resources_dir_for_et_path(
            self.output_file_path, create_dir=can_create
        )
        if not generated_path:
            # could not find or create the resources dir
            return None
        self.resources_dir = generated_path
        return self.resources_dir

    @staticmethod
    def get_resources_dir_for_et_path(
        trace_path, create_dir: bool = False
    ) -> str | None:
        work_dir, file_name = os.path.split(trace_path)
        resource_dir = os.path.join(
            work_dir, os.path.splitext(file_name)[0] + "_resources"
        )
        if not os.path.exists(resource_dir):
            if create_dir:
                try:
                    os.mkdir(resource_dir)
                except Exception:
                    warn(
                        f"Execution trace exception when creating {resource_dir}",
                        stacklevel=2,
                    )
                    return None
            else:
                return None
        return resource_dir

    def unregister_callback(self) -> None:
        """
        Removes ET observer from record function callbacks.
        """

        def _save_triton_kernels() -> None:
            try:
                resource_dir = self.get_resources_dir()
            except Exception as e:
                warn(
                    f"Execution trace exception when generating resource directory: {e}",
                    stacklevel=2,
                )
                return
            if not resource_dir:
                return

            # Save the kernel paths for the generated kernels
            from torch._inductor.codecache import PyCodeCache

            kernel_files = [
                v.__file__
                for v in PyCodeCache.modules
                if getattr(v, "__file__", None) is not None
            ]

            for kernel_file in kernel_files:
                if kernel_file is None:
                    continue
                name = os.path.basename(kernel_file)
                dst = os.path.join(resource_dir, name)
                shutil.copyfile(kernel_file, dst)

        def _save_gz_file(uncompressed_file: str, output_file: str) -> None:
            print(f"Execution Trace: compressing {uncompressed_file} to {output_file}")
            with open(uncompressed_file, "rb") as fin:
                with gzip.open(output_file, "wb") as fout:
                    fout.writelines(fin)
            os.remove(uncompressed_file)

        if self._registered:
            self.stop()

            try:
                _save_triton_kernels()
            except Exception as e:
                warn(f"Execution trace failed to save kernels: {e}", stacklevel=2)

            _remove_execution_trace_observer()
            if self.output_file_path.endswith("gz"):
                _save_gz_file(self.output_file_path_observer, self.output_file_path)

            self._registered = False

    @property
    def is_registered(self):
        """
        Returns True if the execution trace observer is registered, otherwise False.
        """
        return self._registered

    def is_running(self):
        """
        Returns True if the observer is running, otherwise False.
        """
        return self._execution_trace_running

    def start(self) -> None:
        """
        Starts to capture.
        """
        if self._registered and not self._execution_trace_running:
            _enable_execution_trace_observer()
            self._execution_trace_running = True
            self._record_pg_config()

    def stop(self) -> None:
        """
        Stops to capture.
        """
        if self._execution_trace_running:
            _disable_execution_trace_observer()
            self._execution_trace_running = False

    def cleanup(self) -> None:
        """
        Calls unregister_callback() to make sure to finalize outputs.
        """
        self.unregister_callback()

    def get_output_file_path(self) -> str | None:
        """
        Returns the output file name or None.
        """
        if self.output_file_path:
            return self.output_file_path
        else:
            return None

    def _record_pg_config(self) -> None:
        # Records the PG config info to the trace as node:
        #  ## process_group:init ##
        if (
            self.is_registered
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
        ):
            pg_config_info = torch.distributed.distributed_c10d._world.pg_config_info
            torch.autograd._record_function_with_args_enter(
                "## process_group:init ##",
                json.dumps(pg_config_info, cls=_NumpyEncoder),
            )
