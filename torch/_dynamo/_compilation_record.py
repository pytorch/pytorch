"""
The record that Dynamo logs for each compile: CompilationMetrics, and the JSON text of
the configs that go into it. torch._dynamo.utils fills in the records and keeps them.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, cast, TYPE_CHECKING

import torch
import torch._functorch.config
from torch._utils_internal import justknobs_check

from . import config


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


# Version field added to every log. Increment to make it easier to distinguish new
# vs. old entries when you make a substantive change to how the logs are populated.
LOG_FORMAT_VERSION = 3


@dataclasses.dataclass
class CompilationMetrics:
    compile_id: str | None = None
    frame_key: str | None = None
    co_name: str | None = None
    co_filename: str | None = None
    co_firstlineno: int | None = None
    cache_size: int | None = None
    accumulated_cache_size: int | None = None
    guard_count: int | None = None
    shape_env_guard_count: int | None = None
    graph_op_count: int | None = None
    graph_node_count: int | None = None
    graph_input_count: int | None = None
    start_time: float | None = None
    entire_frame_compile_time_s: float | None = None
    backend_compile_time_s: float | None = None
    inductor_compile_time_s: float | None = None
    code_gen_time_s: float | None = None
    fail_type: str | None = None
    fail_reason: str | None = None
    fail_user_frame_filename: str | None = None
    fail_user_frame_lineno: int | None = None
    non_compliant_ops: set[str] | None = None
    compliant_custom_ops: set[str] | None = None
    restart_reasons: set[str] | None = None
    dynamo_time_before_restart_s: float | None = None
    stack_trace: list[str] | None = None
    exception_stack_trace: list[str] | None = None
    graph_node_shapes: str | None = None
    # Sometimes, we will finish analyzing a frame but conclude we don't want
    # to install any guarded code.  True means we actually decided to install
    # a compiled frame
    has_guarded_code: bool | None = None
    remote_cache_time_saved_s: float | None = None
    structured_logging_overhead_s: float | None = None
    config_suppress_errors: bool | None = None
    config_inline_inbuilt_nn_modules: bool | None = None
    specialize_float: bool | None = None
    dynamo_config: str | None = None
    compiler_config: str | None = None
    is_forward: bool | None = None
    num_triton_bundles: int | None = None
    remote_fx_graph_cache_get_time_ms: int | None = None
    remote_fx_graph_cache_put_time_ms: int | None = None
    start_time_us: int | None = None
    duration_us: int | None = None
    dynamo_cumulative_compile_time_us: int | None = None
    aot_autograd_cumulative_compile_time_us: int | None = None
    inductor_cumulative_compile_time_us: int | None = None
    inductor_code_gen_cumulative_compile_time_us: int | None = None
    triton_compile_time_us: int | None = None
    runtime_cudagraphify_time_us: int | None = None
    runtime_triton_autotune_time_us: int | None = None
    dynamo_compile_time_before_restart_us: int | None = None
    distributed_ephemeral_timeout_us: int | None = None
    structured_logging_overhead_us: int | None = None
    remote_fx_graph_cache_get_time_us: int | None = None
    remote_fx_graph_cache_put_time_us: int | None = None
    backward_cumulative_compile_time_us: int | None = None
    end_time_us: int | None = None
    pre_grad_pass_time_us: int | None = None
    post_grad_pass_time_us: int | None = None
    joint_graph_pass_time_us: int | None = None
    log_format_version: int = LOG_FORMAT_VERSION
    inductor_config: str | None = None
    remote_cache_version: int | None = None
    inductor_fx_remote_cache_hit_count: int | None = 0
    inductor_fx_remote_cache_miss_count: int | None = 0
    inductor_fx_remote_cache_backend_type: str | None = None
    inductor_fx_remote_cache_hit_keys: str | None = None
    inductor_fx_remote_cache_miss_keys: str | None = None
    inductor_fx_local_cache_hit_count: int | None = 0
    inductor_fx_local_cache_miss_count: int | None = 0
    aotautograd_remote_cache_hit_count: int | None = 0
    aotautograd_remote_cache_miss_count: int | None = 0
    aotautograd_local_cache_hit_count: int | None = 0
    aotautograd_local_cache_miss_count: int | None = 0
    cuda_version: str | None = None
    triton_version: str | None = None
    feature_usage: dict[str, bool] | None = None
    compile_time_autotune_time_us: int | None = None
    is_runtime: bool | None = False
    gc_time_us: int | None = None
    tensorify_float_attempt: bool | None = None
    tensorify_float_success: bool | None = None
    tensorify_float_failure: set[str] | None = None
    guard_latency_us: float | None = None
    recompile_reason: str | None = None
    num_graph_breaks: int | None = None
    triton_kernel_compile_times_us: str | None = None
    ir_count: int | None = None
    cudagraph_skip_reason: str | None = None
    python_version: str | None = None
    pgo_put_remote_code_state_time_us: int | None = None
    pgo_get_remote_code_state_time_us: int | None = None
    # The number of elements within parameters. This is classically what people
    # think of when they think of parameters in a ML model.
    param_numel: int | None = None
    # The number of elements counted by bytes - i.e. a float32 is 4 bytes
    # per element.
    param_bytes: int | None = None
    # The number of parameters counted by fields. This is mostly a proxy for
    # the number of distinct type of params.
    param_count: int | None = None
    recompile_user_contexts: set[str] | None = None
    inline_inbuilt_nn_modules_candidate: bool | None = False
    pytorch_version: str | None = None
    inductor_provenance: set[str] | None = None
    functorch_config: str | None = None

    @classmethod
    def create(cls, metrics: dict[str, object]) -> CompilationMetrics:
        """
        Factory method to create a CompilationMetrics from a dict of fields.
        Includes the logic to add legacy fields and any pre-processing, e.g.,
        we transform some fields to comma-separated strings for scuba logging.
        """

        def us_to_s(metric: int | None) -> float | None:
            return metric / 1e6 if metric is not None else None

        def us_to_ms(metric: int | None) -> int | None:
            return metric // 1000 if metric is not None else None

        def collection_to_str(metric: object | None) -> str | None:
            def safe_str(item: object) -> str:
                try:
                    return str(item)
                except Exception:
                    return "<unknown>"

            if metric is None:
                return None

            if not isinstance(metric, (set, list)):
                return "<unknown>"

            return ",".join(safe_str(item) for item in sorted(metric))

        def collection_to_json_str(metric: object | None) -> str | None:
            if metric is None:
                return None
            try:
                return json.dumps(list(cast("Iterable[object]", metric)))
            except Exception:
                return "<unknown>"

        # TODO: The following are legacy fields, populated from the fields that replace
        # them. Remove these when we decide we can really deprecate them.
        legacy_metrics = {
            "start_time": us_to_s(cast("int | None", metrics.get("start_time_us"))),
            "entire_frame_compile_time_s": us_to_s(
                cast("int | None", metrics.get("dynamo_cumulative_compile_time_us"))
            ),
            "backend_compile_time_s": us_to_s(
                cast(
                    "int | None",
                    metrics.get("aot_autograd_cumulative_compile_time_us"),
                )
            ),
            "inductor_compile_time_s": us_to_s(
                cast("int | None", metrics.get("inductor_cumulative_compile_time_us"))
            ),
            "code_gen_time_s": us_to_s(
                cast(
                    "int | None",
                    metrics.get("inductor_code_gen_cumulative_compile_time_us"),
                )
            ),
            "remote_cache_time_saved_s": us_to_s(
                cast("int | None", metrics.get("distributed_ephemeral_timeout_us"))
            ),
            "remote_fx_graph_cache_get_time_ms": us_to_ms(
                cast("int | None", metrics.get("remote_fx_graph_cache_get_time_us"))
            ),
            "remote_fx_graph_cache_put_time_ms": us_to_ms(
                cast("int | None", metrics.get("remote_fx_graph_cache_put_time_us"))
            ),
            "structured_logging_overhead_s": us_to_s(
                cast("int | None", metrics.get("structured_logging_overhead_us"))
            ),
        }

        all_metrics = {**legacy_metrics, **metrics}

        # Processing before logging:
        all_metrics["inductor_fx_remote_cache_hit_keys"] = collection_to_str(
            all_metrics.get("inductor_fx_remote_cache_hit_keys")
        )
        all_metrics["inductor_fx_remote_cache_miss_keys"] = collection_to_str(
            all_metrics.get("inductor_fx_remote_cache_miss_keys")
        )
        all_metrics["triton_kernel_compile_times_us"] = collection_to_json_str(
            all_metrics.get("triton_kernel_compile_times_us")
        )
        compile_id = all_metrics.get("compile_id")
        all_metrics["compile_id"] = str(compile_id) if compile_id else None

        # pyrefly: ignore [bad-argument-type]
        return cls(**all_metrics)


# The last snapshot of each config, and the JSON made from it.
_logged_configs: dict[str, tuple[dict[str, Any], str]] = {}


def _config_to_json(
    name: str, snapshot: dict[str, Any], to_json: Callable[[dict[str, Any]], str]
) -> str:
    last = _logged_configs.get(name)
    # Snapshots share the values of options that didn't change. Don't compare with ==,
    # which doesn't tell True from 1.
    if (
        last is not None
        and last[0].keys() == snapshot.keys()
        and all(last[0][key] is value for key, value in snapshot.items())
    ):
        return last[1]
    result = to_json(dict(snapshot))
    _logged_configs[name] = snapshot, result
    return result


def _get_dynamo_config_for_logging() -> str | None:
    def clean_for_json(d: dict[str, Any]) -> dict[str, Any]:
        blocklist = {
            "TYPE_CHECKING",
            "log_file_name",
            "verbose",
            "repro_after",
            "repro_level",
            "repro_forward_only",
            "repro_tolerance",
            "repro_ignore_non_fp",
            "same_two_models_use_fp64",
            "base_dir",
            "debug_dir_root",
            "_save_config_ignore",
            "log_compilation_metrics",
            "inject_BUILD_SET_unimplemented_TESTING_ONLY",
            "_autograd_backward_strict_mode_banned_ops",
            "reorderable_logging_functions",
            "ignore_logger_methods",
            "ignore_logging_functions",
            "traceable_tensor_subclasses",
            "nontraceable_tensor_subclasses",
            "_custom_ops_profile",
        }

        return {
            key: (
                sorted(value)
                if isinstance(value, set)
                else value.to_jsonable()
                if hasattr(value, "to_jsonable")
                else value
            )
            for key, value in d.items()
            if key not in blocklist
        }

    return _config_to_json(
        "dynamo",
        config.get_config_copy(readonly_values=True),
        lambda d: json.dumps(clean_for_json(d), sort_keys=True),
    )


def _compiler_config_for_logging() -> str | None:
    def clean_for_json(d: dict[str, Any]) -> dict[str, Any]:
        blocklist = {
            "TYPE_CHECKING",
        }

        return {
            key: sorted(value) if isinstance(value, set) else value
            for key, value in d.items()
            if key not in blocklist
        }

    if not torch.compiler.config:
        return None

    try:
        compiler_config_copy = torch.compiler.config.get_config_copy(  # type: ignore[attr-defined]
            readonly_values=True
        )
    except (TypeError, AttributeError):
        return "Compiler Config cannot be pickled"

    return _config_to_json(
        "compiler",
        compiler_config_copy,
        lambda d: json.dumps(clean_for_json(d), sort_keys=True),
    )


def _scrubbed_inductor_config_for_logging() -> str | None:
    """
    Method to parse and scrub uninteresting configs from inductor config
    """

    def to_json(inductor_config_copy: dict[str, Any]) -> str:
        # TypeSafeSerializer for json.dumps()
        # Skips complex types as values in config dict
        class TypeSafeSerializer(json.JSONEncoder):
            def default(self, o: Any) -> Any:
                try:
                    return super().default(o)
                except Exception:
                    return "Value is not JSON serializable"

        keys_to_scrub: set[Any] = set()
        for key, val in inductor_config_copy.items():
            if not isinstance(key, str):
                keys_to_scrub.add(key)
            # Convert set() to list for json.dumps()
            if isinstance(val, set):
                inductor_config_copy[key] = list(val)
        # Evict unwanted keys
        for key in keys_to_scrub:
            del inductor_config_copy[key]
        # Stringify Inductor config
        return json.dumps(
            inductor_config_copy,
            cls=TypeSafeSerializer,
            skipkeys=True,
            sort_keys=True,
        )

    inductor_conf_str = None
    inductor_config_copy = None

    if torch._inductor.config:
        try:
            # Skips entries excluded from saved configs, such as custom passes,
            # which can hold arbitrary objects.
            inductor_config_copy = torch._inductor.config.get_serializable_config_copy(
                readonly_values=True
            )
        except (TypeError, AttributeError, RuntimeError, AssertionError):
            inductor_conf_str = "Inductor Config cannot be pickled"

    if inductor_config_copy is not None:
        try:
            inductor_conf_str = _config_to_json(
                "inductor", inductor_config_copy, to_json
            )
        except Exception:
            # Don't crash because of runtime logging errors
            inductor_conf_str = "Inductor Config is not JSON serializable"
    return inductor_conf_str


def _functorch_config_for_logging() -> str | None:
    """Serialize functorch config (AOT autograd settings) for Scuba logging."""
    if not justknobs_check("pytorch/dynamo:log_functorch_config"):
        return None

    try:
        functorch_config_copy = torch._functorch.config.get_serializable_config_copy(
            readonly_values=True
        )
    except (TypeError, AttributeError, RuntimeError, AssertionError):
        return None

    try:
        blocklist = {
            "TYPE_CHECKING",
            "_save_config_ignore",
        }
        clean = {
            k: (list(v) if isinstance(v, set) else v)
            for k, v in functorch_config_copy.items()
            if k not in blocklist and isinstance(k, str)
        }
        return json.dumps(clean, sort_keys=True, default=str)
    except Exception:
        return "Functorch Config is not JSON serializable"
