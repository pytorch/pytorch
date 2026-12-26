"""
preserve_global_state, the decorator around Dynamo's frame tracing that saves
the process state tracing can disturb (grad and inference mode, deterministic
algorithm settings, default dtype, RNG states, matmul precision, dispatch keys)
and restores it afterwards, failing loudly if a GlobalStateGuard still sees a
change. While it is active, FX's _forward_from_src is swapped for
fx_forward_from_src_skip_result so Dynamo skips the code FX generates.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Any, TYPE_CHECKING, TypeVar
from typing_extensions import ParamSpec

import torch
from torch._C._dynamo.guards import GlobalStateGuard
from torch.fx.graph_module import _forward_from_src as original_forward_from_src

from .eval_frame import skip_code
from .graph_bytecode_inputs import reset_user_object_tracking
from .utils import (
    maybe_disable_inference_mode,
    maybe_disable_inference_mode_for_fake_prop,
    setup_compile_debug,
)


if TYPE_CHECKING:
    from collections.abc import Callable
    from types import FunctionType


_T = TypeVar("_T")
_P = ParamSpec("_P")


@functools.wraps(original_forward_from_src)
def fx_forward_from_src_skip_result(
    src: str, globals: dict[str, Any], co_fields: dict[str, str] | None = None
) -> FunctionType:
    # we monkey patch FX to prevent infinite loop of trying to convert
    # our generated code
    result = original_forward_from_src(src, globals, co_fields)
    skip_code(result.__code__)
    return result


def preserve_global_state(fn: Callable[_P, _T]) -> Callable[_P, _T]:
    """
    Context manager to:
        1) Save/restore torch.is_grad_enabled() state
        2) Save/restore torch random state
        3) Monkey patch torch.fx.graph_module._forward_from_src

    NOTE: Python random state is preserved in eval_frame_cpp.cpp instead,
    so that it wraps more of the compilation pipeline.
    """

    @functools.wraps(fn)
    def _fn(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        guards = GlobalStateGuard()
        prior_grad_mode = torch.is_grad_enabled()

        # Just in case we get left in a bad dispatch state we want to restore
        # it. This can happen because the dispatch bits aren't a true
        # stack/counter - so we can't just increment/decrement them as we enter
        # and leave.
        with (
            torch._C._PreserveDispatchKeyGuard(),
            maybe_disable_inference_mode(),
            maybe_disable_inference_mode_for_fake_prop(),
        ):
            prior_inference_mode = torch.is_inference_mode_enabled()
            # Save the process default and this thread's override separately:
            # restoring the resolved value through the global setter would
            # leak a torch.deterministic_policy scope into the process default.
            prior_deterministic, prior_warn_only = (
                torch._C._get_deterministic_algorithms_default()
            )
            prior_deterministic_override = (
                torch._C._get_deterministic_algorithms_override()
            )
            import torch._inductor.config as inductor_config

            prior_inductor_deterministic = inductor_config.deterministic
            prior_mobile_allocator_state = (
                torch._C._is_default_mobile_cpu_allocator_set()
            )
            prior_dtype = torch.get_default_dtype()
            torch_rng_state = torch.random.get_rng_state()
            cuda_rng_state = None
            # get_rng_state() initializes CUDA, so only save an initialized device.
            if torch.cuda.is_initialized():
                with torch._C.DisableTorchFunction():
                    cuda_rng_state = torch.cuda.get_rng_state()
            cuda_matmul_fp32_prec = torch.backends._get_fp32_precision_state(
                "cuda.matmul"
            )
            prior_fwd_from_src = torch.fx.graph_module._forward_from_src
            torch.fx.graph_module._forward_from_src = fx_forward_from_src_skip_result
            cleanup = setup_compile_debug()
            exit_stack = contextlib.ExitStack()
            exit_stack.enter_context(
                torch.fx._symbolic_trace._maybe_revert_all_patches()
            )
            reset_user_object_tracking()
            try:
                return fn(*args, **kwargs)
            finally:
                cleanup.close()
                exit_stack.close()
                torch._C._set_grad_enabled(prior_grad_mode)
                torch.autograd.grad_mode._enter_inference_mode(prior_inference_mode)
                torch._C._set_deterministic_algorithms(
                    prior_deterministic, warn_only=prior_warn_only
                )
                torch._C._set_deterministic_algorithms_override(
                    prior_deterministic_override
                )
                if inductor_config.deterministic != prior_inductor_deterministic:
                    inductor_config.deterministic = prior_inductor_deterministic
                torch.random.set_rng_state(torch_rng_state)
                torch.set_default_dtype(prior_dtype)
                curr_mobile_allocator_state = (
                    torch._C._is_default_mobile_cpu_allocator_set()
                )
                if prior_mobile_allocator_state != curr_mobile_allocator_state:
                    torch._C._unset_default_mobile_cpu_allocator()
                if cuda_rng_state is not None:
                    with torch._C.DisableTorchFunction():
                        torch.cuda.set_rng_state(cuda_rng_state)
                torch.backends._set_fp32_precision_state(cuda_matmul_fp32_prec)
                torch.fx.graph_module._forward_from_src = prior_fwd_from_src
                # The trace-time objects are stale once compilation ends; leaving
                # them makes every forward of a graph without a pre-graph store
                # snapshot them for backward.
                reset_user_object_tracking()
                if not guards.check():
                    raise AssertionError(
                        f"Global {guards.reason()}state changed while dynamo tracing, please report a bug"
                    )

    _fn._torchdynamo_orig_backend = fn  # type: ignore[attr-defined]
    return _fn
