# mypy: allow-untyped-decorators
# mypy: allow-untyped-defs
import functools
import logging
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import Any, cast, Generic, TYPE_CHECKING, TypeVar

import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.autograd.graph import _MultiHandle
from torch.distributed import _spmd_no_typecheck
from torch.distributed._composable_state import (
    _get_module_state,
    _insert_module_state,
    _State,
)
from torch.distributed.device_mesh import _get_device_handle
from torch.distributed.fsdp._common_utils import collect_grad_tensors
from torch.distributed.tensor import DTensor
from torch.distributed.utils import _apply_to_tensors, _to_kwargs

from ._fsdp_api import MixedPrecisionPolicy
from ._fsdp_common import (
    _cast_fp_tensor,
    _disable_functorch_if_active,
    _dynamo_disable,
    DDPMeshInfo,
    is_bw,
    TrainingState,
)
from ._fsdp_param_group import _GradientReductionState, FSDPCommContext, FSDPParamGroup


if TYPE_CHECKING:
    from ._fsdp_param import FSDPParam

logger = logging.getLogger("torch.distributed.fsdp.fully_shard")

_StateType = TypeVar("_StateType", bound="FSDPState")


class FSDPStateContext(Generic[_StateType]):
    """This has state shared across FSDP states."""

    def __init__(self) -> None:
        # All FSDP states in the root state's module tree, in
        # ``named_modules()`` pre-order. ``_force_complete_incomplete_states``
        # iterates ``reversed`` so within a nesting chain the deepest
        # state's ``output_dtype`` cast applies first, matching the order
        # ``_post_forward`` would unwind in the non-partial case.
        self.all_states: list[_StateType] = []
        # Iteration's forward root runs the once-per-forward logic; this root
        # may not be the overall root set by lazy initialization in cases where
        # only a submodule runs forward (e.g. encoder-only for eval)
        self.iter_forward_root: _StateType | None = None
        # Final callback should only be queued once per backward
        self.post_backward_final_callback_queued: bool = False
        # Whether to finalize backward in this backward's final callback
        self.is_last_backward: bool = True
        # Whether backward finalization is owned by the caller
        self.manual_backward_finalization: bool = False
        # Manual finalization mode selected when backward starts
        self.manual_backward_finalization_active: bool | None = None
        # An asynchronous explicit finalization must be waited on before this
        # FSDP tree starts more work.
        self.gradient_reduction_pending: bool = False
        # Optional user-provided event recorded after optimizer for the
        # all-gather streams to wait on in the root pre-forward
        self.post_optim_event: torch.Event | None = None
        # Whether a reduction used reduce_buffers_in_current_stream, so that a
        # sharded gradient may be on the current stream. It stays set after the
        # option is unset. See Note [Reduce buffers on the current stream].
        self.grads_maybe_on_current_stream: bool = False
        # Whether a parameter has a post-accumulate-grad hook, checked at the
        # first reduction of each backward; None before the check. Only read
        # when grads_maybe_on_current_stream is set.
        self.has_post_accumulate_grad_hooks: bool | None = None
        # Parameters of the root module that FSDP does not manage, e.g. those
        # in ignored_params
        self.non_fsdp_params: list[nn.Parameter] = []
        # Gradients that reduce_buffers_in_current_stream allocated, held while
        # hooks may free them. held_grads_stream is the current stream at the
        # check; releasing to it assumes backward runs on the same stream in
        # every iteration.
        self.held_grads: list[torch.Tensor] = []
        self.held_grads_stream: torch.Stream | None = None
        # Active FSDPModule.set_partial_backward(True) state and group scopes, if any
        self.partial_backward_states: frozenset[_StateType] | None = None
        self.partial_backward_groups: frozenset[FSDPParamGroup] | None = None
        # Set once a with-grad forward or backward runs under
        # set_partial_backward(True) and cleared by any unscoped backward
        # callback, finalize_backward(), or reset_iter_state().
        self.partial_backward_pending: bool = False
        # Set when an unscoped with-grad forward registers pre-backward hooks
        # and cleared by any unscoped backward callback, finalize_backward(),
        # or reset_iter_state().
        self.has_pending_with_grad_forward: bool = False
        # Set when automatic backward finalization rejects active overrides,
        # forcing reset_iter_state() before the next root forward.
        self.failed_backward_finalization: bool = False

    def check_post_accumulate_grad_hooks(self, current_stream: torch.Stream) -> None:
        """If a parameter of the root module has a post-accumulate-grad hook,
        holds the sharded gradients that reduce_buffers_in_current_stream
        allocated. A hook can free any of them while FSDP's streams still read
        or add into them."""
        fsdp_params = [
            fsdp_param
            for state in self.all_states
            for group in state._fsdp_param_groups
            for fsdp_param in group.fsdp_params
        ]
        self.has_post_accumulate_grad_hooks = any(
            fsdp_param.sharded_param._post_accumulate_grad_hooks
            for fsdp_param in fsdp_params
        ) or any(param._post_accumulate_grad_hooks for param in self.non_fsdp_params)
        if self.has_post_accumulate_grad_hooks:
            self.held_grads.extend(
                cast(DTensor, fsdp_param.sharded_param.grad)._local_tensor
                for fsdp_param in fsdp_params
                if fsdp_param.sharded_grad_on_current_stream
                and fsdp_param.sharded_param.grad is not None
            )
            self.held_grads_stream = current_stream

    def release_held_grads(
        self, current_stream: torch.Stream, post_reduce_events: Iterable[torch.Event]
    ) -> None:
        """Releases the held gradients. The current stream must have waited on
        the last post-reduce events."""
        stream = self.held_grads_stream
        if stream is not None and stream != current_stream:
            for event in post_reduce_events:
                stream.wait_event(event)
        self.held_grads.clear()
        self.held_grads_stream = None


class FSDPState(_State):
    # Name used in error messages; subclasses can override
    _state_name: str = "FSDP"

    def __init__(self) -> None:
        super().__init__()
        # Support multiple param groups for per-param mesh support.
        # Each group has params with the same mesh_info.
        self._fsdp_param_groups: list[FSDPParamGroup] = []
        self._is_root: bool | None = None  # root set during lazy init
        self._state_ctx = FSDPStateContext()
        self._comm_ctx = FSDPCommContext()
        self._training_state: TrainingState = TrainingState.IDLE
        self._states_to_forward_prefetch: list[FSDPState] = []
        self._states_to_backward_prefetch: list[FSDPState] = []
        self._modules_to_run_forward: set[nn.Module] = set()
        self._standalone_frozen_input: bool = False
        # ``False`` when user set reshard_after_forward
        # through ``fully_shard`` or ``set_reshard_after_forward``
        self._auto_reshard_after_forward: bool | None = True

    def _get_state_for_module(self, module: nn.Module) -> "FSDPState | None":
        """Get the state for a module. Subclasses can override to use different state getters."""
        return _get_module_fsdp_state(module)

    @property
    def _fsdp_param_group(self) -> FSDPParamGroup | None:
        """
        Returns the param group for backward compatibility.
        This property is only valid when there is at most one param group.
        For per-param mesh support with multiple param groups, use
        ``_fsdp_param_groups`` instead.
        """
        if len(self._fsdp_param_groups) > 1:
            group_fqns = [g._module_fqn for g in self._fsdp_param_groups]
            raise AssertionError(
                f"Expected at most 1 param group for backward compatibility, "
                f"but got {len(self._fsdp_param_groups)} (fqns: {group_fqns}). "
                f"Use `_fsdp_param_groups` (plural) to access all param groups "
                f"when using per-param mesh via shard_placement_fn returning "
                f"ShardPlacementResult."
            )
        if self._fsdp_param_groups:
            return self._fsdp_param_groups[0]
        return None

    # Define a separate init since `__init__` is called in the contract
    def init(
        self,
        modules: tuple[nn.Module, ...],
        device: torch.device,
        mp_policy: MixedPrecisionPolicy,
        auto_reshard_after_forward: bool,
    ) -> None:
        for module in modules:
            _insert_module_state(module, self)
        self._modules = modules
        self._device = device
        self._device_handle = _get_device_handle(device.type)
        self._mp_policy = replace(mp_policy, param_dtype_override_fn=None)
        self._auto_reshard_after_forward = auto_reshard_after_forward
        if len(modules) == 1:
            self._pre_forward_hook_handle = modules[0].register_forward_pre_hook(
                self._pre_forward, prepend=True, with_kwargs=True
            )
            self._post_forward_hook_handle = modules[0].register_forward_hook(
                self._post_forward, prepend=False
            )
        else:
            hook_handle = _register_group_forward_hooks(modules, self)
            self._pre_forward_hook_handle = hook_handle
            self._post_forward_hook_handle = hook_handle

    def _root_pre_forward(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        self._lazy_init()
        if self._state_ctx.iter_forward_root is not None:
            return args, kwargs
        logger.debug("FSDP::root_pre_forward")
        self._state_ctx.iter_forward_root = self
        if not is_bw() and self._state_ctx.partial_backward_states is None:
            self._comm_ctx.mark_forward_start()
        with torch.profiler.record_function("FSDP::root_pre_forward"):
            # Wait for optimizer before implicitly prefetched all-gathers
            if (event := self._state_ctx.post_optim_event) is not None:
                self._comm_ctx.all_gather_copy_in_stream.wait_event(event)
                self._comm_ctx.all_gather_stream.wait_event(event)
                self._state_ctx.post_optim_event = None
            else:
                current_stream = self._device_handle.current_stream()
                self._comm_ctx.all_gather_copy_in_stream.wait_stream(current_stream)
                self._comm_ctx.all_gather_stream.wait_stream(current_stream)
            if self._device.type in [
                "cuda",
                "hpu",
                "xpu",
                "mtia",
                torch._C._get_privateuse1_backend_name(),
            ]:
                if args or kwargs:
                    with torch.profiler.record_function("FSDP::inputs_to_device"):
                        args_tuple, kwargs_tuple = _to_kwargs(
                            args, kwargs, self._device, False
                        )  # same as DDP
                    args = args_tuple[0]
                    kwargs = kwargs_tuple[0]
        return args, kwargs

    def _lazy_init(self) -> None:
        """
        Lazy initialization represents when all modules' parallelisms have
        finalized (e.g. FSDP has been applied to all desired modules). This
        means that we can determine which state is the root, and we do so by
        the 1st state to run forward.
        """
        if self._is_root is not None:
            return  # no-op: already initialized
        if len(self._modules) > 1:
            raise RuntimeError(
                f"{self._state_name} requires a single root module but got {self._modules}"
            )
        root_module = self._modules[0]
        for module in root_module.modules():
            state = self._get_state_for_module(module)
            if (
                state is not None
                and state is not self
                and state._state_ctx.manual_backward_finalization
            ):
                raise RuntimeError(
                    "set_manual_backward_finalization must be called on the "
                    f"root {self._state_name} module"
                )
        self._is_root = True
        visited_states: set[FSDPState] = set()
        for module_name, module in root_module.named_modules():
            if (state := self._get_state_for_module(module)) is None:
                continue
            if module is not root_module:
                if state not in visited_states and state._is_root is not None:
                    raise RuntimeError(
                        f"{self._state_name} state has already been lazily initialized for "
                        f"{module_name}\n{self._state_name} requires running forward through "
                        "the root module first"
                    )
                state._is_root = False
            # A single state can map to multiple modules (e.g.
            # fully_shard([mod_a, mod_b, mod_c])), so dedup here.
            if state not in visited_states:
                self._state_ctx.all_states.append(state)
            visited_states.add(state)
        # For the root, do not reshard after forward since for training,
        # the parameters would be freed and all-gathered immediately
        if self._auto_reshard_after_forward:
            for fsdp_param_group in self._fsdp_param_groups:
                fsdp_param_group.post_forward_mesh_info = None
        self._init_fqns()
        self._init_shared_state()
        self._validate_no_duplicate_params()
        fsdp_params = {
            fsdp_param.sharded_param
            for state in self._state_ctx.all_states
            for fsdp_param_group in state._fsdp_param_groups
            for fsdp_param in fsdp_param_group.fsdp_params
        }
        self._state_ctx.non_fsdp_params = [
            param for param in root_module.parameters() if param not in fsdp_params
        ]
        # Run parameter group lazy inits after initializing FQNs for improved
        # error messages
        for state in self._state_ctx.all_states:
            for fsdp_param_group in state._fsdp_param_groups:
                fsdp_param_group.lazy_init()

    def _validate_no_duplicate_params(self) -> None:
        seen: set[int] = set()
        for state in self._state_ctx.all_states:
            for fsdp_param_group in state._fsdp_param_groups:
                for fsdp_param in fsdp_param_group.fsdp_params:
                    if fsdp_param._orig_param_uid in seen:
                        raise ValueError(
                            f"Parameter '{fsdp_param._param_fqn}' is shared with a "
                            f"parameter already managed by another FSDP group. "
                            f"For shared/tied parameters, use "
                            f"fully_shard([module_a, module_b]) to place them in "
                            f"the same FSDP group."
                        )
                    seen.add(fsdp_param._orig_param_uid)

    def _init_shared_state(self) -> None:
        self._comm_ctx.lazy_init(self._device)
        for state in self._state_ctx.all_states:
            state._state_ctx = self._state_ctx
            state._comm_ctx = self._comm_ctx
            num_groups = len(state._fsdp_param_groups)
            for i, fsdp_param_group in enumerate(state._fsdp_param_groups):
                fsdp_param_group.comm_ctx = self._comm_ctx
                fsdp_param_group._state_ctx = self._state_ctx
                fsdp_param_group._param_group_index = i
                fsdp_param_group._num_param_groups = num_groups
        # The reduce-scatter input-buffer cap governs the single shared
        # reduce_scatter_states list, so resolve the per-group caps into one
        # effective value (the most aggressive); a lower-cap group must not
        # silently undo a higher-cap group's retention.
        self._comm_ctx.reduce_scatter_max_input_buffers = max(
            (
                fsdp_param_group.reduce_scatter_max_input_buffers
                for state in self._state_ctx.all_states
                for fsdp_param_group in state._fsdp_param_groups
            ),
            default=1,
        )

    def _init_fqns(self) -> None:
        """Sets module and parameter FQN attributes for debugging."""
        if not self._is_root:
            raise AssertionError("Expected _is_root to be True")
        root_module = self._modules[0]
        param_to_fsdp_param: dict[nn.Parameter, FSDPParam] = {}
        # Build a mapping from module to all its FSDPParamGroups (not just one)
        module_to_fsdp_param_groups: dict[nn.Module, list[FSDPParamGroup]] = {}
        for state in self._state_ctx.all_states:
            for fsdp_param_group in state._fsdp_param_groups:
                for fsdp_param in fsdp_param_group.fsdp_params:
                    param_to_fsdp_param[fsdp_param.sharded_param] = fsdp_param
                for module in fsdp_param_group.modules:
                    if module not in module_to_fsdp_param_groups:
                        module_to_fsdp_param_groups[module] = []
                    module_to_fsdp_param_groups[module].append(fsdp_param_group)
        for param_name, param in root_module.named_parameters():
            if param in param_to_fsdp_param:
                param_to_fsdp_param[param]._param_fqn = param_name
        for module_name, module in root_module.named_modules():
            if module in module_to_fsdp_param_groups:
                # Set FQN for all param groups associated with this module
                for fsdp_param_group in module_to_fsdp_param_groups[module]:
                    module_fqn = fsdp_param_group._module_fqn
                    if module_fqn is None:
                        fsdp_param_group._module_fqn = module_name
                    else:
                        if not isinstance(module_fqn, str):
                            raise AssertionError(
                                f"Expected module_fqn to be str, got {type(module_fqn)}: {module_fqn}"
                            )
                        module_fqn += f", {module_name}"
                        fsdp_param_group._module_fqn = module_fqn

    @_dynamo_disable
    def _pre_forward(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if (
            self._state_ctx.gradient_reduction_pending
            or self._comm_ctx.active_gradient_reduction is not None
        ):
            raise RuntimeError(
                "The previous gradient reduction must be waited on before forward"
            )
        if self._is_root and not is_bw():
            if self._state_ctx.failed_backward_finalization:
                raise RuntimeError(
                    f"{self._state_name} started a new forward after automatic "
                    "backward finalization failed; call reset_iter_state() to "
                    "discard the failed iteration."
                )
            if (
                torch.is_grad_enabled()
                and (
                    self._state_ctx.partial_backward_states is None
                    or self not in self._state_ctx.partial_backward_states
                )
                and not self._state_ctx.manual_backward_finalization
                and self._state_ctx.partial_backward_pending
            ):
                raise RuntimeError(
                    f"{self._state_name} started a new forward after a "
                    "forward/backward under set_partial_backward(True) that "
                    "was not followed by a full backward. When no outer "
                    "backward follows (e.g. a frozen decoder), disable "
                    "set_partial_backward / set_defer_gradient_reduction / "
                    "set_manual_reshard before the final backward, or call "
                    "reset_iter_state() to discard."
                )
        # When composing with module-hook-based activation checkpointing, the
        # pre-backward hook is responsible for the unshard
        if self._training_state == TrainingState.PRE_BACKWARD:
            with _spmd_no_typecheck():
                # With nested FSDP and multiple forward passes before backward,
                # the params might have been resharded by a previous post_backward.
                # We need to ensure params are unsharded for AC recomputation.
                for fsdp_param_group in self._fsdp_param_groups:
                    if not fsdp_param_group.is_unsharded:
                        fsdp_param_group.unshard()
                        fsdp_param_group.wait_for_unshard()
            return self._cast_forward_inputs(args, kwargs)

        # With grouped ``fully_shard([a, b, ...])`` the pre-hook fires per
        # module (so ``cast_forward_inputs`` and ``fsdp_param_group.pre_forward``
        # run for each). Root setup and forward prefetch are one-shot, gated
        # on the first module's entry.
        with _spmd_no_typecheck():
            state_first_in_pass = self._training_state != TrainingState.FORWARD
            if state_first_in_pass:
                args, kwargs = self._root_pre_forward(module, args, kwargs)
            self._training_state = TrainingState.FORWARD
        args, kwargs = self._cast_forward_inputs(args, kwargs)
        for fsdp_param_group in self._fsdp_param_groups:
            args, kwargs = fsdp_param_group.pre_forward(module, args, kwargs)
        with _spmd_no_typecheck():
            if state_first_in_pass:
                scope = self._state_ctx.partial_backward_states
                for fsdp_state in self._states_to_forward_prefetch:
                    if scope is not None and fsdp_state not in scope:
                        continue
                    # Forward order (not reversed) to match forward execution
                    # order; contrast with reversed() in _pre_backward.
                    for target_param_group in fsdp_state._fsdp_param_groups:
                        FSDPParamGroup._prefetch_unshard(target_param_group, "forward")
            return args, kwargs

    def _should_record_post_forward(self, output: Any) -> bool:
        scope = self._state_ctx.partial_backward_states
        if scope is not None and self in scope:
            return False
        # When grad is enabled and the output has no grad-requiring tensors
        # (e.g. a frozen decoder layer), no pre-backward hook is registered,
        # so recording it would only trigger wasted backward prefetches later.
        # Keep recording under no_grad (e.g. reentrant AC forward) and
        # functorch transforms.
        return (
            not torch.is_grad_enabled()
            or bool(collect_grad_tensors(output))
            or torch._C._are_functorch_transforms_active()
        )

    @_dynamo_disable
    def _post_forward(self, module: nn.Module, input: Any, output: Any) -> Any:
        with _spmd_no_typecheck():
            # When composing with module-hook-based activation checkpointing, the
            # post-backward hook is responsible for the reshard
            if self._training_state == TrainingState.PRE_BACKWARD:
                return self._cast_output_dtype(output)
            record_post_forward = self._should_record_post_forward(output)
            for fsdp_param_group in self._fsdp_param_groups:
                output = fsdp_param_group.post_forward(
                    module, input, output, record_post_forward=record_post_forward
                )
            output = self._register_pre_backward_hook(output)
            self._training_state = TrainingState.IDLE
            if self._state_ctx.iter_forward_root is self:
                output = self._force_complete_incomplete_states(output)
                # Free the last result retained for forward copy-in overlap; see
                # [Note: Overlapping all-gather copy-in and all-gather].
                self._comm_ctx.release_all_gather_state_for_comm_reuse()
                self._state_ctx.iter_forward_root = None
            return self._cast_output_dtype(output)

    @_dynamo_disable
    def _complete_standalone_no_grad_forward(self, output: Any) -> Any:
        # Standalone no-grad call on a subset of a grouped FSDP unit (e.g. eval
        # or RL logit computation): reshard per policy, return to IDLE, and
        # release iter_forward_root / deferred all-gather state without adding
        # entries to post_forward_order (no backward will follow).
        with _spmd_no_typecheck():
            for fsdp_param_group in self._fsdp_param_groups:
                logger.debug("%s", fsdp_param_group._with_fqn("FSDP::post_forward"))
                with torch.profiler.record_function(
                    fsdp_param_group._with_fqn("FSDP::post_forward")
                ):
                    fsdp_param_group.reshard()
                fsdp_param_group._training_state = TrainingState.IDLE
            self._training_state = TrainingState.IDLE
            output = self._force_complete_incomplete_states(output)
            self._comm_ctx.release_all_gather_state_for_comm_reuse()
            self._state_ctx.iter_forward_root = None
            return self._cast_output_dtype(output)

    def _cast_forward_inputs(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if not (self._mp_policy.cast_forward_inputs and self._mp_policy.param_dtype):
            return args, kwargs
        with torch.profiler.record_function("FSDP::cast_forward_inputs"):
            cast_fn = functools.partial(_cast_fp_tensor, self._mp_policy.param_dtype)
            return _apply_to_tensors(cast_fn, args), _apply_to_tensors(cast_fn, kwargs)

    def _cast_output_dtype(self, output: Any) -> Any:
        if self._mp_policy.output_dtype is None:
            return output
        with torch.profiler.record_function("FSDP::cast_forward_outputs"):
            return _apply_to_tensors(
                functools.partial(_cast_fp_tensor, self._mp_policy.output_dtype),
                output,
            )

    def _force_complete_incomplete_states(self, output: Any) -> Any:
        # Complete post-forward for any state whose group forward did not
        # run all modules (e.g. chunked loss where model.forward skips
        # head). See ``all_states`` init for why we iterate ``reversed``.
        for state in reversed(self._state_ctx.all_states):
            if state is self or not state._modules_to_run_forward:
                continue
            logger.debug("FSDP::force_complete_post_forward")
            record_post_forward = state._should_record_post_forward(output)
            for fsdp_param_group in state._fsdp_param_groups:
                output = fsdp_param_group.post_forward(
                    None, None, output, record_post_forward=record_post_forward
                )
            output = state._register_pre_backward_hook(output)
            state._training_state = TrainingState.IDLE
            output = state._cast_output_dtype(output)
            state._modules_to_run_forward.clear()
        return output

    @_dynamo_disable
    def _pre_backward(self, grad: torch.Tensor) -> torch.Tensor:
        scope = self._state_ctx.partial_backward_states
        if scope is not None and self not in scope:
            fqn = (
                self._fsdp_param_groups[0]._module_fqn
                if self._fsdp_param_groups
                else ""
            ) or "<root>"
            raise RuntimeError(
                f"Backward inside set_partial_backward(True) reached a "
                f"{self._state_name} module outside the scope ({fqn}); detach "
                "inputs to the scoped module and call reset_iter_state() on "
                "the root module to recover."
            )
        with _spmd_no_typecheck():
            self._training_state = TrainingState.PRE_BACKWARD
            self._register_root_post_backward_final_callback()
            default_prefetch = len(self._states_to_backward_prefetch) == 0
            allowed_groups = self._state_ctx.partial_backward_groups
            for fsdp_param_group in self._fsdp_param_groups:
                fsdp_param_group.pre_backward(
                    default_prefetch, allowed_prefetch_groups=allowed_groups
                )
            for fsdp_state in self._states_to_backward_prefetch:
                if scope is not None and fsdp_state not in scope:
                    continue
                # Reverse so higher-indexed groups are prefetched first,
                # matching backward execution order (reverse of forward).
                for target_param_group in reversed(fsdp_state._fsdp_param_groups):
                    FSDPParamGroup._prefetch_unshard(target_param_group, "backward")
            return grad

    @_dynamo_disable
    def _root_post_backward_final_callback(self) -> None:
        logger.debug("FSDP::root_post_backward")
        with torch.profiler.record_function("FSDP::root_post_backward_callback"):
            manual_finalization = self._state_ctx.manual_backward_finalization_active
            if manual_finalization is None:
                raise AssertionError(
                    "Expected manual backward finalization mode to be set"
                )
            scope = self._state_ctx.partial_backward_states
            is_auto_finalize = (
                scope is None
                and self._state_ctx.is_last_backward
                and not manual_finalization
            )
            if is_auto_finalize:
                try:
                    self._validate_no_active_overrides(
                        "automatic backward finalization"
                    )
                except BaseException:
                    self._state_ctx.failed_backward_finalization = True
                    self._state_ctx.post_backward_final_callback_queued = False
                    raise
            states = (
                self._state_ctx.all_states
                if scope is None
                else [s for s in self._state_ctx.all_states if s in scope]
            )
            # Reset per-iteration state. Standalone per-chunk with-grad calls on
            # a subset of grouped modules leave ``_modules_to_run_forward`` and
            # ``iter_forward_root`` populated when outputs still require grad;
            # clear both here so the next iteration starts fresh.
            if scope is None or self._state_ctx.iter_forward_root in scope:
                self._state_ctx.iter_forward_root = None
            for state in states:
                state._modules_to_run_forward.clear()
                # Reverse so that the last param group (which gates the
                # reduce-scatter wait/clear) fires first, matching the
                # autograd backward order and preserving RS overlap for
                # per-param-mesh modules whose inputs lack gradients.
                for fsdp_param_group in reversed(state._fsdp_param_groups):
                    if fsdp_param_group._training_state != TrainingState.POST_BACKWARD:
                        if (
                            manual_finalization
                            and fsdp_param_group._effective_reduce_grads
                        ):
                            fsdp_param_group._post_backward_pending = True
                        else:
                            # Run post-backward in case forward inputs did not require
                            # gradient so the autograd backward did not run
                            fsdp_param_group.post_backward()
                    elif (
                        not manual_finalization
                        and fsdp_param_group._post_backward_pending
                        and fsdp_param_group._effective_reduce_grads
                    ):
                        # Flush gradients deferred during an earlier partial backward
                        # when this group was not re-entered during the outer backward.
                        fsdp_param_group.post_backward()
                    elif (
                        not manual_finalization
                        and fsdp_param_group._effective_reshard_after_backward
                        and fsdp_param_group.is_unsharded
                    ):
                        # Reshard groups whose post_backward ran under
                        # set_manual_reshard(True) without deferring reduction
                        # and were not re-entered during outer backward.
                        with _spmd_no_typecheck():
                            fsdp_param_group.reshard()
                    fsdp_param_group._training_state = TrainingState.IDLE
                state._training_state = TrainingState.IDLE
            self._state_ctx.partial_backward_pending = scope is not None
            if scope is None:
                self._state_ctx.has_pending_with_grad_forward = False
            if is_auto_finalize:
                self.wait_for_gradient_reduction()
            else:
                if scope is not None and self._comm_ctx._last_post_reduce_events:
                    # Order the current stream past any reductions launched
                    # inside this partial backward without clearing events for
                    # outer finalization.
                    current_stream = self._device_handle.current_stream()
                    for event in self._comm_ctx._last_post_reduce_events.values():
                        current_stream.wait_event(event)
                # A partial grouped forward can retain the last all-gather result
                # until backward. Release it at every non-finalized boundary so
                # gradient accumulation does not retain the buffer.
                self._comm_ctx.release_all_gather_state_on_current_stream()
            self._state_ctx.post_backward_final_callback_queued = False

    def _validate_no_active_overrides(self, caller: str) -> None:
        if self._state_ctx.partial_backward_states is not None:
            raise RuntimeError(
                f"{self._state_name} {caller} cannot run while "
                "set_partial_backward(True) is active; disable overrides before "
                "finalizing or call reset_iter_state() on the root module to "
                "discard this iteration"
            )
        for fsdp_state in self._state_ctx.all_states:
            for group in fsdp_state._fsdp_param_groups:
                fqn = group._module_fqn or "<root>"
                if group._defer_gradient_reduction:
                    raise RuntimeError(
                        f"{self._state_name} {caller} cannot run while "
                        f"set_defer_gradient_reduction(True) is active on {fqn}; "
                        "disable overrides before finalizing or call "
                        "reset_iter_state() on the root module to discard this "
                        "iteration"
                    )
                if group._manual_reshard:
                    raise RuntimeError(
                        f"{self._state_name} {caller} cannot run while "
                        f"set_manual_reshard(True) is active on {fqn}; disable "
                        "overrides before finalizing or call reset_iter_state() "
                        "on the root module to discard this iteration"
                    )

    @_disable_functorch_if_active
    def _reshard(self) -> None:
        """See ``FSDPModule.reshard``."""
        with _spmd_no_typecheck():
            for fsdp_param_group in self._fsdp_param_groups:
                if (
                    fsdp_param_group._training_state == TrainingState.FORWARD
                    and self._modules_to_run_forward
                    and not fsdp_param_group._reshard_after_forward
                ):
                    # Keep unsharded while an open with-grad partial grouped
                    # forward has a pending backward with no pre-backward hook.
                    continue
                fsdp_param_group._to_sharded()

    def finalize_backward(self, *, wait_for_gradient_reduction: bool = True) -> None:
        if self._is_root is None:
            return
        logger.debug("%s::finalize_backward", self._state_name)
        with torch.profiler.record_function(f"{self._state_name}::finalize_backward"):
            self._validate_finalize_backward()
            # Autograd has completed, and wait_for_gradient_reduction waits for
            # these reductions, so no inter-autograd wait is needed.
            for fsdp_state in reversed(self._state_ctx.all_states):
                for group in reversed(fsdp_state._fsdp_param_groups):
                    if group._post_backward_pending:
                        group.post_backward()
                    elif group._effective_reshard_after_backward:
                        with _spmd_no_typecheck():
                            group.reshard()
                    group._training_state = TrainingState.IDLE
            if wait_for_gradient_reduction:
                self.wait_for_gradient_reduction()
            self._state_ctx.partial_backward_pending = False
            self._state_ctx.has_pending_with_grad_forward = False

    def _validate_finalize_backward(self) -> None:
        if self._is_root is None:
            raise RuntimeError(
                "finalize_backward must be called after the first forward"
            )
        if self._state_ctx.gradient_reduction_pending:
            raise RuntimeError(
                "The previous gradient reduction must be waited on before "
                "finalizing backward again"
            )
        if not self._is_root:
            raise RuntimeError(
                "finalize_backward must be called on the root "
                f"{self._state_name} module"
            )
        manual_finalization = self._state_ctx.manual_backward_finalization_active
        if manual_finalization is None:
            manual_finalization = self._state_ctx.manual_backward_finalization
        if not manual_finalization:
            raise RuntimeError(
                f"{self._state_name} finalize_backward requires manual backward "
                "finalization. Call "
                "set_manual_backward_finalization(True) before forward"
            )
        if self._state_ctx.post_backward_final_callback_queued:
            raise RuntimeError(
                f"{self._state_name} finalize_backward must be called after "
                "backward completes"
            )
        self._validate_no_active_overrides("finalize_backward")
        param_groups = [
            group
            for fsdp_state in self._state_ctx.all_states
            for group in fsdp_state._fsdp_param_groups
        ]
        if partial_group := next(
            (
                group
                for group in param_groups
                if group._partial_reduce_output is not None
            ),
            None,
        ):
            group_name = partial_group._module_fqn or "<root>"
            raise RuntimeError(
                f"{self._state_name} manual backward finalization does not support "
                f"partial gradient reductions for parameter group {group_name!r}. "
                "Use automatic backward finalization for this configuration"
            )
        if no_all_reduce_group := next(
            (
                group
                for group in param_groups
                if group._post_backward_pending
                and group._effective_reduce_grads
                and isinstance(group.mesh_info, DDPMeshInfo)
                and not group.all_reduce_grads
            ),
            None,
        ):
            group_name = no_all_reduce_group._module_fqn or "<root>"
            raise RuntimeError(
                f"{self._state_name} manual backward finalization requires "
                f"all-reduce for parameter group {group_name!r}. Call "
                "set_requires_all_reduce(True) before finalization"
            )

    def _end_backward_iteration(self) -> None:
        current_stream = self._device_handle.current_stream()
        for event in self._comm_ctx._last_post_reduce_events.values():
            current_stream.wait_event(event)
        if self._state_ctx.held_grads:
            self._state_ctx.release_held_grads(
                current_stream, self._comm_ctx._last_post_reduce_events.values()
            )
        self._comm_ctx._last_post_reduce_events.clear()
        for state in self._state_ctx.all_states:
            for fsdp_param_group in state._fsdp_param_groups:
                fsdp_param_group.finalize_backward()
        self._comm_ctx.release_all_gather_state_on_current_stream()
        self._comm_ctx.clear_post_forward_order()
        # Wait on and release any retained reduce-scatter input buffers:
        # the last module's (which no later module's rs_wait clears) and,
        # when set_reduce_scatter_max_input_buffers retains more than
        # one in flight, the rest. The compute stream (which reuses the
        # memory) is ordered past each buffer's last use first.
        for rs_state in self._comm_ctx.reduce_scatter_states:
            if rs_state.event is not None:
                rs_state.allocation_stream.wait_event(rs_state.event)
        self._comm_ctx.reduce_scatter_states.clear()
        self._state_ctx.manual_backward_finalization_active = None

    def wait_for_gradient_reduction(
        self, reduction: _GradientReductionState | None = None
    ) -> None:
        """Wait for gradient reduction and finish the backward iteration."""
        if reduction is not None:
            if self._comm_ctx.active_gradient_reduction is not reduction:
                raise RuntimeError("This gradient reduction handle was invalidated")

        self._end_backward_iteration()
        if reduction is not None:
            self._state_ctx.gradient_reduction_pending = False
            self._comm_ctx.active_gradient_reduction = None

    def _register_pre_backward_hook(
        self, output: Any, *, mark_pending: bool = True
    ) -> Any:
        if not torch.is_grad_enabled():
            return output
        # In eager, register hooks directly on grad-requiring outputs.
        tensors = collect_grad_tensors(output)
        if tensors:
            if self._state_ctx.partial_backward_states is not None:
                self._state_ctx.partial_backward_pending = True
            elif mark_pending:
                self._state_ctx.has_pending_with_grad_forward = True
        for t in tensors:
            # Autograd already raises on in-place ops on non-DEFAULT views
            # (e.g. created in a custom Function), so only warn for DEFAULT.
            if (
                t._base is not None
                and torch._C._autograd._get_creation_meta(t)
                == torch._C._autograd.CreationMeta.DEFAULT
            ):
                cls = ", ".join(type(m).__name__ for m in self._modules) or "?"
                warnings.warn(
                    f"FSDP2-wrapped module ({cls}) returned a view tensor. "
                    "An in-place op on this view (e.g., `x += y`) will silently "
                    "drop the pre-backward hook and skip the all-gather, which "
                    "can cause backward to fail or produce wrong gradients. "
                    "Use out-of-place ops (`out = out + y`, not `out += y`) or "
                    "`.clone()` the output before any in-place op.",
                    UserWarning,
                    stacklevel=2,
                )
            t.register_hook(self._pre_backward)
        if torch._C._are_functorch_transforms_active():
            # Under functorch, some differentiable outputs report
            # requires_grad=False inside the transform even when returned
            # primals participate in outer autograd.
            return _apply_to_tensors(
                lambda t: RegisterPreBackwardFunction.apply(self, t)
                if not t.requires_grad
                and (torch.is_floating_point(t) or torch.is_complex(t))
                else t,
                output,
            )
        return output

    def _register_root_post_backward_final_callback(self):
        if self._state_ctx.post_backward_final_callback_queued:
            return
        if self._state_ctx.manual_backward_finalization_active is None:
            self._state_ctx.manual_backward_finalization_active = (
                self._state_ctx.manual_backward_finalization
            )
        self._state_ctx.post_backward_final_callback_queued = True
        self._state_ctx.has_post_accumulate_grad_hooks = None
        # TODO: To support modifying the sharded parameters between forward and
        # backward, make the all-gather copy-in and all-gather streams
        # wait_stream(current_stream) here, as _root_pre_forward does. This runs
        # once per backward before any backward all-gather. The cost is that the
        # first backward all-gather cannot overlap the forward tail.
        Variable._execution_engine.queue_callback(
            self._root_post_backward_final_callback
        )

    def _reset_iter_state(self) -> None:
        # Iteration-wide recovery after a mid-forward or mid-backward
        # exception. Waits on in-flight collectives, reshards every param
        # group, and clears per-iteration trackers so the next forward can
        # start from a clean state. Any in-flight gradients (reduce-scatter
        # results, HSDP partial reduce outputs, grad-accum state) are
        # discarded: the failed iteration is treated as lost.
        if self._is_root is False:
            raise RuntimeError(
                "reset_iter_state must be called on the root FSDP module"
            )
        if (
            reduction := self._comm_ctx.active_gradient_reduction
        ) is not None and reduction.owner is not self._state_ctx:
            raise RuntimeError(
                "reset_iter_state cannot reset a gradient reduction owned by "
                "another FSDP root sharing the communication context"
            )
        current_stream = self._device_handle.current_stream()
        self._comm_ctx.release_all_gather_state_on_current_stream()
        for rs_state in self._comm_ctx.reduce_scatter_states:
            if rs_state.event is not None:
                rs_state.allocation_stream.wait_event(rs_state.event)
        self._comm_ctx.reduce_scatter_states.clear()
        for event in self._comm_ctx._last_post_reduce_events.values():
            current_stream.wait_event(event)
        if self._state_ctx.held_grads:
            self._state_ctx.release_held_grads(
                current_stream, self._comm_ctx._last_post_reduce_events.values()
            )
        self._comm_ctx._last_post_reduce_events.clear()
        self._comm_ctx.clear_post_forward_order()
        for state in self._state_ctx.all_states:
            state._modules_to_run_forward.clear()
            state._standalone_frozen_input = False
            state._training_state = TrainingState.IDLE
            for fsdp_param_group in state._fsdp_param_groups:
                fsdp_param_group._reset_iter_state()
        self._state_ctx.iter_forward_root = None
        self._state_ctx.post_backward_final_callback_queued = False
        self._state_ctx.manual_backward_finalization_active = None
        self._state_ctx.partial_backward_states = None
        self._state_ctx.partial_backward_groups = None
        self._state_ctx.partial_backward_pending = False
        self._state_ctx.has_pending_with_grad_forward = False
        self._state_ctx.failed_backward_finalization = False
        self._state_ctx.gradient_reduction_pending = False
        self._comm_ctx.active_gradient_reduction = None


def _get_module_fsdp_state(module: nn.Module) -> FSDPState | None:
    state = _get_module_state(module)
    if isinstance(state, FSDPState):
        return state
    return None


class RegisterPreBackwardFunction(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(state: FSDPState, output: torch.Tensor):
        return output

    @staticmethod
    def setup_context(ctx, inputs: tuple[Any, ...], output: Any) -> None:
        state, _ = inputs
        ctx.state = state

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> Any:
        (grad,) = grad_outputs
        return None, ctx.state._pre_backward(grad)

    @staticmethod
    def jvp(ctx: Any, *grad_inputs: Any) -> Any:
        # Drop the non-tensor FSDP state tangent; keep tangent backward on the
        # FSDP pre-backward path.
        tangent = grad_inputs[1]
        if tangent is None:
            return None
        return RegisterPreBackwardFunction.apply(ctx.state, tangent)


def _register_group_forward_hooks(
    modules: Sequence[nn.Module],
    state: FSDPState,
) -> _MultiHandle:
    """
    Registers group forward pre and post-hooks. The pre-hook tracks which
    modules in the group have yet to run; the post-hook applies only
    ``mp_policy.output_dtype`` until the last module finishes (or the root's
    post-forward calls ``_force_complete_incomplete_states``). When a grouped
    module enters standalone outside a root forward with gradients disabled
    (pre-hook: ``iter_forward_root is None and not is_grad_enabled()``, leaving
    ``_modules_to_run_forward`` empty; post-hook: ``iter_forward_root is state
    and not _modules_to_run_forward and not is_grad_enabled()`` -- e.g. eval or
    RL logit computation), each call completes the group immediately instead of
    leaving it in ``FORWARD``. When it runs standalone with gradients enabled
    on grad-free inputs while inside ``set_partial_backward`` or with no
    with-grad outer forward awaiting backward, the post-hook attaches
    ``_pre_backward`` to grad-requiring outputs (or completes immediately if
    outputs are also grad-free).
    """
    modules_set = set(modules)
    modules_to_run = state._modules_to_run_forward

    @_dynamo_disable
    @functools.wraps(state._pre_forward)
    def wrapped_pre_hook(*args: Any, **kwargs: Any):
        is_standalone_no_grad = (
            state._state_ctx.iter_forward_root is None and not torch.is_grad_enabled()
        )
        state._standalone_frozen_input = (
            state._is_root is not None
            and state._state_ctx.iter_forward_root in (None, state)
            and torch.is_grad_enabled()
            and not is_bw()
            and (
                state._state_ctx.partial_backward_states is not None
                or not state._state_ctx.has_pending_with_grad_forward
            )
            and not collect_grad_tensors((args, kwargs))
            and not torch._C._are_functorch_transforms_active()
        )
        if not is_standalone_no_grad and len(modules_to_run) == 0:
            modules_to_run.update(modules_set)
        return state._pre_forward(*args, **kwargs)

    def get_wrapped_post_hook(module: nn.Module):
        @_dynamo_disable
        @functools.wraps(state._post_forward)
        def wrapped_post_hook(hook_module: nn.Module, input: Any, output: Any) -> Any:
            is_frozen = state._standalone_frozen_input
            state._standalone_frozen_input = False
            if (
                state._state_ctx.iter_forward_root is state
                and not modules_to_run
                and not torch.is_grad_enabled()
            ):
                return state._complete_standalone_no_grad_forward(output)
            if module in modules_to_run:
                modules_to_run.remove(module)
                if len(modules_to_run) == 0:
                    return state._post_forward(hook_module, input, output)
            if is_frozen and state._state_ctx.iter_forward_root is state:
                if not collect_grad_tensors(output):
                    modules_to_run.clear()
                    return state._complete_standalone_no_grad_forward(output)
                output = state._register_pre_backward_hook(output, mark_pending=False)
            elif (
                state._state_ctx.partial_backward_states is not None
                and torch.is_grad_enabled()
                and collect_grad_tensors(output)
            ):
                state._state_ctx.partial_backward_pending = True
            return state._cast_output_dtype(output)

        return wrapped_post_hook

    pre_handles = [
        module.register_forward_pre_hook(
            wrapped_pre_hook, prepend=True, with_kwargs=True
        )
        for module in modules
    ]
    post_handles = [
        module.register_forward_hook(
            get_wrapped_post_hook(module), prepend=False, always_call=True
        )
        for module in modules
    ]
    return _MultiHandle(tuple(pre_handles + post_handles))
