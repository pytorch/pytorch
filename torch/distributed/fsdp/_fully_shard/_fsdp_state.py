# mypy: allow-untyped-decorators
# mypy: allow-untyped-defs
import functools
import logging
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast, Generic, TYPE_CHECKING, TypeVar

import torch
import torch.distributed as dist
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
    _dynamo_disable,
    DDPMeshInfo,
    FSDPMeshInfo,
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
        # Gradient reductions as (group, reduced parameter indices) since
        # FSDPState._backward_reduction_scope started logging; None when not
        # logging. See FSDPState._gather_gradient_reductions.
        self.reduction_log: list[tuple[FSDPParamGroup, tuple[int, ...]]] | None = None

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
            hook_handle = _register_group_forward_hooks(
                modules,
                self._pre_forward,
                self._post_forward,
                self._modules_to_run_forward,
                self._cast_output_dtype,
            )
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
        if not is_bw():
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
            if self._is_root and self._state_ctx.manual_backward_finalization_active:
                # Under manual finalization, e.g. a pipeline schedule's
                # per-microbatch reduction, a backward that reduces gradients
                # retains its last reduce-scatter input until finalize_backward.
                # A new forward does not reduce-scatter, so release the buffer
                # before the forward allocates. Releasing after the all-gather
                # streams' ordering above keeps those streams from waiting on
                # the reduce-scatter.
                self._comm_ctx.release_reduce_scatter_states()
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
            self._training_state = TrainingState.FORWARD
            if state_first_in_pass:
                args, kwargs = self._root_pre_forward(module, args, kwargs)
        args, kwargs = self._cast_forward_inputs(args, kwargs)
        for fsdp_param_group in self._fsdp_param_groups:
            args, kwargs = fsdp_param_group.pre_forward(module, args, kwargs)
        with _spmd_no_typecheck():
            if state_first_in_pass:
                for fsdp_state in self._states_to_forward_prefetch:
                    # Forward order (not reversed) to match forward execution
                    # order; contrast with reversed() in _pre_backward.
                    for target_param_group in fsdp_state._fsdp_param_groups:
                        FSDPParamGroup._prefetch_unshard(target_param_group, "forward")
            return args, kwargs

    @_dynamo_disable
    def _post_forward(self, module: nn.Module, input: Any, output: Any) -> Any:
        with _spmd_no_typecheck():
            # When composing with module-hook-based activation checkpointing, the
            # post-backward hook is responsible for the reshard
            if self._training_state == TrainingState.PRE_BACKWARD:
                return self._cast_output_dtype(output)
            for fsdp_param_group in self._fsdp_param_groups:
                output = fsdp_param_group.post_forward(module, input, output)
            output = self._register_pre_backward_hook(output)
            self._training_state = TrainingState.IDLE
            if self._state_ctx.iter_forward_root is self:
                output = self._force_complete_incomplete_states(output)
                # Free the last result retained for forward copy-in overlap; see
                # [Note: Overlapping all-gather copy-in and all-gather].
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
            for fsdp_param_group in state._fsdp_param_groups:
                output = fsdp_param_group.post_forward(None, None, output)
            output = state._register_pre_backward_hook(output)
            state._training_state = TrainingState.IDLE
            output = state._cast_output_dtype(output)
            state._modules_to_run_forward.clear()
        return output

    @_dynamo_disable
    def _pre_backward(self, grad: torch.Tensor) -> torch.Tensor:
        with _spmd_no_typecheck():
            self._training_state = TrainingState.PRE_BACKWARD
            self._register_root_post_backward_final_callback()
            default_prefetch = len(self._states_to_backward_prefetch) == 0
            for fsdp_param_group in self._fsdp_param_groups:
                fsdp_param_group.pre_backward(default_prefetch)
            for fsdp_state in self._states_to_backward_prefetch:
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
            # Reset per-iteration state. With chunked loss, each standalone
            # per-chunk call repopulates an inner state's
            # ``_modules_to_run_forward`` (and claims ``iter_forward_root``)
            # but the group post-hook never empties it because not all
            # modules run; clear both here so the next iteration starts
            # fresh.
            self._state_ctx.iter_forward_root = None
            for state in self._state_ctx.all_states:
                state._modules_to_run_forward.clear()
                # Reverse so that the last param group (which gates the
                # reduce-scatter wait/clear) fires first, matching the
                # autograd backward order and preserving RS overlap for
                # per-param-mesh modules whose inputs lack gradients.
                for fsdp_param_group in reversed(state._fsdp_param_groups):
                    if fsdp_param_group._training_state != TrainingState.POST_BACKWARD:
                        if manual_finalization and fsdp_param_group.reduce_grads:
                            fsdp_param_group._post_backward_pending = True
                            # A split backward's weight pass may still produce
                            # this group's gradients, so only a caller that
                            # knows the backward was complete may run it. See
                            # _backward_reduction_scope.
                            if (
                                fsdp_param_group._training_state
                                == TrainingState.PRE_BACKWARD
                            ):
                                fsdp_param_group._post_backward_skipped = True
                        else:
                            # Run post-backward in case forward inputs did not require
                            # gradient so the autograd backward did not run
                            fsdp_param_group.post_backward()
                    fsdp_param_group._training_state = TrainingState.IDLE
                state._training_state = TrainingState.IDLE
            if self._state_ctx.is_last_backward and not manual_finalization:
                self.wait_for_gradient_reduction()
            else:
                # A partial grouped forward can retain the last all-gather result
                # until backward. Release it at every non-finalized boundary so
                # gradient accumulation does not retain the buffer.
                self._comm_ctx.release_all_gather_state_on_current_stream()
            self._state_ctx.post_backward_final_callback_queued = False

    @contextmanager
    def _backward_reduction_scope(self) -> Iterator[None]:
        """Scope one full backward that reduces gradients under manual finalization.

        Under manual finalization, groups whose post-backward hook did not fire,
        e.g. with inputs that do not require gradients, wait for
        ``finalize_backward``. On exit, this reduces and reshards the groups
        that the enclosed backward used but whose hook did not fire, per their
        current settings and without ending the backward iteration. Groups that
        earlier backwards deferred stay pending for ``finalize_backward``. The
        scope also starts logging gradient reductions for
        ``_gather_gradient_reductions``.
        """
        for state in self._state_ctx.all_states:
            for group in state._fsdp_param_groups:
                group._post_backward_skipped = False
        if self._state_ctx.reduction_log is None:
            self._state_ctx.reduction_log = []
        yield
        if self._state_ctx.post_backward_final_callback_queued:
            raise RuntimeError(
                f"{self._state_name} _backward_reduction_scope must exit after "
                "backward completes"
            )
        for fsdp_state in reversed(self._state_ctx.all_states):
            for group in reversed(fsdp_state._fsdp_param_groups):
                if group._post_backward_skipped:
                    group.post_backward()
                    group._training_state = TrainingState.IDLE

    def _gather_gradient_reductions(
        self,
    ) -> list[tuple[dist.ProcessGroup, torch.Tensor]]:
        """All-gather the gradient reductions logged since
        ``_backward_reduction_scope`` started logging, then stop logging.

        Returns each reduction process group of this FSDP tree with every
        rank's hash of its log, for ``_check_gradient_reductions``. Does not
        synchronize the host. Returns no hashes during graph capture, since the
        check cannot read them and replays would reuse the captured hashes, so
        captured steps and their replays are not checked.
        """
        reduction_log = self._state_ctx.reduction_log
        if reduction_log is None:
            return []
        self._state_ctx.reduction_log = None
        is_capturing = getattr(self._device_handle, "is_current_stream_capturing", None)
        if is_capturing is not None and is_capturing():
            return []
        groups = [g for s in self._state_ctx.all_states for g in s._fsdp_param_groups]
        group_process_groups: dict[FSDPParamGroup, list[dist.ProcessGroup]] = {}
        for group in groups:
            process_groups = group_process_groups[group] = []
            if isinstance(group.mesh_info, FSDPMeshInfo):
                process_groups.append(group._reduce_scatter_process_group)
            if isinstance(group.mesh_info, DDPMeshInfo):
                process_groups.append(group._all_reduce_process_group)
        group_indices = {group: i for i, group in enumerate(groups)}
        entries: dict[dist.ProcessGroup, list[tuple[int, tuple[int, ...]]]] = {
            pg: [] for pgs in group_process_groups.values() for pg in pgs
        }
        for group, param_indices in reduction_log:
            for pg in group_process_groups[group]:
                entries[pg].append((group_indices[group], param_indices))
        gathered = []
        for pg, pg_entries in entries.items():
            if pg.size() == 1:
                continue
            # Unlike torch.tensor's host-to-device copy, the fill kernel takes
            # the hash as an argument, so the host does not wait.
            signature = hash(tuple(pg_entries))
            local = torch.full((1,), signature, dtype=torch.int64, device=self._device)
            output = local.new_empty(pg.size())
            dist.all_gather_into_tensor(output, local, group=pg)
            gathered.append((pg, output))
        return gathered

    def _check_gradient_reductions(
        self, gathered: list[tuple[dist.ProcessGroup, torch.Tensor]]
    ) -> None:
        """Raise if data-parallel ranks issued different gradient reductions.

        ``gathered`` is from ``_gather_gradient_reductions``. Ranks that reduce
        different groups or parameters, or in a different order, pair unrelated
        gradients in a collective. Reading the hashes synchronizes the host, and
        every rank should gather all of its hashes first so that no rank waits
        in a collective that a raising rank skips.
        """
        for pg, output in gathered:
            if len(set(output.tolist())) > 1:
                raise RuntimeError(
                    f"{self._state_name} data-parallel ranks "
                    f"{dist.get_process_group_ranks(pg)} reduced different "
                    "parameter groups or parameters, or in a different order, "
                    "since the gradients were last finalized, so the reduced "
                    "gradients are invalid. Every rank must reduce the same "
                    "groups and parameters in the same order. "
                    "set_reduce_scatter_unused_params(True) also reduces "
                    "parameters that a rank did not use."
                )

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
                    elif group.reshard_after_backward:
                        with _spmd_no_typecheck():
                            group.reshard()
                    group._training_state = TrainingState.IDLE
            if wait_for_gradient_reduction:
                self.wait_for_gradient_reduction()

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
                and group.reduce_grads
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
        # one in flight, the rest.
        self._comm_ctx.release_reduce_scatter_states()
        # Only the caller of a manual finalization gathers the log, so an
        # automatic one, e.g. eager training after a deferred PP step, drops it.
        if not self._state_ctx.manual_backward_finalization_active:
            self._state_ctx.reduction_log = None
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

    def _register_pre_backward_hook(self, output: Any) -> Any:
        if not torch.is_grad_enabled():
            return output
        # In eager, register hooks directly on grad-requiring outputs.
        tensors = collect_grad_tensors(output)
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
        self._comm_ctx.release_reduce_scatter_states()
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
            state._training_state = TrainingState.IDLE
            for fsdp_param_group in state._fsdp_param_groups:
                fsdp_param_group._reset_iter_state()
        self._state_ctx.iter_forward_root = None
        self._state_ctx.post_backward_final_callback_queued = False
        self._state_ctx.manual_backward_finalization_active = None
        self._state_ctx.gradient_reduction_pending = False
        self._state_ctx.reduction_log = None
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
    pre_hook: Callable,
    post_hook: Callable,
    modules_to_run: set[nn.Module],
    cast_output_dtype: Callable[[Any], Any],
) -> _MultiHandle:
    """
    Registers group forward pre and post-hooks. The pre-hook runs on every
    module pre-forward; downstream state gating ensures one-shot work
    (root setup, post_backward hook registration) fires once per group
    pass. The post-hook runs on every module's post-forward: on the
    partial path (group not yet complete) it applies only the
    ``mp_policy.output_dtype`` cast so standalone per-module callers
    observe the same output dtype semantics as the non-grouped case; on
    the last module it runs the full ``post_hook`` (which reshards,
    registers the pre-backward hook, and itself casts output_dtype). If
    a module never runs forward, the post-hook does not fire for it and
    ``_force_complete_incomplete_states`` finishes the group from the
    root's post-forward.
    """
    modules_set = set(modules)

    @_dynamo_disable
    @functools.wraps(pre_hook)
    def wrapped_pre_hook(*args: Any, **kwargs: Any):
        if len(modules_to_run) == 0:
            modules_to_run.update(modules_set)
        return pre_hook(*args, **kwargs)

    def get_wrapped_post_hook(module: nn.Module):
        @_dynamo_disable
        @functools.wraps(post_hook)
        def wrapped_post_hook(hook_module: nn.Module, input: Any, output: Any) -> Any:
            # Full path fires once, when this invocation completes the
            # group. Otherwise apply only the output_dtype cast so every
            # module in the group (including repeat invocations such as
            # per-chunk standalone head calls) produces output in the
            # mp_policy's output_dtype.
            if module in modules_to_run:
                modules_to_run.remove(module)
                if len(modules_to_run) == 0:
                    return post_hook(hook_module, input, output)
            return cast_output_dtype(output)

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
