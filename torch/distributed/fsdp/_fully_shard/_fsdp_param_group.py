# mypy: allow-untyped-defs
from __future__ import annotations

import contextlib
import functools
import logging
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, TYPE_CHECKING
from typing_extensions import TypeVarTuple

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed import _spmd_no_typecheck
from torch.distributed.device_mesh import _get_device_handle
from torch.distributed.fsdp._common_utils import (
    _named_parameters_with_duplicates,
    collect_grad_tensors,
    replace_grad_tensors,
)
from torch.profiler import record_function
from torch.utils.hooks import RemovableHandle

from ._fsdp_api import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy
from ._fsdp_collectives import (
    _default_all_gather_output_fn,
    _default_reduce_scatter_input_fn,
    _parameter_major_all_gather,
    _wait_all_gather,
    AllGather,
    AllGatherResult,
    AllReduce,
    DefaultAllGather,
    DefaultAllReduce,
    DefaultReduceScatter,
    foreach_all_gather,
    foreach_all_gather_copy_out,
    foreach_reduce,
    ProcessGroupAllocAllGather,
    ProcessGroupAllocReduceScatter,
    ReduceScatter,
    SymmMemAllGather,
    SymmMemReduceScatter,
)
from ._fsdp_common import (
    _disable_functorch_if_active,
    _dynamo_disable,
    DataParallelMeshInfo,
    DDPMeshInfo,
    FSDPMeshInfo,
    HSDPMeshInfo,
    is_bw,
    ShardPlacementFnResult,
    TrainingState,
)
from ._fsdp_param import alloc_storage, FSDPParam, ParamModuleInfo, ShardedState


if TYPE_CHECKING:
    from collections.abc import Callable

    from ._fsdp_state import FSDPStateContext


logger = logging.getLogger("torch.distributed.fsdp.fully_shard")

_ModuleToHandleDict = dict[nn.Module, RemovableHandle]  # for state dict
_GradInputs = TypeVarTuple("_GradInputs")


"""
[Note: Overlapping all-gather copy-in and all-gather]
For implicit forward prefetching, we want to overlap the next copy-in with the
current all-gather. We do so using a separate copy-in stream. However, since
we have the all-gather input as a view into the output, we must make sure to
copy into different memory from the current all-gather's output. Thus, we keep
a reference to the current all-gather's output and have the next FSDP parameter
group free it after its copy-in. Finally, we have the last FSDP state flush the
reference to avoid holding onto memory after forward.
"""


class FSDPCommContext:
    """This has the communication state shared across FSDP states/parameter groups."""

    all_gather_state: AllGatherState | None = None
    active_gradient_reduction: _GradientReductionState | None = None

    def __init__(self) -> None:
        # Post-forward order for implicit backward prefetching. Clear via
        # clear_post_forward_order() so _forward_start_indices stays in sync.
        self.post_forward_order: list[FSDPParamGroup] = []  # will cause ref cycles
        # Indices in post_forward_order where each root forward began. Implicit
        # backward prefetch stops at these boundaries so a microbatch never
        # prefetches a prior forward's modules.
        self._forward_start_indices: set[int] = set()

    def lazy_init(self, device: torch.device):
        self.device_handle = _get_device_handle(device.type)
        # Setting the all-gather/reduce-scatter streams to be higher priority
        # can help avoid some issues where their copies in/out are delayed and
        # block computation (this is different from high-pri NCCL streams)
        high_priority = -1
        # All-gather state and copy-in stream allow overlapping the next
        # copy-in with the current all-gather in forward; copy-in overlaps with
        # reduce-scatter in backward without the separate copy-in stream
        self.all_gather_copy_in_stream = self.device_handle.Stream(
            priority=high_priority
        )
        # All-gather stream allows overlapping next all-gather with current
        # forward compute
        self.all_gather_stream = self.device_handle.Stream(priority=high_priority)
        # Reduce-scatter stream gives separate execution "thread" for post-
        # backward logic like pre/post-gradient division and reduce-scatter
        self.reduce_scatter_stream = self.device_handle.Stream(priority=high_priority)
        # The most recent post-reduce event across all param groups, recorded
        # on reduce_scatter_stream (FSDP) or all_reduce_stream (HSDP). Since
        # later events subsume earlier ones on the same stream, a single wait
        # on the last event recorded on each stream used in the post backward
        # hook covers all groups.
        self._last_post_reduce_events: dict[torch.Stream, torch.Event] = dict()
        # Run the HSDP all-reduces concurrently with all-gather/reduce-scatter
        # since collectives use different network resources and can overlap
        # in the typical intra-node sharding / inter-node replication case
        self.all_reduce_stream = self.device_handle.Stream()
        # All-gather/reduce-scatter states keep references to collective
        # tensors produced in one stream and used in another and accompanying
        # CUDA events for synchronization
        self.reduce_scatter_states: list[ReduceScatterState] = []
        # Effective cap on retained reduce_scatter_states, resolved from the
        # per-group reduce_scatter_max_input_buffers in
        # FSDPState._init_shared_state. It lives here, not per group, because
        # reduce_scatter_states is a single shared list governed by one cap.
        self.reduce_scatter_max_input_buffers: int = 1
        self.clear_post_forward_order()

    def mark_forward_start(self) -> None:
        """Record the start index of a root forward in ``post_forward_order``."""
        if not self.post_forward_order:
            self._forward_start_indices.clear()
        self._forward_start_indices.add(len(self.post_forward_order))

    def clear_post_forward_order(self) -> None:
        """Clear ``post_forward_order`` and its recorded forward boundaries."""
        self.post_forward_order.clear()
        self._forward_start_indices.clear()

    def get_all_gather_streams(
        self, async_op: bool, training_state: TrainingState
    ) -> tuple[torch.Stream, torch.Stream]:
        if not async_op and training_state in (
            TrainingState.FORWARD,
            TrainingState.PRE_BACKWARD,
        ):
            # Use separate streams for implicit prefetching
            return self.all_gather_copy_in_stream, self.all_gather_stream
        current_stream = self.device_handle.current_stream()
        return current_stream, current_stream

    def wait_all_gather_streams_on_event(self, event: torch.Event | None) -> None:
        """Order both all-gather streams after the given event."""
        if event is None:
            return
        # Calling ``unshard`` before lazy init means streams are not initialized.
        if not hasattr(self, "all_gather_copy_in_stream"):
            return
        self.all_gather_copy_in_stream.wait_event(event)
        self.all_gather_stream.wait_event(event)

    def release_all_gather_state_for_comm_reuse(self) -> None:
        """Release deferred state before reuse by all-gather streams.

        Forward prefetch may immediately reuse the retained buffers on either
        all-gather stream, so both streams must follow the saved copy-out event
        before ownership is released.
        """
        if (all_gather_state := self.all_gather_state) is None:
            return
        self.wait_all_gather_streams_on_event(all_gather_state.event)
        self.all_gather_state = None

    def release_all_gather_state_on_current_stream(self) -> None:
        """Release deferred state at a current-stream lifecycle boundary.

        Post-backward and reset execute on the current stream. Ordering that
        stream after copy-out avoids introducing reverse dependencies onto the
        communication streams. Root pre-forward orders those streams after the
        current stream before the next implicit all-gather.
        """
        if (all_gather_state := self.all_gather_state) is None:
            return
        if all_gather_state.event is not None and hasattr(self, "device_handle"):
            self.device_handle.current_stream().wait_event(all_gather_state.event)
        self.all_gather_state = None


# See [Note: Overlapping all-gather copy-in and all-gather]
class AllGatherState(NamedTuple):
    all_gather_result: AllGatherResult
    event: torch.Event | None  # all-gather copy-out


class ReduceScatterState(NamedTuple):
    # The reduce-scatter input, or for a single-rank group the reduce-dtype
    # copies of the gradients. It can also hold the reduce output, the casts,
    # and the sharded gradient buffers, see Note [Reduce buffers on the
    # current stream].
    buffers: torch.Tensor | list[torch.Tensor]
    event: torch.Event | None  # last use of the buffers (see foreach_reduce)
    allocation_stream: torch.Stream  # Owns the buffer allocations
    param_group: FSDPParamGroup  # Identifies the owning FSDP root


@dataclass
class _GradientReductionState:
    owner: object


class AllReduceState(NamedTuple):
    # Holding all_reduce_input (the reduce-dtype AR buffer, or the RS output
    # passed to the all-reduce hook) keeps the caching allocator from reusing
    # the block across layers. This is a structural invariant, not
    # bookkeeping: without it, the next layer's RS can reuse the same
    # physical block before this layer's AR or hook finishes under slow AR,
    # causing gradient aliasing. See PR #140044, PR #180900. It can also hold
    # sharded gradient buffers, see Note [Reduce buffers on the current stream].
    all_reduce_input: torch.Tensor | list[torch.Tensor]
    event: torch.Event | None  # all-reduce event
    # The current stream if reduce_buffers_in_current_stream allocated the
    # held buffers there, else None
    allocation_stream: torch.Stream | None


class FSDPParamGroup:
    """This class represents a parameter group to communicate together."""

    _reduce_dtype: torch.dtype | None
    _state_ctx: FSDPStateContext  # Set by the root's lazy init

    def __init__(
        self,
        params: list[nn.Parameter],
        modules: tuple[nn.Module, ...],
        mesh_info: DataParallelMeshInfo,
        post_forward_mesh_info: FSDPMeshInfo | None,
        device: torch.device,
        shard_placement_fn: Callable[[nn.Parameter], ShardPlacementFnResult] | None,
        mp_policy: MixedPrecisionPolicy,
        offload_policy: OffloadPolicy,
    ):
        self.modules = modules  # permit ref cycle because 1:1 lifetime
        param_module_infos = _get_param_module_infos(params, modules)

        self.fsdp_params = [
            FSDPParam(
                param,
                module_info,
                mesh_info,
                post_forward_mesh_info,
                device,
                shard_placement_fn,
                mp_policy._resolve_for_param(param),
                offload_policy,
            )
            for param, module_info in zip(params, param_module_infos)
        ]
        self.mesh_info = mesh_info
        self.post_forward_mesh_info = post_forward_mesh_info
        self.device = device
        self.device_handle = _get_device_handle(device.type)
        self.offload_policy = offload_policy
        self._training_state = TrainingState.IDLE
        # Group's sharded state always matches its parameters' sharded states
        self._sharded_state = ShardedState.SHARDED
        self._module_fqn: str | None = None  # prefixed from root module
        # Only consider resetting sharded parameters once in lazy init since it
        # can incur nontrivial overhead to reset them
        self._reset_sharded_params: bool = False

        # - Hook state
        self._module_to_pre_save_state_dict_hook_handle: _ModuleToHandleDict = {}
        self._module_to_pre_load_state_dict_hook_handle: _ModuleToHandleDict = {}
        self._all_reduce_hook: Callable[[torch.Tensor], None] | None = None
        self._all_reduce_comm: AllReduce = DefaultAllReduce()
        self._all_gather_comm: AllGather = DefaultAllGather()
        self._all_gather_output = torch.empty(0, device=self.device)
        self._reduce_scatter_comm: ReduceScatter = DefaultReduceScatter()
        # Optional stream to run the user-defined all-reduce hook in
        # Saved here and not in the comm. context because we allow the user to
        # specify it, possibly at construction time before lazy init
        self._all_reduce_hook_stream: torch.Stream | None = None

        # - Communication and communication/computation overlap
        self.comm_ctx = FSDPCommContext()
        # See Note [All-gather output fn] and Note [Reduce-scatter input fn]
        self._all_gather_output_fn: Callable = _default_all_gather_output_fn
        self._prepare_reduce_scatter_inputs: Callable = _default_reduce_scatter_input_fn
        self._reduce_scatter_param_indices: list[int] = []
        self._fsdp_params_deferring_grad_upcast: list[FSDPParam] = []
        self._param_group_index: int = 0
        self._num_param_groups: int = 1
        # Group's indices in the shared post-forward order
        self._post_forward_indices: list[int] = []
        # Whether to reduce gradients at all (whether for FSDP or HSDP)
        self.reduce_grads: bool = True
        # Non-destructive runtime overrides (FSDPModule.set_manual_reshard /
        # set_defer_gradient_reduction); combined via AND with persistent policy
        # fields without mutating them.
        self._manual_reshard: bool = False
        self._defer_gradient_reduction: bool = False
        # Populated by _init_mp_dtypes(); maps each module in self.modules to
        # its grad-upcast-deferring FSDPParams for module-local grad_dtype updates
        self._deferring_params_by_module: dict[nn.Module, list[FSDPParam]] = {}
        # Whether to all-reduce gradients for HSDP; only used if
        # `self.reduce_grads` is true, in which case setting this to false
        # means reduce-scatter but no all-reduce
        self.all_reduce_grads: bool = True
        # Whether to reshard parameters after backward (only useful for
        # gradient accumulation)
        self.reshard_after_backward: bool = True
        # Per-group input for the reduce-scatter copy-in (chunk_cat) buffer
        # cap-K, set via FSDPModule.set_reduce_scatter_max_input_buffers (see
        # its docstring). FSDP keeps 1 by default. These per-group values are
        # resolved into the single shared
        # comm_ctx.reduce_scatter_max_input_buffers that post_backward reads.
        self.reduce_scatter_max_input_buffers: int = 1
        # Optional custom factor for the gradient reduction op (e.g. to divide
        # by a factor other than the world size)
        self.gradient_divide_factor: float | None = None
        # Whether to include zero gradients for parameters that did not
        # receive a gradient in backward (e.g. due to conditional parameter
        # usage across ranks). This ensures all ranks participate in the same
        # reduce-scatter collectives, avoiding collective mismatch errors.
        self.reduce_scatter_unused_params: bool = False
        # Whether reduce-scatter and all-reduce should be issued using only
        # summations, potentially with separate pre-/post-scaling.
        self.force_sum_reduction_for_comms: bool = False
        # `async_op` arg used for pre-forward/pre-backward unshard; can be
        # overridden to only do explicit prefetching and avoid inter-stream
        # fragmentation from using separate unshard streams
        self.unshard_async_op: bool = False
        # Whether to allocate the gradient reduction buffers on the current
        # stream, see Note [Reduce buffers on the current stream]
        self.reduce_buffers_in_current_stream: bool = False
        # Whether to unshard in backward: can be overridden by the user if the
        # parameters in this group are not needed for backward (e.g. embedding)
        self.unshard_in_backward: bool = True

        # - CUDA events for stream synchronization
        # Holds the all-gather output buffer, sync objects, and metadata
        self._all_gather_result: AllGatherResult | None = None
        # The all-gather comm's parameter-major output, which the unsharded
        # parameters view (see AllGather), chosen at lazy init before they exist
        self._parameter_major_output: torch.Tensor | None = None
        # Holds the reduce-scatter/all-reduce view-out CUDA event that marks the end of
        # the group's post-backward (e.g. reduce-scatter, all-reduce and div), which
        # should be waited on at the end of backward
        self._post_reduce_event: torch.Event | None = None
        # Holds the reshard-after-forward CUDA event when resharding to a
        # different world size, which should be waited on in the next unshard;
        # also recorded after allocating and releasing a parameter-major output
        self._reshard_after_forward_event: torch.Event | None = None

        # Gradients awaiting all-reduce (HSDP or replication), in reduction dtype.
        self._partial_reduce_output: torch.Tensor | None = None
        # Whether post-backward work remains for this group.
        self._post_backward_pending: bool = False
        # Parameter order and (offset, padded numel) persist after all-reduce so the
        # next accumulation can reuse the layout without retaining gradient storage.
        self._partial_reduce_output_layout: dict[FSDPParam, tuple[int, int]] = {}
        # Holds the reduce-dtype AR buffer + completion event across
        # layers in HSDP+AR or with an all-reduce hook, with reduce_dtype !=
        # orig_dtype (e.g., bf16 reduce + fp32 params). Structural invariant:
        # the live Python ref keeps the buffer off the caching allocator's
        # free list, preventing the next layer's RS from reusing the same
        # physical block while this layer's AR or hook is still in flight. See
        # AllReduceState docstring and regression test PR #180900.
        self._all_reduce_state: AllReduceState | None = None

    # Initialization #
    def _init_mp_dtypes(self) -> None:
        for fsdp_param in self.fsdp_params:
            fsdp_param.init_dtype_attrs(fsdp_param.mp_policy)
        trainable_params: list[FSDPParam] = [
            p for p in self.fsdp_params if p.sharded_param.requires_grad
        ]
        if trainable_params:
            params_for_dtype = trainable_params
        else:
            params_for_dtype = [
                p for p in self.fsdp_params if p.orig_dtype.is_floating_point
            ]
        orig_dtypes = {p.orig_dtype for p in params_for_dtype}
        reduce_dtypes = {p.reduce_dtype for p in params_for_dtype}
        if len(trainable_params) > 0 and len(orig_dtypes) != 1:
            # Models may have no grad params
            raise AssertionError(
                f"FSDP expects uniform original parameter dtype but got {orig_dtypes}"
            )
        if len(trainable_params) > 0 and len(reduce_dtypes) != 1:
            raise AssertionError(
                f"FSDP expects uniform reduce dtype but got {reduce_dtypes}"
            )
        dtype_sets_are_uniform = len(orig_dtypes) == 1 and len(reduce_dtypes) == 1
        self._reduce_dtype = (
            next(iter(reduce_dtypes)) if dtype_sets_are_uniform else None
        )
        self._fsdp_params_deferring_grad_upcast = [
            p for p in self.fsdp_params if p.defers_grad_upcast
        ]
        if not self._fsdp_params_deferring_grad_upcast:
            self._deferring_params_by_module = {module: [] for module in self.modules}
        else:
            self._deferring_params_by_module = {}
            for module in self.modules:
                submodules = set(module.modules())
                self._deferring_params_by_module[module] = [
                    p
                    for p in self._fsdp_params_deferring_grad_upcast
                    if p._module_info.module in submodules
                    or any(sm in submodules for sm in p._module_info.shared_modules)
                ]

    def _init_reduce_scatter_param_order(self) -> None:
        # Cache the packing order after resolving dtypes, keeping all-gather's
        # parameter order unchanged. Backward filters this order to active grads.
        dtype_indices: dict[torch.dtype | None, list[int]] = {}
        for index, fsdp_param in enumerate(self.fsdp_params):
            dtype_indices.setdefault(fsdp_param.sharded_grad_dtype, []).append(index)
        self._reduce_scatter_param_indices = [
            index for indices in dtype_indices.values() for index in indices
        ]

    def lazy_init(self):
        # Lazy init should be idempotent
        # Users may change or register parameters after construction time.
        # For example, DoRA (https://arxiv.org/abs/2402.09353) initializes linear magnitudes based on
        # other parameters (e.g. loaded from the state dict).
        if not hasattr(self.comm_ctx, "device_handle"):
            self.comm_ctx.device_handle = _get_device_handle(self.device.type)
        if self.is_sharded and not self._reset_sharded_params:
            for fsdp_param in self.fsdp_params:
                fsdp_param.reset_sharded_param()
                fsdp_param._init_extensions()  # allow monkey patch after init
            self._reset_sharded_params = True
        self._validate_no_meta_params()
        self._validate_cpu_offload_params()
        self._validate_reduce_scatter_max_input_buffers()
        # Initialize mixed precision attributes lazily in case the user changes
        # the parameter dtypes after construction time but before forward
        self._init_mp_dtypes()
        # A pending all-gather already chose the layout it will be copied out with
        if self._parameter_major_output is None and self._all_gather_result is None:
            self._parameter_major_output = self._init_parameter_major_output()
        self._init_reduce_scatter_param_order()
        self._register_state_dict_hooks()

    def set_symm_mem(self, backend: Literal["NCCL"] = "NCCL") -> None:
        if not isinstance(self._all_gather_comm, (DefaultAllGather | SymmMemAllGather)):
            raise AssertionError(
                "cannot call set_symm_mem() "
                f"when all gather comm is custom: {self._all_gather_comm.__class__.__name__}"
            )
        self._all_gather_comm = SymmMemAllGather(
            self._all_gather_process_group, backend
        )
        if not isinstance(
            self._reduce_scatter_comm, (DefaultReduceScatter | SymmMemReduceScatter)
        ):
            raise AssertionError(
                "cannot call set_symm_mem() "
                f"when reduce scatter comm is custom: {self._reduce_scatter_comm.__class__.__name__}"
            )
        if self.force_sum_reduction_for_comms:
            # As of NCCL 2.29.3, NCCL symmetric reduce-scatter only supports SUM reduction
            self._reduce_scatter_comm = SymmMemReduceScatter(
                self._reduce_scatter_process_group, backend
            )

    def set_allocate_memory_from_process_group(self, enable: bool) -> None:
        """
        Whether to (try to) use the ProcessGroup's allocate_tensor method for
        the staging buffers for collective comms.
        """
        if not isinstance(
            self._all_gather_comm, (DefaultAllGather | ProcessGroupAllocAllGather)
        ):
            raise AssertionError(
                "cannot call set_allocate_memory_from_process_group() "
                f"when all gather comm is custom: {self._all_gather_comm.__class__.__name__}"
            )
        self._all_gather_comm = (
            ProcessGroupAllocAllGather(self._all_gather_process_group)
            if enable
            else DefaultAllGather()
        )

        if not isinstance(
            self._reduce_scatter_comm,
            (DefaultReduceScatter | ProcessGroupAllocReduceScatter),
        ):
            raise AssertionError(
                "cannot call set_allocate_memory_from_process_group() "
                f"when reduce scatter comm is custom: {self._reduce_scatter_comm.__class__.__name__}"
            )
        self._reduce_scatter_comm = (
            ProcessGroupAllocReduceScatter(self._reduce_scatter_process_group)
            if enable
            else DefaultReduceScatter()
        )

    # Runtime #
    @_disable_functorch_if_active
    def unshard(self, async_op: bool = False):
        if self._all_gather_result is not None:  # already called, pending wait
            return
        if self.is_unsharded:
            return  # no-op
        if (
            not self.unshard_in_backward
            and self._training_state == TrainingState.PRE_BACKWARD
        ):
            return
        if self._reshard_after_forward_event is not None:
            # Resharded parameter data is allocated in the default stream and
            # used in the all-gather streams
            self.comm_ctx.wait_all_gather_streams_on_event(
                self._reshard_after_forward_event
            )
            self._reshard_after_forward_event = None

        if isinstance(self.mesh_info, FSDPMeshInfo):
            world_size = self._all_gather_process_group.size()
        else:
            world_size = 1
        if world_size == 1:
            # can't skip due to early return in wait_for_unshard if
            # no self._all_gather_result
            self._all_gather_result = AllGatherResult(
                all_gather_output=self._all_gather_output,
                all_gather_event=self.device_handle.Event().record(),
                all_gather_work=None,
                param_all_gather_input_dtypes=[],
                param_all_gather_input_numels=[],
                all_gather_input_split_sizes=[],
            )

            return

        with record_function(self._with_fqn("FSDP::all_gather")):
            args = (
                self.fsdp_params,
                self._all_gather_process_group,
                async_op,
                *self.comm_ctx.get_all_gather_streams(async_op, self._training_state),
                self.device,
                self._all_gather_comm,
            )
            output = self._parameter_major_output
            self._all_gather_result = (
                foreach_all_gather(*args)
                if output is None
                else _parameter_major_all_gather(*args, output)
            )

    def _init_parameter_major_output(self) -> torch.Tensor | None:
        comm, mesh_info = self._all_gather_comm, self.mesh_info
        # set_custom_all_gather accepts comms that do not subclass AllGather
        supported = getattr(comm, "supports_parameter_major_output", False)
        if not supported or self._use_post_forward_mesh:
            return None
        if not isinstance(mesh_info, FSDPMeshInfo) or mesh_info.shard_mesh_size == 1:
            return None  # FSDP never calls the all-gather comm
        params = self.fsdp_params
        if hasattr(params[0], "_unsharded_param"):
            return None  # already built from FSDP's own storage
        # Parameters can view the output only where the collective writes their
        # unsharded data: plain Shard(0) of one dtype (mixed dtypes pack as uint8)
        dtypes = {p.param_dtype or p.orig_dtype for p in params}
        if len(dtypes) != 1 or any(p.fsdp_placement.dim != 0 for p in params):
            return None
        if any(hasattr(p._sharded_local_tensor, "fsdp_pre_all_gather") for p in params):
            return None
        (dtype,) = dtypes
        world_size = mesh_info.shard_mesh_size
        numels = [p._sharded_param_data.numel() * world_size for p in params]
        numel = sum(numels)
        # Allocated on the current stream, where the unsharded parameters are read
        output = comm.allocate(
            (numel,), dtype=dtype, device=self.device, parameter_major=True
        )
        layout = (output.shape, output.stride(), output.dtype, output.device)
        if layout != ((numel,), (1,), dtype, self.device):
            raise ValueError(
                f"A parameter-major all-gather output must be a contiguous {dtype} "
                f"tensor of shape ({numel},) on {self.device}, but allocate returned "
                f"(shape, stride, dtype, device) {layout}"
            )
        for fsdp_param, view in zip(params, torch.split(output, numels)):
            fsdp_param.all_gather_outputs = [view]
            fsdp_param.all_gather_outputs_owned_by_comm = True
        self._reshard_after_forward_event = (
            self.device_handle.current_stream().record_event()
        )
        return output

    @_disable_functorch_if_active
    def wait_for_unshard(self):
        """
        1. In forward with implicit prefetching, to overlap the current copy-out
        with the next all-gather, we save a reference to the current all-gather
        result to free after the next copy-out.
        2. Otherwise (explicit prefetching or in backward), we free the
        all-gather result immediately after the current copy-out since we can
        already overlap the current copy-out with the previous reduce-scatter.
        """
        if not self._all_gather_result:
            return  # no preceding unshard
        async_op = self._all_gather_result.all_gather_work is not None
        if self._training_state == TrainingState.FORWARD:  # implicit prefetch
            self.comm_ctx.release_all_gather_state_for_comm_reuse()
        if isinstance(self.mesh_info, FSDPMeshInfo):
            world_size = self._all_gather_process_group.size()
        else:
            world_size = 1
        if world_size == 1:
            # directly initialize unsharded parameters from sharded parameters

            for fsdp_param in self.fsdp_params:
                local_tensor = fsdp_param._sharded_local_tensor
                # The copy below casts a plain shard, which saves a cast kernel
                if (
                    fsdp_param.sharded_state == ShardedState.SHARDED
                    and fsdp_param.param_dtype is not None
                    and not fsdp_param.offload_to_cpu
                    and not hasattr(local_tensor, "fsdp_pre_all_gather")
                ):
                    all_gather_inputs = [fsdp_param._sharded_param_data]
                    dtypes = [fsdp_param.param_dtype]
                else:
                    all_gather_inputs = fsdp_param.all_gather_inputs
                    dtypes = [t.dtype for t in all_gather_inputs]
                # Avoids building the lists once the outputs exist
                if not fsdp_param.all_gather_outputs:
                    fsdp_param.init_all_gather_outputs(
                        [t.numel() for t in all_gather_inputs],
                        dtypes,
                        world_size,
                        self.device,
                    )
                for tensor, all_gather_input in zip(
                    fsdp_param.all_gather_outputs, all_gather_inputs, strict=True
                ):
                    alloc_storage(tensor)
                    with (
                        torch.autograd._unsafe_preserve_version_counter(tensor)
                        if not tensor.is_inference()
                        else contextlib.nullcontext()
                    ):
                        # Copy smaller payloads of the same dtype into a prefix, and
                        # byte payloads of typed outputs into all of their bytes
                        if (
                            tensor.dtype == all_gather_input.dtype
                            and tensor.numel() != all_gather_input.numel()
                        ):
                            tensor = tensor[: all_gather_input.numel()]
                        elif all_gather_input.dtype == torch.uint8:
                            tensor = tensor.view(torch.uint8)
                        tensor.copy_(all_gather_input)

        elif self._parameter_major_output is not None:
            # The collective wrote the unsharded parameters
            _wait_all_gather(self._all_gather_result)
        else:
            with record_function(self._with_fqn("FSDP::all_gather_copy_out")):
                foreach_all_gather_copy_out(
                    self._all_gather_result,
                    self.fsdp_params,
                    self._all_gather_process_group,
                    all_gather_output_fn=self._all_gather_output_fn,
                )

        for fsdp_param in self.fsdp_params:
            fsdp_param.init_unsharded_param()

        self._to_unsharded()
        all_gather_copy_out_event = self.device_handle.Event()
        all_gather_copy_out_event.record()

        if (
            not async_op
            and self._training_state == TrainingState.FORWARD
            and world_size > 1
        ):
            # Defer free to allow for overlap of this copy-out with next
            # all-gather collective
            self.comm_ctx.all_gather_state = AllGatherState(
                self._all_gather_result, all_gather_copy_out_event
            )
        else:
            self.comm_ctx.wait_all_gather_streams_on_event(all_gather_copy_out_event)

        self._all_gather_result = None  # free unless saved in `all_gather_state`

    @_disable_functorch_if_active
    def reshard(self):
        if self._manual_reshard:
            return
        if self._training_state == TrainingState.FORWARD:
            if not self._reshard_after_forward:
                return
            if self._use_post_forward_mesh:
                if self.is_sharded:
                    return
                self._to_sharded_post_forward()
                self._reshard_after_forward_event = self.device_handle.Event()
                if self._reshard_after_forward_event is not None:
                    self._reshard_after_forward_event.record()
                return
        self._to_sharded()

    def _reset_iter_state(self) -> None:
        # See FSDPState._reset_iter_state for semantics. Waits on any
        # in-flight collective events owned by this group, discards
        # accumulated grad-reduction state, and restores sharded params.
        current_stream = self.device_handle.current_stream()
        if self._all_gather_result is not None:
            _wait_all_gather(self._all_gather_result)
            self._all_gather_result = None
            # No parameter reads what the dropped all-gather wrote
            self._release_parameter_major_output()
        post_reduce_event = self._post_reduce_event
        if post_reduce_event is not None:
            current_stream.wait_event(post_reduce_event)
            self._post_reduce_event = None
        if (
            self._all_reduce_state is not None
            and self._all_reduce_state.event is not None
        ):
            current_stream.wait_event(self._all_reduce_state.event)
        self._release_all_reduce_state(post_reduce_event)
        if self._reshard_after_forward_event is not None:
            self.comm_ctx.wait_all_gather_streams_on_event(
                self._reshard_after_forward_event
            )
            self._reshard_after_forward_event = None
        for fsdp_param in self.fsdp_params:
            fsdp_param.sharded_param.grad = None
            leaf = getattr(fsdp_param, "_unsharded_param", None)
            if leaf is not None:
                leaf.grad = None
        self._restore_unsharded_grad_dtypes()
        self._partial_reduce_output = None
        self._post_backward_pending = False
        self._manual_reshard = False
        self._defer_gradient_reduction = False
        self._partial_reduce_output_layout.clear()
        self._post_forward_indices.clear()
        self._training_state = TrainingState.IDLE
        self._to_sharded()

    def pre_forward(
        self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        logger.debug("%s", self._with_fqn("FSDP::pre_forward"))
        with record_function(self._with_fqn("FSDP::pre_forward")):
            # FORWARD at entry means another module in the grouped
            # ``fully_shard([a, b])`` already registered post_backward this
            # pass; skip to avoid duplicate ``RegisterPostBackwardFunction``
            # autograd nodes.
            with _spmd_no_typecheck():
                entering_forward_pass = self._training_state != TrainingState.FORWARD
                self._training_state = TrainingState.FORWARD
                self.unshard(self.unshard_async_op)
                self.wait_for_unshard()
                # No-grad forwards have no backward, and recomputation keeps the
                # choice of the forward it recomputes
                if torch.is_grad_enabled() and not is_bw():
                    self._set_unsharded_grad_dtypes(module)
            for fsdp_param in self.fsdp_params:
                fsdp_param._restore_spmd_types(fsdp_param.unsharded_param)
            if entering_forward_pass:
                args, kwargs = self._register_post_backward_hook(args, kwargs)
            return args, kwargs

    def post_forward(
        self,
        module: nn.Module,
        input: Any,
        output: Any,
        *,
        record_post_forward: bool = True,
    ):
        logger.debug("%s", self._with_fqn("FSDP::post_forward"))
        with (
            _spmd_no_typecheck(),
            record_function(self._with_fqn("FSDP::post_forward")),
        ):
            # for AC(fully_shard(model)), AC runs fsdp's _pre_forward
            # it shouldn't change post_forward_order
            if not is_bw():
                self.reshard()
                if record_post_forward:
                    self._record_post_forward()
            self._training_state = TrainingState.IDLE
            return output

    def _record_post_forward(self) -> None:
        # Since a group has one pre-backward unshard for each forward call
        # before the backward, we record each usage (with multiplicity)
        post_forward_index = len(self.comm_ctx.post_forward_order)
        self.comm_ctx.post_forward_order.append(self)
        self._post_forward_indices.append(post_forward_index)

    @_dynamo_disable
    def pre_backward(
        self,
        default_prefetch: bool,
        *unused: Any,
        allowed_prefetch_groups: frozenset[FSDPParamGroup] | None = None,
    ):
        if self._training_state == TrainingState.PRE_BACKWARD:
            return
        logger.debug("%s", self._with_fqn("FSDP::pre_backward"))
        with (
            _spmd_no_typecheck(),
            record_function(self._with_fqn("FSDP::pre_backward")),
        ):
            self._training_state = TrainingState.PRE_BACKWARD
            self.unshard(self.unshard_async_op)  # no-op if prefetched
            self.wait_for_unshard()
            if default_prefetch:
                self._backward_prefetch(allowed_prefetch_groups)

    @_dynamo_disable
    def post_backward(self, *unused: Any):
        with _spmd_no_typecheck():
            # This method should be idempotent and safe to call even when this
            # FSDP parameter group was not used in backward (should be a no-op)
            logger.debug("%s", self._with_fqn("FSDP::post_backward"))
            # Partial-group-forward detection: grouped ``fully_shard([a, b, ...])``
            # where the forward ran only a subset of the group's modules (chunked
            # loss, 1F1B, etc.). The wrapped post-hook took its partial path, so
            # ``state._post_forward`` never ran and no ``_pre_backward`` hook was
            # registered — ``pre_backward`` therefore never fired and state stays
            # at FORWARD instead of transitioning IDLE → PRE_BACKWARD.
            is_partial_group_backward = (
                len(self.modules) > 1  # grouped (structural)
                and self._training_state == TrainingState.FORWARD  # partial path taken
            )
            self._training_state = TrainingState.POST_BACKWARD
            with record_function(self._with_fqn("FSDP::post_backward_reshard")):
                if not self._effective_reduce_grads:
                    self._post_backward_pending = True
                    self._restore_unsharded_grad_dtypes(
                        only_with_grad=self._defer_gradient_reduction
                    )
                    if self._effective_reshard_after_backward:
                        self.reshard()
                    return
                self._post_backward_pending = False
                self._validate_unused_param_grad_dtypes()
                # Save the autograd-computed gradients before resharding to only
                # access the unsharded parameters when their data is present
                fsdp_params_with_grad, unsharded_grads = (
                    self._take_unsharded_grads_to_reduce()
                )
                self._restore_unsharded_grad_dtypes()
                if self._effective_reshard_after_backward:
                    self.reshard()
            # Recycle prior modules' reduce-scatter input buffers, keeping at most
            # `max_input_buffers` in flight: reclaim the oldest (wait on its last
            # use, then drop the keepalive ref that was deferring the
            # allocator's reuse of its memory) until fewer than that remain, before
            # this module's reduce appends one more. See
            # set_reduce_scatter_max_input_buffers for the memory/overlap tradeoff.
            # (Assumes backward fires groups N-1 first; if not, overlap degrades but
            # correctness is preserved.)
            max_input_buffers = self.comm_ctx.reduce_scatter_max_input_buffers
            states = self.comm_ctx.reduce_scatter_states
            if (
                self._param_group_index == self._num_param_groups - 1
                and len(states) >= max_input_buffers
            ):
                with record_function(
                    f"FSDP::post_backward_rs_wait ({self._module_fqn})"
                ):
                    while len(states) >= max_input_buffers:
                        oldest = states.pop(0)
                        if oldest.event is not None:
                            # The allocation stream waits before the input storage
                            # is released. The current stream also waits, when
                            # different, so the next allocation cannot exceed the
                            # global buffer cap.
                            oldest.allocation_stream.wait_event(oldest.event)
                            current_stream = self.device_handle.current_stream()
                            if current_stream != oldest.allocation_stream:
                                current_stream.wait_event(oldest.event)
                        del oldest
            if not unsharded_grads:
                return
            self._wait_for_post_backward()
            with record_function(self._with_fqn("FSDP::post_backward_reduce")):
                all_reduce_pg = (
                    self._all_reduce_process_group
                    if isinstance(self.mesh_info, DDPMeshInfo)
                    else None
                )
                all_reduce_stream: torch.Stream
                if all_reduce_pg is None and self._all_reduce_hook_stream is not None:
                    # this means the native HSDP is not enabled,
                    # but user may want to have a custom HSDP setup
                    if self._all_reduce_hook is None:
                        raise AssertionError(
                            "all reduce hook stream is specified but hook itself is missing."
                        )
                    all_reduce_stream = self._all_reduce_hook_stream
                else:
                    all_reduce_stream = self.comm_ctx.all_reduce_stream

                reduce_dtype = self._get_reduce_dtype(
                    fsdp_params_with_grad, unsharded_grads
                )
                partial_sizes = (
                    [p.padded_sharded_param_size.numel() for p in fsdp_params_with_grad]
                    if isinstance(self.mesh_info, DDPMeshInfo)
                    else []
                )
                partial_input = None
                if partial_sizes:
                    rs_stream = self.comm_ctx.reduce_scatter_stream
                    if self._partial_reduce_output is not None:
                        # The cast/repack below allocates on the RS stream before
                        # foreach_reduce orders it after the compute stream. Wait
                        # now so it cannot reuse a block another stream still uses,
                        # e.g. an all-reduce buffer released by finalize_backward.
                        rs_stream.wait_stream(self.device_handle.current_stream())
                    # Allocate on the RS stream so reuse is ordered after consumption.
                    with self.device_handle.stream(rs_stream):
                        partial_input = self._prepare_partial_reduce_output(
                            fsdp_params_with_grad, partial_sizes, reduce_dtype
                        )
                state_ctx = self._state_ctx
                state_ctx.grads_maybe_on_current_stream |= (
                    self.reduce_buffers_in_current_stream
                )
                if (
                    state_ctx.grads_maybe_on_current_stream
                    and state_ctx.has_post_accumulate_grad_hooks is None
                ):
                    state_ctx.check_post_accumulate_grad_hooks(
                        self.device_handle.current_stream()
                    )
                # A hook may free the gradients of any group, so a backward with
                # hooks allocates nothing new on the current stream. See Note
                # [Reduce buffers on the current stream].
                reduce_buffers_in_current_stream = (
                    self.reduce_buffers_in_current_stream
                    and not state_ctx.has_post_accumulate_grad_hooks
                )
                try:
                    (
                        reduce_buffers,
                        reduce_scatter_event,
                        post_reduce_stream,
                        self._post_reduce_event,
                        all_reduce_input,
                        all_reduce_event,
                        self._partial_reduce_output,
                        holds_reduce_buffers,
                    ) = foreach_reduce(
                        fsdp_params_with_grad,
                        unsharded_grads,
                        (
                            # pyrefly: ignore [bad-argument-type]
                            self._reduce_scatter_process_group
                            if isinstance(self.mesh_info, FSDPMeshInfo)
                            else None  # pyre-fixme[6]
                        ),
                        self.comm_ctx.reduce_scatter_stream,
                        self._reduce_scatter_comm,
                        reduce_dtype,
                        self.device,
                        self.gradient_divide_factor,
                        (
                            self._all_reduce_process_group
                            if isinstance(self.mesh_info, DDPMeshInfo)
                            else None
                        ),
                        all_reduce_stream,
                        self.all_reduce_grads,
                        partial_input,
                        self._all_reduce_hook,
                        self.force_sum_reduction_for_comms,
                        prepare_reduce_scatter_inputs=self._prepare_reduce_scatter_inputs,
                        all_reduce_comm=self._all_reduce_comm,
                        reduce_buffers_in_current_stream=reduce_buffers_in_current_stream,
                        grads_maybe_on_current_stream=state_ctx.grads_maybe_on_current_stream,
                    )
                except BaseException:
                    # The comm streams may still use current-stream buffers that
                    # are freed with the exception, or held gradients that
                    # reset_iter_state releases
                    if reduce_buffers_in_current_stream or state_ctx.held_grads:
                        current_stream = self.device_handle.current_stream()
                        current_stream.wait_stream(self.comm_ctx.reduce_scatter_stream)
                        current_stream.wait_stream(all_reduce_stream)
                    raise
                self.comm_ctx._last_post_reduce_events[post_reduce_stream] = (
                    self._post_reduce_event
                )
                self.comm_ctx.reduce_scatter_states.append(
                    ReduceScatterState(
                        reduce_buffers,
                        reduce_scatter_event,
                        self.device_handle.current_stream(),
                        self,
                    )
                )
                if is_partial_group_backward:
                    # Serialize the default stream on this invocation's
                    # post-accumulate event before returning to autograd.
                    # Otherwise the next partial-group invocation's autograd
                    # kernels queue on the default stream concurrently with
                    # this one's accumulate on the RS stream; the caching
                    # allocator then hands an autograd kernel a block that is
                    # a live input/output of this accumulate, corrupting grads
                    # on non-zero ranks. The post-accumulate event is load-
                    # bearing (pre-accumulate reduce_scatter_event is NOT, per
                    # MI350X); waiting at the next post_backward's entry is
                    # too late because autograd runs between post_backwards.
                    # No CPU sync.
                    #
                    # TODO(#181218): open questions on scope.
                    #   1. Conditional vs unconditional. The same cross-stream
                    #      hazard exists structurally in regular FSDP but has
                    #      not been observed to fire, plausibly because
                    #      ``reduce_scatter_states.append(...)`` ref-holds
                    #      ``reduce_scatter_input`` and cross-layer allocator
                    #      pressure is looser than within a group. Dropping
                    #      the gate needs a real-model overlap-loss measurement.
                    #   2. ROCm-specific vs cross-platform. Only observed on
                    #      ROCm/RCCL/MI350X; CUDA FSDP passes without this fix.
                    #      The standalone repro shows the stream-ordering
                    #      hazard (vector 1) is cross-platform, but FSDP's
                    #      ref-hold closes it on both. The residual FSDP-side
                    #      race on ROCm (vector 2) is on a non-Python-reachable
                    #      buffer — RCCL workspace or allocator fragment.
                    #      Whether vector 2 exists on CUDA FSDP but is timing-
                    #      masked is unresolved. See
                    #      ``fsdp2_chunked_loss_rocm_race.md``.
                    self.device_handle.current_stream().wait_event(
                        self._post_reduce_event
                    )
                if all_reduce_input is not None:
                    if self.device.type != "cpu":
                        if all_reduce_event is None:
                            raise AssertionError(
                                "Expected all_reduce_event to be set for non-CPU device"
                            )
                    self._all_reduce_state = AllReduceState(
                        all_reduce_input,
                        all_reduce_event,
                        self.device_handle.current_stream()
                        if holds_reduce_buffers
                        else None,
                    )

    def finalize_backward(self):
        self._release_all_reduce_state(self._post_reduce_event)
        self._post_reduce_event = None
        for fsdp_param in self.fsdp_params:
            if fsdp_param.grad_offload_event is not None:
                fsdp_param.grad_offload_event.synchronize()
                fsdp_param.grad_offload_event = None
        if self._all_gather_result is not None:
            # If there was a mistargeted unshard without a corresponding wait,
            # then we wait here and clear the unshard
            _wait_all_gather(self._all_gather_result)
            self._all_gather_result = None
            self._release_parameter_major_output()
        self._post_forward_indices.clear()

    def _get_partial_reduce_grad(self, param: FSDPParam) -> torch.Tensor | None:
        output = self._partial_reduce_output
        if output is None or param not in self._partial_reduce_output_layout:
            return None
        # The padded flat shard, as the reduce-scatter output holds it
        offset, size = self._partial_reduce_output_layout[param]
        return output.narrow(0, offset, size)

    def _validate_unused_param_grad_dtypes(self) -> None:
        # Check configuration rather than gradient presence so every rank raises
        # together; a rank-local error would leave peers hanging in reduction.
        if not self.reduce_scatter_unused_params:
            return
        for fsdp_param in self.fsdp_params:
            if (
                fsdp_param.sharded_param.requires_grad
                and fsdp_param.unsharded_grad_dtype is None
            ):
                raise ValueError(
                    "Reducing unused parameters with grad_dtype=None requires an "
                    "explicit MixedPrecisionPolicy.reduce_dtype so every rank can "
                    f"build zero gradients of the same dtype: {fsdp_param._param_fqn}. "
                    "Set reduce_dtype to the dtype its gradients already have."
                )

    def _set_unsharded_grad_dtypes(self, module: nn.Module) -> None:
        # Leave gradients in the dtype autograd produces, saving a cast per
        # parameter: AccumulateGrad adds them in place to existing wider
        # gradients, and the reduce-scatter copy-in upcasts the rest. Only a
        # gradient that starts accumulating across backwards needs the cast.
        # Chosen in pre-forward and kept until post-backward so that a
        # compiled backward can use the grad_dtype its forward was traced with.
        # Filter to parameters owned by the called module so standalone calls
        # on one module in a grouped FSDP unit never mutate sibling modules'
        # forward-traced grad_dtype.
        params = self._deferring_params_by_module[module]
        for fsdp_param in params:
            param = getattr(fsdp_param, "_unsharded_param", None)
            if param is None or not param.requires_grad:
                continue
            defer = self._effective_reduce_grads or param.grad is not None
            param.grad_dtype = None if defer else fsdp_param.unsharded_grad_dtype

    def _restore_unsharded_grad_dtypes(self, *, only_with_grad: bool = False) -> None:
        # Gradients produced outside a forward and its backward, e.g. by a
        # pipeline schedule's weight passes, get autograd's upcast. Widen a
        # gradient created while deferred but not reduced, so later ones
        # accumulate in the unsharded gradient dtype.
        for fsdp_param in self._fsdp_params_deferring_grad_upcast:
            param = getattr(fsdp_param, "_unsharded_param", None)
            if param is None or not param.requires_grad:
                continue
            grad, dtype = param.grad, fsdp_param.unsharded_grad_dtype
            if only_with_grad and grad is None:
                continue
            if grad is not None and grad.dtype != dtype:
                param.grad = grad.to(dtype)
            if not only_with_grad:
                param.grad_dtype = dtype

    def _get_reduce_dtype(
        self, fsdp_params: list[FSDPParam], grads: list[torch.Tensor]
    ) -> torch.dtype:
        if self._reduce_dtype is not None:
            return self._reduce_dtype
        # Promote over accumulation dtypes (grad_dtype, or the original dtype if
        # unset) since they match across ranks. Gradient dtypes may not: a fresh
        # gradient may not be upcast to its accumulation dtype yet, while an
        # accumulated one is. grad_dtype=None has no accumulation dtype, so use
        # its gradient's dtype.
        dtypes = {p.unsharded_grad_dtype or g.dtype for p, g in zip(fsdp_params, grads)}
        if self._partial_reduce_output is not None:
            # The pending partial has an earlier backward's reduce dtype, and
            # _prepare_partial_reduce_output casts it to this one's. Only
            # grad_dtype=None params can make these dtypes narrower: their dtype
            # follows the computation, e.g. fp32 in one microbatch and bf16 in
            # the next. Promoting over these dtypes alone would then cast the
            # fp32 partial down to bf16.
            dtypes.add(self._partial_reduce_output.dtype)
        return functools.reduce(torch.promote_types, dtypes)

    def _take_unsharded_grads_to_reduce(
        self,
    ) -> tuple[list[FSDPParam], list[torch.Tensor]]:
        """Returns the gradients to reduce, clearing them from the unsharded parameters."""
        fsdp_params_with_grad: list[FSDPParam] = []
        unsharded_grads: list[torch.Tensor] = []
        for index in self._reduce_scatter_param_indices:
            fsdp_param = self.fsdp_params[index]
            if (grad := self._get_unsharded_grad_to_reduce(fsdp_param)) is None:
                continue
            fsdp_params_with_grad.append(fsdp_param)
            unsharded_grads.append(grad)
            fsdp_param.unsharded_param.grad = None
        return fsdp_params_with_grad, unsharded_grads

    def _get_unsharded_grad_to_reduce(self, param: FSDPParam) -> torch.Tensor | None:
        """Returns the unsharded gradient to reduce-scatter, or ``None`` to skip."""
        if not hasattr(param, "_unsharded_param"):
            return None
        unsharded_param = param.unsharded_param
        # A group unused in this microbatch may still own gradients from an
        # earlier backward without synchronization.
        if unsharded_param.grad is not None:
            return param.unsharded_grad_data
        if self._get_partial_reduce_grad(param) is not None or (
            self.reduce_scatter_unused_params and unsharded_param.requires_grad
        ):
            return param.unsharded_zero_grad_data
        return None

    def _prepare_partial_reduce_output(
        self,
        params: list[FSDPParam],
        sizes: list[int],
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        output = self._partial_reduce_output
        if output is None and self.all_reduce_grads:
            return None
        layout_matches = len(params) == len(self._partial_reduce_output_layout) and all(
            param is cached_param and size == cached_size
            for param, size, (cached_param, (_, cached_size)) in zip(
                params, sizes, self._partial_reduce_output_layout.items()
            )
        )
        if layout_matches:
            # Reuse the allocation directly. An unrestricted gradient policy can
            # change the reduction dtype, requiring only one flat cast here.
            if output is not None and output.dtype != dtype:
                self._partial_reduce_output = output.to(dtype)
            return self._partial_reduce_output

        # Preserve parameter identities when the next microbatch changes the
        # packed layout, zero-filling entries with no previous contribution.
        # Per-parameter copies are fine: the layout only changes when a parameter
        # first gets a gradient partway through accumulation.
        repacked_output = (
            torch.zeros(sum(sizes), dtype=dtype, device=output.device)
            if output is not None
            else None
        )
        new_layout = {}
        offset = 0
        for param, size in zip(params, sizes):
            new_layout[param] = (offset, size)
            if repacked_output is not None:
                grad_pending_all_reduce = self._get_partial_reduce_grad(param)
                if grad_pending_all_reduce is not None:
                    repacked_output.narrow(0, offset, size).copy_(
                        grad_pending_all_reduce
                    )
            offset += size
        self._partial_reduce_output_layout = new_layout
        self._partial_reduce_output = repacked_output
        return repacked_output

    def _wait_for_post_backward(self):
        post_reduce_event = self._post_reduce_event
        if post_reduce_event is not None:
            self.device_handle.current_stream().wait_event(post_reduce_event)
            self._post_reduce_event = None
        if (
            self._all_reduce_state is not None
            and self._all_reduce_state.event is not None
        ):
            self.device_handle.current_stream().wait_event(self._all_reduce_state.event)
        self._release_all_reduce_state(post_reduce_event)

    def _release_all_reduce_state(self, post_reduce_event: torch.Event | None):
        # The held buffers return to the pool of the stream that allocated them.
        # Every caller already made the current stream wait on the post-reduce
        # event, so only another allocation stream needs to wait.
        state = self._all_reduce_state
        if (
            state is not None
            and state.allocation_stream is not None
            and post_reduce_event is not None
            and state.allocation_stream != self.device_handle.current_stream()
        ):
            state.allocation_stream.wait_event(post_reduce_event)
        self._all_reduce_state = None

    def _backward_prefetch(
        self,
        allowed_prefetch_groups: frozenset[FSDPParamGroup] | None = None,
    ) -> None:
        if self._training_state != TrainingState.PRE_BACKWARD:
            return
        if not self._post_forward_indices:
            # Can be cleared if running multiple `backward`s
            return
        curr_index = (
            self._post_forward_indices.pop()
            if allowed_prefetch_groups is None
            else self._post_forward_indices[-1]
        )
        # FSDPState._pre_backward invokes pre_backward() for groups 0..N-1 in
        # forward order; trigger prefetch once on the last group so every group
        # of this module has unsharded before queuing predecessor all-gathers.
        if self._param_group_index != self._num_param_groups - 1:
            return
        module_start = curr_index - self._param_group_index
        if module_start <= 0 or module_start in self.comm_ctx._forward_start_indices:
            return
        order = self.comm_ctx.post_forward_order
        prev_last = order[module_start - 1]
        if prev_last.modules is self.modules:
            return
        prev_start = module_start - (prev_last._param_group_index + 1)
        if prev_start < 0:
            raise AssertionError(
                f"Expected non-negative prev_start, got {prev_start} "
                f"(module_start={module_start}, "
                f"prev_group_idx={prev_last._param_group_index})"
            )
        targets = [order[idx] for idx in range(module_start - 1, prev_start - 1, -1)]
        if allowed_prefetch_groups is not None and not all(
            t in allowed_prefetch_groups for t in targets
        ):
            return
        for target in targets:
            self._prefetch_unshard(target, "backward")

    @staticmethod
    def _prefetch_unshard(
        target_fsdp_param_group: FSDPParamGroup, pass_type: str
    ) -> None:
        if pass_type == "backward":
            training_state = TrainingState.PRE_BACKWARD
        elif pass_type == "forward":
            training_state = TrainingState.FORWARD
        else:
            raise ValueError(f"Unknown pass type: {pass_type}")
        target_fqn = target_fsdp_param_group._module_fqn
        with (
            record_function(f"FSDP::{pass_type}_prefetch for {target_fqn}"),
            target_fsdp_param_group.use_training_state(training_state),
        ):
            async_op = target_fsdp_param_group.unshard_async_op
            target_fsdp_param_group.unshard(async_op)

    # Utilities #
    def _to_sharded(self):
        if not self.is_sharded:
            if self._all_gather_result is not None:
                # A backward prefetch of a group that backward did not use was
                # gathered over the post-forward mesh, which a later forward
                # cannot copy out, so wait for it and discard it
                _wait_all_gather(self._all_gather_result)
                self._all_gather_result = None
            for fsdp_param in self.fsdp_params:
                fsdp_param.to_sharded()
            self._release_parameter_major_output()
            self._sharded_state = ShardedState.SHARDED

    def _release_parameter_major_output(self) -> None:
        if self._parameter_major_output is None:
            return
        self._reshard_after_forward_event = (
            self.device_handle.current_stream().record_event()
        )
        if not any(p.keep_unsharded_storage for p in self.fsdp_params):
            self._all_gather_comm.release_output(self._parameter_major_output)

    def _to_sharded_post_forward(self):
        if not self.is_sharded_post_forward:
            # Check every parameter before resharding any
            for fsdp_param in self.fsdp_params:
                fsdp_param.check_post_forward_reshard()
            for fsdp_param in self.fsdp_params:
                fsdp_param.to_sharded_post_forward()
            self._sharded_state = ShardedState.SHARDED_POST_FORWARD

    def _to_unsharded(self):
        if not self.is_unsharded:
            for fsdp_param in self.fsdp_params:
                fsdp_param.to_unsharded()
            self._sharded_state = ShardedState.UNSHARDED

    @property
    def is_sharded(self) -> bool:
        return self._sharded_state == ShardedState.SHARDED

    @property
    def is_sharded_post_forward(self) -> bool:
        return self._sharded_state == ShardedState.SHARDED_POST_FORWARD

    @property
    def is_unsharded(self) -> bool:
        return self._sharded_state == ShardedState.UNSHARDED

    @contextlib.contextmanager
    def use_training_state(self, training_state: TrainingState):
        old_training_state = self._training_state
        self._training_state = training_state
        try:
            yield
        finally:
            self._training_state = old_training_state

    # Hook Registration #
    def _register_post_backward_hook(
        self, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        if not torch.is_grad_enabled():
            return args, kwargs

        # Collect all tensors that require gradients (including from dataclasses)
        inp_tensors = collect_grad_tensors((args, kwargs))
        if not inp_tensors:
            return args, kwargs

        # Apply RegisterPostBackwardFunction to all tensors at once
        out_tensors = RegisterPostBackwardFunction.apply(self, *inp_tensors)

        # Replace tensors in the structure (iterator order matches collect order)
        new_args, new_kwargs = replace_grad_tensors((args, kwargs), iter(out_tensors))
        return new_args, new_kwargs

    def _register_state_dict_hooks(self) -> None:
        num_pre_save_hooks = len(self._module_to_pre_save_state_dict_hook_handle)
        num_pre_load_hooks = len(self._module_to_pre_load_state_dict_hook_handle)
        if num_pre_save_hooks != num_pre_load_hooks:
            raise AssertionError(
                f"Pre-save: {num_pre_save_hooks} pre-load: {num_pre_load_hooks}"
            )
        if num_pre_save_hooks > 0:
            return  # already registered
        modules_with_fsdp_params: set[nn.Module] = {
            fsdp_param._module_info.module for fsdp_param in self.fsdp_params
        }

        def to_sharded_hook(*args: Any, **kwargs: Any) -> None:
            self._to_sharded()

        for module in modules_with_fsdp_params:
            self._module_to_pre_save_state_dict_hook_handle[module] = (
                module.register_state_dict_pre_hook(to_sharded_hook)
            )
            self._module_to_pre_load_state_dict_hook_handle[module] = (
                module._register_load_state_dict_pre_hook(to_sharded_hook)
            )

    # Properties #
    @property
    def _reshard_after_forward(self) -> bool:
        return self.post_forward_mesh_info is not None

    @property
    def _effective_reshard_after_backward(self) -> bool:
        return self.reshard_after_backward and not self._manual_reshard

    @property
    def _effective_reduce_grads(self) -> bool:
        return self.reduce_grads and not self._defer_gradient_reduction

    @property
    def _use_post_forward_mesh(self) -> bool:
        return (
            self._reshard_after_forward
            and self.mesh_info != self.post_forward_mesh_info
        )

    @property
    def _is_hsdp(self) -> bool:
        return isinstance(self.mesh_info, HSDPMeshInfo)

    @property
    def _all_gather_process_group(self) -> dist.ProcessGroup:
        # Post-forward shards are gathered over the mesh their parameters resharded
        # with, which set_reshard_after_forward does not change
        mesh_info = (
            self.fsdp_params[0].post_forward_mesh_info
            if self.is_sharded_post_forward
            else self.mesh_info
        )
        if not isinstance(mesh_info, FSDPMeshInfo):
            raise AssertionError(
                f"Expected mesh_info to be FSDPMeshInfo, got {type(mesh_info)}"
            )
        return mesh_info.shard_process_group

    @property
    def _reduce_scatter_process_group(self) -> dist.ProcessGroup:
        if not isinstance(self.mesh_info, FSDPMeshInfo):
            raise AssertionError(
                f"Expected mesh_info to be FSDPMeshInfo, got {type(self.mesh_info)}"
            )
        # Falls back to the shard PG (shared with all-gather) unless
        # set_separate_reduce_scatter_group opted in to a dedicated PG.
        return (
            self.mesh_info.reduce_scatter_process_group
            or self.mesh_info.shard_process_group
        )

    def _set_separate_reduce_scatter_group(
        self, enable: bool, new_groups: dict[tuple[int, ...], dist.ProcessGroup]
    ) -> None:
        # Give reduce-scatter its own process group (separate from the shared
        # all-gather/shard PG) so the two can overlap in backward, or reset to
        # the shared group. ``new_groups`` caches groups by shard ranks within
        # one set_separate_reduce_scatter_group call so meshes sharding over the
        # same ranks share one communicator (typically one total) rather than one
        # per mesh. HSDP ranks may create only their local shard subgroup, so
        # use local synchronization to avoid waiting for nonmember ranks in
        # new_group's post-init barrier.
        mesh_info = self.mesh_info
        if not isinstance(mesh_info, FSDPMeshInfo):
            raise AssertionError(
                f"Expected mesh_info to be FSDPMeshInfo, got {type(mesh_info)}"
            )
        if not enable:
            mesh_info.reduce_scatter_process_group = None
            return
        ranks = tuple(dist.get_process_group_ranks(mesh_info.shard_process_group))
        if ranks not in new_groups:
            # Reuse the mesh's existing group if already enabled (idempotent),
            # else create one for this rank set.
            existing = mesh_info.reduce_scatter_process_group
            if existing is not None:
                new_groups[ranks] = existing
            else:
                new_group = dist.new_group(
                    list(ranks),
                    use_local_synchronization=True,
                    group_desc="fsdp_reduce_scatter",
                )
                if new_group == dist.GroupMember.NON_GROUP_MEMBER:
                    raise AssertionError(
                        f"Current rank was not included in process group {ranks}"
                    )
                new_groups[ranks] = new_group
        mesh_info.reduce_scatter_process_group = new_groups[ranks]

    @property
    def _all_reduce_process_group(self) -> dist.ProcessGroup:
        if not isinstance(self.mesh_info, DDPMeshInfo):
            raise AssertionError(
                f"Expected mesh_info to be DDPMeshInfo or HSDPMeshInfo, got {type(self.mesh_info)}"
            )
        return self.mesh_info.replicate_process_group

    def _with_fqn(self, label: str) -> str:
        if self._module_fqn:
            label = f"{label} ({self._module_fqn})"
        if self._num_param_groups > 1 and isinstance(self.mesh_info, FSDPMeshInfo):
            label = f"{label} [pg={self.mesh_info.shard_mesh_size}]"
        return label

    def __repr__(self):
        return f"FSDPParamGroup(fqn={self._module_fqn})"

    def _validate_no_meta_params(self):
        param_names_on_meta = [
            fsdp_param._param_fqn
            for fsdp_param in self.fsdp_params
            if fsdp_param.sharded_param.device.type == "meta"
        ]
        if param_names_on_meta:
            raise RuntimeError(
                "FSDP parameters should be materialized from meta device before training, "
                f"but the following were still on meta device: {param_names_on_meta}\n"
                "For example, call module.to_empty(device) to materialize to device and "
                "call module.reset_parameters() on each module to initialize values."
            )

    def _validate_cpu_offload_params(self):
        if not isinstance(self.offload_policy, CPUOffloadPolicy):
            return
        fsdp_params_not_on_cpu = [
            fsdp_param
            for fsdp_param in self.fsdp_params
            if fsdp_param.sharded_param.device.type != "cpu"
        ]
        if fsdp_params_not_on_cpu:
            raise RuntimeError(
                "FSDP parameters should be materialized on CPU when enabling CPU offloading. "
                'For example, load a CPU state dict or call module.to_empty(device="cpu"). '
                "Found following parameters on non-CPU device: "
                f"{[(fsdp_param._param_fqn, fsdp_param.sharded_param.device) for fsdp_param in fsdp_params_not_on_cpu]}\n"
            )

    def _validate_reduce_scatter_max_input_buffers(self):
        # Reject max_input_buffers > 1 with the symmetric-memory reduce-scatter
        # comm: retaining >1 input buffers relies on the allocator handing out a
        # fresh buffer while prior ones are ref-held, but the symmetric-memory
        # pool reuses a single buffer, so retaining K would force K symmetric
        # segments and can exhaust symmetric memory. Read the per-group cap (set
        # in __init__) so this is safe to call before the comm context is lazily
        # initialized (e.g. unshard before the first forward).
        if self.reduce_scatter_max_input_buffers > 1 and isinstance(
            self._reduce_scatter_comm, SymmMemReduceScatter
        ):
            raise ValueError(
                "set_reduce_scatter_max_input_buffers(>1) is not supported with "
                "the symmetric-memory reduce-scatter comm, but got "
                f"{self.reduce_scatter_max_input_buffers} for module "
                f"'{self._module_fqn}' using "
                f"{self._reduce_scatter_comm.__class__.__name__}. Keep "
                "max_input_buffers=1 with symmetric memory, or use the default "
                "reduce-scatter comm."
            )


def _get_param_module_infos(
    params: list[nn.Parameter], modules: tuple[nn.Module, ...]
) -> list[ParamModuleInfo]:
    """
    Shared parameter: lin1.weight = lin2.weight
    Shared module: mlp.lin1 = mlp.lin2
    We do not remove duplicates when traversing both modules and parameters to
    find shared modules' parameters and shared parameters within a module.
    """
    params_set = set(params)
    param_to_module_info: dict[nn.Parameter, ParamModuleInfo] = {}
    for module in modules:
        for _, submodule in module.named_modules(remove_duplicate=False):
            for param_name, param in _named_parameters_with_duplicates(
                submodule, recurse=False
            ):
                if param in params_set:
                    if param not in param_to_module_info:
                        param_to_module_info[param] = ParamModuleInfo(
                            submodule, param_name
                        )
                    else:
                        param_to_module_info[param].shared_modules.append(submodule)
                        param_to_module_info[param].shared_param_names.append(
                            param_name
                        )
    if len(param_to_module_info) != len(params):
        raise AssertionError(f"Some parameters are not in the module tree of {modules}")
    return [param_to_module_info[param] for param in params]


class RegisterPostBackwardFunction(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    # pyrefly: ignore [bad-override]
    def forward(param_group: FSDPParamGroup, *inputs: torch.Tensor):
        # All tensors in `inputs` should require gradient
        return inputs

    @staticmethod
    def setup_context(ctx, inputs: tuple[Any, ...], output: Any) -> None:
        param_group, *_ = inputs
        ctx.param_group = param_group

    @staticmethod
    def backward(ctx, *grads: torch.Tensor):
        ctx.param_group.post_backward()
        return (None,) + grads

    @staticmethod
    # pyrefly: ignore [bad-override]
    def jvp(
        ctx: Any,
        param_group_tangent: object,
        *grad_inputs: *_GradInputs,
    ) -> tuple[*_GradInputs]:
        # Drop the non-tensor param_group tangent. The output pre-backward hook
        # queues final post-backward after all primal/tangent paths finish.
        return grad_inputs


if dist._is_spmd_types_available():
    import spmd_types

    spmd_types.register_local_autograd_function(RegisterPostBackwardFunction)
