import math
from collections.abc import Callable, Sequence
from itertools import chain, groupby
from typing import Any, cast, Literal, NamedTuple

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch._prims_common import make_contiguous_strides_for
from torch.distributed.device_mesh import _get_device_handle
from torch.distributed.distributed_c10d import ReduceOp
from torch.distributed.fsdp._fully_shard._fsdp_api import (
    AllGather,
    AllReduce,
    ReduceScatter,
)
from torch.distributed.tensor import DTensor

from ._fsdp_api import _ReduceOp
from ._fsdp_common import _to_dtype_if_needed
from ._fsdp_param import FSDPParam, ShardedState


class AllGatherResult(NamedTuple):
    all_gather_output: torch.Tensor
    all_gather_event: torch.Event | None
    all_gather_work: dist.distributed_c10d.Work | None
    # For each parameter, the all-gather input dtype for each input
    param_all_gather_input_dtypes: list[list[torch.dtype]]
    # For each parameter, the all-gather input numel for each input
    param_all_gather_input_numels: list[list[int]]
    # 1D flattened version of `param_all_gather_input_numels` saved to avoid
    # CPU overhead from recomputing
    all_gather_input_split_sizes: list[int]
    # Kept alive until the all-gather finishes, as a parameter-major all-gather
    # reads it out of place
    all_gather_input: torch.Tensor | None = None


lib = torch.library.Library("fsdp", "FRAGMENT")

lib.define(
    """
    all_gather_copy_in(
        Tensor[] all_gather_inputs,
        Tensor all_gather_output,
        SymInt[] inp_split_sizes,
        SymInt all_gather_input_numel,
        SymInt rank
    ) -> (Tensor, Tensor)
    """
)


class DefaultAllocMixin:
    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.empty(*size, dtype=dtype, device=device)


class ProcessGroupAllocMixin:
    def __init__(self, group: dist.ProcessGroup, *args: Any, **kwargs: Any):
        self._group = group
        super().__init__(*args, **kwargs)

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        backend = self._group._get_backend(device)
        if backend.supports_tensor_alloc(device):
            size_1d = math.prod(int(s) for s in size)
            return backend.allocate_tensor(size_1d, dtype=dtype, device=device)
        return torch.empty(*size, dtype=dtype, device=device)


class SymmMemAllocMixin:
    def __init__(
        self,
        group: dist.ProcessGroup,
        backend: Literal["NCCL"] = "NCCL",
        *args: Any,
        **kwargs: Any,
    ):
        self._group = group
        symm_mem.set_backend(backend)
        # Force initialization of communicator; otherwise, the rendezvous may
        # see empty communicator.
        # TODO: Remove this, maybe by warning user to perform eager dist init.
        # For now, it is okay since it is just a one-time cost at init.
        dist.barrier(group=group)

    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        # Leverage MemPool to reuse the symmetric buffer, avoiding allocation
        # and rendezvous overhead
        mempool = symm_mem.get_mem_pool(device)
        with torch.get_device_module(device).use_mem_pool(mempool, device=device):
            return torch.empty(size, dtype=dtype, device=device)


class DefaultAllGather(DefaultAllocMixin, AllGather):
    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> dist.Work | None:
        return dist.all_gather_single(
            output_tensor,
            input_tensor,
            group=group,
            async_op=async_op,
        )


class ProcessGroupAllocAllGather(ProcessGroupAllocMixin, AllGather):
    def __init__(self, group: dist.ProcessGroup) -> None:
        super().__init__(group)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> dist.Work | None:
        return dist.all_gather_single(
            output_tensor,
            input_tensor,
            group=group,
            async_op=async_op,
        )


class SymmMemAllGather(SymmMemAllocMixin, AllGather):
    def __init__(
        self,
        group: dist.ProcessGroup,
        backend: Literal["NCCL"] = "NCCL",
    ) -> None:
        super().__init__(group, backend)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
    ) -> dist.Work | None:
        # We are doing inplace all-gather, so we need to rendezvous the output tensor only
        symm_mem.rendezvous(output_tensor, group=group.group_name)
        # Calling regular all-gather would already cause libraries like NCCL to
        # use its optimized all-gather implementation for symmetric memory:
        # - Copy Engine All-Gather (when zero-CTA policy is enabled)
        # - Symmetric Kernel All-Gather (when zero-CTA policy is not enabled)
        return dist.all_gather_single(
            output_tensor,
            input_tensor,
            group=group,
            async_op=async_op,
        )


class DefaultAllReduce(DefaultAllocMixin, AllReduce):
    def __call__(
        self,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None:
        return dist.all_reduce(tensor, group=group, op=op, async_op=async_op)


class DefaultReduceScatter(DefaultAllocMixin, ReduceScatter):
    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None:
        return dist.reduce_scatter_single(
            output=output_tensor,
            input=input_tensor,
            group=group,
            op=op,
            async_op=async_op,
        )


class ProcessGroupAllocReduceScatter(ProcessGroupAllocMixin, ReduceScatter):
    def __init__(self, group: dist.ProcessGroup) -> None:
        super().__init__(group)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None:
        return dist.reduce_scatter_single(
            output=output_tensor,
            input=input_tensor,
            group=group,
            op=op,
            async_op=async_op,
        )


class SymmMemReduceScatter(SymmMemAllocMixin, ReduceScatter):
    def __init__(
        self,
        group: dist.ProcessGroup,
        backend: Literal["NCCL"] = "NCCL",
    ) -> None:
        super().__init__(group, backend)

    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None:
        symm_mem.rendezvous(input_tensor, group=group.group_name)
        symm_mem.rendezvous(output_tensor, group=group.group_name)
        # Calling regular reduce-scatter would already cause libraries like NCCL to
        # use its optimized reduce-scatter implementation for symmetric memory
        return dist.reduce_scatter_single(
            output=output_tensor,
            input=input_tensor,
            group=group,
            op=op,
            async_op=async_op,
        )


# These ops only call other ATen ops, so their impls register once to a
# composite-explicit alias key instead of once per backend: that covers every
# backend (Meta included) and, unlike CompositeImplicitAutograd, keeps the ops
# from being decomposed when traced, so compile still sees them.
# all_gather_copy_in fills its output by mutating views of it, so it uses the
# NonFunctional variant, which leaves out functional backends (XLA, Lazy). Its
# Meta impl, which skips the copy, takes precedence on meta tensors.
@torch.library.impl(lib, "all_gather_copy_in", "Meta")
def all_gather_copy_in_meta(
    all_gather_inputs: list[torch.Tensor],
    all_gather_output: torch.Tensor,
    inp_split_sizes: list[int],
    all_gather_input_numel: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_gather_input = all_gather_output.narrow(
        0, all_gather_input_numel * rank, all_gather_input_numel
    )
    return all_gather_input, all_gather_output


@torch.library.impl(lib, "all_gather_copy_in", "CompositeExplicitAutogradNonFunctional")
def all_gather_copy_in_default(
    all_gather_inputs: list[torch.Tensor],
    all_gather_output: torch.Tensor,
    inp_split_sizes: list[int],
    all_gather_input_numel: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_gather_input = all_gather_output.narrow(
        0, all_gather_input_numel * rank, all_gather_input_numel
    )
    foreach_copy_dsts = torch.split(all_gather_input, inp_split_sizes)
    with torch.no_grad():
        torch._foreach_copy_(foreach_copy_dsts, all_gather_inputs)
    return all_gather_input, all_gather_output


lib.define(
    "split_with_sizes_copy(Tensor all_gather_output, SymInt[] all_gather_input_split_sizes, int dim=0, *, Tensor(a!)[] out) -> ()"
)


@torch.library.impl(lib, "split_with_sizes_copy", "CompositeExplicitAutograd")
def split_with_sizes_copy(
    all_gather_output: torch.Tensor,
    all_gather_input_split_sizes: list[int],
    dim: int = 0,
    *,
    out: list[torch.Tensor],
) -> None:
    torch.split_with_sizes_copy(
        all_gather_output, all_gather_input_split_sizes, dim=dim, out=out
    )


# Unused within FSDP since the reduce-scatter copy-in moved to
# fsdp::chunk_cat_mixed_dtype; kept to avoid breaking potential external callers.
lib.define(
    "chunk_cat(Tensor[] tensors, int dim, int num_chunks, *, Tensor(a!) out) -> ()"
)


@torch.library.impl(lib, "chunk_cat", "CompositeExplicitAutograd")
def chunk_cat(
    tensors: list[torch.Tensor],
    dim: int,
    num_chunks: int,
    out: torch.Tensor,
) -> None:
    torch._chunk_cat(tensors, dim, num_chunks, out=out)


lib.define(
    "record_grad_output_stream(Tensor buffer, int stream_id, int device_index, int device_type) -> ()"
)


@torch.library.impl(lib, "record_grad_output_stream", "CompositeExplicitAutograd")
def _record_grad_output_stream_default(
    buffer: torch.Tensor,
    stream_id: int,
    device_index: int,
    device_type: int,
) -> None:
    # No-op default. Where free is host-side bookkeeping (e.g. CUDA) the block
    # stays mapped, so no read-before-free edge is needed. A backend whose free
    # releases device memory registers its own impl. See foreach_reduce.
    return


def record_grad_output_stream(buffer: torch.Tensor, stream: torch.Stream) -> None:
    # A CPU buffer has no device free to order against and no stream to record,
    # so skip the op to avoid crashing on a CPU stream.
    if buffer.device.type == "cpu":
        return
    torch.ops.fsdp.record_grad_output_stream(
        buffer, stream.stream_id, stream.device_index, stream.device_type
    )


@torch.no_grad()
def foreach_all_gather(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm: AllGather,
) -> AllGatherResult | None:
    world_size, rank = group.size(), group.rank()
    device_handle = _get_device_handle(device.type)
    with device_handle.stream(all_gather_copy_in_stream):
        param_all_gather_inputs = _get_param_all_gather_inputs(fsdp_params)
        (
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            dtype,
        ) = _get_all_gather_input_metadatas(param_all_gather_inputs)
        if dtype == torch.uint8:
            all_gather_inputs = [
                t.view(torch.uint8) for ts in param_all_gather_inputs for t in ts
            ]
        else:
            all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
        inp_split_sizes = [t.numel() for t in all_gather_inputs]
        all_gather_input_numel = sum(inp_split_sizes)
        all_gather_output = all_gather_comm.allocate(
            (all_gather_input_numel * world_size,), dtype=dtype, device=device
        )
        all_gather_input, all_gather_output = torch.ops.fsdp.all_gather_copy_in(
            all_gather_inputs,
            all_gather_output,
            inp_split_sizes,
            all_gather_input_numel,
            rank,
        )
        del param_all_gather_inputs
    all_gather_stream.wait_stream(all_gather_copy_in_stream)
    with device_handle.stream(all_gather_stream):
        all_gather_work = all_gather_comm(
            output_tensor=all_gather_output,
            input_tensor=all_gather_input,
            group=group,
            async_op=async_op,
        )
        all_gather_event = all_gather_stream.record_event()
        return AllGatherResult(
            all_gather_output,
            all_gather_event,
            all_gather_work,
            param_all_gather_input_dtypes,
            param_all_gather_input_numels,
            inp_split_sizes,
        )


@torch.no_grad()
def _parameter_major_all_gather(
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    async_op: bool,
    all_gather_copy_in_stream: torch.Stream,
    all_gather_stream: torch.Stream,
    device: torch.device,
    all_gather_comm: AllGather,
    all_gather_output: torch.Tensor,
) -> AllGatherResult:
    device_handle = _get_device_handle(device.type)
    with device_handle.stream(all_gather_copy_in_stream):
        param_all_gather_inputs = _get_param_all_gather_inputs(fsdp_params)
        all_gather_inputs = [*chain.from_iterable(param_all_gather_inputs)]
        inp_split_sizes = [t.numel() for t in all_gather_inputs]
        # Rank r's shards are not contiguous in a parameter-major output
        all_gather_input = torch.cat(all_gather_inputs)
    all_gather_stream.wait_stream(all_gather_copy_in_stream)
    # Keep the version counter that autograd checks on the unsharded parameters
    preserved = () if all_gather_output.is_inference() else (all_gather_output,)
    with (
        device_handle.stream(all_gather_stream),
        torch.autograd._unsafe_preserve_version_counter(preserved),
    ):
        all_gather_work = all_gather_comm(
            output_tensor=all_gather_output,
            input_tensor=all_gather_input,
            group=group,
            async_op=async_op,
            input_split_sizes=inp_split_sizes,
        )
        all_gather_event = all_gather_stream.record_event()
    return AllGatherResult(
        all_gather_output=all_gather_output,
        all_gather_event=all_gather_event,
        all_gather_work=all_gather_work,
        param_all_gather_input_dtypes=[],
        param_all_gather_input_numels=[],
        all_gather_input_split_sizes=inp_split_sizes,
        all_gather_input=all_gather_input,
    )


@torch.no_grad()
def _get_param_all_gather_inputs(
    fsdp_params: list[FSDPParam],
) -> list[list[torch.Tensor]]:
    # Intentionally try to run a fast-path that bypasses abstractions for the
    # common FSDP case of bf16/fp32 mixed precision in order to use foreach
    # copy for lower CPU overhead and more efficient copying in eager
    def use_foreach_copy(fsdp_param: FSDPParam) -> bool:
        return (
            fsdp_param.param_dtype is not None
            and not fsdp_param.offload_to_cpu
            and not hasattr(fsdp_param._sharded_local_tensor, "fsdp_pre_all_gather")
            and not fsdp_param.needs_nonzero_dim_padding
        )

    param_all_gather_inputs: list[list[torch.Tensor]] = [[] for _ in fsdp_params]
    foreach_copy_indices: list[int] = []
    foreach_copy_inputs: list[torch.Tensor] = []
    foreach_copy_input_numels: list[int] = []

    # 1st pass: for foreach-copy parameters, get inputs and metadata for the
    # foreach copy, and for the others, actually get their all-gather inputs
    for i, fsdp_param in enumerate(fsdp_params):
        if use_foreach_copy(fsdp_param):
            foreach_copy_indices.append(i)
            all_gather_input = (
                fsdp_param._sharded_param_data
                if fsdp_param.sharded_state == ShardedState.SHARDED
                else cast(torch.Tensor, fsdp_param._sharded_post_forward_param_data)
            )
            foreach_copy_inputs.append(all_gather_input)
            foreach_copy_input_numels.append(all_gather_input.numel())
        else:
            param_all_gather_inputs[i] = fsdp_param.all_gather_inputs

    # 2nd pass: use foreach copy to compute the remaining all-gather inputs
    if foreach_copy_inputs:
        fsdp_param_0 = fsdp_params[foreach_copy_indices[0]]
        param_dtype, device = fsdp_param_0.param_dtype, fsdp_param_0.device
        flat_foreach_copy_input = torch.empty(
            (sum(foreach_copy_input_numels),), device=device, dtype=param_dtype
        )
        splits = torch.split(flat_foreach_copy_input, foreach_copy_input_numels)
        torch._foreach_copy_(splits, foreach_copy_inputs)
        for i, split in zip(foreach_copy_indices, splits):
            param_all_gather_inputs[i] = [split]

    return param_all_gather_inputs


# Note [All-gather output fn]
# fn(all_gather_output, outputs, split_sizes=..., outer_sizes=..., world_size=...)
# runs under no_grad on the current stream and copies the flat rank-major
# all_gather_output into outputs, flat buffers that FSDP allocates. Each rank's
# chunk has split_sizes[i] elements for outputs[i], and the ranks' chunks, viewed
# as (outer_sizes[i], -1), are concatenated along dim 1 of outputs[i] viewed the
# same way. Outputs with outer_sizes[i] == 1 may be larger and then fill only a
# prefix. Outputs of unevenly sharded Shard(i), i > 0, parameters without an
# all-gather extension are smaller: each of their rows takes the prefix that
# holds data, which skips the padding of the last nonempty rank's chunk and the
# chunks of the empty ranks after it.
# A uint8 all_gather_output has split_sizes in bytes, while outputs keep their
# dtypes. Of its arguments, fn may only write outputs, whose version counters
# FSDP preserves, and must keep none. FSDP skips it for a single rank or an
# empty all-gather.
def _default_all_gather_output_fn(
    all_gather_output: torch.Tensor,
    outputs: list[torch.Tensor],
    *,
    split_sizes: list[int],
    outer_sizes: list[int],
    world_size: int,
) -> None:
    """
    Copies all_gather_output into outputs in two steps. For example, with 4 ranks,
    A (5, 3) on Shard(0), B (2, 8) on Shard(1) and C (2, 5) on Shard(1) give
    split_sizes = [6, 4, 4] and outer_sizes = [1, 2, 2]. Row r of
    all_gather_output.view(4, -1) holds rank r's padded shards, written here as
    b17 for B[1, 7] and .. for padding:

                 A                         B                 C
        rank 0   a00 a01 a02 a10 a11 a12 | b00 b01 b10 b11 | c00 c01 c10 c11
        rank 1   a20 a21 a22 a30 a31 a32 | b02 b03 b12 b13 | c02 c03 c12 c13
        rank 2   a40 a41 a42 ..  ..  ..  | b04 b05 b14 b15 | c04 ..  c14 ..
        rank 3   ..  ..  ..  ..  ..  ..  | b06 b07 b16 b17 | ..  ..  ..  ..

    1. One split_with_sizes_copy writes each column block into a destination
       viewed as (world_size, split_size). A Shard(0) chunk is whole rows, so A's
       block goes straight into its output, where A is the prefix
       output[:15].view(5, 3). B's and C's rows interleave the ranks' chunks
       (outer_size > 1), so their blocks go into rank-major buffers.
    2. Each buffer, viewed as (rank, row, chunk), is copied into its output's
       rows: row j takes row j of every rank's chunk. C's output holds only its
       10 elements, so its rows skip the padding and the empty rank 3:

        B   b00 b01 b02 b03 b04 b05 b06 b07     C   c00 c01 c02 c03 c04
            b10 b11 b12 b13 b14 b15 b16 b17         c10 c11 c12 c13 c14
    """
    byte_views = all_gather_output.dtype == torch.uint8
    split_outputs: list[torch.Tensor] = []
    # (rank-major buffer, output, outer size, whether the output drops padding)
    reassembled: list[tuple[torch.Tensor, torch.Tensor, int, bool]] = []
    for output, split_size, outer_size in zip(outputs, split_sizes, outer_sizes):
        # In all_gather_output's elements, which are bytes for byte views
        gathered = world_size * split_size
        size = output.nbytes if byte_views else output.numel()
        dst = output
        if outer_size > 1 or size < gathered:
            numel = gathered // output.element_size() if byte_views else gathered
            dst = output.new_empty(numel)
            reassembled.append((dst, output, outer_size, size < gathered))
            size = gathered
        if byte_views and size == gathered:
            # View as bytes last: a view of a byte view keeps the byte view alive
            split_outputs.append(dst.view(world_size, -1).view(torch.uint8))
            continue
        if byte_views:
            dst = dst.view(torch.uint8)
        if size > gathered:  # a smaller payload fills a prefix
            dst = dst[:gathered]
        split_outputs.append(dst.view(world_size, split_size))
    torch.ops.fsdp.split_with_sizes_copy(
        all_gather_output.view(world_size, -1), split_sizes, dim=1, out=split_outputs
    )
    for buffer, output, outer_size, drops_padding in reassembled:
        chunks = buffer.view(world_size, outer_size, -1)
        rows = output.view(outer_size, -1)
        if not drops_padding:
            torch.cat(chunks.unbind(0), dim=1, out=rows)
        else:
            # torch.chunk gives full chunks, at most one short chunk, then empty ones,
            # so each row is num_full whole chunks and then the short chunk, if any
            chunk_size = chunks.size(2)
            num_full, short_size = divmod(rows.size(1), chunk_size)
            full_size = num_full * chunk_size
            rows[:, :full_size].view(outer_size, num_full, chunk_size).copy_(
                chunks[:num_full].transpose(0, 1)
            )
            if short_size:
                rows[:, full_size:].copy_(chunks[num_full, :, :short_size])


def _wait_all_gather(all_gather_result: AllGatherResult) -> None:
    all_gather_work = all_gather_result.all_gather_work
    device = all_gather_result.all_gather_output.device
    device_handle = _get_device_handle(device.type)
    if (all_gather_event := all_gather_result.all_gather_event) is not None:
        device_handle.current_stream().wait_event(all_gather_event)
    if isinstance(all_gather_work, dist.distributed_c10d.Work):  # async op
        all_gather_work.wait()


@torch.no_grad()
def foreach_all_gather_copy_out(
    all_gather_result: AllGatherResult,
    fsdp_params: list[FSDPParam],
    group: dist.ProcessGroup,
    *,
    all_gather_output_fn: Callable = _default_all_gather_output_fn,
) -> None:
    _wait_all_gather(all_gather_result)
    all_gather_output = all_gather_result.all_gather_output
    device, world_size = all_gather_output.device, group.size()
    outputs: list[torch.Tensor] = []
    outer_sizes: list[int] = []
    for fsdp_param, numels, dtypes in zip(
        fsdp_params,
        all_gather_result.param_all_gather_input_numels,
        all_gather_result.param_all_gather_input_dtypes,
    ):
        fsdp_param.init_all_gather_outputs(numels, dtypes, world_size, device)
        fsdp_param.alloc_all_gather_outputs()
        outputs.extend(fsdp_param.all_gather_outputs)
        for layout in fsdp_param.all_gather_output_layouts:
            outer_sizes.append(layout.outer_size)
    if all_gather_output.numel() == 0:
        return  # nothing was gathered
    non_inference_outputs = tuple([t for t in outputs if not t.is_inference()])
    # Views share their base's version counter
    with torch.autograd._unsafe_preserve_version_counter(non_inference_outputs):
        # See Note [All-gather output fn]
        all_gather_output_fn(
            all_gather_output,
            outputs,
            split_sizes=all_gather_result.all_gather_input_split_sizes,
            outer_sizes=outer_sizes,
            world_size=world_size,
        )


# Note [Reduce-scatter input fn]
# copy_in = fn(unsharded_grads, shard_dims=..., world_size=...) runs before FSDP
# allocates the reduce-scatter input and may replace entries of unsharded_grads.
# copy_in(reduce_scatter_input) then fills that flat buffer so that, viewed as
# (world_size, -1), row r holds each gradient's padded shard r in order, cast to the
# buffer's dtype. Both run under no_grad on the current stream, also for a single
# rank; FSDP frees copy_in and the gradients afterward, so keep neither.
def _default_reduce_scatter_input_fn(
    unsharded_grads: list[torch.Tensor],
    *,
    shard_dims: list[int],
    world_size: int,
) -> Callable[[torch.Tensor], None]:
    """Reorder gradients sharded on a nonzero dim by rank, zero-padding that dim
    to the padded sharded size, and return their copy-in."""
    if world_size > 1:
        # The copy-in gives rank r the r-th of world_size chunks along dim 0. For
        # Shard(0) that is already its shard, so stack the other gradients' rank
        # chunks along dim 0.
        for i, shard_dim in enumerate(shard_dims):
            if shard_dim != 0:
                grad = unsharded_grads[i]
                if grad.shape[shard_dim] % world_size == 0:
                    grad = torch.cat(torch.chunk(grad, world_size, shard_dim), dim=0)
                else:
                    grad = _pad_and_reorder_by_rank(grad, shard_dim, world_size)
                unsharded_grads[i] = grad
    return lambda out: foreach_reduce_scatter_copy_in(unsharded_grads, out, world_size)


def _pad_and_reorder_by_rank(
    grad: torch.Tensor, shard_dim: int, world_size: int
) -> torch.Tensor:
    """
    Returns grad's chunks on shard_dim, each zero-padded to the first chunk's
    size and stacked along dim 0, in one pass over grad. For example, a (2, 5)
    gradient on Shard(1) over 4 ranks gives the ranks 2, 2, 1 and 0 columns:

        grad                    shards (4, 2, 2), returned as (8, 2)
        g00 g01 g02 g03 g04     rank 0    rank 1    rank 2    rank 3
        g10 g11 g12 g13 g14     g00 g01   g02 g03   g04 0     0 0
                                g10 g11   g12 g13   g14 0     0 0
    """
    size = grad.shape[shard_dim]
    chunk_size = math.ceil(size / world_size)
    # Full chunks come first, then at most one short chunk, then empty ones
    num_full, short_size = divmod(size, chunk_size)
    shard_shape = (*grad.shape[:shard_dim], chunk_size, *grad.shape[shard_dim + 1 :])
    shards = grad.new_zeros(world_size, *shard_shape)
    # One copy moves the full chunks to a leading rank dim, a second the short chunk
    full = grad.narrow(shard_dim, 0, num_full * chunk_size)
    full = full.unflatten(shard_dim, (num_full, chunk_size)).movedim(shard_dim, 0)
    shards[:num_full].copy_(full)
    if short_size:
        short_chunk = grad.narrow(shard_dim, num_full * chunk_size, short_size)
        shards[num_full].narrow(shard_dim, 0, short_size).copy_(short_chunk)
    return shards.flatten(0, 1)


@torch.no_grad()
def foreach_reduce(
    fsdp_params: list[FSDPParam],
    unsharded_grads: list[torch.Tensor],
    reduce_scatter_group: dist.ProcessGroup,
    reduce_scatter_stream: torch.Stream,
    reduce_scatter_comm: ReduceScatter,
    reduce_dtype: torch.dtype,
    device: torch.device,
    gradient_divide_factor: float | None,
    all_reduce_group: dist.ProcessGroup | None,  # HSDP or replication
    all_reduce_stream: torch.Stream,
    all_reduce_grads: bool,
    # Gradients awaiting all-reduce (HSDP or replication)
    partial_reduce_output: torch.Tensor | None,
    all_reduce_hook: Callable[[torch.Tensor], None] | None,
    force_sum_reduction_for_comms: bool = False,
    *,
    prepare_reduce_scatter_inputs: Callable = _default_reduce_scatter_input_fn,
    all_reduce_comm: AllReduce = DefaultAllReduce(),
    reduce_buffers_in_current_stream: bool = False,
    grads_maybe_on_current_stream: bool = False,
) -> tuple[
    torch.Tensor | list[torch.Tensor],
    torch.Event,
    torch.Stream,
    torch.Event,
    torch.Tensor | list[torch.Tensor] | None,
    torch.Event | None,
    torch.Tensor | None,
    torch.Stream | None,
]:
    """
    ``unsharded_grads`` owns the references to the gradients computed by
    autograd, so clearing the list frees the gradients. The first return value
    holds the buffers that the reduce-scatter state keeps alive until its
    event: the reduce-scatter input,
    ``[reduce_scatter_input, reduce_output, *sharded_grads, *held_grads]``, or,
    without an all-reduce input, ``[reduce_scatter_input, *held_grads]``. A
    single-rank group with no all-reduce, no all-reduce hook, the default
    reduce-scatter input fn, and no CPU offload skips the reduce-scatter
    buffers. It returns a list of the reduce-dtype copies, the casts on the
    current stream, and the held gradients instead. The all-reduce input, if
    any, is the reduce output, ``[reduce_output, *sharded_grads]``, or
    ``[reduce_output, *held_grads]``. The last value, used only with an
    all-reduce input, is the current stream with the option or with held
    gradients, else None. ``grads_maybe_on_current_stream`` says whether this
    or an earlier reduction of the group used the option, so that a sharded
    gradient may be flagged. Without it, no gradient is held or flagged.
    See Note [Reduce buffers on the current stream].
    """

    (predivide_factor, postdivide_factor, reduce_scatter_op, all_reduce_op) = (
        _get_gradient_divide_factors(
            reduce_scatter_group,
            all_reduce_group,
            reduce_dtype,
            device.type,
            gradient_divide_factor,
            force_sum_reduction_for_comms,
        )
    )

    if reduce_scatter_group is None:
        world_size = 1
    else:
        world_size = reduce_scatter_group.size()
    # A singleton group runs no collective to fold the division into, so it
    # applies only the factor that pre/post division does not already cover
    divide_in_op = (
        gradient_divide_factor
        if predivide_factor is None and postdivide_factor is None
        else None
    )
    # Only the option reads has_grad_hooks, so skip the per-parameter scan
    # without it
    has_grad_hooks = reduce_buffers_in_current_stream and any(
        getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", None)
        for fsdp_param in fsdp_params
    )
    if (
        world_size == 1
        and all_reduce_group is None
        and all_reduce_hook is None
        # TODO: Remove this special case for the default input fn. It leaks the
        # input fn abstraction into foreach_reduce.
        and prepare_reduce_scatter_inputs is _default_reduce_scatter_input_fn
        and not any(fsdp_param.offload_to_cpu for fsdp_param in fsdp_params)
    ):
        div_factors = [
            factor
            for factor in (predivide_factor, divide_in_op, postdivide_factor)
            if factor is not None and factor != 1
        ]
        return _reduce_single_rank(
            fsdp_params,
            unsharded_grads,
            reduce_scatter_stream,
            reduce_dtype,
            device,
            div_factors,
            reduce_buffers_in_current_stream and not has_grad_hooks,
            grads_maybe_on_current_stream,
        )
    device_handle = _get_device_handle(device.type)
    current_stream = device_handle.current_stream()

    shard_dims = [p.fsdp_placement.dim for p in fsdp_params]
    padded_sharded_numels = [p.padded_sharded_param_size.numel() for p in fsdp_params]
    # See Note [Reduce-scatter input fn]
    copy_in = prepare_reduce_scatter_inputs(
        unsharded_grads, shard_dims=shard_dims, world_size=world_size
    )
    reduce_scatter_output_numel = sum(padded_sharded_numels)
    # A singleton group runs no reduce-scatter, so FSDP owns the packed buffer
    # instead of the comm, whose allocator may return a persistent buffer.
    skip_reduce_scatter = world_size == 1
    if skip_reduce_scatter:
        reduce_scatter_input = torch.empty(
            reduce_scatter_output_numel, dtype=reduce_dtype, device=device
        )
    else:
        reduce_scatter_input = reduce_scatter_comm.allocate(
            (reduce_scatter_output_numel * world_size,),
            dtype=reduce_dtype,
            device=device,
        )

    copy_in(reduce_scatter_input)
    # Only after the copy-in finishes can we free the gradients, including any
    # that copy_in holds
    del copy_in
    unsharded_grads.clear()
    # Note [Reduce buffers on the current stream]: the caching allocator reuses a
    # block only on the stream that allocated it. With
    # reduce_buffers_in_current_stream, the reduce output and the cast and
    # padding copies go on the current stream, where they can reuse blocks it
    # freed, e.g. activations, when a state holds them until the current stream
    # waits on the post-reduce event:
    # - Without an all-reduce or an all-reduce hook, the ReduceScatterState
    #   holds them all. It is released at the next group's post_backward.
    # - With an all-reduce or an all-reduce hook, and no partial reduce, the
    #   AllReduceState holds the reduce output, as on the comm streams. It also
    #   holds the copies when they become the gradients (all grads None),
    #   since holding a temporary until the group's next post_backward costs
    #   memory.
    # - Post-accumulate-grad hooks (e.g. optimizer in backward) may free the
    #   gradients, so all buffers stay on the comm streams. Holding the
    #   buffers would keep freed gradients allocated: the ReduceScatterState
    #   until the next group's post_backward, which would wait behind the
    #   hooks, and the AllReduceState until the end of backward.
    # - A hook registered later can still free an existing sharded gradient
    #   that the option allocated on the current stream in an earlier
    #   backward, while the post-reduce stream still adds into it. An
    #   AllReduceState, if any, holds these gradients. Otherwise the
    #   ReduceScatterState holds them and its event becomes the post-reduce
    #   event.
    # An AllReduceState with the option or with these gradients is released
    # only after the current stream waits on the post-reduce event.
    # FSDPParam.sharded_grad_on_current_stream marks only the gradients that
    # the option allocated, not those that view the single-rank packed input
    # or reduce-dtype copies. So with the option off and no such gradients,
    # no state holds the existing gradients and no AllReduceState release
    # waits.
    # Copies into current-stream buffers rely on nothing being queued on the
    # current stream after reduce_scatter_stream.wait_stream(current_stream).
    # CPU offload keeps all of them on the comm streams.
    on_current_stream = (
        reduce_buffers_in_current_stream
        and not has_grad_hooks
        and not any(fsdp_param.offload_to_cpu for fsdp_param in fsdp_params)
    )
    held_by_reduce_scatter_state = (
        on_current_stream and all_reduce_group is None and all_reduce_hook is None
    )
    # A partial reduce returns before the all-reduce and holds no state
    partial_reduce = all_reduce_group is not None and not all_reduce_grads
    held_by_all_reduce_state = (
        on_current_stream
        and not partial_reduce
        and (all_reduce_group is not None or all_reduce_hook is not None)
    )
    copies_on_current_stream = held_by_reduce_scatter_state or (
        held_by_all_reduce_state
        and all(fsdp_param.sharded_param.grad is None for fsdp_param in fsdp_params)
    )

    def allocate_reduce_output() -> torch.Tensor:
        if skip_reduce_scatter:
            # HSDP/replicate keeps a separate output, since its all-reduce and
            # partial accumulation outlive the input
            return torch.empty_like(reduce_scatter_input)
        return reduce_scatter_comm.allocate(
            (reduce_scatter_output_numel,), dtype=reduce_dtype, device=device
        )

    reduce_output = None
    if skip_reduce_scatter and all_reduce_group is None:
        # The packed input already is the reduction output
        reduce_output = reduce_scatter_input
    elif held_by_reduce_scatter_state or held_by_all_reduce_state:
        # Allocate before the wait below, so the comm streams write the block
        # only after its last use on the current stream
        reduce_output = allocate_reduce_output()
    # Whether the option allocated the reduce output; the packed input is not
    option_allocated_reduce_output = (
        reduce_output is not None and reduce_output is not reduce_scatter_input
    )
    reduce_scatter_stream.wait_stream(current_stream)
    all_reduce_input = None
    all_reduce_event = None

    with device_handle.stream(reduce_scatter_stream):
        _div_if_needed(reduce_scatter_input, predivide_factor)
        if reduce_output is None:
            # Allocate after the wait, which also joins this stream to a graph
            # capture on the current stream
            reduce_output = allocate_reduce_output()
        if skip_reduce_scatter:
            if reduce_output is not reduce_scatter_input:
                reduce_output.copy_(reduce_scatter_input)
            _div_if_needed(reduce_output, divide_in_op)
        else:
            reduce_scatter_comm(
                output_tensor=reduce_output,
                input_tensor=reduce_scatter_input,
                group=reduce_scatter_group,
                op=reduce_scatter_op,
            )
        reduce_scatter_event = reduce_scatter_stream.record_event()
        post_reduce_stream = reduce_scatter_stream
        if all_reduce_group is not None:  # HSDP or DDP/replicate
            # Accumulations must run in the reduce-scatter stream
            if not all_reduce_grads:
                if partial_reduce_output is not None:
                    partial_reduce_output += reduce_output
                else:
                    partial_reduce_output = reduce_output
                return (
                    reduce_scatter_input,
                    reduce_scatter_event,
                    post_reduce_stream,
                    post_reduce_stream.record_event(),
                    all_reduce_input,
                    all_reduce_event,
                    partial_reduce_output,
                    None,
                )
            if partial_reduce_output is not None:
                reduce_output += partial_reduce_output
            post_reduce_stream = all_reduce_stream
            if world_size >= 1:
                all_reduce_stream.wait_stream(reduce_scatter_stream)
            else:
                all_reduce_stream.wait_stream(current_stream)
            with device_handle.stream(all_reduce_stream):
                all_reduce_comm(
                    tensor=reduce_output, group=all_reduce_group, op=all_reduce_op
                )
                # Keep refs to the reduce-dtype AR buffer + completion
                # event so FSDPParamGroup._all_reduce_state can hold them
                # across layers. This keeps the buffer off the caching
                # allocator's free list; otherwise the next layer's
                # reduce-scatter can reuse the same physical block while
                # this layer's AR is still in flight, causing cross-layer
                # gradient aliasing under slow AR. See PR #140044,
                # regression test PR #180900.
                all_reduce_input = reduce_output
                all_reduce_event = all_reduce_stream.record_event()
    # -- END: ops in reduce_scatter stream

    if all_reduce_hook is not None:
        # Execute user-specified all reduce hook.
        # If native HSDP is used, this is executed after the HSDP all reduce.
        # If 1-d FSDP is used, this is executed post reduce-scatter.
        post_reduce_stream = all_reduce_stream
        all_reduce_stream.wait_stream(reduce_scatter_stream)
        with device_handle.stream(all_reduce_stream):
            all_reduce_hook(reduce_output)
            if copies_on_current_stream:
                # The copy buffers below come from the current stream's pool
                # and this stream writes them. Wait for any current-stream
                # work that the hook queued on those blocks.
                all_reduce_stream.wait_stream(current_stream)
            # The hook and the post-reduce ops below read the RS output off
            # the RS stream. Without native HSDP nothing else holds it, so
            # hold it the same way as the HSDP AR buffer (see AllReduceState).
            all_reduce_input = reduce_output
            all_reduce_event = all_reduce_stream.record_event()
    # -- END: ops post reduce_scatter

    runs, copy_uncast = _sharded_grad_runs(
        fsdp_params, padded_sharded_numels, reduce_dtype
    )
    # Allocate the copies that the option puts on the current stream here,
    # before entering the post-reduce stream, so they come from the current
    # stream's pool. See Note [Reduce buffers on the current stream].
    copy_buffers = (
        _allocate_sharded_grad_copies(runs, copy_uncast, reduce_dtype, device)
        if copies_on_current_stream
        else None
    )
    with device_handle.stream(post_reduce_stream):
        _div_if_needed(reduce_output, postdivide_factor)
        # Casting may rebind to a new tensor. Do NOT rely on this rebind to manage
        # the old reduce-dtype buffer's lifetime: the rebind orders the
        # cast before the free-event on AR stream, but the freed block
        # lands on the caching allocator's free list and the next layer's
        # RS on RS stream can reuse it without waiting for this layer's
        # AR to finish. The reduce-dtype buffer is held across layers by
        # FSDPParamGroup._all_reduce_state (captured above) to prevent
        # this. See PR #140044, regression test PR #180900.
        # reduce_output backs the sharded gradients (via the views below):
        # produced on the reduce-scatter / all-reduce stream but consumed on the
        # caller's stream. The op is a no-op by default; a backend whose free is
        # a device op that releases the memory registers an impl that records
        # the consumer stream, so the free is ordered behind that read.
        record_grad_output_stream(reduce_output, current_stream)
        sharded_grads = _cast_and_view_sharded_grads(
            reduce_output, runs, copy_uncast, current_stream, copy_buffers
        )

        # Accumulate the reduced gradients in each parameter's sharded dtype.
        # A gradient that does not view the reduce output is a cast or padding
        # copy, allocated on the current stream only if copies_on_current_stream.
        # Fake tensors, e.g. under FSDPMemTracker, have no data_ptr.
        reduce_output_data_ptr = (
            reduce_output.untyped_storage().data_ptr()
            if grads_maybe_on_current_stream
            and option_allocated_reduce_output != copies_on_current_stream
            and type(reduce_output) is torch.Tensor
            else None
        )
        held_grads: list[torch.Tensor] = []
        for fsdp_param, new_sharded_grad in zip(fsdp_params, sharded_grads):
            to_accumulate_grad = fsdp_param.sharded_param.grad is not None
            if fsdp_param.offload_to_cpu:
                # Only overlap the D2H copy (copying to pinned memory) when no
                # in-backward CPU consumer of the grad exists. Two such
                # consumers suppress the overlap:
                #   - Accumulating grads: the CPU add kernel depends on the
                #     copy result and we cannot run the add as a callback.
                #   - Post-accumulate-grad hooks: user code (e.g.
                #     optimizer-in-backward) reads ``param.grad`` on CPU
                #     synchronously. With ``non_blocking=True`` the hook would
                #     observe in-flight pinned memory — silently wrong
                #     optimizer updates.
                has_post_acc_grad_hook = bool(
                    getattr(
                        fsdp_param.sharded_param,
                        "_post_accumulate_grad_hooks",
                        None,
                    )
                )
                non_blocking = (
                    fsdp_param.pin_memory
                    and not to_accumulate_grad
                    and not has_post_acc_grad_hook
                )
                # Since the GPU sharded gradient is allocated in the RS stream
                # (or a reused input is kept alive past the copy), we can free
                # it here by not keeping a ref without waiting for the D2H copy
                # since future RS-stream ops run after the copy
                new_sharded_grad = new_sharded_grad.to(
                    torch.device("cpu"), non_blocking=non_blocking
                )
                if non_blocking:
                    # Record an event on which to block the CPU thread to
                    # ensure that the D2H copy finishes before the optimizer
                    fsdp_param.grad_offload_event = post_reduce_stream.record_event()
            if to_accumulate_grad:
                if fsdp_param.sharded_grad_on_current_stream:
                    # A hook of this or a later group can free a gradient that
                    # the option put on the current stream while the
                    # post-reduce stream still adds into it, so a returned
                    # state holds it, even if the option is unset now
                    held_grads.append(
                        cast(DTensor, fsdp_param.sharded_param.grad)._local_tensor
                    )
            elif grads_maybe_on_current_stream:
                views_reduce_output = (
                    reduce_output_data_ptr is not None
                    and new_sharded_grad.untyped_storage().data_ptr()
                    == reduce_output_data_ptr
                )
                fsdp_param.sharded_grad_on_current_stream = (
                    not fsdp_param.offload_to_cpu
                    and (
                        option_allocated_reduce_output
                        if views_reduce_output
                        else copies_on_current_stream
                    )
                )
            _accumulate_sharded_grad(fsdp_param, new_sharded_grad)
        post_reduce_event = post_reduce_stream.record_event()
    # The RS output is used in the default stream (for optimizer); when the
    # sharded gradients view it, they hold refs through the end of backward, so
    # its memory is not reused for later RSs. A reused input is instead
    # allocated in the current stream and read by the post-reduce ops
    # above, so keep it alive until they finish. With all_reduce_input set, its
    # AllReduceState is only released after waiting on the post-reduce event.
    # See Note [Reduce buffers on the current stream].
    held_buffers: torch.Tensor | list[torch.Tensor] = reduce_scatter_input
    if held_by_reduce_scatter_state:
        held_buffers = [
            reduce_scatter_input,
            reduce_output,
            *sharded_grads,
            *held_grads,
        ]
        reduce_scatter_event = post_reduce_event
    elif held_grads and all_reduce_input is None:
        held_buffers = [reduce_scatter_input, *held_grads]
        reduce_scatter_event = post_reduce_event
    elif reduce_output is reduce_scatter_input and all_reduce_input is None:
        reduce_scatter_event = post_reduce_event
    if held_by_all_reduce_state and copies_on_current_stream:
        all_reduce_input = [reduce_output, *sharded_grads]
    elif all_reduce_input is not None and held_grads:
        all_reduce_input = [reduce_output, *held_grads]
    return (
        held_buffers,
        reduce_scatter_event,
        post_reduce_stream,
        post_reduce_event,
        all_reduce_input,
        all_reduce_event,
        None,
        current_stream if held_by_all_reduce_state or held_grads else None,
    )


def _reduce_single_rank(
    fsdp_params: list[FSDPParam],
    unsharded_grads: list[torch.Tensor],
    reduce_scatter_stream: torch.Stream,
    reduce_dtype: torch.dtype,
    device: torch.device,
    div_factors: list[float],
    casts_on_current_stream: bool,
    grads_maybe_on_current_stream: bool,
) -> tuple[
    list[torch.Tensor], torch.Event, torch.Stream, torch.Event, None, None, None, None
]:
    """
    Accumulates the gradients of a single-rank group into the sharded gradients
    without the reduce-scatter buffers. Each gradient takes the casts and
    divisions of the buffered path, so the results match it bitwise. Returns the
    reduce-dtype copies of the gradients, which the reduce-scatter stream reads,
    and with ``casts_on_current_stream`` the casts, in place of the
    reduce-scatter input. They also include the existing sharded gradients
    that the option put on the current stream, as in foreach_reduce.
    """
    device_handle = _get_device_handle(device.type)
    current_stream = device_handle.current_stream()
    # Like the copy-in of the buffered path, this copy runs on the current
    # stream, so the gradients are freed here
    reduce_grads = [
        grad.to(reduce_dtype, copy=True, memory_format=torch.contiguous_format)
        for grad in unsharded_grads
    ]
    unsharded_grads.clear()
    # See Note [Reduce buffers on the current stream]: with
    # casts_on_current_stream, the casts are allocated before the wait below
    # and the returned state holds them
    held_buffers = list(reduce_grads)
    casts: list[torch.Tensor | None] = [None] * len(fsdp_params)
    if casts_on_current_stream:
        casts = [
            None
            if fsdp_param.sharded_grad_dtype in (None, reduce_dtype)
            else torch.empty(
                fsdp_param.sharded_size,
                dtype=fsdp_param.sharded_grad_dtype,
                device=device,
            )
            for fsdp_param in fsdp_params
        ]
        held_buffers.extend(buffer for buffer in casts if buffer is not None)
    reduce_scatter_stream.wait_stream(current_stream)
    with device_handle.stream(reduce_scatter_stream):
        for fsdp_param, reduce_grad, cast_buffer in zip(
            fsdp_params, reduce_grads, casts
        ):
            # With one rank, the sharded size is the gradient size except for
            # zero-numel gradients: a (3, 0) gradient on Shard(0) has sharded
            # size (0, 0)
            reduce_grad = reduce_grad.view(fsdp_param.sharded_size)
            for factor in div_factors:
                reduce_grad.div_(factor)
            if cast_buffer is not None:
                new_sharded_grad = cast_buffer.copy_(reduce_grad)
            else:
                new_sharded_grad = _to_dtype_if_needed(
                    reduce_grad, fsdp_param.sharded_grad_dtype
                )
            sharded_grad = fsdp_param.sharded_param.grad
            if sharded_grad is None and new_sharded_grad is not reduce_grad:
                # Written in the reduce-scatter stream and used in the current one
                record_grad_output_stream(new_sharded_grad, current_stream)
            if sharded_grad is not None:
                if fsdp_param.sharded_grad_on_current_stream:
                    held_buffers.append(cast(DTensor, sharded_grad)._local_tensor)
            elif grads_maybe_on_current_stream:
                # Flag only the casts that the option allocated. The
                # reduce-dtype copies are on the current stream with or
                # without the option.
                fsdp_param.sharded_grad_on_current_stream = cast_buffer is not None
            _accumulate_sharded_grad(fsdp_param, new_sharded_grad)
        # The copies can be the sharded gradients, which the hooks may read on
        # this stream, so keep them alive until the hooks finish
        post_reduce_event = reduce_scatter_stream.record_event()
    return (
        held_buffers,
        post_reduce_event,
        reduce_scatter_stream,
        post_reduce_event,
        None,
        None,
        None,
        None,
    )


def _accumulate_sharded_grad(fsdp_param: FSDPParam, grad: torch.Tensor) -> None:
    """Adds ``grad`` to the sharded gradient, or sets it, and then runs the
    post-accumulate-grad hooks."""
    sharded_param = fsdp_param.sharded_param
    if sharded_param.grad is not None:
        if not isinstance(sharded_param.grad, DTensor):
            raise AssertionError(
                f"Expected fsdp_param.sharded_param.grad to be DTensor, got {type(sharded_param.grad)}"
            )
        sharded_param.grad._local_tensor += grad
    else:
        sharded_param.grad = fsdp_param.to_sharded_dtensor(grad)
    for hook in (
        getattr(sharded_param, "_post_accumulate_grad_hooks", {}) or {}
    ).values():
        hook(sharded_param)


def _sharded_grad_runs(
    fsdp_params: list[FSDPParam],
    padded_sharded_numels: Sequence[int],
    reduce_dtype: torch.dtype,
) -> tuple[list[tuple[torch.dtype | None, list[tuple[FSDPParam, int]]]], bool]:
    """Groups consecutive parameters with the same sharded gradient dtype into
    runs. Also returns whether to copy the uncast runs."""
    runs = [
        (grad_dtype, list(group))
        for grad_dtype, group in groupby(
            zip(fsdp_params, padded_sharded_numels),
            key=lambda param_and_numel: param_and_numel[0].sharded_grad_dtype,
        )
    ]
    cast_numel = sum(
        sum(numel for _, numel in param_group)
        for grad_dtype, param_group in runs
        if grad_dtype is not None and grad_dtype != reduce_dtype
    )
    # Views of an uncast run keep all of reduce_output alive, including the
    # regions of runs cast into their own buffers, so copy the uncast runs when
    # those regions are larger.
    copy_uncast = cast_numel > sum(padded_sharded_numels) - cast_numel
    return runs, copy_uncast


def _allocate_sharded_grad_copies(
    runs: list[tuple[torch.dtype | None, list[tuple[FSDPParam, int]]]],
    copy_uncast: bool,
    reduce_dtype: torch.dtype,
    device: torch.device,
) -> tuple[list[torch.Tensor | None], list[torch.Tensor]]:
    """Allocates the cast and padding copies of _cast_and_view_sharded_grads on
    the current stream, in the same order. Returns a buffer or None per run and
    a buffer per padded gradient. When every gradient of a run is copied out
    for padding, no state holds the run's buffer while the copies may still
    read it, so the run gets None and its buffer stays on the post-reduce
    stream."""
    run_buffers: list[torch.Tensor | None] = []
    padding_buffers: list[torch.Tensor] = []
    for grad_dtype, param_group in runs:
        dtype = grad_dtype or reduce_dtype
        copy_run = (dtype != reduce_dtype or copy_uncast) and not all(
            p.needs_nonzero_dim_padding for p, _ in param_group
        )
        run_buffers.append(
            torch.empty(
                sum(numel for _, numel in param_group), dtype=dtype, device=device
            )
            if copy_run
            else None
        )
        padding_buffers.extend(
            torch.empty(p.sharded_size, dtype=dtype, device=device)
            for p, _ in param_group
            if p.needs_nonzero_dim_padding
        )
    return run_buffers, padding_buffers


def _cast_and_view_sharded_grads(
    reduce_output: torch.Tensor,
    runs: list[tuple[torch.dtype | None, list[tuple[FSDPParam, int]]]],
    copy_uncast: bool,
    consumer_stream: torch.Stream,
    copy_buffers: tuple[list[torch.Tensor | None], list[torch.Tensor]] | None,
) -> list[torch.Tensor]:
    # Inputs follow the sharded gradient dtype order cached at lazy init.
    # Each contiguous region needs at most one flat cast/allocation after
    # RS/AR; parameter gradients become views. Reduction uses one dtype.
    # A fused heterogeneous cast kernel could combine per-dtype launches
    # and fuse accumulation to avoid temporary buffers while preserving
    # cast-before-add rounding. With ``copy_buffers`` from
    # _allocate_sharded_grad_copies, the copies go into those buffers.
    # Otherwise they are allocated here, on the post-reduce stream.
    sharded_grads: list[torch.Tensor] = []
    reduce_output_numel = reduce_output.numel()
    run_buffers, padding_buffers = copy_buffers or ([None] * len(runs), [])
    next_padding_buffer = iter(padding_buffers).__next__
    flat_grad_offset = 0  # [0, reduce_output_numel - 1]
    for (grad_dtype, param_group), run_buffer in zip(runs, run_buffers):
        group_numel = sum(numel for _, numel in param_group)
        group_output = reduce_output
        if group_numel != reduce_output_numel:
            group_output = group_output.narrow(0, flat_grad_offset, group_numel)
        if run_buffer is not None:
            new_output = run_buffer.copy_(group_output)
        else:
            new_output = _to_dtype_if_needed(group_output, grad_dtype)
            if new_output is group_output and copy_uncast:
                new_output = group_output.clone()
        if new_output is not group_output:
            # These sharded gradients alias the new buffer instead
            record_grad_output_stream(new_output, consumer_stream)
        group_output = new_output
        group_offset = group_output.storage_offset()
        for fsdp_param, padded_sharded_numel in param_group:
            if fsdp_param.needs_nonzero_dim_padding:
                # The shard arrives padded on its shard dim, like the all-gather
                # input: rank 2 of a (2, 5) gradient on Shard(1) over 4 ranks gets
                # [[g04, 0], [g14, 0]]. The padded strides view its data,
                # [[g04], [g14]], which is copied into a compact gradient. Not
                # with contiguous(): it would return rank 3's empty view as is,
                # whose padded strides fused optimizers reject.
                padded_stride = make_contiguous_strides_for(
                    fsdp_param.padded_sharded_param_size
                )
                padded_grad = torch.as_strided(
                    group_output,
                    size=fsdp_param.sharded_size,
                    stride=padded_stride,
                    storage_offset=group_offset,
                )
                if copy_buffers is not None:
                    grad = next_padding_buffer().copy_(padded_grad)
                else:
                    grad = padded_grad.clone(memory_format=torch.contiguous_format)
                record_grad_output_stream(grad, consumer_stream)
            else:
                grad = torch.as_strided(
                    group_output,
                    size=fsdp_param.sharded_size,
                    stride=fsdp_param.contiguous_sharded_stride,
                    storage_offset=group_offset,
                )
            sharded_grads.append(grad)
            group_offset += padded_sharded_numel
        flat_grad_offset += group_numel
    return sharded_grads


def foreach_reduce_scatter_copy_in(
    unsharded_grads: list[torch.Tensor],
    reduce_scatter_input: torch.Tensor,
    world_size: int,
) -> None:
    reduce_scatter_input = reduce_scatter_input.view(world_size, -1)
    # With reduce_dtype set, gradients share it. Otherwise each follows its
    # parameter's grad_dtype policy (default: the parameter's dtype), so a group
    # can mix dtypes, e.g. bf16 weights with fp32 norms. Uniform groups run the
    # same _chunk_cat kernels as fsdp.chunk_cat, at the same cost. On CUDA, mixed
    # bf16/fp32 and fp16/fp32 groups run that kernel once per input dtype, casting
    # during the copy-in; other mixes cast each gradient first.
    torch.ops.fsdp.chunk_cat_mixed_dtype(
        unsharded_grads, dim=0, num_chunks=world_size, out=reduce_scatter_input
    )


def _get_all_gather_input_metadatas(
    param_all_gather_inputs: list[list[torch.Tensor]],
) -> tuple[list[list[torch.dtype]], list[list[int]], torch.dtype]:
    param_all_gather_input_dtypes: list[list[torch.dtype]] = []
    param_all_gather_input_numels: list[list[int]] = []
    all_gather_dtype = param_all_gather_inputs[0][0].dtype
    for all_gather_inputs in param_all_gather_inputs:
        input_dtypes: list[torch.dtype] = []
        input_numels: list[int] = []
        for all_gather_input in all_gather_inputs:
            if all_gather_input.dtype != all_gather_dtype:
                all_gather_dtype = torch.uint8
            input_dtypes.append(all_gather_input.dtype)
            input_numels.append(all_gather_input.numel())
        param_all_gather_input_dtypes.append(input_dtypes)
        param_all_gather_input_numels.append(input_numels)
    return (
        param_all_gather_input_dtypes,
        param_all_gather_input_numels,
        all_gather_dtype,
    )


def _get_gradient_divide_factors(
    reduce_scatter_group: dist.ProcessGroup | None,
    all_reduce_group: dist.ProcessGroup | None,
    reduce_dtype: torch.dtype,
    device_type: str = "",
    factor: float | None = None,
    force_sum_reduction_for_comms: bool = False,
) -> tuple[
    float | None,
    float | None,
    dist.ReduceOp | dist.ReduceOp.RedOpType,
    dist.ReduceOp | dist.ReduceOp.RedOpType,
]:
    # MTIA appears to only support SUM reduction, hence we force it implicitly
    if device_type == "mtia":
        force_sum_reduction_for_comms = True

    # For fp32/bf16, we do not need to worry about overflow/underflow, so we
    # use NCCL's built-in division to avoid separate div kernels
    overflow_risk = reduce_dtype not in (torch.float32, torch.bfloat16)
    if reduce_scatter_group is not None:
        data_parallel_size = reduce_scatter_group.size()
    else:
        data_parallel_size = 1

    if all_reduce_group is not None:
        data_parallel_size *= all_reduce_group.size()

    if not overflow_risk and not force_sum_reduction_for_comms:
        if factor is None:
            # Warning: NCCL ReduceOp.AVG may produce incorrect results with
            # world size 1.
            if data_parallel_size == 1:
                return None, None, ReduceOp.SUM, ReduceOp.SUM
            return None, None, ReduceOp.AVG, ReduceOp.AVG
        if reduce_scatter_group is not None and factor == reduce_scatter_group.size():
            reduce_scatter_op = ReduceOp.AVG
        else:
            reduce_scatter_op = ReduceOp.PREMUL_SUM(1 / factor)
        return None, None, reduce_scatter_op, ReduceOp.SUM

    if factor is None:
        factor = float(data_parallel_size)
    pre_factor: float | None
    if overflow_risk:
        # Since fp16 has smaller dynamic range than fp32/bf16, we want to avoid
        # overflow/underflow. For N data parallel workers, each worker computes
        # g_i, and they collectively reduce (g_1 + ... + g_N) / N. To avoid
        # overflow/underflow, we divide by ~sqrt(N) before/after the reduction.
        pre_factor = 1
        while factor % pre_factor == 0 and factor / pre_factor > pre_factor:
            pre_factor *= 2
        post_factor = factor / pre_factor
    else:
        # Prefer post-multiplying as it operates on less data and is thus faster
        pre_factor, post_factor = None, factor

    return pre_factor, post_factor, ReduceOp.SUM, ReduceOp.SUM


def _div_if_needed(tensor: torch.Tensor, div_factor: float | None) -> None:
    if div_factor is not None and div_factor != 1:
        tensor.div_(div_factor)
