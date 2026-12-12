# mypy: allow-untyped-defs
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import torch
import torch.distributed as dist
import torch.nn as nn


_ReduceOp = dist.ReduceOp | dist.ReduceOp.RedOpType


@dataclass(frozen=True)
class MixedPrecisionPolicy:
    r"""
    This configures FSDP's mixed precision. Unlike autocast, parameter casting
    happens when parameters are all-gathered, while optional input and output
    casting happens at module boundaries. This means low-precision activations
    are saved for backward and high-to-low-precision casts are incurred only at
    those boundaries.

    FSDP works well with module-level mixed precision since it keeps the
    high-precision sharded parameters in memory anyway. In other words, FSDP
    does not require any extra memory to keep a high-precision copy of the
    parameters for the optimizer step.

    .. warning::
        ``param_dtype_override_fn`` must return the same result for each logical parameter
        on every rank. Rank-dependent results may cause ranks to build incompatible
        collective buffers, which can fail or hang.

    Attributes:
        param_dtype (Optional[torch.dtype]): This specifies the default dtype
            for the unsharded parameters and hence the dtype for
            forward/backward computation and the parameter all-gather. Forward
            input casting also uses this dtype. If this is ``None``, then the
            unsharded parameters use their original dtype. The optimizer step
            uses the sharded parameters in the original dtype. (Default:
            ``None``)
        reduce_dtype (Optional[torch.dtype]): The dtype for gradient reduction
            (reduce-scatter or all-reduce) and for accumulating gradients while
            reduction is disabled via :meth:`FSDPModule.set_requires_gradient_sync`.
            If ``None``, follows the parameter's ``grad_dtype`` configured before
            lazy initialization (the first forward or :meth:`FSDPModule.unshard`):
            unset uses the original parameter dtype;
            explicit ``None`` accepts any incoming gradient dtype. This fallback
            is independent of ``param_dtype``. Gradients with different dtypes
            in one communication group are reduced in their promoted dtype
            (e.g. fp32 for bf16 and fp32). Reduced shards retain the input
            ``grad_dtype`` policy. (Default: ``None``)

            .. versionchanged:: 2.15
                With ``reduce_dtype=None``, gradients were previously reduced
                in ``param_dtype`` when it was set. They now follow the
                parameter's ``grad_dtype`` as described above, e.g. fp32 for fp32
                parameters with ``param_dtype=torch.bfloat16``. Set
                ``reduce_dtype=torch.bfloat16`` to keep the previous behavior.
                FSDP1 still reduces in ``param_dtype``.
        output_dtype (Optional[torch.dtype]): This specifies the dtype for
            casting floating-point forward outputs. This can be used to
            help implement cases where different modules have different mixed
            precision policies. (Default: ``None``)
        cast_forward_inputs (bool): This specifies whether FSDP should cast the
            forward's floating-point input tensors to ``param_dtype`` or not.
            For grouped ``fully_shard([a, b, ...])``, the cast is applied per
            module, before each module's forward.
        param_dtype_override_fn (Optional[Callable[[nn.Parameter], Optional[torch.dtype]]]):
            Optional per-parameter override for ``param_dtype``. The callable
            is evaluated once for each managed parameter when FSDP is applied.
            Returning the parameter's original dtype preserves that parameter
            in its original dtype; returning ``None`` or ``param_dtype`` uses
            the default ``param_dtype``. Other dtypes are not supported.
            Forward input casting continues to use ``param_dtype``.
            (Default: ``None``)
    """

    param_dtype: torch.dtype | None = None
    reduce_dtype: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    cast_forward_inputs: bool = True
    param_dtype_override_fn: Callable[[nn.Parameter], torch.dtype | None] | None = (
        field(default=None, kw_only=True)
    )

    def _resolve_for_param(self, param: nn.Parameter) -> "MixedPrecisionPolicy":
        if self.param_dtype_override_fn is None:
            return self
        param_dtype = self.param_dtype
        if self.param_dtype_override_fn is not None:
            param_dtype_override = self.param_dtype_override_fn(param)
            if param_dtype_override is not None:
                if not isinstance(param_dtype_override, torch.dtype):
                    raise ValueError(
                        "param_dtype_override_fn must return a torch.dtype or None but got "
                        f"{type(param_dtype_override)}"
                    )
                if param_dtype_override not in (self.param_dtype, param.dtype):
                    raise ValueError(
                        "param_dtype_override_fn must return None, param_dtype, or the "
                        "parameter's original dtype but got "
                        f"{param_dtype_override} for a parameter with dtype "
                        f"{param.dtype} and param_dtype {self.param_dtype}"
                    )
                param_dtype = param_dtype_override
        return replace(
            self,
            param_dtype=param_dtype,
            param_dtype_override_fn=None,
        )


class Comm(ABC):
    """
    Interface for communication primitives.
    A primitive primarily needs to handle 3 tasks, namely:

    1. How to allocate memory for communication
       Depending on the goal, an implementation can choose to:
       a. associate each call to a temporary buffer
          (best for flexibility and simplicity)
       b. reuse a persistent buffer for efficiency reasons

    2. Where to allocate memory
       (e.g. NCCL mem pool or regular cuda caching allocator)

    3. What to do/call upon the comm is called
       (see `AllGather` interface as an example)
    """

    @abstractmethod
    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """
        This handles the "how to allocate memory" part.

        A default implementation could be simply:

        .. code-block:: python
            with self.mem_pool:
                torch.empty(...)

        Args:
            size (Sequence[Union[int, torch.SymInt]]): size of the tensor buffer
            dtype (torch.dtype): dtype of the tensor buffer
            device (torch.device): which device to allocate the tensor onto
        """
        ...


class AllGather(Comm):
    """
    Interface for all_gather comm primitive.

    By default the output is rank-major: rank ``r``'s inputs fill the ``r``-th of
    ``group.size()`` equal chunks, the gather runs in place, and FSDP copies each
    parameter out.

    A comm that sets ``supports_parameter_major_output`` can also write a
    parameter-major output: for each input ``i`` in order, ``group.size()`` shards
    of ``input_split_sizes[i]`` elements (this rank's padded shard), from rank 0 to
    the last rank, so each parameter is the prefix of its slot. FSDP chooses each
    group's layout at the last lazy initialization (the first forward or an
    explicit ``unshard()``) before the group's first all-gather, and keeps it: with
    such a comm set by then, a group that does not reshard after forward to a
    smaller mesh, and whose parameters are all ``Shard(0)``, share one all-gather
    dtype and use no all-gather extensions, gets this layout; other groups get the
    rank-major call. For such a group, FSDP calls ``allocate`` with
    ``parameter_major=True`` once, at that lazy initialization and on the current
    stream, and raises unless it returns a contiguous 1-D tensor of the requested
    size, dtype and device. The unsharded parameters view that output, which stays
    the comm's memory: FSDP never frees it, so resharding saves memory only if the
    comm reuses it. Every all-gather of the group passes the output and
    ``input_split_sizes`` and gathers out of place: from forward and backward
    hooks on FSDP's all-gather stream (the current stream after
    ``set_unshard_in_current_stream(True)``), and on the current stream for an
    explicit ``unshard()``. The comm must issue all its writes to the output
    within ``__call__``, and must not be replaced once the unsharded parameters
    view its output. CUDA graph capture is not supported yet for groups that use a
    parameter-major output.

    A group holds its output from each ``__call__`` until the matching
    ``release_output``, and FSDP may call ``__call__`` for one group, such as a
    prefetch, while other groups hold theirs. A comm may give the same memory to
    several groups only if their holds never overlap.
    """

    supports_parameter_major_output: bool = False

    @abstractmethod
    def allocate(
        self,
        size: Sequence[int | torch.SymInt],
        *,
        dtype: torch.dtype,
        device: torch.device,
        parameter_major: bool = False,
    ) -> torch.Tensor:
        """
        Without ``parameter_major``, returns the buffer of one rank-major
        all-gather, which FSDP writes this rank's input into before ``__call__``
        and drops after copying out, so it must not alias any parameter-major
        output, held or released. FSDP passes ``parameter_major=True`` only to a
        comm that sets ``supports_parameter_major_output``, for that output.
        """
        ...

    @abstractmethod
    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        async_op: bool = False,
        input_split_sizes: list[int] | None = None,
    ) -> dist.Work | None: ...

    def release_output(self, output_tensor: torch.Tensor) -> None:
        """
        Ends the group's hold on its parameter-major ``output_tensor``, on reshard
        or after dropping an unused all-gather. FSDP reads the output only before
        the current stream reaches this call, so a comm that reuses the memory must
        order its next write after that point, for example with an event recorded
        here. FSDP skips this call while the unsharded storage is kept (see
        ``set_keep_unsharded_storage``).
        """


class AllReduce(Comm):
    """Interface for an in-place all-reduce communication primitive.

    FSDP calls this primitive synchronously on its internal all-reduce stream
    with ``SUM`` or ``AVG``. ``AVG`` must divide by the process-group size.
    Implementations using another stream must wait on the calling stream
    before accessing the tensor and join it before returning, so that FSDP's
    completion event covers the collective and protects the buffer lifetime.

    The input buffer is allocated by the reduce-scatter primitive, so FSDP
    does not call this primitive's ``allocate`` method. Implementations needing
    registered memory may require a matching custom ``ReduceScatter``.
    """

    @abstractmethod
    def __call__(
        self,
        tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None: ...


class ReduceScatter(Comm):
    """
    Interface for reduce_scatter comm primitive
    """

    @abstractmethod
    def __call__(
        self,
        output_tensor: torch.Tensor,
        input_tensor: torch.Tensor,
        group: dist.ProcessGroup,
        op: _ReduceOp,
        async_op: bool = False,
    ) -> dist.Work | None: ...


@dataclass
class DataParallelMeshDims:
    """
    Specifies which dimensions of a full SPMD :class:`DeviceMesh` correspond to
    data parallelism when using :func:`fully_shard` whose parameters are already
    DTensors on that mesh.

    Attributes:
        shard (Optional[Union[str, tuple[str, ...]]]): Mesh dimension name(s)
            that FSDP shards parameters on. If a tuple of names, those dims
            are flattened into a single shard dimension. At least one of
            ``shard`` and ``replicate`` must be set.
        replicate (Optional[Union[str, tuple[str, ...]]]): Mesh dimension
            name(s) for HSDP or DDP replication. If a tuple of names, those
            dims are flattened into a single replicate dimension.
    """

    shard: str | tuple[str, ...] | None = None
    replicate: str | tuple[str, ...] | None = None

    def __post_init__(self):
        if self.shard is None and self.replicate is None:
            raise ValueError(
                "At least one of shard or replicate must be set in DataParallelMeshDims"
            )

    @property
    def shard_names(self) -> tuple[str, ...]:
        if self.shard is None:
            return ()
        if isinstance(self.shard, str):
            return (self.shard,)
        return tuple(self.shard)

    @property
    def replicate_names(self) -> tuple[str, ...]:
        if self.replicate is None:
            return ()
        if isinstance(self.replicate, str):
            return (self.replicate,)
        return tuple(self.replicate)


@dataclass
class OffloadPolicy:
    """
    This base class represents the policy of no offloading and is only used as
    the default value for the ``offload_policy`` arg.
    """


@dataclass
class CPUOffloadPolicy(OffloadPolicy):
    """
    This offload policy offloads parameters, gradients, and optimizer states to
    CPU. Sharded parameters are copied host-to-device before all-gather. The
    all-gathered parameters are freed according to ``reshard_after_forward``.
    Sharded gradients are copied device-to-host in backward, and the optimizer
    step runs on CPU with CPU optimizer states.

    Attributes:
        pin_memory (bool): Whether to pin sharded parameter and gradient
            memory. Pinning memory allows both more efficient H2D/D2H copies
            and for the copies to overlap with compute. However, the pinned
            memory cannot be used by other processes. Set this to ``False`` if
            you have insufficient CPU memory. (Default: ``True``)
    """

    pin_memory: bool = True


@dataclass(eq=False, slots=True)
class AllGatherInput:
    r"""Describe one payload returned by an FSDP all-gather extension.

    Return these among the all-gather inputs of ``fsdp_pre_all_gather``. FSDP
    concatenates each rank's ``tensor`` along ``dim`` and passes the result to
    ``fsdp_post_all_gather``, e.g. ``(2, F, D)`` with ``dim=1`` gathers to
    ``(2, N * F, D)`` over ``N`` ranks. Plain tensor inputs are instead read as rows
    of the padded sharded parameter, concatenated along its shard dim, and passed
    viewed as ``(-1, *tensor.shape[1:])``. With several shard ranks and rows, nonempty
    ones need the padded sharded parameter's element count or dims before its shard dim.

    Every rank must return the same shapes and dtypes, and the number of inputs
    and each input's element count and dtype must stay fixed across calls, except
    that plain tensors may become uint8 byte views of their whole outputs, which
    are passed back in the outputs' dtype, or, with a single row (as for Shard(0))
    and nonzero trailing dims, shrink, leaving unspecified data after the gathered
    prefix. Extensions own any padding: the local shard is unpadded on ranks with
    a smaller shard, so per-row payloads such as scales need padding too. On a
    nonzero shard dim, the padding lies inside every row of the gathered
    parameter, and ``fsdp_post_all_gather`` must drop it. When
    ``fsdp_pre_all_gather`` takes ``outer_size``, FSDP requires every plain tensor
    of an unevenly sharded parameter to have the padded sharded size, so return
    payloads of other shapes, such as scales, as records.

    Attributes:
        tensor (Tensor): Local payload, flattened with ``view(-1)``. Scalars count
            as shape ``(1,)``.
        dim (int): Dimension to concatenate along; may be negative.
    """

    tensor: torch.Tensor
    dim: int = field(kw_only=True)
