# mypy: allow-untyped-defs
# Copyright (c) Meta Platforms, Inc. and affiliates
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._op_schema import (
    OpSchema,
    OpSpec,
    OpStrategy,
    RuntimeSchemaInfo,
)
from torch.distributed.tensor._ops._pointwise_ops import (
    _common_pointwise_single_dim_strategy,
)
from torch.distributed.tensor._ops.autogen import _find_out_variant_overloads
from torch.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
    register_single_dim_strategy,
)
from torch.distributed.tensor._ops.utils import (
    as_list,
    generate_redistribute_costs,
    has_empty_shard,
    infer_broadcast_dims_map,
    is_tensor_evenly_shardable_on_dim,
    normalize_dim,
    normalize_dims,
    partial_sum_needs_reduce,
)
from torch.distributed.tensor._utils import (
    compute_local_shape_and_global_offset,
    normalize_to_torch_size,
)
from torch.distributed.tensor.placement_types import (
    _is_shard_like,
    _StridedShard,
    Partial,
    Placement,
    Replicate,
    Shard,
)
from torch.fx.experimental.symbolic_shapes import guard_or_false, sym_eq


aten = torch.ops.aten
prims = torch.ops.prims


class Reduction(Enum):
    NONE = 0
    MEAN = 1
    SUM = 2


@dataclass(frozen=True)
class NormReduction:
    norm_type: int | float


ReductionOpType = NormReduction | str


@dataclass(frozen=True)
class _NormPartial(Partial):
    """
    This placement is used for partial p-norm (p not in {inf, -inf, 0}).

    For p-norms, the p-norm over n elements computes (sum_i x_i^p)^(1/p).
    For example, consider 2 ranks, a (4,) tensor sharded on dim-0, and 2-norm:
        Rank 0: [t1, t2] | Rank 1: [t3, t4]
    After computing 2-norm per gradient (partial placement):
        Rank 0: [sqrt(t1^2 + t2^2)] | Rank 1: [sqrt(t3^2 + t4^2)]
    Converting from partial to replicate wants to ultimately get:
        Rank 0/1: [sqrt(t1^2 + t2^2 + t3^2 + t4^2)]
    This is achieved by: x^p -> allreduce sum -> x^(1/p).
    For fp16/bf16 inputs these steps run in fp32 and the result is cast back.
    """

    norm_type: int | float = 2

    def __init__(self, norm_type: int | float = 2):
        super().__init__("sum")
        object.__setattr__(self, "norm_type", norm_type)

    def _partition_value(
        self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int
    ) -> torch.Tensor:
        return tensor / math.pow(mesh.size(mesh_dim), 1 / self.norm_type)

    def _reduce_shard_value(
        self,
        tensor: torch.Tensor,
        mesh: DeviceMesh,
        mesh_dim: int,
        shard_spec: Placement,
    ) -> torch.Tensor:
        if not isinstance(shard_spec, Shard):
            raise AssertionError(f"Expected Shard, got {type(shard_spec)}")
        dtype = tensor.dtype
        tensor = self._pre_reduce_transform(tensor)
        reduced_tensor = super()._reduce_shard_value(tensor, mesh, mesh_dim, shard_spec)
        return self._post_reduce_transform(reduced_tensor).to(dtype)

    def _reduce_value(
        self, tensor: torch.Tensor, mesh: DeviceMesh, mesh_dim: int
    ) -> torch.Tensor:
        dtype = tensor.dtype
        tensor = self._pre_reduce_transform(tensor)
        reduced_tensor = super()._reduce_value(tensor, mesh, mesh_dim)
        return self._post_reduce_transform(reduced_tensor).to(dtype)

    def _pre_reduce_transform(self, tensor: torch.Tensor) -> torch.Tensor:
        # Raise fp16/bf16 norms to the power in fp32 so the power cannot overflow.
        if tensor.dtype in (torch.float16, torch.bfloat16):
            tensor = tensor.float()
        return tensor**self.norm_type

    def _post_reduce_transform(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor ** (1.0 / self.norm_type)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _NormPartial):
            return False
        return self.norm_type == other.norm_type

    def __hash__(self) -> int:
        return 1 + hash(self.norm_type)

    def __repr__(self) -> str:
        return f"_NormPartial({self.norm_type})"

    def __str__(self) -> str:
        return f"_NormP({self.norm_type})"


def _infer_reduction_dims(
    dims_arg: object, ndim: int, op: torch._ops.OpOverload
) -> list[int] | None:
    """Return the normalized reduction dims; None means all dims.

    An empty dim list means all dims, except for any/all (ATen semantics) and the
    prims reductions (their meta functions keep every dim), where it means none.
    """
    if dims_arg is None:
        return None
    dims = cast(list[int], as_list(dims_arg))
    if not dims and op not in NON_LINEAR_BOOL_REDUCTION_OPS:
        if op.namespace == "prims" and ndim > 0:
            # Using meta functions to deduce semantic of empty dims:
            # sum,amax,amin,var - reduce all dims
            # prod - none
            inp = torch.empty((1,) * ndim, device="meta")
            if op(inp, []).ndim == ndim:
                return dims
        return None
    dims = cast(list[int], normalize_dims(dims, ndim))
    if ndim == 0 and dims_arg in ([0], [-1]):
        return None
    return dims


def _infer_reduce_dims_map(
    reduction_dims: list[int], input_ndim: int, keep_dim=False
) -> list[int]:
    reduction_dims_map = []
    new_dim_count = 0
    for input_dim in range(input_ndim):
        if input_dim in reduction_dims and not keep_dim:
            # if input dim in reduction dims, mark it as -1
            reduction_dims_map.append(-1)
        else:
            # otherwise mark it as the new dim
            reduction_dims_map.append(new_dim_count)
            new_dim_count += 1

    return reduction_dims_map


def _replicate_dims_start_at(
    placements: Sequence[Placement], start_dim: int = 0
) -> tuple[Placement, ...]:
    new_placements: list[Placement] = []
    for p in placements:
        if p.is_partial() or (_is_shard_like(p) and p.dim >= start_dim):
            new_placements.append(Replicate())  # make it replicate
        else:
            new_placements.append(p)  # keep the placement
    return tuple(new_placements)


# return new_placements which align with placements but skip the skipped_dim
# Precondition: no shard-like placement on skipped_dim (callers must
# replicate it first via replicate_reduction_dims).
def _skip_dim(
    placements: tuple[Placement, ...], skipped_dim: int
) -> tuple[Placement, ...]:
    new_placements: list[Placement] = []
    for p in placements:
        if isinstance(p, _StridedShard) and p.dim >= skipped_dim:
            new_placements.append(_StridedShard(p.dim - 1, split_factor=p.split_factor))
        elif isinstance(p, Shard) and p.dim >= skipped_dim:
            new_placements.append(Shard(p.dim - 1))
        else:
            new_placements.append(p)
    return tuple(new_placements)


def replicate_reduction_dims(
    placements: tuple[Placement, ...], reduction_dims: list[int]
) -> tuple[Placement, ...]:
    # replicate the reduction dims if not reduction_linear
    new_placements: list[Placement] = []

    for p in placements:
        if p.is_partial():
            new_placements.append(Replicate())
        elif _is_shard_like(p) and p.dim in reduction_dims:
            new_placements.append(Replicate())
        else:
            new_placements.append(p)

    return tuple(new_placements)


def map_placements_after_reduction(
    placements: tuple[Placement, ...],
    reduction_dims: list[int],
    reduction_dims_map: list[int],
    reduction_op: ReductionOpType,
) -> tuple[Placement, ...]:
    """
    Map each placement based on the output shape after reduction.
    """
    new_placements: list[Placement] = []
    for placement in placements:
        if isinstance(placement, (Replicate, Partial)):
            new_placements.append(placement)
        else:
            if not _is_shard_like(placement):
                raise AssertionError(
                    f"Expected Shard/_StridedShard, got {type(placement)}"
                )
            shard_dim = placement.dim
            new_shard_dim = reduction_dims_map[shard_dim]
            if new_shard_dim == -1 or shard_dim in reduction_dims:
                # if new_shard_dim collapsed or its in the reduction dims
                # (i.e. for the case where keepdims=True), we generate partial
                new_placements.append(get_placement_from_reduction_op(reduction_op))
            else:
                if isinstance(placement, _StridedShard):
                    new_placements.append(
                        _StridedShard(
                            new_shard_dim, split_factor=placement.split_factor
                        )
                    )
                elif isinstance(placement, Shard):
                    new_placements.append(Shard(new_shard_dim))
    return tuple(new_placements)


def get_placement_from_reduction_op(reduction_op: ReductionOpType) -> Placement:
    if isinstance(reduction_op, NormReduction):
        if reduction_op.norm_type == 0:
            # return P(sum) for easier reduction_linear handling.
            return Partial("sum")
        return _NormPartial(norm_type=reduction_op.norm_type)
    return Partial(reduction_op)


def common_reduction_strategy(
    input_strategy: OpStrategy,
    reduce_dims: list[int],
    keep_dim: bool = False,
    reduction_linear: bool = True,
    reduction_op: ReductionOpType = "sum",
) -> OpStrategy:
    """
    reduction_linear means that the reduction `f` follows this rule:
        f([f(a), f(b)]) = f([a, b])

    reduction linear should be super set of linearity.
    """
    reduction_strategy = OpStrategy([])

    for op_spec in input_strategy.strategies:
        is_reduction_linear = reduction_linear
        if reduction_op == "avg":
            output_spec = op_spec.output_spec
            local_shape = output_spec.tensor_meta.shape  # type:ignore[union-attr]
            for dim in reduce_dims:
                if not is_tensor_evenly_shardable_on_dim(local_shape, output_spec, dim):
                    is_reduction_linear = False
                    break

        for p in op_spec.output_spec.placements:
            if isinstance(p, Partial) and p.reduce_op != reduction_op:
                is_reduction_linear = False
                break

        if not is_reduction_linear:
            input_placements = replicate_reduction_dims(
                op_spec.output_spec.placements, reduce_dims
            )
        else:
            input_placements = op_spec.output_spec.placements

        input_spec = DTensorSpec(
            mesh=input_strategy.mesh,
            placements=input_placements,
            tensor_meta=op_spec.output_spec.tensor_meta,
        )

        reduce_dims_map = _infer_reduce_dims_map(reduce_dims, input_spec.ndim, keep_dim)
        out_placements = map_placements_after_reduction(
            input_spec.placements, reduce_dims, reduce_dims_map, reduction_op
        )
        reduction_strategy.strategies.append(
            OpSpec(
                output_specs=DTensorSpec(
                    mesh=input_strategy.mesh,
                    placements=out_placements,
                ),
                input_specs=(input_spec,),
                redistribute_cost=[
                    generate_redistribute_costs(input_strategy, input_spec)
                ],
            )
        )

    return reduction_strategy


def _reduction_single_dim_strategy(
    args_schema: tuple[Any, ...],
    reduction_dims: list[int] | None,
    keep_dim: bool,
    reduction_linear: bool,
    reduction_op: ReductionOpType,
    extra_partial_rules: list[list[Placement | _ShardingPlaceholder]] | None = None,
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Build single-dim strategies for reduction ops.

    For non-reduction dims: shard input and output on that dim (with dim remapping).
    For reduction dims (if reduction_linear): shard input on reduction dim, output is
    Partial. Also adds partial propagation rules for linear reductions.

    "avg" reductions do not shard reduced dims because averaging uneven local
    averages does not produce the global average.
    """
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    reduce_dims = list(range(ndim)) if reduction_dims is None else reduction_dims

    strategies: list[list[Placement | _ShardingPlaceholder]] = []

    for d in range(ndim):
        if d in reduce_dims:
            if reduction_linear and reduction_op != "avg":
                # Shard on reduction dim -> Partial output.
                strategies.append(
                    [
                        get_placement_from_reduction_op(reduction_op),
                        _ShardingPlaceholder(d),
                    ]
                )
        else:
            # Shard on non-reduction dim -> shard output (with dim remapping)
            if keep_dim:
                out_d = d
            else:
                out_d = d - sum(1 for rd in reduce_dims if rd < d)
            strategies.append([_ShardingPlaceholder(out_d), _ShardingPlaceholder(d)])

    # Partial propagation: Partial(reduction_op) input -> Partial(reduction_op) output.
    # Skip for NormReduction: the old OpStrategy path did not propagate
    # _NormPartial through, so keep that behavior.
    # Skip for max/min: NCCL's all_reduce MAX/MIN ignores NaN, so a NaN in one
    # rank's local values would hide that rank's other values. E.g. P(max) with
    # local values [nan, 9] and [1, 2]: on NCCL the input is [1, 9] and amax is 9,
    # but max(amax([nan, 9]), amax([1, 2])) = max(nan, 2) = 2.
    if (
        reduction_linear
        and not isinstance(reduction_op, NormReduction)
        and reduction_op not in ("max", "min")
    ):
        partial_placement = get_placement_from_reduction_op(reduction_op)
        strategies.append([partial_placement, partial_placement])

    if extra_partial_rules:
        strategies.extend(extra_partial_rules)

    return strategies


# Category C: Linear reductions
# all/any are listed here because the remaining reduction helpers share this map,
# but they are registered separately with reduction_linear=False.
LINEAR_REDUCTION_OP_MAP = {
    aten.all.default: "product",
    aten.all.dim: "product",
    aten.any.default: "sum",
    aten.any.dim: "sum",
    aten.any.dims: "sum",
    aten.any.out: "sum",
    aten.sum.default: "sum",
    aten.sum.dim_IntList: "sum",
    prims.sum.default: "sum",
    # These are only valid when there is no padding
    aten.prod.default: "product",
    aten.prod.dim_int: "product",
    aten.prod.int_out: "product",
    prims.prod.default: "product",
    aten.max.default: "max",
    aten.min.default: "min",
    aten.amax.default: "max",
    aten.amax.out: "max",
    prims.amax.default: "max",
    aten.amin.default: "min",
    aten.amin.out: "min",
    prims.amin.default: "min",
    aten.nansum.default: "sum",
}

FOREACH_LINEAR_REDUCTION_OP_MAP = {
    aten._foreach_max.default: "max",
}

FOREACH_LINEAR_REDUCTION_OPS = list(FOREACH_LINEAR_REDUCTION_OP_MAP)

# all/any only shard non-reduction dims: a Partial output would leak into
# decomposition-derived strategies (e.g. isin), and P(sum) counts instead of ORing
# for uint8 any. bool_reduction_handler reduces such shards locally instead.
NON_LINEAR_BOOL_REDUCTION_OPS = [
    aten.all.default,
    aten.all.dim,
    aten.all.dims,
    aten.any.default,
    aten.any.dim,
    aten.any.dims,
    aten.any.out,
]

MEAN_REDUCTION_OPS = [
    aten.mean.default,
    aten.mean.dim,
    aten.mean.out,
]

ARGMAX_ARGMIN_OPS = {
    aten.argmax.default: "max",
    aten.argmin.default: "min",
}


LINEAR_REDUCTION_OPS = [
    op for op in LINEAR_REDUCTION_OP_MAP if op not in NON_LINEAR_BOOL_REDUCTION_OPS
]

# max and min have no identity, so unlike the other linear reductions they
# cannot reduce an empty shard. These ops and _foreach_max are registered with
# _max_min_full_mesh_strategy_filter, which rejects the strategies that would.
MAX_MIN_REDUCTION_OPS = [
    op for op in LINEAR_REDUCTION_OPS if LINEAR_REDUCTION_OP_MAP[op] in ("max", "min")
]


def _max_min_full_mesh_strategy_filter(
    mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """Reject max/min strategies that leave some rank an empty shard of a reduced dim.

    max and min have no identity, so their kernels raise on an empty reduced dim
    instead of producing a value the Partial reduction could ignore. The
    single-dim rule cannot see shard sizes, so this checks the full-mesh input
    spec. Foreach ops reach it with the per-tensor op (_foreach_max as max).
    The candidate specs have the default shard order. An input in another order
    is redistributed to one of them (keeping its placements would cost a
    reorder), so the layout the kernel sees is one this filter checked.
    """
    op = op_schema.op
    if op._schema.name not in (
        "aten::max",
        "aten::min",
        "aten::amax",
        "aten::amin",
        "prims::amax",
        "prims::amin",
    ):
        raise AssertionError(f"Expected a max/min reduction, got {op}")
    input_spec = input_specs[0]
    dims = _argmax_argmin_reduction_dims(
        op, op_schema.args_schema, op_schema.kwargs_schema, input_spec.ndim
    )
    return not has_empty_shard(input_spec, dims)


@register_single_dim_strategy(
    FOREACH_LINEAR_REDUCTION_OPS,
    schema_info=RuntimeSchemaInfo(1, needs_pytree=True),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
    full_mesh_strategy_filter=_max_min_full_mesh_strategy_filter,
)
@register_single_dim_strategy(
    MAX_MIN_REDUCTION_OPS,
    schema_info=RuntimeSchemaInfo(1, ["dtype"]),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
    full_mesh_strategy_filter=_max_min_full_mesh_strategy_filter,
)
@register_single_dim_strategy(
    [op for op in LINEAR_REDUCTION_OPS if op not in MAX_MIN_REDUCTION_OPS],
    schema_info=RuntimeSchemaInfo(1, ["dtype"]),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
def linear_reduction_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    dims = None
    if len(args_schema) > 1:
        dims = _infer_reduction_dims(args_schema[1], ndim, op)

    keep_dim = len(args_schema) > 2 and bool(args_schema[2])
    reduction_op = (
        FOREACH_LINEAR_REDUCTION_OP_MAP[op]
        if op in FOREACH_LINEAR_REDUCTION_OP_MAP
        else LINEAR_REDUCTION_OP_MAP[op]
    )
    strategies = _reduction_single_dim_strategy(
        args_schema,
        reduction_dims=dims,
        keep_dim=keep_dim,
        reduction_linear=True,
        reduction_op=reduction_op,
    )
    if op == aten.nansum.default:
        # No P(sum) -> P(sum): nansum drops a NaN held by one rank, but the
        # reduced input is NaN there. E.g. P(sum) with local values [nan, 1] and
        # [2, 3]: the input is [nan, 4] and its nansum is 4, but
        # nansum([nan, 1]) + nansum([2, 3]) = 6.
        strategies.remove([Partial("sum"), Partial("sum")])
    elif op in (aten.sum.default, aten.sum.dim_IntList):
        if partial_sum_needs_reduce(input_meta.dtype, kwargs_schema.get("dtype")):
            # No P(sum) -> P(sum) if the output dtype is promoted reduce in the input dtype first.
            strategies.remove([Partial("sum"), Partial("sum")])
    return strategies


def _is_spec_evenly_sharded_on_dim(spec: DTensorSpec, dim: int) -> bool:
    shape = spec.shape
    dim = normalize_dim(dim, len(shape))

    num_shards = 1
    for mesh_dim, placement in enumerate(spec.placements):
        if _is_shard_like(placement) and placement.dim == dim:
            num_shards *= spec.mesh.size(mesh_dim)
            if isinstance(placement, _StridedShard):
                num_shards *= placement.split_factor

    return guard_or_false(cast(Any, shape[dim]) % num_shards == 0)


def _mean_full_mesh_strategy_filter(
    mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """Reject mean strategies that would average uneven local means.

    mean uses Partial("avg") for shards on reduction dims. That is only correct
    when every rank contributes the same number of elements; otherwise averaging
    the per-rank means weights small and large shards equally. The single-dim
    rule cannot know the final product of mesh dims sharding a tensor dim, so
    this filter checks the materialized full-mesh input spec.
    """
    input_spec = input_specs[0]
    dims = None
    if len(op_schema.args_schema) > 1:
        dims = _infer_reduction_dims(
            op_schema.args_schema[1], input_spec.ndim, op_schema.op
        )
    reduce_dims = list(range(input_spec.ndim)) if dims is None else dims

    return all(_is_spec_evenly_sharded_on_dim(input_spec, dim) for dim in reduce_dims)


@register_single_dim_strategy(
    MEAN_REDUCTION_OPS,
    schema_info=RuntimeSchemaInfo(1),
    full_mesh_strategy_filter=_mean_full_mesh_strategy_filter,
)
def mean_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    dims = None
    if len(args_schema) > 1:
        dims = _infer_reduction_dims(args_schema[1], ndim, op)

    reduce_dims = list(range(ndim)) if dims is None else dims
    keep_dim = len(args_schema) > 2 and bool(args_schema[2])

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for d in range(ndim):
        if d in reduce_dims:
            strategies.append([Partial("avg"), _ShardingPlaceholder(d)])
        else:
            if keep_dim:
                out_d = d
            else:
                out_d = d - sum(1 for rd in reduce_dims if rd < d)
            strategies.append([_ShardingPlaceholder(out_d), _ShardingPlaceholder(d)])

    strategies.append([Partial("avg"), Partial("avg")])
    return strategies


@register_single_dim_strategy(
    NON_LINEAR_BOOL_REDUCTION_OPS,
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def bool_reduction_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """all/any: only shard on non-reduction dims (no partial propagation)."""
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    dims = None
    if len(args_schema) > 1:
        dims = _infer_reduction_dims(args_schema[1], ndim, op)

    keep_dim = len(args_schema) > 2 and bool(args_schema[2])
    return _reduction_single_dim_strategy(
        args_schema,
        reduction_dims=dims,
        keep_dim=keep_dim,
        reduction_linear=False,
        reduction_op="sum",
    )


def _shard_non_reduction_dim(
    args_schema: tuple[Any, ...],
    dim: int,
    keep_dim: bool,
    n_outputs: int,
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Shared logic for ops that shard on non-reduction dims with dim remapping.

    Used by dim-reduction ops returning (values, indices) and argmax/argmin.

    Args:
        args_schema: Op args with TensorMeta at position 0.
        dim: The reduction dimension.
        keep_dim: Whether the reduction dim is kept.
        n_outputs: Number of output tensors (1 for argmax, 2 for max.dim).
    """
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")

    ndim = len(input_meta.shape)
    dim = normalize_dim(dim, ndim)

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for d in range(ndim):
        if d == dim:
            continue
        out_d = d if keep_dim or d < dim else d - 1
        strategies.append(
            [_ShardingPlaceholder(out_d)]  # pyrefly: ignore[bad-argument-type]
            * n_outputs
            + [_ShardingPlaceholder(d)]
        )
    return strategies


# Category B: Dim-reduction ops returning (values, indices)
# max.dim/min.dim return (values, indices). Indices are local to each shard
# and cannot be combined across ranks, so we force Replicate on reduction dims
# (same approach as argmax/argmin).
@register_single_dim_strategy(
    [aten.max.dim, aten.min.dim],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def max_min_dim_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    dim = cast(int, args_schema[1])
    keep_dim = len(args_schema) > 2 and bool(args_schema[2])
    return _shard_non_reduction_dim(args_schema, dim, keep_dim, n_outputs=2)


def _argmax_argmin_reduction_dims(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
    ndim: int,
) -> list[int]:
    if "dim" in kwargs_schema:
        dims_arg = kwargs_schema["dim"]
    elif len(args_schema) > 1:
        dims_arg = args_schema[1]
    else:
        dims_arg = None
    dims = _infer_reduction_dims(dims_arg, ndim, op)
    return list(range(ndim)) if dims is None else dims


def _argmax_argmin_full_mesh_strategy_filter(
    _mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    _output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """
    Filter strategies to match the custom nonlinear-redux handler.

    The handler follows the target input layout on non-reduction dims and
    materializes Partial inputs. On nonempty, backed reduction Shards it gathers
    local extrema and indices into Replicate instead of gathering the full input,
    so those mesh dims must not be retargeted to a non-reduction shard. Empty or
    unbacked reduction shards and _StridedShard use full-input redistribution.
    """
    if op_schema.op not in ARGMAX_ARGMIN_OPS:
        # The handler is only registered for the default overloads, so e.g.
        # argmax.out takes the normal redistribute path.
        return True

    args_schema = op_schema.args_schema
    input_strategy = args_schema[0]
    if not isinstance(input_strategy, OpStrategy):
        raise AssertionError(f"Expected OpStrategy, got {type(input_strategy)}")

    input_meta = input_strategy.tensor_meta
    if input_meta is None:
        raise AssertionError("Expected input tensor meta")

    reduce_dims = _argmax_argmin_reduction_dims(
        op_schema.op, args_schema, op_schema.kwargs_schema, len(input_meta.shape)
    )

    input_spec = input_strategy.strategies[0].output_spec
    target_input_spec = input_specs[0]
    for input_placement, target_placement in zip(
        input_spec.placements, target_input_spec.placements
    ):
        if input_placement.is_partial() or (
            _is_shard_like(input_placement) and input_placement.dim in reduce_dims
        ):
            if not target_placement.is_replicate():
                return False
    return True


@register_single_dim_strategy(
    list(ARGMAX_ARGMIN_OPS.keys()),
    schema_info=RuntimeSchemaInfo(1, ["dim", "keepdim"]),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
    full_mesh_strategy_filter=_argmax_argmin_full_mesh_strategy_filter,
)
def argmax_argmin_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """argmax/argmin return indices only. Shard on non-reduction dims."""
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    reduce_dims = _argmax_argmin_reduction_dims(op, args_schema, kwargs_schema, ndim)
    keep_dim = (
        bool(kwargs_schema["keepdim"])
        if "keepdim" in kwargs_schema
        else len(args_schema) > 2 and bool(args_schema[2])
    )

    if len(reduce_dims) == ndim:
        return []

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for d in range(ndim):
        if d in reduce_dims:
            continue
        out_d = d
        if not keep_dim:
            out_d = d - sum(1 for rd in reduce_dims if rd < d)
        strategies.append([_ShardingPlaceholder(out_d), _ShardingPlaceholder(d)])
    return strategies


def _shard_except_dim_strategy(
    n_placements: int,
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
    active_dim: int,
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Build single-dim strategies that shard on every dim except an active dim.

    Used by sort-like ops (sort, topk, cummax, cummin), scan ops (cumsum, cumprod,
    logcumsumexp), and softmax-like ops. All outputs and inputs get the same sharding
    placeholder.

    Args:
        n_placements: Total number of placements per rule (outputs + inputs).
        active_dim: The dim to exclude from sharding (e.g. sort dim, softmax dim).
    """
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)
    active_dim = normalize_dim(active_dim, ndim)
    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for d in range(ndim):
        if d != active_dim:
            strategies.append([_ShardingPlaceholder(d)] * n_placements)
    return strategies


# Category A: Sort-like and scan ops
# Scan: 1 output + 1 input = 2 placements
_SCAN_N_PLACEMENTS = 2
# Sort-like: 2 outputs (values, indices) + 1 input = 3 placements
_SORT_LIKE_N_PLACEMENTS = 3
# Softmax forward: 1 output + 1 input = 2 placements
_SOFTMAX_FWD_N_PLACEMENTS = 2
# Softmax backward: 1 output + 2 inputs = 3 placements
_SOFTMAX_BWD_N_PLACEMENTS = 3


@register_single_dim_strategy(
    [aten.cumsum.default, aten.cumprod.default, aten.logcumsumexp.default],
    schema_info=RuntimeSchemaInfo(1, ["dtype"]),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
def scan_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    dim = args_schema[1]
    if not isinstance(dim, int):
        raise AssertionError(f"Expected int, got {type(dim)}")
    strategies = _shard_except_dim_strategy(
        _SCAN_N_PLACEMENTS, op, args_schema, kwargs_schema, active_dim=dim
    )
    # cumsum is linear for sum/avg: partial sums/avgs propagate through
    if op == aten.cumsum.default:
        dtype = kwargs_schema.get("dtype")
        # No P(sum) -> P(sum) when integer pieces wrap in their dtype before promotion.
        if not partial_sum_needs_reduce(args_schema[0].dtype, dtype):
            strategies.append([Partial("sum"), Partial("sum")])
        strategies.append([Partial("avg"), Partial("avg")])
    return strategies


@register_single_dim_strategy(
    [aten.median.default, aten.nanmedian.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def global_median_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Global median reduces all dims — only Replicate is valid."""
    return []


@register_single_dim_strategy(
    [aten.median.dim, aten.nanmedian.dim, aten.mode.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def dim_reduction_with_indices_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    dim = cast(int, args_schema[1]) if len(args_schema) > 1 else -1
    keep_dim = len(args_schema) > 2 and bool(args_schema[2])
    return _shard_non_reduction_dim(args_schema, dim, keep_dim, n_outputs=2)


@register_single_dim_strategy(
    [aten.kthvalue.default],
    schema_info=RuntimeSchemaInfo(2),
    allow_uneven_sharding=True,
)
def kthvalue_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    dim = cast(int, args_schema[2]) if len(args_schema) > 2 else -1
    keep_dim = len(args_schema) > 3 and bool(args_schema[3])
    return _shard_non_reduction_dim(args_schema, dim, keep_dim, n_outputs=2)


@register_single_dim_strategy(
    [aten.cummax.default, aten.cummin.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def cummax_cummin_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    dim = cast(int, args_schema[1])
    return _shard_except_dim_strategy(
        _SORT_LIKE_N_PLACEMENTS, op, args_schema, kwargs_schema, active_dim=dim
    )


_STD_VAR_OPS = [
    aten.std.correction,
    aten.std.correction_out,
    aten.var.correction,
    aten.var.correction_out,
    aten.var_mean.correction,
    aten.var_mean.correction_out,
    prims.var.default,
]


@register_single_dim_strategy(
    _STD_VAR_OPS,
    schema_info=RuntimeSchemaInfo(1, ["keepdim"]),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
def std_var_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    dims = None
    if len(args_schema) > 1:
        dims = _infer_reduction_dims(args_schema[1], ndim, op)

    keep_dim = cast(bool, kwargs_schema.get("keepdim", False))
    strategies = _reduction_single_dim_strategy(
        args_schema,
        reduction_dims=dims,
        keep_dim=keep_dim,
        reduction_linear=False,
        reduction_op="sum",
    )
    num_outputs = len(op._schema.returns)
    if num_outputs == 1 and not any(
        isinstance(arg, TensorMeta) for arg in kwargs_schema.values()
    ):
        return strategies

    expanded_strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for rule in strategies:
        output_placements = [rule[0]] * num_outputs
        input_placements = rule[1:]
        kwarg_placements: list[Placement | _ShardingPlaceholder] = []
        for arg in kwargs_schema.values():
            if isinstance(arg, TensorMeta):
                kwarg_placements.append(output_placements[len(kwarg_placements)])
        expanded_strategies.append(
            output_placements + input_placements + kwarg_placements
        )
    return expanded_strategies


def _get_norm_reduction_op(norm_type: int | float | str) -> ReductionOpType:
    """Get the reduction op for vector/foreach norm based on norm_type.

    For inf/-inf norms, returns simple reduction ops ("max", "min").
    For other norms (including 0), returns NormReduction which produces the
    appropriate Partial placement via get_placement_from_reduction_op.
    """
    if norm_type in (float("inf"), "inf"):
        return "max"
    elif norm_type in (float("-inf"), "-inf"):
        return "min"
    else:
        if not isinstance(norm_type, (int, float)):
            raise AssertionError
        return NormReduction(norm_type)


def _dim_keepdim_from_schema(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> tuple[Any, bool]:
    """Read dim and keepdim from the positions op's schema gives them.

    The _foreach_*.Scalar overloads reduce each tensor fully and have neither:
    their schema is (self, ord, dtype), so a positional read would take dtype for dim.
    """
    names = [arg.name for arg in op._schema.arguments]
    dim = kwargs_schema.get("dim")
    keepdim = kwargs_schema.get("keepdim", False)
    if "dim" in names and len(args_schema) > names.index("dim"):
        dim = args_schema[names.index("dim")]
    if "keepdim" in names and len(args_schema) > names.index("keepdim"):
        keepdim = args_schema[names.index("keepdim")]
    return dim, keepdim


def _vector_norm_full_mesh_strategy_filter(
    mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """Reject norm strategies without an identity that leave a reduced dim's shard empty.

    The vector_norm kernel raises on an empty reduced dim for ord = inf and for
    every negative ord (-inf, and finite ones like -1 or -2.5): these norms have
    no identity, so the rank holding an empty shard raises while the other
    ranks wait in the all-reduce. Shard splits like torch.chunk, so 6 rows on 4
    ranks are split 2, 2, 2, 0. The other norms (ord >= 0 finite) reduce an
    empty shard to 0, which the Partial reduction ignores. Foreach ops reach
    this with the per-tensor op, whose ord is also the second argument.
    """
    args = op_schema.args_schema
    norm_type = args[1] if len(args) > 1 else 2
    if not isinstance(norm_type, (int, float, str)):
        raise AssertionError(f"Expected int, float, or str, got {type(norm_type)}")
    norm_type = float(norm_type)
    if not (norm_type < 0 or norm_type == math.inf):
        return True
    input_spec = input_specs[0]
    dim, _ = _dim_keepdim_from_schema(op_schema.op, args, op_schema.kwargs_schema)
    dims = _infer_reduction_dims(dim, input_spec.ndim, op_schema.op)
    return not has_empty_shard(input_spec, dims)


@register_single_dim_strategy(
    [aten.linalg_vector_norm.default, aten.norm.Scalar],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
    full_mesh_strategy_filter=_vector_norm_full_mesh_strategy_filter,
)
def vector_norm_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Vector norm: linear reduction with NormPartial.

    S(reduction_dim)->_NormPartial(ord) rules appear as false positives in
    strategy_validation because the validator doesn't enumerate _NormPartial
    as an output placement. The rules are correct at runtime.
    TODO: remove this comment when _NormPartial is deprecated.
    """
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    norm_type = args_schema[1] if len(args_schema) > 1 else 2
    if not isinstance(norm_type, (int, float, str)):
        raise AssertionError(f"Expected int, float, or str, got {type(norm_type)}")
    dim, keepdim = _dim_keepdim_from_schema(op, args_schema, kwargs_schema)
    dims = _infer_reduction_dims(dim, ndim, op)

    return _reduction_single_dim_strategy(
        args_schema,
        reduction_dims=dims,
        keep_dim=cast(bool, keepdim),
        reduction_linear=True,
        reduction_op=_get_norm_reduction_op(norm_type),
    )


register_single_dim_strategy(
    [aten._foreach_norm.Scalar],
    schema_info=RuntimeSchemaInfo(1, needs_pytree=True),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
    full_mesh_strategy_filter=_vector_norm_full_mesh_strategy_filter,
)(vector_norm_single_dim_strategy)


@register_single_dim_strategy(
    [aten.linalg__powsum.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
def powsum_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """linalg__powsum: computes sum(|x|^ord), always reducible with Partial("sum")."""
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    dim, keepdim = _dim_keepdim_from_schema(op, args_schema, kwargs_schema)
    dims = _infer_reduction_dims(dim, ndim, op)

    strategies = _reduction_single_dim_strategy(
        args_schema,
        reduction_dims=dims,
        keep_dim=cast(bool, keepdim),
        reduction_linear=True,
        reduction_op="sum",
    )
    # No P(sum) -> P(sum): |x|^ord is not additive.
    strategies.remove([Partial("sum"), Partial("sum")])
    return strategies


register_single_dim_strategy(
    [aten._foreach_powsum.Scalar],
    schema_info=RuntimeSchemaInfo(1, needs_pytree=True),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)(powsum_single_dim_strategy)


_REPLICATE_ONLY_OPS = [
    aten._linalg_svd.default,
    aten.linalg_qr.default,
    # TODO: The diagonal ops can have an improved sharding strategy for
    # shard placements that does not require redistributing to replicate.
    aten.diagonal_copy.default,
    aten.diag_embed.default,
    aten.diag.default,
    aten.diagonal.default,
    aten.tril.default,
    aten.triu.default,
    aten._linalg_eigh.default,
]


@register_single_dim_strategy(
    _REPLICATE_ONLY_OPS,
    schema_info=RuntimeSchemaInfo(1),
)
def linalg_replicate_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Replicate-only ops: only the all-Replicate strategy is valid."""
    return []


# Maps each pooling op to its spatial rank (number of spatial dimensions).
# Batched inputs have layout (N, C, *spatial) with ndim = spatial_rank + 2;
# unbatched inputs drop the batch dim giving ndim = spatial_rank + 1.
POOL_SPATIAL_RANK: dict[torch._ops.OpOverload, int] = {
    aten.avg_pool1d.default: 1,
    aten.avg_pool2d.default: 2,
    aten.avg_pool3d.default: 3,
    aten.adaptive_avg_pool1d.default: 1,
    aten._adaptive_avg_pool2d.default: 2,
    aten._adaptive_avg_pool3d.default: 3,
    aten.adaptive_max_pool1d.default: 1,
    aten.adaptive_max_pool2d.default: 2,
    aten.adaptive_max_pool3d.default: 3,
    aten.fractional_max_pool2d.default: 2,
    aten.fractional_max_pool3d.default: 3,
    aten.max_pool1d_with_indices.default: 1,
    aten.max_pool2d_with_indices.default: 2,
    aten.max_pool3d_with_indices.default: 3,
    aten.max_unpool2d.default: 2,
    aten.max_unpool3d.default: 3,
    aten._adaptive_avg_pool2d_backward.default: 2,
    aten._adaptive_avg_pool3d_backward.default: 3,
    aten.avg_pool2d_backward.default: 2,
    aten.avg_pool3d_backward.default: 3,
    aten.adaptive_max_pool2d_backward.default: 2,
    aten.adaptive_max_pool3d_backward.default: 3,
    aten.fractional_max_pool2d_backward.default: 2,
    aten.fractional_max_pool3d_backward.default: 3,
    aten.max_pool2d_with_indices_backward.default: 2,
    aten.max_pool3d_with_indices_backward.default: 3,
}

AVG_POOL_OPS = [
    aten.avg_pool1d.default,
    aten.avg_pool2d.default,
    aten.avg_pool3d.default,
    aten.adaptive_avg_pool1d.default,
    aten._adaptive_avg_pool2d.default,
    aten._adaptive_avg_pool3d.default,
]

FRACTIONAL_MAX_POOL_OPS = [
    aten.fractional_max_pool2d.default,
    aten.fractional_max_pool3d.default,
]

MAX_POOL_OPS = [
    aten.adaptive_max_pool1d.default,
    aten.adaptive_max_pool2d.default,
    aten.adaptive_max_pool3d.default,
    *FRACTIONAL_MAX_POOL_OPS,
    aten.max_pool1d_with_indices.default,
    aten.max_pool2d_with_indices.default,
    aten.max_pool3d_with_indices.default,
]


def _pool_full_mesh_strategy_filter(
    mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """Reject strategies that leave some rank an empty shard of a non-batch input dim.

    Most pooling, max_unpool and upsampling kernels reject an empty dim other
    than the batch dim (ATen's PoolingChecks.h and UpSample.h), and channel
    shards can be empty: 4 channels on 3 ranks are split 2, 2, 0. One rule covers
    every op of these families, so the few kernels that would accept an empty
    channel gather it too. Whether the call is batched is decided from the first
    tensor input (``self`` or ``grad_output``), and the other inputs follow that
    decision: fractional pooling's ``_random_samples`` is 3-D either way.
    Upsampling inputs, which are not in POOL_SPATIAL_RANK, are always batched.
    """
    spatial_rank = POOL_SPATIAL_RANK.get(op_schema.op.overloadpacket.default)
    unbatched = spatial_rank is not None and input_specs[0].ndim == spatial_rank + 1
    first = 0 if unbatched else 1
    return not any(has_empty_shard(s, range(first, s.ndim)) for s in input_specs)


@register_single_dim_strategy(
    AVG_POOL_OPS + MAX_POOL_OPS,
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
    full_mesh_strategy_filter=_pool_full_mesh_strategy_filter,
)
def pooling_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")

    ndim = len(input_meta.shape)
    num_outputs = sum(1 for r in op._schema.returns if "Tensor" in str(r.type))
    num_inputs = sum(1 for a in args_schema if isinstance(a, TensorMeta))
    n = num_outputs + num_inputs

    strategies: list[list[Placement | _ShardingPlaceholder]] = []

    # Batched inputs have layout (N, C, *spatial) with ndim = spatial_rank + 2.
    spatial_rank = POOL_SPATIAL_RANK[op]
    is_batched = ndim >= spatial_rank + 2
    if op in FRACTIONAL_MAX_POOL_OPS and not is_batched:
        # input is (C, *spatial)
        # _random_samples is (1, C, spatial_rank),
        # output is (C*, output_size)
        # the channels are dim 0 of the input and dim 1 of the samples.
        s0, s1 = _ShardingPlaceholder(0), _ShardingPlaceholder(1)
        strategies.append([s0, s0, s0, s1])  # output, indices, input, samples
        return strategies

    # S(0) for batch dim — always valid
    strategies.append([_ShardingPlaceholder(0)] * n)

    # avg_pool is linear for floating inputs: Partial(sum) and Partial(avg)
    # pass through unchanged. Integer avg_pool truncates, so it is not.
    if op in AVG_POOL_OPS and input_meta.dtype.is_floating_point:
        strategies.append([Partial("sum")] * n)
        strategies.append([Partial("avg")] * n)

    # S(1) is safe when dim 1 is the channel dim (pooling never touches it).
    if is_batched:
        strategies.append([_ShardingPlaceholder(1)] * n)

    return strategies


# Category F: Softmax-like ops
@register_single_dim_strategy(
    [aten._log_softmax.default, aten._softmax.default, aten._safe_softmax.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
def softmax_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    softmax_dim = cast(int, args_schema[1])
    return _shard_except_dim_strategy(
        _SOFTMAX_FWD_N_PLACEMENTS,
        op,
        args_schema,
        kwargs_schema,
        active_dim=softmax_dim,
    )


@register_single_dim_strategy(
    [
        aten._log_softmax_backward_data.default,
        aten._softmax_backward_data.default,
    ],
    schema_info=RuntimeSchemaInfo(2),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
def softmax_backward_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    softmax_dim = cast(int, args_schema[2])
    return _shard_except_dim_strategy(
        _SOFTMAX_BWD_N_PLACEMENTS,
        op,
        args_schema,
        kwargs_schema,
        active_dim=softmax_dim,
    )


@register_single_dim_strategy(
    [aten.nll_loss_forward.default, aten.nll_loss2d_forward.default],
    schema_info=RuntimeSchemaInfo(3),
)
def nll_loss_forward_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    if len(args_schema) != 5:
        raise AssertionError(f"Expected 5 args, got {len(args_schema)}")

    (
        input_meta,
        target_meta,
        weight_meta,
        reduction,
        _,
    ) = args_schema
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    if not isinstance(target_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(target_meta)}")
    if weight_meta is not None and not isinstance(weight_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(weight_meta)}")
    reduction = cast(int, reduction)

    input_shape = input_meta.shape
    channel_dim = 1 if len(input_shape) >= 2 else 0
    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    # weight, if given, has size input_shape[channel_dim], so replicate it.
    weight_placement = [Replicate()] if weight_meta is not None else []

    for input_dim in range(len(input_shape)):
        # Input must be replicated along the channel dim.
        if input_dim == channel_dim:
            continue
        # Target has no channel dim and follows input on the other dims.
        target_dim = input_dim if input_dim < channel_dim else input_dim - 1
        input_shard = _ShardingPlaceholder(input_dim)
        target_shard = _ShardingPlaceholder(target_dim)
        if reduction == Reduction.NONE.value:
            # With reduction="none", output follows target and total_weight is
            # a replicated scalar.
            strategies.append(
                [
                    target_shard,
                    Replicate(),
                    input_shard,
                    target_shard,
                    *weight_placement,
                ]
            )
        elif reduction == Reduction.SUM.value:
            # The output reduces across all target dims. total_weight is summed
            # across ranks if not replicated.
            strategies.append(
                [
                    Partial("sum"),
                    Partial("sum"),
                    input_shard,
                    target_shard,
                    *weight_placement,
                ]
            )

    return strategies


@register_single_dim_strategy(
    [aten.nll_loss_backward.default, aten.nll_loss2d_backward.default],
    schema_info=RuntimeSchemaInfo(4),
)
def nll_loss_backward_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    if len(args_schema) != 7:
        raise AssertionError(f"Expected 7 args, got {len(args_schema)}")
    (
        grad_out_meta,
        input_meta,
        target_meta,
        weight_meta,
        reduction,
        _,
        total_weight_meta,
    ) = args_schema
    if not isinstance(grad_out_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(grad_out_meta)}")
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    if not isinstance(target_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(target_meta)}")
    if weight_meta is not None and not isinstance(weight_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(weight_meta)}")
    if not isinstance(total_weight_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(total_weight_meta)}")
    reduction = cast(int, reduction)

    input_shape = input_meta.shape
    channel_dim = 1 if len(input_shape) >= 2 else 0
    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    # weight, if given, has size input_shape[channel_dim], so replicate it.
    weight_placement = [Replicate()] if weight_meta is not None else []

    for input_dim in range(len(input_shape)):
        # Input must be replicated along the channel dim.
        if input_dim == channel_dim:
            continue
        # Target has no channel dim and follows input on the other dims.
        target_dim = input_dim if input_dim < channel_dim else input_dim - 1
        input_shard = _ShardingPlaceholder(input_dim)
        target_shard = _ShardingPlaceholder(target_dim)

        if reduction == Reduction.NONE.value:
            # grad_out follows target when there is no reduction; total_weight
            # is unused by the kernel, so keep it replicated here.
            strategies.append(
                [
                    input_shard,
                    target_shard,
                    input_shard,
                    target_shard,
                    *weight_placement,
                    Replicate(),
                ]
            )
        else:
            # grad_out is a replicated scalar for reduced outputs.
            total_weight_placements: list[Placement] = [Replicate()]
            if reduction != Reduction.MEAN.value:
                # total_weight is only used for reduction="mean". For sum it is
                # unused, so a partial placement is also valid and avoids
                # unnecessary redistribution.
                total_weight_placements.append(Partial("sum"))

            for total_weight_placement in total_weight_placements:
                strategies.append(
                    [
                        input_shard,
                        Replicate(),
                        input_shard,
                        target_shard,
                        *weight_placement,
                        total_weight_placement,
                    ]
                )

    if reduction != Reduction.MEAN.value:
        # When total_weight is unused, also allow a replicated input/output
        # strategy that preserves Partial("sum") total_weight.
        strategies.append(
            [
                Replicate(),
                Replicate(),
                Replicate(),
                Replicate(),
                *weight_placement,
                Partial("sum"),
            ]
        )

    return strategies


_POINTWISE_LOSS_OPS = [
    aten.binary_cross_entropy.default,
    aten.binary_cross_entropy.out,
    aten.binary_cross_entropy_with_logits.default,
    aten.binary_cross_entropy_with_logits.out,
    aten.huber_loss.default,
    aten.huber_loss.out,
    aten.mse_loss.default,
    aten.mse_loss.out,
    aten.smooth_l1_loss.default,
    aten.smooth_l1_loss.out,
    aten.soft_margin_loss.default,
    aten.soft_margin_loss.out,
]
_POINTWISE_LOSS_BACKWARD_OPS = [
    aten.binary_cross_entropy_backward.default,
    aten.binary_cross_entropy_backward.grad_input,
    aten.huber_loss_backward.default,
    aten.huber_loss_backward.out,
    aten.mse_loss_backward.default,
    aten.mse_loss_backward.grad_input,
    aten.smooth_l1_loss_backward.default,
    aten.smooth_l1_loss_backward.grad_input,
    aten.soft_margin_loss_backward.default,
    aten.soft_margin_loss_backward.grad_input,
]
_BINARY_CROSS_ENTROPY_OPS = {
    aten.binary_cross_entropy.default,
    aten.binary_cross_entropy.out,
    aten.binary_cross_entropy_backward.default,
    aten.binary_cross_entropy_backward.grad_input,
}
_elementwise_single_dim_strategy = _common_pointwise_single_dim_strategy()


# op -> (position of its ``reduction`` argument, defaults of the positional
# arguments up to it), read once because op._schema.arguments copies every
# Argument on each access and the custom op handler below runs on every call of
# these ops.
_LOSS_REDUCTION_ARG = {
    op: next(
        (i, tuple(a.default_value for a in op._schema.arguments[: i + 1]))
        for i, a in enumerate(op._schema.arguments)
        if a.name == "reduction"
    )
    for op in _POINTWISE_LOSS_OPS + _POINTWISE_LOSS_BACKWARD_OPS
}
_MEAN_REDUCTION = Reduction.MEAN.value
_SUM_REDUCTION = Reduction.SUM.value


def _loss_reduction(op: torch._ops.OpOverload, args: Sequence[object]) -> object:
    """Return the value of the loss op's ``reduction`` argument."""
    idx, defaults = _LOSS_REDUCTION_ARG[op]
    return args[idx] if len(args) > idx else defaults[idx]


def _pointwise_loss_backward_handler(
    op_call: torch._ops.OpOverload,
    args: tuple[object, ...],
    kwargs: dict[str, object],
) -> object:
    """Run a "mean" loss backward as a "sum" one with grad_output / numel.

    The backward kernels divide by their input's numel for "mean", which on a
    shard is the local numel. Their result is linear in grad_output and the
    "mean" result is the "sum" one divided by numel, so this rewrite lets them
    run sharded; a DTensor's numel() is the global one. Scaling grad_output
    first rounds like autograd's backward of ``reduction="none"`` + ``.mean()``:
    in fp16 with a unit grad_output (no loss scaling), the scaled value is
    subnormal above 2^14 global elements and zero from about 2^25, where
    binary_cross_entropy's fused kernel, which divides last, rounds less. Other
    reductions, and the rewritten call itself, dispatch as usual.
    """
    if _loss_reduction(op_call, args) != _MEAN_REDUCTION:
        return NotImplemented
    reduction_idx, defaults = _LOSS_REDUCTION_ARG[op_call]
    # When ``reduction`` is omitted, so may be the positional arguments before it
    # (binary_cross_entropy_backward's weight); fill in their defaults so the
    # rewritten call can pass ``reduction`` positionally.
    args = (*args, *defaults[len(args) : reduction_idx])
    grad_output = cast(torch.Tensor, args[0])
    numel = cast(torch.Tensor, args[1]).numel()
    # aten.div.Scalar keeps numel a Python scalar; `grad_output / numel` would
    # wrap it in a tensor, which sends the division down DTensor's slower
    # dispatch path.
    args = (
        aten.div.Scalar(grad_output, numel),
        *args[1:reduction_idx],
        _SUM_REDUCTION,
        *args[reduction_idx + 1 :],
    )
    return op_call(*args, **kwargs)


def _pointwise_loss_full_mesh_strategy_filter(
    _mesh: DeviceMesh,
    _op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """Reject Partial("avg") outputs unless every rank holds the same number of
    input elements: averaging per-rank means is only correct then."""
    output_spec = output_specs[0] if isinstance(output_specs, tuple) else output_specs
    if output_spec is None or Partial("avg") not in output_spec.placements:
        return True
    return all(
        _is_spec_evenly_sharded_on_dim(spec, dim)
        for spec in input_specs
        for dim in range(spec.ndim)
    )


@register_single_dim_strategy(
    _POINTWISE_LOSS_OPS + _POINTWISE_LOSS_BACKWARD_OPS,
    schema_info=RuntimeSchemaInfo(2, static_kwargkey=["out", "grad_input"]),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=True,
    full_mesh_strategy_filter=_pointwise_loss_full_mesh_strategy_filter,
)
def pointwise_loss_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Losses that compute an elementwise loss and then apply ``reduction``.

    The forward kernel reduces its local shard, so "sum" and "mean" turn a
    sharded input into Partial("sum") and Partial("avg") outputs; the full-mesh
    filter keeps Partial("avg") to even shards. The backward kernels divide by
    the local numel for "mean", so no sharded rule is valid for them; DTensor
    runs them as "sum" instead (see _pointwise_loss_backward_handler).
    Otherwise the losses are elementwise in all their tensor arguments. An
    ``out`` or ``grad_input`` tensor takes the output's placement.
    """
    reduction = _loss_reduction(op, args_schema)
    is_backward = op in _POINTWISE_LOSS_BACKWARD_OPS
    if op in _BINARY_CROSS_ENTROPY_OPS:
        # The BCE kernels squeeze (grad,) input and target instead of broadcasting
        # them, so they only match the elementwise rule below when those have one
        # shape; a 0-d grad (reduction "sum" or "mean") broadcasts either way.
        shapes = [t.shape for t in args_schema[: 2 + is_backward] if len(t.shape)]
        if not all(guard_or_false(sym_eq(s, shapes[0])) for s in shapes[1:]):
            return []
    output_partial: Partial | None
    if is_backward:
        # The backward kernels treat every reduction other than "mean" like "sum".
        if reduction == Reduction.MEAN.value:
            return []
        output_partial = None
    elif reduction == Reduction.NONE.value:
        output_partial = None
    elif reduction == Reduction.SUM.value:
        output_partial = Partial("sum")
    elif reduction == Reduction.MEAN.value:
        output_partial = Partial("avg")
    else:
        return []

    strategies = _elementwise_single_dim_strategy(op, args_schema, kwargs_schema)
    if output_partial is not None:
        strategies = [[output_partial, *s[1:]] for s in strategies]
    num_out_kwargs = sum(isinstance(v, TensorMeta) for v in kwargs_schema.values())
    return [s + [s[0]] * num_out_kwargs for s in strategies]


@register_single_dim_strategy(
    [aten.native_layer_norm.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def layer_norm_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    normalized_shape = args_schema[1]
    weight_meta = args_schema[2]
    bias_meta = args_schema[3]

    axis = len(input_meta.shape) - len(normalize_to_torch_size(normalized_shape))

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for dim in range(axis):
        # [out, mean, rstd, input, weight?, bias?]
        rule: list[Placement | _ShardingPlaceholder] = [
            _ShardingPlaceholder(dim),  # out
            _ShardingPlaceholder(dim),  # mean
            _ShardingPlaceholder(dim),  # rstd
            _ShardingPlaceholder(dim),  # input
        ]
        if weight_meta is not None:
            rule.append(Replicate())
        if bias_meta is not None:
            rule.append(Replicate())
        strategies.append(rule)
    return strategies


@register_single_dim_strategy(
    [aten._fused_rms_norm.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def rms_norm_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    normalized_shape = args_schema[1]
    weight_meta = args_schema[2]

    axis = len(input_meta.shape) - len(normalize_to_torch_size(normalized_shape))

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for dim in range(axis):
        # [out, rrms, input, weight?]
        rule: list[Placement | _ShardingPlaceholder] = [
            _ShardingPlaceholder(dim),  # out
            _ShardingPlaceholder(dim),  # rrms
            _ShardingPlaceholder(dim),  # input
        ]
        if weight_meta is not None:
            rule.append(Replicate())
        strategies.append(rule)
    return strategies


@register_single_dim_strategy(
    [aten.native_layer_norm_backward.default],
    schema_info=RuntimeSchemaInfo(2),
)
def layer_norm_bwd_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder | None]]:
    input_meta = args_schema[1]
    normalized_shape = args_schema[2]
    # mean = args_schema[3], rstd = args_schema[4]
    weight_meta = args_schema[5]
    bias_meta = args_schema[6]
    output_mask = args_schema[7]
    compute_d_input = output_mask[0]
    compute_d_weight = weight_meta is not None and output_mask[1]
    compute_d_bias = bias_meta is not None and output_mask[2]

    axis = len(input_meta.shape) - len(normalize_to_torch_size(normalized_shape))

    strategies: list[list[Placement | _ShardingPlaceholder | None]] = []
    for dim in range(axis):
        # outputs: [d_input, d_weight, d_bias] — always 3 per schema
        # Masked-off outputs use None even if the corresponding input exists.
        rule: list[Placement | _ShardingPlaceholder | None] = [
            _ShardingPlaceholder(dim) if compute_d_input else None,
            Partial("sum") if compute_d_weight else None,
            Partial("sum") if compute_d_bias else None,
        ]
        # inputs: [grad_out, input, mean, rstd, weight?, bias?]
        rule.extend(
            [
                _ShardingPlaceholder(dim),  # grad_out
                _ShardingPlaceholder(dim),  # input
                _ShardingPlaceholder(dim),  # mean
                _ShardingPlaceholder(dim),  # rstd
            ]
        )
        if weight_meta is not None:
            rule.append(Replicate())
        if bias_meta is not None:
            rule.append(Replicate())
        strategies.append(rule)

    return strategies


@register_single_dim_strategy(
    [aten._fused_rms_norm_backward.default],
    schema_info=RuntimeSchemaInfo(2),
)
def rms_norm_bwd_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder | None]]:
    input_meta = args_schema[1]
    normalized_shape = args_schema[2]
    # rstd = args_schema[3]
    weight_meta = args_schema[4]
    output_mask = args_schema[5]
    compute_d_input = output_mask[0]
    compute_d_weight = weight_meta is not None and output_mask[1]

    axis = len(input_meta.shape) - len(normalize_to_torch_size(normalized_shape))

    strategies: list[list[Placement | _ShardingPlaceholder | None]] = []
    for dim in range(axis):
        # outputs: [d_input, d_weight] — always 2 per schema
        # Masked-off outputs use None even if the corresponding input exists.
        # inputs: [grad_out, input, rstd, weight?]
        rule: list[Placement | _ShardingPlaceholder | None] = [
            _ShardingPlaceholder(dim) if compute_d_input else None,
            Partial("sum") if compute_d_weight else None,
            _ShardingPlaceholder(dim),  # grad_out
            _ShardingPlaceholder(dim),  # input
            _ShardingPlaceholder(dim),  # rstd
        ]
        if weight_meta is not None:
            rule.append(Replicate())
        strategies.append(rule)

    return strategies


@register_single_dim_strategy(
    [aten.topk.default],
    schema_info=RuntimeSchemaInfo(2),
    allow_uneven_sharding=True,
)
def topk_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    topk_dim = cast(int, args_schema[2]) if len(args_schema) > 2 else -1
    return _shard_except_dim_strategy(
        _SORT_LIKE_N_PLACEMENTS, op, args_schema, kwargs_schema, active_dim=topk_dim
    )


@register_single_dim_strategy(
    aten.sort.default,
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def sort_default_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    sort_dim = cast(int, args_schema[1]) if len(args_schema) > 1 else -1
    return _shard_except_dim_strategy(
        _SORT_LIKE_N_PLACEMENTS, op, args_schema, kwargs_schema, active_dim=sort_dim
    )


@register_single_dim_strategy(
    aten.sort.stable,
    schema_info=RuntimeSchemaInfo(
        1,
        static_kwargkey=["dim", "descending", "stable"],
    ),
    allow_uneven_sharding=True,
)
def sort_stable_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    sort_dim = cast(int, kwargs_schema.get("dim", -1))
    return _shard_except_dim_strategy(
        _SORT_LIKE_N_PLACEMENTS, op, args_schema, kwargs_schema, active_dim=sort_dim
    )


@register_single_dim_strategy(
    [aten.histc.default],
    schema_info=RuntimeSchemaInfo(2),
    allow_uneven_sharding=True,
)
def histc_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    # histc supports sharded input -> partial output only when min/max are specified
    if len(args_schema) == 4:
        for dim in range(ndim):
            strategies.append([Partial(), _ShardingPlaceholder(dim)])
    return strategies


@register_single_dim_strategy(
    [aten.logsumexp.default],
    schema_info=RuntimeSchemaInfo(
        static_argnum=1,
        static_kwargkey=["keepdim"],
    ),
    allow_uneven_sharding=True,
)
def logsumexp_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    ndim = len(input_meta.shape)

    dim, keepdim = _dim_keepdim_from_schema(op, args_schema, kwargs_schema)
    dims = _infer_reduction_dims(dim, ndim, op)
    return _reduction_single_dim_strategy(
        args_schema,
        reduction_dims=dims,
        keep_dim=keepdim,
        reduction_linear=False,
        reduction_op="sum",
    )


_LINALG_NUM_PLACEMENTS = {
    # 1 in 1 out
    aten.cholesky_inverse.default: 2,
    aten.linalg_matrix_exp.default: 2,
    # 2 in 1 out
    aten.cholesky_solve.default: 3,
    aten.linalg_householder_product.default: 3,
    aten.linalg_solve_triangular.default: 3,
    # 3 in 1 out
    aten.linalg_ldl_solve.default: 4,
    aten.linalg_lu_solve.default: 4,
    aten.ormqr.default: 4,
    # 1 in 2 out
    aten.geqrf.default: 3,
    aten.linalg_cholesky_ex.default: 3,
    aten.linalg_eig.default: 3,
    aten.linalg_inv_ex.default: 3,
    # 2 in 2 out
    aten.triangular_solve.default: 4,
    # 1 in 3 out
    aten._linalg_det.default: 4,
    aten.linalg_ldl_factor_ex.default: 4,
    aten.linalg_lu.default: 4,
    aten.linalg_lu_factor_ex.default: 4,
    # 2 in 3 out
    aten.lu_unpack.default: 5,
    # 1 in 4 out
    aten._linalg_slogdet.default: 5,
    # 2 in 4 out
    aten._linalg_solve_ex.default: 6,
    # 1 in
    aten._linalg_check_errors.default: 1,
}


def _linalg_batch_dim_strategies(
    ndim: int, n_placements: int
) -> list[list[Placement | _ShardingPlaceholder]]:
    """Build single-dim strategies for linalg ops that operate on the last 1-2 dims.

    Returns sharding on each batch dim (all dims except the last 2), with all
    outputs and inputs sharded on the same dim.
    """
    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for dim in range(ndim - 2):
        strategies.append([_ShardingPlaceholder(dim)] * n_placements)
    return strategies


# Ops that do broadcasting of batch dims.
# op -> number of trailing non-batch dims per tensor input.
_LINALG_BROADCAST_TRAILING_NDIMS = {
    aten.cholesky_solve.default: (2, 2),
    aten.linalg_solve_triangular.default: (2, 2),
    aten.linalg_ldl_solve.default: (2, 1, 2),
    aten.linalg_lu_solve.default: (2, 1, 2),
    aten.triangular_solve.default: (2, 2),
}


def _linalg_broadcast_batch_dim_strategies(
    input_metas: list[TensorMeta],
    trailing: tuple[int, ...],
    output_from: tuple[int | None, ...],
) -> list[list[Placement | _ShardingPlaceholder]]:
    batch_shapes = [m.shape[: len(m.shape) - n] for m, n in zip(input_metas, trailing)]
    common_shape = torch.broadcast_shapes(*batch_shapes)
    dims_maps = [
        infer_broadcast_dims_map(common_shape, torch.Size(s)) for s in batch_shapes
    ]

    def place(d: int) -> Placement | _ShardingPlaceholder:
        # d == -1 means broadcast along this axis, so every rank needs it whole => Replicate.
        return _ShardingPlaceholder(d) if d >= 0 else Replicate()

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for dim in range(len(common_shape)):
        # An output carries the broadcast batch dims, or only those of one input.
        outs = [dim if src is None else dims_maps[src][dim] for src in output_from]
        ins = [dims_map[dim] for dims_map in dims_maps]
        strategies.append([place(d) for d in outs + ins])
    return strategies


def _solve_rhs_is_vector(a: TensorMeta, b: TensorMeta) -> bool | None:
    """Whether linalg.solve reads B as (a batch of) vectors; None if the shapes can't tell."""
    if len(b.shape) == 1:
        return True
    if len(b.shape) != len(a.shape) - 1:
        return False
    pairs = list(zip(b.shape, a.shape[:-1]))
    if all(guard_or_false(x == y) for x, y in pairs):
        return True
    return None if not any(guard_or_false(x != y) for x, y in pairs) else False


def _solve_ex_batch_dim_strategies(
    a: TensorMeta, b: TensorMeta
) -> list[list[Placement | _ShardingPlaceholder]]:
    vector = _solve_rhs_is_vector(a, b)
    if vector is None:
        return []
    trailing = (2, 1) if vector else (2, 2)
    # Outputs are (result, LU, pivots, info); LU, pivots and info only carry A's batch dims.
    return _linalg_broadcast_batch_dim_strategies([a, b], trailing, (None, 0, 0, 0))


def _get_ndim(tensor_meta: Any) -> int:
    if not isinstance(tensor_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(tensor_meta)}")
    return len(tensor_meta.shape)


@register_single_dim_strategy(
    [*_LINALG_BROADCAST_TRAILING_NDIMS, aten._linalg_solve_ex.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
    allow_unbacked_sharding=False,
)
@register_single_dim_strategy(
    [
        aten.cholesky_inverse.default,
        aten.linalg_matrix_exp.default,
        aten.linalg_householder_product.default,
        aten.ormqr.default,
        aten.geqrf.default,
        aten.linalg_cholesky_ex.default,
        aten.linalg_eig.default,
        aten.linalg_inv_ex.default,
        aten._linalg_det.default,
        aten.linalg_ldl_factor_ex.default,
        aten.linalg_lu.default,
        aten.linalg_lu_factor_ex.default,
        aten.lu_unpack.default,
        aten._linalg_slogdet.default,
        aten._linalg_check_errors.default,
    ],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def linalg_batch_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    ndim = _get_ndim(args_schema[0])
    if op not in _LINALG_NUM_PLACEMENTS:
        raise AssertionError(f"Expected op in _LINALG_NUM_PLACEMENTS, got {op}")

    n_placements = _LINALG_NUM_PLACEMENTS[op]
    metas = [arg for arg in args_schema if isinstance(arg, TensorMeta)]
    if op == aten._linalg_solve_ex.default:
        strategies = _solve_ex_batch_dim_strategies(*metas)
    elif op in _LINALG_BROADCAST_TRAILING_NDIMS:
        trailing = _LINALG_BROADCAST_TRAILING_NDIMS[op]
        output_from = (None,) * (n_placements - len(trailing))
        strategies = _linalg_broadcast_batch_dim_strategies(
            metas, trailing, output_from
        )
    else:
        strategies = _linalg_batch_dim_strategies(ndim, n_placements=n_placements)

    if op == aten.linalg_solve_triangular.default:
        # solve_triangular(A, B) -> result: linear in B
        strategies.append([Partial(), Replicate(), Partial()])
        strategies.append([Partial("avg"), Replicate(), Partial("avg")])
    elif op == aten.cholesky_solve.default:
        # cholesky_solve(B, A) -> result  (B is arg0)
        strategies.append([Partial(), Partial(), Replicate()])
    elif op == aten.linalg_lu_solve.default:
        # linalg_lu_solve(LU, pivots, B) -> result
        strategies.append([Partial(), Replicate(), Replicate(), Partial()])
    elif op == aten.linalg_ldl_solve.default:
        # linalg_ldl_solve(LD, pivots, B) -> result
        strategies.append([Partial(), Replicate(), Replicate(), Partial()])
    elif op == aten.ormqr.default:
        # ormqr(a, tau, C) -> result  (linear in C)
        strategies.append([Partial(), Replicate(), Replicate(), Partial()])
    elif op == aten._linalg_solve_ex.default:
        # _linalg_solve_ex(A, B) -> (result, LU, pivots, info)
        strategies.append(
            [Partial(), Replicate(), Replicate(), Replicate(), Replicate(), Partial()]
        )

    return strategies


# linalg_pinv(A, *, atol, rtol) cuts singular values below max(atol, rtol * sigma_max)
# per matrix. The optional atol/rtol tensors broadcast against A's batch dims, so
# the output batch shape is broadcast(A.shape[:-2], atol.shape, rtol.shape). Shard
# any dim of that batch shape; an input that broadcasts along it stays Replicate.
@register_single_dim_strategy(
    [aten.linalg_pinv.atol_rtol_tensor],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
)
def linalg_pinv_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # Each strategy lists tensor kwargs after A, in kwargs_schema order.
    tols = [
        v
        for k, v in kwargs_schema.items()
        if k in ("atol", "rtol") and isinstance(v, TensorMeta)
    ]
    shapes = [args_schema[0].shape[:-2], *(t.shape for t in tols)]
    batch_shape = torch.broadcast_shapes(*shapes)
    dims_maps = [infer_broadcast_dims_map(batch_shape, shape) for shape in shapes]

    def place(d: int) -> Placement | _ShardingPlaceholder:
        return _ShardingPlaceholder(d) if d >= 0 else Replicate()

    return [
        [_ShardingPlaceholder(dim), *(place(m[dim]) for m in dims_maps)]
        for dim in range(len(batch_shape))
    ]


# linalg_cross is pointwise on every dim except the cross-product dim (which
# must be size 3).  Shard on any other dim.
@register_single_dim_strategy(
    [aten.linalg_cross.default],
    schema_info=RuntimeSchemaInfo(1, ["dim"]),
    allow_uneven_sharding=True,
)
def linalg_cross_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    ndim = _get_ndim(args_schema[0])
    cross_dim = kwargs_schema.get("dim", -1) % ndim
    shapes = [arg.shape for arg in args_schema if isinstance(arg, TensorMeta)]
    common_shape = torch.broadcast_shapes(*shapes)
    dims_maps = [infer_broadcast_dims_map(common_shape, shape) for shape in shapes]

    def place(d: int) -> Placement | _ShardingPlaceholder:
        # d == -1 means broadcast along this axis, so every rank needs it whole => Replicate.
        return _ShardingPlaceholder(d) if d >= 0 else Replicate()

    strategies: list[list[Placement | _ShardingPlaceholder]] = []
    for dim in range(ndim):
        if dim != cross_dim:
            strategies.append([place(dim), *(place(m[dim]) for m in dims_maps)])
    return strategies


# ---------------------------------------------------------------------------
# Interpolation / upsample / pooling ops
#
# These ops operate on spatial dims and are safely shardable on batch (dim 0)
# and channel (dim 1). grid_sampler is batch-only because the grid tensor has
# no channel dimension.
# ---------------------------------------------------------------------------


# Nearest modes copy elements (forward) or sum gradients (backward), so
# Partial("sum") passes through for every dtype. Partial("avg") does too for
# the forward ops, but the backward ops sum several grad elements, and an
# integer average truncates per rank, so it needs non-integer (floating or
# complex) grads there.
_UPSAMPLE_NEAREST_FORWARD_OPS = [
    aten.upsample_nearest1d.default,
    aten.upsample_nearest2d.default,
    aten.upsample_nearest3d.default,
    aten._upsample_nearest_exact1d.default,
    aten._upsample_nearest_exact2d.default,
    aten._upsample_nearest_exact3d.default,
]
_UPSAMPLE_NEAREST_BACKWARD_OPS = [
    aten.upsample_nearest1d_backward.default,
    aten.upsample_nearest2d_backward.default,
    aten.upsample_nearest3d_backward.default,
    aten._upsample_nearest_exact1d_backward.default,
    aten._upsample_nearest_exact2d_backward.default,
    aten._upsample_nearest_exact3d_backward.default,
]
_UPSAMPLE_NEAREST_OPS = _UPSAMPLE_NEAREST_FORWARD_OPS + _UPSAMPLE_NEAREST_BACKWARD_OPS

# Interpolating modes weight and round, so they are linear only for floating
# dtypes.
_UPSAMPLE_INTERP_OPS = [
    # Forward ops
    aten._upsample_bilinear2d_aa.default,
    aten._upsample_bicubic2d_aa.default,
    aten._upsample_lanczos2d_aa.default,
    aten._upsample_inter_area2d.default,
    aten.upsample_bicubic2d.default,
    aten.upsample_bilinear2d.default,
    aten.upsample_linear1d.default,
    aten.upsample_trilinear3d.default,
    # Backward ops
    aten._upsample_bilinear2d_aa_backward.default,
    aten._upsample_bicubic2d_aa_backward.default,
    aten._upsample_lanczos2d_aa_backward.default,
    aten.upsample_bicubic2d_backward.default,
    aten.upsample_bilinear2d_backward.default,
    aten.upsample_linear1d_backward.default,
    aten.upsample_trilinear3d_backward.default,
]


@register_single_dim_strategy(
    _UPSAMPLE_NEAREST_OPS + _UPSAMPLE_INTERP_OPS,
    schema_info=RuntimeSchemaInfo(1),
    full_mesh_strategy_filter=_pool_full_mesh_strategy_filter,
)
def interp_upsample_1out_1in_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # 1 output + 1 input = 2 placements; shard on batch (0) and channel (1).
    strategies: list[list[Placement | _ShardingPlaceholder]] = [
        [_ShardingPlaceholder(0)] * 2,
        [_ShardingPlaceholder(1)] * 2,
    ]
    # The interpolating modes round integer (uint8) results, so partial inputs
    # must be reduced before resizing them. See _UPSAMPLE_NEAREST_OPS for the
    # nearest modes.
    dtype = cast(TensorMeta, args_schema[0]).dtype
    if dtype.is_floating_point:
        strategies.extend([[Partial("sum")] * 2, [Partial("avg")] * 2])
    elif op in _UPSAMPLE_NEAREST_OPS:
        strategies.append([Partial("sum")] * 2)
        # Only integer/bool grads truncate an average in the backward ops.
        if op in _UPSAMPLE_NEAREST_FORWARD_OPS or dtype.is_complex:
            strategies.append([Partial("avg")] * 2)
    return strategies


def _pixel_shuffle_input_granularity(
    op: torch._ops.OpOverload, factor: int
) -> list[int]:
    """Per-rank block size each of (C, H, W) must be a multiple of for the local op."""
    if op.overloadpacket == aten.pixel_shuffle:
        return [factor * factor, 1, 1]
    return [1, factor, factor]


def _pixel_shuffle_full_mesh_strategy_filter(
    mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    """Require equal per-rank blocks of C/H/W that are multiples of the granularity.

    The local kernel needs pixel_shuffle's local C to be a multiple of r^2 and
    pixel_unshuffle's local H/W to be multiples of r. Even blocks also make the
    output chunks (scaled by r^2 or r) line up with torch.chunk's layout.
    """
    input_spec = input_specs[0]
    shape = input_spec.shape
    ndim = len(shape)
    granularity = _pixel_shuffle_input_granularity(
        op_schema.op, cast(int, op_schema.args_schema[1])
    )
    num_shards = [1] * ndim
    for mesh_dim, placement in enumerate(input_spec.placements):
        if _is_shard_like(placement):
            if isinstance(placement, _StridedShard) and placement.dim >= ndim - 3:
                return False
            num_shards[placement.dim] *= mesh.size(mesh_dim)
    return all(
        guard_or_false(shape[ndim - 3 + i] % (num_shards[ndim - 3 + i] * g) == 0)
        for i, g in enumerate(granularity)
        if num_shards[ndim - 3 + i] > 1
    )


@register_single_dim_strategy(
    [aten.pixel_shuffle.default, aten.pixel_unshuffle.default],
    schema_info=RuntimeSchemaInfo(1),
    allow_uneven_sharding=True,
    full_mesh_strategy_filter=_pixel_shuffle_full_mesh_strategy_filter,
)
def pixel_shuffle_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # Every input dim maps to the same output dim (C, H, W are rescaled by the
    # factor, which the full-mesh filter checks). The op is a permutation of
    # elements, so every pending reduction passes through.
    ndim = _get_ndim(args_schema[0])
    strategies: list[list[Placement | _ShardingPlaceholder]] = [
        [_ShardingPlaceholder(dim)] * 2 for dim in range(ndim)
    ]
    for reduce_op in ("sum", "avg", "max", "min"):
        strategies.append([Partial(reduce_op)] * 2)
    return strategies


@register_single_dim_strategy(
    [
        aten.max_unpool2d.default,
        aten.max_unpool3d.default,
        aten._adaptive_avg_pool2d_backward.default,
        aten._adaptive_avg_pool3d_backward.default,
        aten.avg_pool2d_backward.default,
        aten.avg_pool3d_backward.default,
    ],
    schema_info=RuntimeSchemaInfo(1),
    full_mesh_strategy_filter=_pool_full_mesh_strategy_filter,
)
def interp_pool_1out_2in_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # 1 output + 2 inputs = 3 placements: [output, grad_output/self, self/indices]
    input_meta = cast(TensorMeta, args_schema[0])
    strategies: list[list[Placement | _ShardingPlaceholder]] = [
        [_ShardingPlaceholder(0)] * 3,
    ]
    spatial_rank = POOL_SPATIAL_RANK[op]
    if len(input_meta.shape) >= spatial_rank + 2:
        strategies.append([_ShardingPlaceholder(1)] * 3)
    if (
        op not in (aten.max_unpool2d.default, aten.max_unpool3d.default)
        and input_meta.dtype.is_floating_point
    ):
        # The avg-pool backward ops are linear in grad_output (for floating
        # dtypes; integer division truncates, as in the forward) and only read
        # the shape of self, so P(sum/avg) pass through. max_unpool is
        # excluded: overlapping windows give duplicate indices, and it
        # overwrites rather than accumulates at them, so summing per-rank
        # partial results would mix values from different duplicates.
        for reduce_op in ("sum", "avg"):
            p = Partial(reduce_op)
            strategies.append([p, p, Replicate()])
    return strategies


@register_single_dim_strategy(
    [
        aten.max_pool2d_with_indices_backward.default,
        aten.max_pool3d_with_indices_backward.default,
        aten.adaptive_max_pool2d_backward.default,
        aten.adaptive_max_pool3d_backward.default,
        aten.fractional_max_pool2d_backward.default,
        aten.fractional_max_pool3d_backward.default,
    ],
    schema_info=RuntimeSchemaInfo(1),
    full_mesh_strategy_filter=_pool_full_mesh_strategy_filter,
)
def pool_backward_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # max_pool/adaptive_max_pool backward ops: (grad_output, self, ..., indices) -> grad_input
    # 1 output + 3 tensor inputs = 4 placements
    input_meta = cast(TensorMeta, args_schema[0])
    strategies: list[list[Placement | _ShardingPlaceholder]] = [
        [_ShardingPlaceholder(0)] * 4,
    ]
    spatial_rank = POOL_SPATIAL_RANK[op]
    if len(input_meta.shape) >= spatial_rank + 2:
        strategies.append([_ShardingPlaceholder(1)] * 4)
    # The backward is linear in grad_output, so P(sum/avg) pass through.
    # indices must be replicated (integer positions, not reducible).
    # self is only used for shape, so replicate it too.
    r = Replicate()
    for reduce_op in ("sum", "avg"):
        p = Partial(reduce_op)
        strategies.append([p, p, r, r])
    return strategies


@register_single_dim_strategy(
    [aten.grid_sampler_2d.default, aten.grid_sampler_3d.default],
    schema_info=RuntimeSchemaInfo(1),
)
def grid_sampler_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # grid_sampler_{2,3}d(input[N,C,...], grid[N,...,{2,3}]) -> output[N,C,...]
    # grid has no channel dim, so only batch sharding applies to both inputs.
    # Linear in input: P(sum/avg) on input with replicated grid is valid.
    return [
        [_ShardingPlaceholder(0)] * 3,
        [Partial("sum"), Partial("sum"), Replicate()],
        [Partial("avg"), Partial("avg"), Replicate()],
    ]


@register_single_dim_strategy(
    [aten.grid_sampler_2d_backward.default, aten.grid_sampler_3d_backward.default],
    schema_info=RuntimeSchemaInfo(1),
)
def grid_sampler_backward_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder | None]]:
    # grid_sampler_{2,3}d_backward: 2 outputs (grad_input, grad_grid) + 3 inputs = 5 placements, batch-only
    # The native implementation only honors output_mask[0]; grad_grid is always computed.
    output_mask = args_schema[6]
    return [
        [
            _ShardingPlaceholder(0) if output_mask[0] else None,
            _ShardingPlaceholder(0),
            _ShardingPlaceholder(0),  # grad_output
            _ShardingPlaceholder(0),  # input
            _ShardingPlaceholder(0),  # grid
        ]
    ]


def _adjust_group_norm_scalars(
    input_specs: list[DTensorSpec], schema: OpSchema
) -> OpSchema:
    """Adjust N, C, HxW scalar args in native_group_norm to local values.

    native_group_norm(input, weight?, bias?, N, C, HxW, group, eps)
    The scalar args are derived from the global input shape by the Python frontend.
    When the input is sharded, we recompute them from the local input shape.
    """
    input_spec = input_specs[0]
    if input_spec.tensor_meta is None:
        raise AssertionError("input_spec must have tensor_meta")
    local_shape, _ = compute_local_shape_and_global_offset(
        input_spec.tensor_meta.shape,
        input_spec.mesh,
        input_spec.placements,
        skip_offset=True,
    )
    # N = local_shape[0], C = local_shape[1], HxW = product of remaining dims
    n_local = local_shape[0]
    c_local = local_shape[1]
    hxw_local = 1
    for d in local_shape[2:]:
        hxw_local *= d
    args = list(schema.args_schema)
    arg_indices = {arg.name: i for i, arg in enumerate(schema.op._schema.arguments)}
    for name, value in zip(
        ("N", "C", "HxW"),
        (n_local, c_local, hxw_local),
        strict=True,
    ):
        args[arg_indices[name]] = value
    return OpSchema(schema.op, tuple(args), schema.kwargs_schema)


# ---------------------------------------------------------------------------
# Normalization ops
#
# Batch norm reduces over batch (dim 0) + spatial dims (2+), keeping only
# channel (dim 1).  Channel-dim sharding is valid for both forward and
# backward: each shard processes independent channels.
#
# Group norm reduces over (C/groups, spatial) within each group per sample.
# Batch dim (0) is safe to shard — each sample is independent.
# ---------------------------------------------------------------------------

BATCH_NORM_3OUT_OPS = [
    aten.native_batch_norm.default,
    aten._native_batch_norm_legit.default,
    aten._native_batch_norm_legit.no_stats,
    aten._native_batch_norm_legit_no_training.default,
]

BATCH_NORM_4OUT_OPS = [
    aten._batch_norm_with_update.default,
    aten._batch_norm_no_update.default,
]


@register_single_dim_strategy(
    BATCH_NORM_3OUT_OPS + BATCH_NORM_4OUT_OPS,
    schema_info=RuntimeSchemaInfo(1),
)
def batch_norm_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # Batch norm normalizes per-channel (reduces over batch + spatial dims),
    # so channel-dim sharding is valid: each shard processes independent channels.
    # Unlike group_norm, batch_norm infers shapes from tensors (no scalar N/C/HxW).
    num_outputs = 4 if op in BATCH_NORM_4OUT_OPS else 3
    num_tensor_inputs = sum(isinstance(a, TensorMeta) for a in args_schema)
    # output [N,C,*] shards on dim 1; save_mean, save_invstd [C] shard on dim 0
    rule: list[Placement | _ShardingPlaceholder] = [_ShardingPlaceholder(1)]
    rule.extend([_ShardingPlaceholder(0)] * 2)  # save_mean, save_invstd
    if num_outputs == 4:
        rule.append(Replicate())  # reserve: opaque cuDNN workspace
    # input [N,C,*] shards on dim 1; weight, bias, running_mean, running_var [C] on dim 0
    rule.append(_ShardingPlaceholder(1))  # input
    rule.extend([_ShardingPlaceholder(0)] * (num_tensor_inputs - 1))
    return [rule]


@register_single_dim_strategy(
    [aten.native_batch_norm_backward.default],
    schema_info=RuntimeSchemaInfo(1),
)
def batch_norm_backward_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder | None]]:
    # Backward reduces over batch + spatial dims, orthogonal to the channel dim,
    # so channel sharding commutes with the op (same principle as forward).
    # Tensors are [N,C,*] -> Shard(1) or [C] -> Shard(0).
    output_mask = args_schema[9]
    num_tensor_inputs = sum(isinstance(a, TensorMeta) for a in args_schema)
    rule: list[Placement | _ShardingPlaceholder | None] = [
        _ShardingPlaceholder(1) if output_mask[0] else None,  # grad_input [N,C,*]
        _ShardingPlaceholder(0) if output_mask[1] else None,  # grad_weight [C]
        _ShardingPlaceholder(0) if output_mask[2] else None,  # grad_bias [C]
        _ShardingPlaceholder(1),  # grad_out [N,C,*]
        _ShardingPlaceholder(1),  # input [N,C,*]
    ]
    rule.extend([_ShardingPlaceholder(0)] * (num_tensor_inputs - 2))
    return [rule]


# The batch_norm ops whose selected strategy is checked: the ones with a
# single-dim strategy, their functional variants, and the ones DTensor propagates
# through their decompositions (cudnn, miopen and batch_norm_backward).
_BATCH_NORM_SINGLE_DIM_OPS = [
    *BATCH_NORM_3OUT_OPS,
    *BATCH_NORM_4OUT_OPS,
    aten.native_batch_norm_backward.default,
]
_BATCH_NORM_OPS = [
    *_BATCH_NORM_SINGLE_DIM_OPS,
    aten._native_batch_norm_legit_functional.default,
    aten._batch_norm_with_update_functional.default,
    aten.cudnn_batch_norm.default,
    aten.miopen_batch_norm.default,
    aten.batch_norm_backward.default,
    aten.cudnn_batch_norm_backward.default,
    aten.miopen_batch_norm_backward.default,
]
# auto_register_op_variants gives the out= overloads of the ops with a
# single-dim strategy that strategy, limited to the placements of their out
# tensors, so they are checked too.
_BATCH_NORM_OPS += [
    out_op
    for op in _BATCH_NORM_SINGLE_DIM_OPS
    for out_op, _ in _find_out_variant_overloads(op)
]
_BATCH_NORM_UPDATING_STATS_IN_PLACE = {
    aten.native_batch_norm,
    aten._native_batch_norm_legit,
    aten._batch_norm_with_update,
    aten.cudnn_batch_norm,
    aten.miopen_batch_norm,
}


def _batch_norm_selected_strategy_check(
    op_schema: OpSchema,
    schema_info: RuntimeSchemaInfo | None,
    candidates: OpStrategy,
    selected: OpSpec,
) -> list[OpSpec] | None:
    """Filter candidates when the selected strategy leaves some rank 0 channels.

    Channel shards follow torch.chunk (4 channels on 3 ranks: 2, 2, 0), and most
    batch_norm kernels reject 0 channels. Such a selection is replaced by the
    cheapest candidate that gives every rank channels and keeps where they are
    the running stats that training updates in place; if there is none, this
    raises. Not checked: _StridedShard channel dims and symbolic channel counts,
    whose empty shards has_empty_shard cannot see, and rules whose sharding cache
    key leaves out ``training``, whose result would be reused across training
    and eval.
    """
    op, input_spec = op_schema.op, op_schema.args_spec[0]
    selected_specs = selected.input_specs
    if selected_specs is None or not has_empty_shard(selected_specs[0], [1]):
        return None

    names = [arg.name for arg in op._schema.arguments]
    in_place = op.overloadpacket in _BATCH_NORM_UPDATING_STATS_IN_PLACE
    if in_place and "training" in names:
        if schema_info is None or schema_info.static_argnum > names.index("training"):
            return None
    args = dict(zip(names, op_schema.args_schema))
    args.update(op_schema.kwargs_schema)
    # The candidates' input_specs hold one spec per tensor arg in argument
    # order, so the running stats are found by their position among the args
    # that are DTensorSpecs (absent optional tensors have no spec).
    spec_names = [name for name in names if isinstance(args.get(name), DTensorSpec)]
    # Only in training do these ops update running_mean and running_var in
    # place; _batch_norm_with_update, which has no training argument, always
    # trains.
    kept: dict[str, DTensorSpec] = {}
    if in_place and args.get("training", True):
        kept = {
            name: cast(DTensorSpec, args[name])
            for name in ("running_mean", "running_var")
            if name in spec_names
        }
    kept_at = {spec_names.index(n): spec.placements for n, spec in kept.items()}
    keeping = [
        c
        for c in candidates.strategies
        if c.input_specs is not None
        and all(c.input_specs[i].placements == p for i, p in kept_at.items())
    ]
    eligible = [
        c
        for c in keeping
        if c.input_specs is not None and not has_empty_shard(c.input_specs[0], [1])
    ]
    if eligible:
        return eligible
    # The candidates of an out= overload keep its out tensors where they are, so
    # out tensors that are sharded, like running stats in training, are among
    # the tensors to replicate.
    outs = [n for n in spec_names if op._schema.arguments[names.index(n)].is_out]
    kept.update((n, cast(DTensorSpec, args[n])) for n in outs)
    msg = (
        f"{op}: no strategy gives every rank some of the input's "
        f"{input_spec.shape[1]} channels on mesh {tuple(input_spec.mesh.shape)}"
    )
    stuck = [n for n, spec in kept.items() if not spec.is_replicated()]
    if stuck:
        # A sharded tensor that this call writes in place has to be replicated.
        # More channels help only if some candidate keeps such tensors where
        # they are and the input is sharded on its channels.
        *rest, last = stuck
        tensors = f"{', '.join(rest)} and {last}" if rest else last
        msg += f" without moving {tensors}, which this call writes in place"
        msg += f". Replicate {tensors}"
        if keeping and any(p.is_shard(1) for p in input_spec.placements):
            msg += ", or give every rank at least one channel"
    raise RuntimeError(f"{msg}.")


@register_single_dim_strategy(
    [aten.native_group_norm.default],
    schema_info=RuntimeSchemaInfo(1),
)
def group_norm_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    # native_group_norm(input, weight?, bias?, N, C, HxW, group, eps) -> (out, mean, rstd)
    # Batch dim (0) is independent. The scalar N/C/HxW args are adjusted to local
    # values by _adjust_group_norm_scalars in the sharding propagation layer.
    num_tensor_inputs = sum(isinstance(a, TensorMeta) for a in args_schema)
    # 3 outputs + input all shard on batch dim
    placements: list[Placement | _ShardingPlaceholder] = [_ShardingPlaceholder(0)] * 4
    # weight and bias (if present) must be Replicate
    placements.extend([Replicate()] * (num_tensor_inputs - 1))
    return [placements]


@register_single_dim_strategy(
    [aten.native_group_norm_backward.default],
    schema_info=RuntimeSchemaInfo(1),
)
def group_norm_backward_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder | None]]:
    # native_group_norm_backward(grad_out, input, mean, rstd, weight?,
    #                            N, C, HxW, group, output_mask)
    output_mask = args_schema[-1]
    placements: list[Placement | _ShardingPlaceholder | None] = [
        _ShardingPlaceholder(0) if output_mask[0] else None,
        Partial("sum") if output_mask[1] else None,
        Partial("sum") if output_mask[2] else None,
        _ShardingPlaceholder(0),  # grad_out
        _ShardingPlaceholder(0),  # input
        _ShardingPlaceholder(0),  # mean
        _ShardingPlaceholder(0),  # rstd
    ]
    if args_schema[4] is not None:
        placements.append(Replicate())
    return [placements]


# Register scalar shape adjuster for group_norm so the sharding propagator
# rewrites the N/C/HxW args to local values when the input is sharded.
from torch.distributed.tensor._api import DTensor


DTensor._op_dispatcher.sharding_propagator.op_to_scalar_shape_adjuster[
    aten.native_group_norm.default
] = _adjust_group_norm_scalars
DTensor._op_dispatcher.sharding_propagator.op_to_scalar_shape_adjuster[
    aten.native_group_norm_backward.default
] = _adjust_group_norm_scalars
DTensor._op_dispatcher._custom_op_handlers.update(
    dict.fromkeys(_POINTWISE_LOSS_BACKWARD_OPS, _pointwise_loss_backward_handler)
)

DTensor._op_dispatcher.sharding_propagator._op_to_selected_strategy_check.update(
    dict.fromkeys(_BATCH_NORM_OPS, _batch_norm_selected_strategy_check)
)
