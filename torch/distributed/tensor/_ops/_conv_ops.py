# Copyright (c) Meta Platforms, Inc. and affiliates
# implement matrix related ops for distributed tensor

from typing import Any

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor._dtensor_spec import DTensorSpec, TensorMeta
from torch.distributed.tensor._op_schema import OpSchema, RuntimeSchemaInfo
from torch.distributed.tensor._ops.single_dim_strategy import (
    _ShardingPlaceholder,
    register_single_dim_strategy,
)
from torch.distributed.tensor.placement_types import (
    _StridedShard,
    Partial,
    Placement,
    Replicate,
    Shard,
)
from torch.fx.experimental.symbolic_shapes import guard_or_false


aten = torch.ops.aten


# Propagation uses these single-dim strategies for conv. The custom handlers in
# _tp_conv.py still handle runtime dispatch.


def _supports_last_dim_sharding(
    input_meta: TensorMeta,
    weight_meta: TensorMeta,
    stride: list[Any],
    padding: list[Any],
    dilation: list[Any],
    transposed: bool,
) -> bool:
    ndim = len(input_meta.shape)
    return (
        ndim == len(weight_meta.shape)
        and ndim in (3, 4, 5)
        and not transposed
        and guard_or_false(padding[-1] == 0)
        and guard_or_false(dilation[-1] == 1)
        and guard_or_false(stride[-1] == weight_meta.shape[-1])
    )


def _convolution_full_mesh_strategy_filter(
    mesh: DeviceMesh,
    op_schema: OpSchema,
    input_specs: list[DTensorSpec],
    _output_specs: DTensorSpec | tuple[DTensorSpec | None, ...],
) -> bool:
    packet = op_schema.op.overloadpacket
    if packet == aten.convolution:
        input_idx, stride_idx = 0, 3
    elif packet == aten.convolution_backward:
        input_idx, stride_idx = 1, 4
    else:
        raise AssertionError(f"Unexpected op {op_schema.op}")

    input_spec = input_specs[input_idx]
    last_dim = len(input_spec.shape) - 1
    last_dim_mesh_dims = [
        mesh_dim
        for mesh_dim, placement in enumerate(input_spec.placements)
        if placement.is_shard(last_dim)
    ]
    if not last_dim_mesh_dims:
        return True
    # The alignment check below only handles one mesh dimension sharding last_dim.
    if len(last_dim_mesh_dims) != 1:
        return False

    last_dim_mesh_dim = last_dim_mesh_dims[0]
    last_dim_placement = input_spec.placements[last_dim_mesh_dim]
    if not isinstance(last_dim_placement, Shard) or isinstance(
        last_dim_placement, _StridedShard
    ):
        return False

    stride = op_schema.args_schema[stride_idx]
    if not isinstance(stride, list):
        raise AssertionError(f"Expected stride list, got {type(stride)}")
    num_shards = mesh.size(last_dim_mesh_dim)
    if num_shards == 1:
        return True
    width = input_spec.shape[last_dim]
    shard_width, _ = Shard.local_shard_size_and_offset(width, num_shards, 0)
    last_shard_width, _ = Shard.local_shard_size_and_offset(
        width, num_shards, num_shards - 1
    )
    # _supports_last_dim_sharding guarantees kernel == stride, padding 0, dilation 1.
    return guard_or_false(shard_width % stride[-1] == 0) and guard_or_false(
        last_shard_width >= stride[-1]
    )


@register_single_dim_strategy(
    [aten.convolution.default],
    schema_info=RuntimeSchemaInfo(2),
    full_mesh_strategy_filter=_convolution_full_mesh_strategy_filter,
)
def convolution_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder]]:
    input_meta = args_schema[0]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    weight_meta = args_schema[1]
    if not isinstance(weight_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(weight_meta)}")
    bias_meta = args_schema[2]
    stride, padding, dilation = args_schema[3:6]
    transposed = args_schema[6]
    # [output, input, weight, (bias)]
    rule: list[Placement | _ShardingPlaceholder] = [
        _ShardingPlaceholder(0),  # output
        _ShardingPlaceholder(0),  # input
        Replicate(),  # weight
    ]
    if bias_meta is not None:
        rule.append(Replicate())  # bias
    strategies = [rule]

    if _supports_last_dim_sharding(
        input_meta, weight_meta, stride, padding, dilation, transposed
    ):
        last_dim = len(input_meta.shape) - 1
        last_dim_rule: list[Placement | _ShardingPlaceholder] = [
            Shard(last_dim),  # output
            Shard(last_dim),  # input
            Replicate(),  # weight
        ]
        if bias_meta is not None:
            last_dim_rule.append(Replicate())  # bias
        strategies.append(last_dim_rule)

    return strategies


@register_single_dim_strategy(
    [aten.convolution_backward.default],
    schema_info=RuntimeSchemaInfo(3),
    full_mesh_strategy_filter=_convolution_full_mesh_strategy_filter,
)
def convolution_backward_single_dim_strategy(
    op: torch._ops.OpOverload,
    args_schema: tuple[Any, ...],
    kwargs_schema: dict[str, Any],
) -> list[list[Placement | _ShardingPlaceholder | None]]:
    input_meta = args_schema[1]
    if not isinstance(input_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(input_meta)}")
    weight_meta = args_schema[2]
    if not isinstance(weight_meta, TensorMeta):
        raise AssertionError(f"Expected TensorMeta, got {type(weight_meta)}")
    bias_sizes = args_schema[3]
    stride, padding, dilation = args_schema[4:7]
    transposed = args_schema[7]
    has_bias = bias_sizes is not None
    # TODO: Respect output_mask by using None for masked outputs, as the all-Replicate
    # rule does. Until then, mixing that rule with these on a multi-dim mesh can fail.
    # outputs: [grad_input, grad_weight, grad_bias]
    # inputs: [grad_output, input, weight]
    rule: list[Placement | _ShardingPlaceholder | None] = [
        _ShardingPlaceholder(0),  # grad_input
        Partial("sum"),  # grad_weight
        Partial("sum") if has_bias else None,  # grad_bias
        _ShardingPlaceholder(0),  # grad_output
        _ShardingPlaceholder(0),  # input
        Replicate(),  # weight
    ]
    strategies = [rule]

    if _supports_last_dim_sharding(
        input_meta, weight_meta, stride, padding, dilation, transposed
    ):
        last_dim = len(input_meta.shape) - 1
        strategies.append(
            [
                Shard(last_dim),  # grad_input
                Partial("sum"),  # grad_weight
                Partial("sum") if has_bias else None,  # grad_bias
                Shard(last_dim),  # grad_output
                Shard(last_dim),  # input
                Replicate(),  # weight
            ]
        )

    return strategies
