# mypy: allow-untyped-defs
"""Lower CPU FlexAttention training to bounded-workspace C++ templates."""

import math

import sympy

import torch
from torch._inductor.codegen.cpp_flex_attention_training import (
    CppFlexAttentionTrainingTemplate,
)
from torch._inductor.ir import FixedLayout
from torch._inductor.lowering import full_like, slice_, to_dtype, view
from torch._inductor.select_algorithm import autotune_select_algorithm
from torch._inductor.virtualized import V
from torch.utils._sympy.numbers import int_oo
from torch.utils._sympy.value_ranges import ValueRanges

from .common import build_subgraph_buffer, create_placeholder, maybe_realize
from .flex_cpu import _realize_duplicate_buffer_inputs


def lower_cpu_training(
    query,
    key,
    value,
    score_graph,
    block_mask,
    scale,
    kernel_options,
    score_captures,
    mask_captures,
    *,
    backward_inputs=None,
    joint_graph=None,
):
    """Build score/mask subgraphs and unpack the native kernel's linear outputs."""
    if query.get_dtype() not in (torch.float32, torch.float16, torch.bfloat16):
        raise NotImplementedError(
            "CPU training kernels support float32, float16 and bfloat16"
        )
    if kernel_options.get("OUTPUT_MAX", False):
        raise NotImplementedError("Returning max scores is not supported on CPU.")
    device = query.get_device()
    dtype = torch.float32
    width = V.graph.sizevars.shape_env.create_unbacked_symint().node.expr
    rows = V.graph.sizevars.shape_env.create_unbacked_symint().node.expr
    for symbol in (rows, width):
        V.graph.sizevars.shape_env.var_to_range[symbol] = ValueRanges(1, int_oo)
    fake_buffers = []

    def placeholder(name, kind, size):
        result = create_placeholder(name, kind, device, size)
        fake_buffers.append(result.data.data)
        return result

    scalar_args = [placeholder("score", dtype, [rows, width])] + [
        placeholder(name, torch.int64, size)
        for name, size in (
            ("b", []),
            ("h", []),
            ("q_idx", [rows, 1]),
            ("kv_idx", [1, width]),
        )
    ]
    score_captures = maybe_realize(list(score_captures))
    mask_captures = maybe_realize(list(mask_captures))
    # Captures are ordinary tensor inputs. Scalar/SymInt captures require a
    # separate argument binding and are rejected rather than silently ignored.
    if any(not hasattr(x, "get_name") for x in score_captures + mask_captures):
        raise NotImplementedError(
            "CPU training kernels do not yet support scalar captures"
        )
    graphs = {
        "score": build_subgraph_buffer(scalar_args + score_captures, score_graph),
        "mask": build_subgraph_buffer(scalar_args[1:] + mask_captures, block_mask[-1]),
    }
    if joint_graph is not None:
        grad = placeholder("grad_score_mod", dtype, [rows, width])
        outputs = build_subgraph_buffer(
            scalar_args + [grad] + score_captures, joint_graph
        )
        if any(output is not None for output in outputs[5:]):
            raise NotImplementedError(
                "CPU training kernels do not support captured-buffer gradients"
            )
        graphs["joint"] = outputs[0]
    for buf in graphs.values():
        if buf is not None:
            buf.freeze_layout()
    pending = V.graph.sizevars.shape_env.pending_fresh_unbacked_symbols
    V.graph.sizevars.shape_env.pending_fresh_unbacked_symbols = [
        s for s in pending if s not in (rows, width)
    ]

    inputs = {"query": query, "key": key, "value": value}
    if backward_inputs is not None:
        out, lse, grad_out, grad_lse = backward_inputs
        inputs.update(
            out=out,
            lse=lse,
            grad_out=full_like(out, 0) if grad_out is None else grad_out,
            grad_lse=full_like(lse, 0) if grad_lse is None else grad_lse,
        )
    inputs.update(counts=block_mask[2], indices=block_mask[3])
    if block_mask[4] is not None:
        inputs.update(full_counts=block_mask[4], full_indices=block_mask[5])
    inputs.update({f"score_capture_{i}": buf for i, buf in enumerate(score_captures)})
    inputs.update({f"mask_capture_{i}": buf for i, buf in enumerate(mask_captures)})
    core_names = [name for name in inputs if "capture_" not in name]
    core_values = _realize_duplicate_buffer_inputs(
        maybe_realize([inputs[name] for name in core_names])
    )
    inputs.update(zip(core_names, core_values))
    qsize, ksize, vsize = (sympy.prod(x.get_size()) for x in (query, key, value))
    output_shape = [*query.get_size()[:-1], value.get_size()[-1]]
    osize = sympy.prod(output_shape)
    lse_shape = query.get_size()[:-1]
    lsize = sympy.prod(lse_shape)
    total = qsize + ksize + vsize if backward_inputs is not None else osize + lsize
    layout = FixedLayout(device, dtype, [total], [sympy.Integer(1)])
    q_block = V.graph.sizevars.guard_int(block_mask[-3])
    kv_block = V.graph.sizevars.guard_int(block_mask[-2])
    tile = math.gcd(128, kv_block)
    template = CppFlexAttentionTrainingTemplate(
        inputs,
        layout,
        graphs,
        fake_buffers,
        (rows, width),
        scale,
        q_block,
        kv_block,
        tile,
        backward_inputs is not None,
        score_captures,
        mask_captures,
    )
    choices = []
    template.maybe_append_choice(choices)
    packed, _ = autotune_select_algorithm(
        "flex_attention_cpu_training", choices, list(inputs.values()), layout
    )
    packed.data.data.subgraph_inps = score_captures + mask_captures
    packed.data.data.subgraph_outs = list(graphs.values())

    def unpack(start, size, shape, output_dtype):
        return to_dtype(
            view(slice_(packed, 0, start, start + size), shape), output_dtype
        )

    if backward_inputs is None:
        return (
            unpack(0, osize, output_shape, query.get_dtype()),
            unpack(osize, lsize, lse_shape, dtype),
            full_like(unpack(osize, lsize, lse_shape, dtype), 0),
        )
    return (
        unpack(0, qsize, query.get_size(), query.get_dtype()),
        unpack(qsize, ksize, key.get_size(), key.get_dtype()),
        unpack(qsize + ksize, vsize, value.get_size(), value.get_dtype()),
        tuple(None for _ in score_captures),
    )
