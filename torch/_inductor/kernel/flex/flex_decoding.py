# mypy: allow-untyped-defs
"""Triton Implementation of the flex_attention Kernel for short query length (FlexDecoding)"""

import functools
import logging
from typing import Any

import sympy

import torch
from torch._dynamo.device_interface import get_interface_for_device
from torch._inductor.virtualized import V
from torch.utils._sympy.functions import FloorDiv, Mod

from ... import config, ir
from ...ir import FixedLayout, FlexibleLayout
from ...lowering import empty, empty_strided, lowerings
from ...runtime.runtime_utils import ceildiv, is_power_of_2, next_power_of_2
from ...select_algorithm import (
    autotune_select_algorithm,
    SymbolicGridFn,
    TritonTemplate,
)
from ...utils import can_use_tma, use_flex_tdm_descriptor
from .common import (
    _flex_kernel_options_example,
    _flex_kernel_tuning_options,
    can_skip_boundary_checks,
    configs_within_example_budget,
    contiguous_last_dim,
    create_indices_fake,
    create_num_blocks_fake_generator,
    freeze_irnodes,
    get_fwd_subgraph_outputs,
    get_gqa_shared_heads,
    load_flex_template,
    maybe_realize,
    set_head_dim_values,
)


aten = torch.ops.aten
prims = torch.ops.prims

log = logging.getLogger(__name__)


def raise_flex_decoding_kernel_options_error(
    kernel_options: dict[str, Any],
    sparse_q_block_size: int,
    sparse_kv_block_size: int,
) -> None:
    formated_kernel_options = ", ".join(
        f"{name}={kernel_options[name]}"
        for name in ("BLOCK_M", "BLOCK_N", "GQA_SHARED_HEADS")
    )
    raise ValueError(
        "Invalid FlexAttention decode kernel options: BLOCK_M must be a multiple "
        "of GQA_SHARED_HEADS, SPARSE_Q_BLOCK_SIZE a multiple of BLOCK_M // "
        "GQA_SHARED_HEADS, and SPARSE_KV_BLOCK_SIZE a multiple of BLOCK_N. Got "
        f"SPARSE_Q_BLOCK_SIZE={sparse_q_block_size}, "
        f"SPARSE_KV_BLOCK_SIZE={sparse_kv_block_size}, and "
        f"{formated_kernel_options}. "
        "Pass compatible values with kernel_options. Available decode tuning "
        f"options are {_flex_kernel_tuning_options('decode')}. For example: "
        f"{_flex_kernel_options_example('decode')}. If you did not pin "
        "these options, compiling with mode='max-autotune-no-cudagraphs' "
        "tries more BLOCK_N values, which can fix a SPARSE_KV_BLOCK_SIZE "
        "mismatch (not a BLOCK_M one)."
    )


def _batch_invariant_single_token(seq_len_q) -> bool:
    """True under config.batch_invariant when the query length is statically 1, the
    only case where flex_decoding takes a dynamic batch and splits KV as for B=1."""
    return config.batch_invariant and V.graph.sizevars.statically_known_true(
        sympy.Eq(seq_len_q, 1)
    )


def _use_flex_decoding(query, kv_indices, value, kernel_options, enable_gqa) -> bool:
    """Decide which kernel to use, return true if use flex decoding kernel.
    Note:
       Since the number of splits is calculated based on the number of batch and head dims
       we need to ensure that the batch and head dims are statically known. Otherwise we just
       use the main flex_attention kernel. Under config.batch_invariant a dynamic batch may
       take this kernel for single-token decode (query length statically 1), whose number of
       splits does not depend on the batch size.
    """
    force_flex = kernel_options.get("FORCE_USE_FLEX_ATTENTION", False)

    # Decode eligibility is an optimization choice, not a user-visible contract,
    # so every predicate below uses guard_or_false (case 2 of Note [guard_or_]:
    # the program behaves equivalently whether we pick decode or the general
    # kernel). guard_or_false returns the real result when ShapeEnv can prove or
    # guard it, and conservatively returns False for an unprovable unbacked size.
    # We deliberately do NOT use torch._check here: failing to prove eligibility
    # must fall back to the general FlexAttention kernel, never impose a runtime
    # constraint on the user's shapes. We also do NOT use guard_or_true: an
    # unknown predicate should disable decode, not silently enable it.
    short_query_length = V.graph.sizevars.guard_or_false(
        sympy.Lt(query.get_size()[-2], 128)
    )
    non_zero_length = V.graph.sizevars.guard_or_false(sympy.Gt(query.get_size()[-2], 0))
    Bq, Bkv = query.get_size()[0], value.get_size()[0]
    supported_batch = isinstance(Bq, (int, sympy.Integer)) or (
        _batch_invariant_single_token(query.get_size()[-2])
        and V.graph.sizevars.guard_or_false(
            sympy.Or(sympy.Eq(Bq, Bkv), sympy.Eq(Bkv, 1))
        )
    )
    static_num_heads = isinstance(query.get_size()[1], (int, sympy.Integer))
    if enable_gqa:
        # in the current flex decoding triton kernel, grouped query heads for the
        # same kv head are handled by the same block. So it's hard to support different
        # kv num blocks for grouped query heads. We just fall back to main flex_attention
        # kernel where each query head is handled by a separate block.
        valid_block_mask_num_heads = V.graph.sizevars.guard_or_false(
            sympy.Eq(kv_indices.get_size()[1], 1)
        )
    else:
        valid_block_mask_num_heads = V.graph.sizevars.guard_or_false(
            sympy.Or(
                sympy.Eq(kv_indices.get_size()[1], 1),
                sympy.Eq(kv_indices.get_size()[1], query.get_size()[1]),
            )
        )

    # Like the batch and head checks above, only take decode for a statically known
    # GQA ratio; a symbolic one falls back to the main kernel, which guards on it.
    ratio = V.graph.sizevars.simplify(
        FloorDiv(query.get_size()[1], value.get_size()[1])
    )
    pw_of_two = isinstance(ratio, (int, sympy.Integer)) and is_power_of_2(int(ratio))

    out = (
        not force_flex
        and not kernel_options.get("OUTPUT_MAX", False)
        and short_query_length
        and supported_batch
        and static_num_heads
        and non_zero_length
        and valid_block_mask_num_heads
        and pw_of_two
    )
    log.debug(
        "Use flex decoding %s, force_flex_attention=%s, short_query_length=%s, supported_batch=%s, static_num_heads=%s",
        out,
        force_flex,
        short_query_length,
        supported_batch,
        static_num_heads,
    )
    return out


@SymbolicGridFn
def flex_decoding_grid(batch_size, kv_heads, gqa_group_size, seq_len_q, d_model, meta):
    """How is this kernel parallelized?
    We create a grid of (num_block_m * batch_size * kv_heads, 1, SPLIT_KV)
    Each block is responsible for iterating over blocks of keys and values calculating
    the local output for their tile of keys and values over all full length of query.
    groups of SPLIT_KV blocks then combine their output to produce the final result.
    Grid X is flattened, block_m fastest, since CUDA limits grid Y and Z to 65535.
    """

    BLOCK_M = meta["BLOCK_M"]
    num_block_m = ceildiv(seq_len_q * gqa_group_size, BLOCK_M)
    return (num_block_m * batch_size * kv_heads, 1, meta["SPLIT_KV"])


flex_decoding_template = TritonTemplate(
    name="flex_decoding",
    grid=flex_decoding_grid,
    source=load_flex_template("flex_decode")
    + load_flex_template("utilities")
    + load_flex_template("common"),
    always_freeze_layout=True,
)


def get_split_k(B: int, H: int, Mk: int, device: torch.device) -> int:
    interface = get_interface_for_device(device)
    num_SM = interface.get_multi_processor_count(device)
    bh = max(B * H, 1)  # NOTE: Handle B*h=0 case
    if not isinstance(bh, (int, sympy.Integer)):
        raise AssertionError("B and H must be concrete integers")
    split_k = num_SM // bh * 2  # Each SM should at least get one block.
    # TODO: workload evening at runtime for splits fully masked out.
    # Before we have runtime workload evening, assign 2 splits per SM.
    split_k = max(split_k, 1)

    return split_k


def create_flex_decoding_kernel(*args, out_dtype: torch.dtype, **kwargs):
    """Flex decode lowering that is optimized for small Q_LEN and GQA packing"""
    (
        query,
        key,
        value,
        block_mask,
        scale,
        kernel_options,
        score_mod_subgraph,
        mask_mod_subgraph,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    ) = args
    (
        _,  # q_length
        _,  # kv_length
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,  # full_kv_num_blocks,
        full_kv_indices,  # full_kv_indices,
        _,  # q_num_blocks
        _,  # q_indices
        _,  # full_q_num_blocks,
        _,  # full_q_indices,
        _,  # dq_write_order
        _,  # dq_write_order_full
        _,  # dq_kv_order
        _,  # dq_kv_order_spt
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
        _,
    ) = block_mask

    Bq, Hq, seq_len_q, qk_head_dim = query.get_size()
    Bkv, Hkv, seq_len_kv, v_head_dim = value.get_size()
    device = query.get_device()

    if not V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv) | sympy.Eq(Bkv, 1)):
        raise AssertionError(
            f"Bq and Bkv must broadcastable. Got Bq={Bq} and Bkv={Bkv}"
        )

    B = Bq
    kernel_options = dict(kernel_options)
    # Mark symbols in custom kernel options as static shapes and add guards.
    kernel_options = {
        k: V.graph.sizevars.guard_int(v) if isinstance(v, sympy.Symbol) else v
        for k, v in kernel_options.items()
    }

    seq_q_divisible = can_skip_boundary_checks(seq_len_q, SPARSE_Q_BLOCK_SIZE)
    seq_kv_divisible = can_skip_boundary_checks(seq_len_kv, SPARSE_KV_BLOCK_SIZE)
    if seq_q_divisible and seq_kv_divisible:
        kernel_options.setdefault("IS_DIVISIBLE", True)
    else:
        kernel_options.setdefault("IS_DIVISIBLE", False)

    # Calculate GQA head sharing
    gqa_shared_heads = get_gqa_shared_heads(Hq, Hkv)
    if not is_power_of_2(gqa_shared_heads):
        raise ValueError(
            "Number of shared query heads sharing the same KV head must be power of 2. "
        )
    kernel_options.setdefault("GQA_SHARED_HEADS", gqa_shared_heads)

    # Determine if there are "full" blocks where we only need to apply score_mod, and can skip mask_mod
    has_full_blocks = full_kv_num_blocks is not None
    kernel_options.setdefault("HAS_FULL_BLOCKS", has_full_blocks)
    if not has_full_blocks:
        # Create a placeholder full block list in case it is empty
        full_kv_num_blocks, full_kv_indices = (
            empty(0, device=device) for _ in range(2)
        )

    (
        query,
        key,
        value,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ]
    )
    kv_num_blocks = contiguous_last_dim(kv_num_blocks)
    kv_indices = contiguous_last_dim(kv_indices)
    if has_full_blocks:
        full_kv_num_blocks = contiguous_last_dim(full_kv_num_blocks)
        full_kv_indices = contiguous_last_dim(full_kv_indices)
    score_mod_other_buffers = maybe_realize(score_mod_other_buffers)
    mask_mod_other_buffers = maybe_realize(mask_mod_other_buffers)

    freeze_irnodes(score_mod_other_buffers)
    freeze_irnodes(mask_mod_other_buffers)

    choices: list[Any] = []
    dtype = key.get_dtype()
    head_dim = V.graph.sizevars.guard_int(key.get_size()[-1])

    # TODO: fix autotuning.

    kernel_options.setdefault("SM_SCALE", scale)
    if "SPLIT_KV" not in kernel_options:
        if _batch_invariant_single_token(seq_len_q):
            # Split as if B=1 so a row's KV partition and the cross-split combine do not
            # depend on the batch size. The cap bounds the [B, SPLIT_KV, Hq, 1, D] fp32
            # partial buffer that large batches pay for.
            split_kv = min(get_split_k(1, Hkv, seq_len_kv, device), 16)
        else:
            split_kv = get_split_k(B, Hkv, seq_len_kv, device)
        kernel_options["SPLIT_KV"] = split_kv
    MAX_SPLIT_KV = kernel_options["SPLIT_KV"]

    # create config dependent intermediate buffers
    buf_ACC_shape = [B, MAX_SPLIT_KV, Hq, seq_len_q, v_head_dim]
    buf_ML_shape = buf_ACC_shape[:-1]
    buf_M = empty_strided(
        buf_ML_shape,
        None,
        dtype=torch.float32,  # The rowmax is always stored in fp32 regardless of the input dtype
        device=device,
    )
    buf_L = empty_strided(
        buf_ML_shape,
        None,
        dtype=torch.float32,  # The intermediate sumexp is always stored in fp32 regardless of the input dtype
        device=device,
    )

    layout_acc = FixedLayout(
        device,
        torch.float32,
        buf_ACC_shape,
        FlexibleLayout.contiguous_strides(buf_ACC_shape),
    )

    set_head_dim_values(kernel_options, qk_head_dim, v_head_dim, V.graph.sizevars)

    # Mark SPARSE_Q_BLOCK_SIZE as static: the default BLOCK_M below depends on it.
    SPARSE_Q_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_Q_BLOCK_SIZE)
    kernel_options.setdefault(
        "BLOCK_M",
        (
            # m
            # if V.graph.sizevars.evaluate_expr(sympy.Lt(query.get_size()[-2], 0))
            # else  # Always use a BLOCK_M > 16 before Triton fix https://github.com/triton-lang/triton/pull/4061 is in pin
            # BLOCK_M tiles GQA-folded rows. Cap it at 128 rows (or GQA_SHARED_HEADS if larger):
            # bigger tiles overflow shared memory in fp32 and run 5-8x slower in bf16. Also cap
            # its BLOCK_M // GQA_SHARED_HEADS query positions at the largest power of two that
            # divides SPARSE_Q_BLOCK_SIZE, so every tile reads one sparse Q row. The 16-row floor
            # wins only when that cap is below 16 rows (e.g. 8-row sparse blocks without GQA);
            # the check below then rejects every config, as it did before.
            max(
                min(
                    next_power_of_2(
                        V.graph.sizevars.optimization_hint(seq_len_q) * gqa_shared_heads
                    ),
                    max(128, gqa_shared_heads),
                    gqa_shared_heads * (SPARSE_Q_BLOCK_SIZE & -SPARSE_Q_BLOCK_SIZE),
                ),
                1 if torch.xpu.is_available() else 16,
            )
        ),
    )

    query = ir.ExternKernel.realize_input(query)
    # Decide the layout before reading strides: the as_strided view below bakes them in.
    ir.as_storage_and_layout(query, freeze=True)
    stride_b, stride_hq, stride_seq_len_q, stride_qk_head_dim = query.get_stride()

    # Reshape query for GQA: [B, Hq, Mq, D] -> [B, Hkv, G, Mq, D]
    gqa_query_shape = (B, Hkv, gqa_shared_heads, seq_len_q, qk_head_dim)
    gqa_query_stride = (
        stride_b,
        stride_hq * gqa_shared_heads,
        stride_hq,
        stride_seq_len_q,
        stride_qk_head_dim,
    )
    query = lowerings[aten.as_strided](query, gqa_query_shape, gqa_query_stride)

    # TODO: This feels sketchy
    kernel_options.setdefault("SAFE_N_BOUNDARY", True)
    # Mark SPARSE_KV_BLOCK_SIZE as static shapes and add guards.
    SPARSE_KV_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_KV_BLOCK_SIZE)

    original_kernel_options = kernel_options.copy()

    # Default config for warp specialization
    num_consumer_groups, num_buffers_warp_spec = 0, 0
    invalid_block_options: dict[str, Any] | None = None

    input_nodes = [
        query,
        key,
        value,
        buf_M,
        buf_L,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
    ]
    configs = configs_within_example_budget(
        "flex_decoding",
        functools.partial(
            V.choices.get_flex_decode_configs, head_dim, dtype, device.type
        ),
        [*input_nodes, *score_mod_other_buffers, *mask_mod_other_buffers],
        layout_acc,
    )
    for conf in configs:
        cur_kernel_options = original_kernel_options.copy()
        # Remove prefix for forward kernels options and delete backward kernel options.
        for k in list(cur_kernel_options.keys()):
            if k.startswith("fwd_"):
                v = cur_kernel_options.pop(k)
                cur_kernel_options[k[4:]] = v
            if k.startswith("bwd_"):
                cur_kernel_options.pop(k)
        # The decode kernel has no XCC remap.
        cur_kernel_options.pop("NUM_XCCS", None)
        # Performance tuning
        cur_kernel_options.setdefault(
            "BLOCK_N", min(conf.block_n, SPARSE_KV_BLOCK_SIZE)
        )
        cur_kernel_options.setdefault("SPARSE_Q_BLOCK_SIZE", SPARSE_Q_BLOCK_SIZE)
        cur_kernel_options.setdefault("SPARSE_KV_BLOCK_SIZE", SPARSE_KV_BLOCK_SIZE)
        cur_kernel_options.setdefault("num_warps", conf.num_warps)
        cur_kernel_options.setdefault("num_stages", conf.num_stages)
        # After the fwd_ overrides: a pinned fwd_BLOCK_M changes which rows are
        # out of bounds, and the kernel skips its Q_LEN masks when this is True.
        cur_kernel_options.setdefault(
            "SAFE_M_BOUNDARY",
            Mod(seq_len_q * gqa_shared_heads, cur_kernel_options["BLOCK_M"]) == 0,
        )

        # BLOCK_M tiles GQA-folded rows: each tile covers BLOCK_M // GQA_SHARED_HEADS
        # query positions, and those must fit inside one sparse Q block.
        block_m = cur_kernel_options["BLOCK_M"]
        gqa_heads = cur_kernel_options["GQA_SHARED_HEADS"]
        if (
            block_m % gqa_heads != 0
            or cur_kernel_options["SPARSE_Q_BLOCK_SIZE"] % (block_m // gqa_heads) != 0
            or cur_kernel_options["SPARSE_KV_BLOCK_SIZE"]
            % cur_kernel_options["BLOCK_N"]
            != 0
        ):
            invalid_block_options = cur_kernel_options
            if len(configs) == 1:
                raise_flex_decoding_kernel_options_error(
                    cur_kernel_options,
                    SPARSE_Q_BLOCK_SIZE,
                    SPARSE_KV_BLOCK_SIZE,
                )
            continue

        if cur_kernel_options.get("num_consumer_groups", False):
            cur_kernel_options.setdefault("num_consumer_groups", num_consumer_groups)
            cur_kernel_options.setdefault(
                "num_buffers_warp_spec", num_buffers_warp_spec
            )

        # A default of True means "absent": omission keeps automatic selection,
        # while any explicit falsy value (False, 0, None) forces pointer loads.
        tdm_requested = bool(cur_kernel_options.get("USE_TMA", True))

        # ROCm reports device type "cuda", so route it exclusively. The generic
        # probe excludes HIP only in its CUDA arm, so it can read true on a ROCm
        # host and would then enable descriptors under NVIDIA's rules, skipping
        # the ROCm floor, the gfx1250 probe and the operand policy.
        if torch.version.hip is not None and key.get_device().type == "cuda":
            cur_kernel_options["USE_TMA"] = tdm_requested and use_flex_tdm_descriptor(
                key,
                value,
                block_shapes=[
                    (
                        cur_kernel_options["BLOCK_N"],
                        cur_kernel_options["QK_HEAD_DIM_ROUNDED"],
                    ),
                    (
                        cur_kernel_options["BLOCK_N"],
                        cur_kernel_options["V_HEAD_DIM_ROUNDED"],
                    ),
                ],
            )
        else:
            # Intel GPU enables TMA by default
            cur_kernel_options.setdefault("USE_TMA", bool(torch.xpu.is_available()))

            if cur_kernel_options["USE_TMA"] and not can_use_tma(query, key, value):
                cur_kernel_options["USE_TMA"] = False

        # Add ROCm-specific parameters if they exist in the config
        for attrib in ["kpack", "matrix_instr_nonkdim", "waves_per_eu"]:
            if hasattr(conf, attrib):
                cur_kernel_options[attrib] = getattr(conf, attrib)

        flex_decoding_template.maybe_append_choice(
            choices=choices,
            input_nodes=input_nodes,
            layout=layout_acc,
            subgraphs=[
                score_mod_subgraph,
                mask_mod_subgraph,
            ],
            mutated_inputs=[buf_M, buf_L],
            call_sizes=query.get_size(),
            **cur_kernel_options,
        )

    if not choices and invalid_block_options is not None:
        raise_flex_decoding_kernel_options_error(
            invalid_block_options,
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
        )

    input_gen_fns = {
        5: create_num_blocks_fake_generator(kv_indices),
        6: create_indices_fake,
        7: create_num_blocks_fake_generator(full_kv_indices),
        8: create_indices_fake,
    }

    buf_ACC, _ = autotune_select_algorithm(
        "flex_decoding",
        choices,
        # Use generated inputs because codegen can inline capture producers.
        list(choices[0].input_nodes) if choices else [],
        layout_acc,
        input_gen_fns=input_gen_fns,
    )

    # need subgraph inputs and outputs to analyze all symints used in flex attention
    buf_ACC.data.data.subgraph_inps = list(score_mod_other_buffers) + list(
        mask_mod_other_buffers
    )
    buf_ACC.data.data.subgraph_outs = get_fwd_subgraph_outputs(
        score_mod_subgraph, mask_mod_subgraph
    )

    # Reduction

    g_M = lowerings[aten.max](buf_M, dim=1, keepdim=True)[0]
    # See [Note] Handle fully masked out rows:
    # g_M Is the global max among split kv blocks.
    masked_rows = lowerings[aten.eq](g_M, -float("inf"))
    adj_M = lowerings[aten.sub](buf_M, g_M)
    adj_M = lowerings[aten.where](masked_rows, 0, adj_M)
    alpha = lowerings[aten.exp2](adj_M)

    buf_L = lowerings[aten.mul](buf_L, alpha)
    g_L = lowerings[aten.sum](buf_L, axis=1)
    masked_rows_squeezed = lowerings[aten.squeeze](masked_rows, dim=1)
    g_L = lowerings[aten.where](masked_rows_squeezed, 1.0, g_L)
    logsumexp = lowerings[aten.log2](g_L)
    logsumexp = lowerings[aten.add](logsumexp, lowerings[aten.squeeze](g_M, dim=1))

    alpha_unseq = lowerings[aten.unsqueeze](alpha, 4)
    buf_ACC = lowerings[aten.mul](buf_ACC, alpha_unseq)
    output = lowerings[aten.sum](buf_ACC, axis=1)
    L_unseq = lowerings[aten.unsqueeze](g_L, 3)
    output = lowerings[aten.div](output, L_unseq)
    output = lowerings[prims.convert_element_type](output, out_dtype)

    return (
        output,
        logsumexp,
    )
