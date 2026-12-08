# mypy: allow-untyped-defs
"""Triton Implementation of the flex_attention Kernel"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, cast, TYPE_CHECKING

import sympy

import torch
from torch._inductor.virtualized import V
from torch._logging import warning_once
from torch.fx.experimental.symbolic_shapes import statically_known_true, sym_eq
from torch.nn.attention.flex_attention import _Backend, _LARGE_SPARSE_BLOCK_SIZE
from torch.utils._sympy.functions import CeilDiv, FloorDiv, Max

from ... import config
from ...ir import (
    ComputedBuffer,
    ExternKernel,
    FixedLayout,
    is_dense_contiguous_storage_and_layout,
    StorageBox,
    TensorBox,
    TritonTemplateBuffer,
)
from ...lowering import empty, empty_strided, lowerings, register_lowering, to_dtype
from ...runtime.hints import DeviceProperties, get_warp_size
from ...runtime.runtime_utils import is_power_of_2
from ...select_algorithm import (
    autotune_select_algorithm,
    SymbolicGridFn,
    TritonTemplate,
)
from ...utils import _rocm_native_device_arch_name, can_use_tma, use_flex_tdm_descriptor
from . import flex_rocm_backward as rocm_backward
from .common import (
    _flex_kernel_options_example,
    _flex_kernel_tuning_options,
    build_subgraph_buffer,
    can_skip_boundary_checks,
    create_indices_fake,
    create_num_blocks_fake_generator,
    create_placeholder,
    freeze_irnodes,
    get_fwd_subgraph_outputs,
    infer_dense_strides,
    is_tensor_ir_node,
    load_flex_template,
    maybe_realize,
    realize_captures_for_cutedsl,
    set_head_dim_values,
    SubgraphResults,
)
from .flex_cpu import lower_cpu
from .flex_decoding import _use_flex_decoding, create_flex_decoding_kernel
from .flex_flash_attention import (
    _use_flex_flash_attention,
    _use_flex_flash_attention_backward,
    create_flex_flash_attention_backward_kernel,
    create_flex_flash_attention_kernel,
    has_unsupported_cpu_scalar_tensor_captures,
    is_trivial_mask_graph,
    is_trivial_score_graph,
)
from .flex_flydsl_attention import create_flydsl_flex_attention_kernel
from .flex_flydsl_backward import create_flydsl_flex_attention_backward_kernel
from .flex_rocm_backward_autotune import (
    prepare_backward_benchmark_requests,
    RocmBackwardChoiceCaller,
)


if TYPE_CHECKING:
    from ...heuristics.template.triton import FlexBwDConfig, FlexConfig


log = logging.getLogger(__name__)
aten = torch.ops.aten
prims = torch.ops.prims
Expr = sympy.Expr


def _append_flex_attention_backward_choices(
    choices,
    configs,
    input_nodes,
    subgraphs,
    layout,
    kernel_options,
    sparse_q_block_size,
    sparse_kv_block_size,
    *,
    mutated_inputs,
    split_available,
):
    """Preserve the fused hook ABI and prefer its custom pool over split execution."""
    default_choices = tuple(choices)
    choices = V.choices.append_flex_attention_backward_choices(
        choices,
        configs,
        list(input_nodes),
        list(subgraphs),
        layout,
        kernel_options,
        sparse_q_block_size,
        sparse_kv_block_size,
        mutated_inputs=list(mutated_inputs),
    )
    use_split = (
        split_available
        and len(choices) == len(default_choices)
        and all(actual is default for actual, default in zip(choices, default_choices))
    )
    return choices, use_split


def _sanitize_kernel_options_for_triton(
    kernel_options: dict[str, Any],
) -> tuple[dict[str, Any], _Backend]:
    """We always strip quotes around str values, we only need this in lowering, so we pop it here
    to avoid passing to triton constexpr dict
    """
    sanitized = dict(kernel_options)
    backend = cast(_Backend, sanitized.pop("BACKEND", "AUTO"))
    return sanitized, backend


def raise_flex_kernel_options_error(
    kernel_name: str,
    kernel_options: dict[str, Any],
    option_names: Sequence[str],
    sparse_q_block_size: int,
    sparse_kv_block_size: int,
) -> None:
    option_values = ", ".join(f"{name}={kernel_options[name]}" for name in option_names)
    raise ValueError(
        f"Invalid FlexAttention {kernel_name} kernel options: Q and KV block sizes "
        f"must be divisible by the selected tile sizes. Got "
        f"SPARSE_Q_BLOCK_SIZE={sparse_q_block_size}, "
        f"SPARSE_KV_BLOCK_SIZE={sparse_kv_block_size}, and {option_values}. "
        f"Pass compatible values with kernel_options. Available {kernel_name} "
        f"tuning options are {_flex_kernel_tuning_options(kernel_name)}. For example: "
        f"{_flex_kernel_options_example(kernel_name)}. If you did not pin "
        f"these options, and the default choice errors, compiling with "
        f"mode='max-autotune-no-cudagraphs' can also fix this by trying more "
        f"FlexAttention configs."
    )


def _check_flash_supported_scalar_captures(
    score_mod_other_buffers,
    mask_mod_other_buffers,
    *,
    backward: bool = False,
) -> None:
    if has_unsupported_cpu_scalar_tensor_captures(
        score_mod_other_buffers, mask_mod_other_buffers
    ):
        direction = " backward" if backward else ""
        raise RuntimeError(
            f"BACKEND='FLASH' but flash attention{direction} cannot be used: "
            "NYI: score_mod or mask_mod captures a 0-dim CPU tensor scalar. "
            "Workarounds: use BACKEND='TRITON' or pass the value as a tensor "
            "on device instead of capturing a CPU scalar tensor."
        )


@SymbolicGridFn
def flex_attention_grid(batch_size, q_heads, num_queries, d_model, meta, *, cdiv):
    """How is this kernel parallelized?
    We create a grid of (ceil_div(n_queries, query_block_size), batch_size, num_heads)
    Each block is responsible for iterating over blocks of keys and values calculating
    the final attention output. With NUM_XCCS the grid is flattened so the kernel
    can remap programs across XCCs.
    """
    if "NUM_XCCS" in meta:
        return (cdiv(num_queries, meta["BLOCK_M"]) * batch_size * q_heads, 1, 1)
    return (cdiv(num_queries, meta["BLOCK_M"]), batch_size, q_heads)


# Archs the remap is enabled on by default, where it has been benchmarked. The
# XCC count comes from the device, as it depends on the compute partition mode.
# TODO: add gfx1250 (MI450) once the remap is benchmarked there.
_XCC_REMAP_ARCHS = ("gfx942", "gfx950")


def _default_num_xccs(device: torch.device) -> int | None:
    if torch.version.hip is None or device.type != "cuda":
        return None
    if _rocm_native_device_arch_name(str(device)).split(":")[0] not in _XCC_REMAP_ARCHS:
        return None
    return DeviceProperties.create(device).xcc_count


# HIP's limit on total threads along a grid dimension, as in _check_max_grid_x.
_MAX_GRID_WORK_ITEMS = 2**31 - 1


def _set_num_xccs(
    kernel_options: dict[str, Any],
    default_num_xccs: int | None,
    num_programs: sympy.Expr,
    device: torch.device,
) -> sympy.Expr | None:
    """Set NUM_XCCS when the flattened grid fits. Returns the grid's work-item
    count when that was decided from the size hint, for _guard_num_xccs."""
    num_xccs = kernel_options.pop("NUM_XCCS", default_num_xccs)
    if num_xccs is None:
        return None
    if type(num_xccs) is not int or num_xccs < 0:
        raise ValueError(f"NUM_XCCS must be a non-negative int, got {num_xccs!r}")
    if num_xccs <= 1:
        return None
    sizevars = V.graph.sizevars
    work_items = num_programs * kernel_options["num_warps"] * get_warp_size(device)
    hinted = None
    if not sizevars.statically_known_leq(work_items, _MAX_GRID_WORK_ITEMS):
        # As in expr_fits_within_32bit: AOTI doesn't check guards, so a bounded
        # range must fit statically; otherwise decide on the hint. Unbacked
        # sizes have no hint and keep the 3D grid.
        if V.aot_compilation and sizevars.statically_known_true(work_items < 1e20):
            return None
        if not sizevars.shape_env.has_guarding_hint(work_items):
            return None
        if sizevars.guarding_hint_or_throw(work_items) > _MAX_GRID_WORK_ITEMS:
            return None
        hinted = work_items
    kernel_options["NUM_XCCS"] = num_xccs
    return hinted


def _guard_num_xccs(hinted_work_items: list[sympy.Expr]) -> None:
    # One guard on the largest remapped grid among the added choices, instead of
    # one per config, so a cached graph is only reused for inputs it fits.
    if hinted_work_items:
        largest = Max(*hinted_work_items)
        V.graph.sizevars.check_leq(largest, _MAX_GRID_WORK_ITEMS)


def set_float32_precision(kernel_options: dict[str, Any], dtype: torch.dtype) -> None:
    precision = torch.backends.cuda.matmul.fp32_precision
    if precision == "none":
        # Unset at every level of the per-backend hierarchy; the legacy
        # default is "highest". Do not fall back to the legacy getter,
        # which throws under mixed legacy/new API state.
        precision = "ieee"
    if dtype == torch.float32 and precision == "bfx9":
        # See Note [BF16x9 precision] in torch/_inductor/utils.py.
        warning_once(
            log,
            "FP32 FlexAttention does not support bfx9 precision; using IEEE precision instead.",
        )
        kernel_options["FLOAT32_PRECISION"] = "'ieee'"
        return
    precision = (
        "ieee"
        if precision == "ieee" or torch.version.hip or torch.mtia.is_available()
        else "tf32"
    )
    kernel_options.setdefault("FLOAT32_PRECISION", repr(precision))


flex_attention_template = TritonTemplate(
    name="flex_attention",
    grid=flex_attention_grid,
    source=load_flex_template("flex_attention")
    + load_flex_template("utilities")
    + load_flex_template("common"),
    always_freeze_layout=True,
)


@register_lowering(torch.ops.higher_order.flex_attention, type_promotion_kind=None)
def flex_attention(
    query,
    key,
    value,
    subgraph,
    block_mask,
    scale,
    kernel_options: dict[str, Any],
    score_mod_other_buffers,
    mask_mod_other_buffers,
):
    """The main lowering for the flex_attention hop
    This can currently lower to one of 4 templates:
    1. Base Triton Template
    2. Flex Decode Triton Template
    3. Cpu specific CPP template
    4. MPS specific Metal template
    """
    if query.get_device().type == "cpu":
        return lower_cpu(
            query,
            key,
            value,
            subgraph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )
    if query.get_device().type == "mps":
        from .flex_mps import lower_mps

        return lower_mps(
            query,
            key,
            value,
            subgraph,
            block_mask,
            scale,
            kernel_options,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )
    # below is cuda path if device is not cpu or mps
    # tl.dot does not support embedding size less than 16
    small_dqk = V.graph.sizevars.evaluate_expr(sympy.Lt(query.get_size()[-1], 16))
    small_dv = V.graph.sizevars.evaluate_expr(sympy.Lt(value.get_size()[-1], 16))
    if small_dqk or small_dv:
        raise NotImplementedError(
            f"NYI: embedding dimension of the query, key, and value must be "
            f"at least 16 but got E={query.get_size()[-1]} and Ev={value.get_size()[-1]}"
        )

    (
        _,  # q_length
        _,  # kv_length
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        _,  # dq_write_order (backward-only)
        _,  # dq_write_order_full (backward-only)
        _,  # dq_kv_order (backward-only)
        _,  # dq_kv_order_spt (backward-only)
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
        mask_graph,
    ) = block_mask

    kernel_options, backend = _sanitize_kernel_options_for_triton(kernel_options)
    rocm_backward._strip_rocm_query_tile_outer_options(kernel_options)
    for fp16_alias in (
        "ROCM_D128_FP16_COVERAGE",
        "fwd_ROCM_D128_FP16_COVERAGE",
        "bwd_ROCM_D128_FP16_COVERAGE",
    ):
        kernel_options.pop(fp16_alias, None)
    for fp32_balanced64_alias in (
        "ROCM_D128_FP32_BALANCED64_COVERAGE",
        "fwd_ROCM_D128_FP32_BALANCED64_COVERAGE",
        "bwd_ROCM_D128_FP32_BALANCED64_COVERAGE",
    ):
        kernel_options.pop(fp32_balanced64_alias, None)

    # Early check for FLASH backend: reject scalar captures that cannot be
    # represented by flash-attn aux_scalars before building subgraph buffers.
    if backend == "FLASH":
        _check_flash_supported_scalar_captures(
            score_mod_other_buffers, mask_mod_other_buffers
        )

    if backend == "FLASH":
        score_mod_other_buffers = realize_captures_for_cutedsl(score_mod_other_buffers)
        mask_mod_other_buffers = realize_captures_for_cutedsl(mask_mod_other_buffers)
    elif backend == "FLYDSL":
        score_mod_other_buffers = maybe_realize(score_mod_other_buffers)
        mask_mod_other_buffers = maybe_realize(mask_mod_other_buffers)

    placeholder_inps = [
        create_placeholder(name, dtype, query.get_device())
        for name, dtype in [
            ("score", query.get_dtype()),
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    subgraph_buffer = build_subgraph_buffer(
        placeholder_inps + list(score_mod_other_buffers), subgraph
    )
    freeze_irnodes(subgraph_buffer)

    mask_graph_placeholder_inps = [
        create_placeholder(name, dtype, query.get_device())
        for name, dtype in [
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    mask_graph_buffer = build_subgraph_buffer(
        mask_graph_placeholder_inps + list(mask_mod_other_buffers), mask_graph
    )
    freeze_irnodes(mask_graph_buffer)
    # Mark symbols in custom kernel options as static shapes and add guards.
    kernel_options = {
        k: V.graph.sizevars.guard_int(v) if isinstance(v, sympy.Symbol) else v
        for k, v in kernel_options.items()
    }
    set_float32_precision(kernel_options, query.get_dtype())
    enable_gqa = V.graph.sizevars.evaluate_expr(
        sympy.Ne(query.get_size()[1], key.get_size()[1]),
    )

    if backend == "FLYDSL":
        return create_flydsl_flex_attention_kernel(
            query=query,
            key=key,
            value=value,
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            full_kv_num_blocks=full_kv_num_blocks,
            full_kv_indices=full_kv_indices,
            subgraph=subgraph,
            mask_graph=mask_graph,
            score_mod_other_buffers=score_mod_other_buffers,
            mask_mod_other_buffers=mask_mod_other_buffers,
            scale=scale,
            sparse_q_block_size=SPARSE_Q_BLOCK_SIZE,
            sparse_kv_block_size=SPARSE_KV_BLOCK_SIZE,
            subgraph_buffer=subgraph_buffer,
            mask_graph_buffer=mask_graph_buffer,
            write_max_scores=kernel_options.get("OUTPUT_MAX", True),
        )

    can_use_decode = _use_flex_decoding(
        query, kv_indices, value, kernel_options, enable_gqa
    )
    use_decode = (backend == "TRITON_DECODE") or (backend == "AUTO" and can_use_decode)

    if backend == "TRITON_DECODE" and not can_use_decode:
        raise RuntimeError(
            "BACKEND='TRITON_DECODE' was specified but flex_decoding cannot be used for this input. "
            "flex_decoding is only available for short sequence lengths with specific configurations."
        )

    if use_decode:
        return create_flex_decoding_kernel(
            query,
            key,
            value,
            block_mask,
            scale,
            kernel_options,
            subgraph_buffer,
            mask_graph_buffer,
            score_mod_other_buffers,
            mask_mod_other_buffers,
        )

    (
        query,
        key,
        value,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
        ]
    )

    if _use_flex_flash_attention(
        subgraph,
        mask_graph,
        kernel_options,
        num_score_mod_placeholders=len(placeholder_inps),
        backend=backend,
    ):
        return create_flex_flash_attention_kernel(
            query,
            key,
            value,
            block_mask,
            scale,
            kernel_options,
            subgraph_buffer,
            mask_graph_buffer,
            score_mod_other_buffers,
            mask_mod_other_buffers,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
            mask_graph=mask_graph,
            subgraph=subgraph,
        )

    score_mod_other_buffers = maybe_realize(score_mod_other_buffers)
    mask_mod_other_buffers = maybe_realize(mask_mod_other_buffers)

    freeze_irnodes(score_mod_other_buffers)
    freeze_irnodes(mask_mod_other_buffers)

    Bq, Hq, seq_len_q, qk_head_dim = query.get_size()
    Bkv, Hkv, seq_len_kv, v_head_dim = value.get_size()
    if not V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv) | sympy.Eq(Bkv, 1)):
        raise AssertionError(
            f"Bq and Bkv must be broadcastable. Got Bq={Bq} and Bkv={Bkv}"
        )
    if not V.graph.sizevars.evaluate_expr(sympy.Gt(seq_len_q, 0)):
        raise AssertionError("Query length must be greater than 0")
    if not V.graph.sizevars.evaluate_expr(sympy.Gt(seq_len_kv, 0)):
        raise AssertionError("Key length must be greater than 0")

    B = Bq

    seq_q_divisible = can_skip_boundary_checks(seq_len_q, SPARSE_Q_BLOCK_SIZE)
    seq_kv_divisible = can_skip_boundary_checks(seq_len_kv, SPARSE_KV_BLOCK_SIZE)
    if seq_q_divisible and seq_kv_divisible:
        kernel_options.setdefault("IS_DIVISIBLE", True)
    else:
        kernel_options.setdefault("IS_DIVISIBLE", False)

    # NB it is okay that the v_head_dim is different
    # We are using these to match fill order of the output.
    q_strides = query.get_stride()
    # Construct output layout with strides matching the query.
    out_size = [B, Hq, seq_len_q, v_head_dim]
    out_strides = infer_dense_strides(out_size, q_strides)

    layout = FixedLayout(
        query.get_device(),
        query.get_dtype(),
        [B, Hq, seq_len_q, v_head_dim],
        stride=[sympy.sympify(s) for s in out_strides],
    )
    # see NOTE:[TritonTemplates with multiple outputs]
    logsumexp_shape = [B, Hq, seq_len_q]
    logsumexp = empty_strided(
        logsumexp_shape,
        None,
        dtype=torch.float32,  # The logsumexp is always stored in fp32 regardless of the input dtype
        device=query.get_device(),
    )
    max_scores = empty_strided(
        logsumexp_shape,  # Same shape as logsumexp
        None,
        dtype=torch.float32,  # The max scores are always stored in fp32 regardless of the input dtype
        device=query.get_device(),
    )
    kernel_options.setdefault("SM_SCALE", scale)

    # Determine GQA broadcast factor.
    gqa_shared_heads = FloorDiv(Hq, Hkv)
    kernel_options.setdefault("GQA_SHARED_HEADS", gqa_shared_heads)

    # Inside of Triton kernel, only apply partial masking if partial blocks are computed.
    # full_kv_num_blocks is None if partial blocks are not computed
    has_full_blocks = full_kv_num_blocks is not None
    kernel_options.setdefault("HAS_FULL_BLOCKS", has_full_blocks)
    if not has_full_blocks:
        full_kv_num_blocks, full_kv_indices = (
            empty(0, device=query.get_device()) for _ in range(2)
        )

    set_head_dim_values(kernel_options, qk_head_dim, v_head_dim, V.graph.sizevars)

    choices: list[Any] = []

    dtype = query.get_dtype()
    head_dim = V.graph.sizevars.guard_int(query.get_size()[-1])
    # Mark SPARSE_KV_BLOCK_SIZE & SPARSE_Q_BLOCK_SIZE as static shapes and add guards.
    SPARSE_KV_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_KV_BLOCK_SIZE)
    SPARSE_Q_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_Q_BLOCK_SIZE)

    unrefined_configs: list[FlexConfig] = V.choices.get_flex_attention_fwd_configs(
        head_dim,
        seq_len_q,
        dtype,
        query.get_device().type,
        V.graph.sizevars.guard_int(v_head_dim),
    )
    # Not a top-level import: the heuristics module imports kernel templates,
    # and importing the kernel package imports this module.
    from ...heuristics.template.triton import FlexAttentionConfigContext

    context = FlexAttentionConfigContext(
        batch_size=B,
        kv_batch_size=Bkv,
        num_heads=Hq,
        num_kv_heads=Hkv,
        seq_len_q=seq_len_q,
        seq_len_kv=seq_len_kv,
        qk_head_dim=qk_head_dim,
        v_head_dim=v_head_dim,
        qk_head_dim_rounded=kernel_options["QK_HEAD_DIM_ROUNDED"],
        v_head_dim_rounded=kernel_options["V_HEAD_DIM_ROUNDED"],
        dtype=dtype,
        key_dtype=key.get_dtype(),
        value_dtype=value.get_dtype(),
        device=query.get_device(),
        inputs_contiguous=all(
            is_dense_contiguous_storage_and_layout(node) for node in (query, key, value)
        ),
        is_noop_block_mask=(
            not has_full_blocks
            and SPARSE_Q_BLOCK_SIZE == _LARGE_SPARSE_BLOCK_SIZE
            and SPARSE_KV_BLOCK_SIZE == _LARGE_SPARSE_BLOCK_SIZE
            and is_trivial_mask_graph(mask_graph.graph_module)
        ),
        score_mod_reads_buffers=bool(score_mod_other_buffers),
        kernel_options=MappingProxyType(dict(kernel_options)),
    )
    configs = V.choices.refine_flex_attention_fwd_configs(unrefined_configs, context)
    if unrefined_configs and not configs:
        raise RuntimeError(
            f"{type(V.choices).__name__}.refine_flex_attention_fwd_configs returned "
            "no configs for a non-empty pool"
        )

    original_kernel_options = kernel_options.copy()
    device = query.get_device()
    default_num_xccs = _default_num_xccs(device)
    hinted_work_items: list[sympy.Expr] = []
    # Default config for warp specialization
    num_consumer_groups, num_buffers_warp_spec = 0, 0
    invalid_block_options: dict[str, Any] | None = None

    for conf in configs:
        cur_kernel_options = original_kernel_options.copy()
        # Performance tuning
        # Triton parameters
        # Remove prefix for forward kernels options and delete backward kernel options.
        for k in list(cur_kernel_options.keys()):
            if k.startswith("fwd_"):
                v = cur_kernel_options.pop(k)
                cur_kernel_options[k[4:]] = v
            if k.startswith("bwd_"):
                cur_kernel_options.pop(k)
        cur_kernel_options.setdefault("num_stages", conf.num_stages)
        cur_kernel_options.setdefault("num_warps", conf.num_warps)
        if cur_kernel_options.get("num_consumer_groups", False):
            cur_kernel_options.setdefault("num_consumer_groups", num_consumer_groups)
            cur_kernel_options.setdefault(
                "num_buffers_warp_spec", num_buffers_warp_spec
            )

        # Shrink default tiles to fit smaller pow2 sparse block sizes;
        # user-pinned tiles and non-pow2 sparse sizes still error out below.
        block_m, block_n = conf.block_m, conf.block_n
        if len(configs) == 1 and all(
            is_power_of_2(s) and s >= 16
            for s in (SPARSE_Q_BLOCK_SIZE, SPARSE_KV_BLOCK_SIZE)
        ):
            block_m = min(block_m, SPARSE_Q_BLOCK_SIZE)
            block_n = min(block_n, SPARSE_KV_BLOCK_SIZE)
        cur_kernel_options.setdefault("BLOCK_M", block_m)
        cur_kernel_options.setdefault("BLOCK_N", block_n)

        # Blocksparse options
        cur_kernel_options.setdefault("SPARSE_Q_BLOCK_SIZE", SPARSE_Q_BLOCK_SIZE)
        cur_kernel_options.setdefault("SPARSE_KV_BLOCK_SIZE", SPARSE_KV_BLOCK_SIZE)

        if (
            cur_kernel_options["SPARSE_KV_BLOCK_SIZE"] % cur_kernel_options["BLOCK_N"]
            != 0
            or cur_kernel_options["SPARSE_Q_BLOCK_SIZE"] % cur_kernel_options["BLOCK_M"]
            != 0
        ):
            invalid_block_options = cur_kernel_options
            if len(configs) == 1:
                raise_flex_kernel_options_error(
                    "forward",
                    cur_kernel_options,
                    ("BLOCK_M", "BLOCK_N"),
                    SPARSE_Q_BLOCK_SIZE,
                    SPARSE_KV_BLOCK_SIZE,
                )
            continue

        # Descriptor selection runs after the tile rejection above so a config
        # that is about to be discarded cannot install descriptor range bounds.
        #
        # A default of True means "absent": omission keeps automatic selection,
        # while any explicit falsy value (False, 0, None) forces pointer loads.
        tdm_requested = bool(cur_kernel_options.get("USE_TMA", True))

        # ROCm reports device type "cuda", so route it exclusively. The generic
        # probe excludes HIP only in its CUDA arm, so it can read true on a ROCm
        # host and would then enable descriptors under NVIDIA's rules, skipping
        # the ROCm floor, the gfx1250 probe and the operand policy.
        if torch.version.hip is not None and query.get_device().type == "cuda":
            cur_kernel_options["USE_TMA"] = tdm_requested and use_flex_tdm_descriptor(
                query,
                key,
                value,
                block_shapes=[
                    (
                        cur_kernel_options["BLOCK_M"],
                        cur_kernel_options["QK_HEAD_DIM_ROUNDED"],
                    ),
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

        # ROCm specific kernargs
        for attrib in ["kpack", "matrix_instr_nonkdim", "waves_per_eu"]:
            if hasattr(conf, attrib):
                cur_kernel_options[attrib] = getattr(conf, attrib)

        num_programs = CeilDiv(seq_len_q, cur_kernel_options["BLOCK_M"]) * Bq * Hq
        hinted = _set_num_xccs(
            cur_kernel_options, default_num_xccs, num_programs, device
        )

        error = flex_attention_template.maybe_append_choice(
            choices=choices,
            input_nodes=[
                query,
                key,
                value,
                logsumexp,
                max_scores,
                kv_num_blocks,
                kv_indices,
                full_kv_num_blocks,
                full_kv_indices,
            ],
            layout=layout,
            subgraphs=[
                subgraph_buffer,
                mask_graph_buffer,
            ],
            mutated_inputs=[
                logsumexp,
                max_scores,
            ],
            call_sizes=query.get_size(),
            **cur_kernel_options,
        )
        if error is not None and len(configs) == 1:
            raise error
        if error is None and hinted is not None:
            hinted_work_items.append(hinted)
    _guard_num_xccs(hinted_work_items)

    # Let the active choices handler append any backend-specific flex-attention
    # template choices (e.g. TLX on Blackwell in fbcode). No-op by default.
    choices = V.choices.append_flex_attention_choices(
        choices,
        unrefined_configs,
        [
            query,
            key,
            value,
            logsumexp,
            max_scores,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
        ],
        [subgraph_buffer, mask_graph_buffer],
        layout,
        original_kernel_options,
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
    )

    if not choices and invalid_block_options is not None:
        raise_flex_kernel_options_error(
            "forward",
            invalid_block_options,
            ("BLOCK_M", "BLOCK_N"),
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
        )

    input_gen_fns = {
        5: create_num_blocks_fake_generator(kv_indices),
        6: create_indices_fake,
        7: create_num_blocks_fake_generator(full_kv_indices),
        8: create_indices_fake,
    }

    out, _ = autotune_select_algorithm(
        "flex_attention",
        choices,
        # Use generated inputs because codegen can inline capture producers.
        list(choices[0].input_nodes) if choices else [],
        layout,
        input_gen_fns=input_gen_fns,
    )

    # need subgraph inputs and outputs to analyze all symints used in flex attention
    out.data.data.subgraph_inps = list(score_mod_other_buffers) + list(
        mask_mod_other_buffers
    )
    out.data.data.subgraph_outs = get_fwd_subgraph_outputs(
        subgraph_buffer, mask_graph_buffer
    )

    return (out, logsumexp, max_scores)


# ---------------------------- Backward HOP Implementation ----------------------------


@SymbolicGridFn
def flex_attention_backward_grid(
    batch_size, q_heads, num_queries, d_model, kv_heads, num_key_value, meta, *, cdiv
):
    """How is this kernel parallelized?
    We create a grid of (ceil_div(n_queries, query_block_size) * heads_ratio + ceil_div(n_kv, kv_block_size), batch_size, kv_heads)
    Currently this is only parallelizing over batch* kv_heads, but we can, and want to
    parallelize over ceil_div(q_heads//kv_heads * num_key_value, key_value_block_size).
    To do this will either require atomic updates to some grad values or to have a two pass kernel design.
    With NUM_XCCS the grid is flattened so the kernel can remap programs across XCCs.
    """
    q_pids = cdiv(num_queries, meta["BLOCK_M2"]) * (q_heads // kv_heads)
    num_pids = q_pids + cdiv(num_key_value, meta["BLOCK_N1"])
    if "NUM_XCCS" in meta:
        return (num_pids * batch_size * kv_heads, 1, 1)
    return (num_pids, batch_size, kv_heads)


flex_attention_backward_template = TritonTemplate(
    name="flex_attention_backward",
    grid=flex_attention_backward_grid,
    source=load_flex_template("flex_backwards") + load_flex_template("utilities"),
    always_freeze_layout=True,
)


def _fuse_nested_index_backward(joint_graph: torch.fx.GraphModule) -> None:
    r"""Fuse the backward of table[i][j] into one scatter for table[i, j]."""
    from torch._inductor.pattern_matcher import (
        CallFunction,
        KeywordArg,
        Match,
        PatternMatcherPass,
        register_graph_pattern,
    )

    scatter = torch.ops.flex_lib.zeros_and_scatter.default
    patterns = PatternMatcherPass(pass_name="flex_attention_index_backward")

    def same_shape(match: Match) -> bool:
        args = match.kwargs
        shapes = (args["shape"][len(args["indices"]) :], args["inner_shape"])
        remaining, inner = torch.fx.map_arg(shapes, lambda n: n.meta["val"])
        return statically_known_true(sym_eq(remaining, inner))

    @register_graph_pattern(
        CallFunction(
            scatter,
            KeywordArg("shape"),
            KeywordArg("indices"),
            CallFunction(
                scatter,
                KeywordArg("inner_shape"),
                KeywordArg("inner_indices"),
                KeywordArg("value"),
            ),
        ),
        extra_check=same_shape,
        # pyrefly: ignore [bad-argument-type]
        pass_dict=patterns,
    )
    def fuse(match: Match, shape, indices, inner_shape, inner_indices, value):
        match.output_node().args = (shape, [*indices, *inner_indices], value)
        match.erase_nodes()

    # Matching runs backward through the graph; repeat to collapse longer chains.
    changed = False
    while patterns.apply(joint_graph):
        changed = True
    if changed:
        joint_graph.graph.lint()
        joint_graph.recompile()


def validate_joint_graph(joint_graph: torch.fx.Graph):
    """We do some pre lowering graph checks in order to raise nicer error messages"""
    for node in joint_graph.nodes:
        if (
            node.op == "call_function"
            and node.target is torch.ops.flex_lib.zeros_and_scatter.default
        ):
            for user in node.users:
                if user.op != "output":
                    raise NotImplementedError(
                        "Using multiple indexing operations on the same tensor that requires gradients "
                        "in a score_mod function is not currently supported. "
                        "This typically happens when indexing the same tensor multiple times, like:\n\n"
                        "    def score_mod(score, b, h, q_idx, kv_idx):\n"
                        "        return score + bias[q_idx] + bias[kv_idx]  # bias used twice!\n\n"
                        "A valid workaround is to clone() the tensors that will be indexed multiple times. For example:\n\n"
                        "    bias1 = bias.clone()\n"
                        "    def score_mod(score, b, h, q_idx, kv_idx):\n"
                        "        return score + bias[q_idx] + bias1[kv_idx]\n\n"
                        "Note that this solution will use additional memory.\n\n"
                        "For chained indexing with operations in between, such as "
                        "(table[idx] * 2)[0], apply all indices in one indexing "
                        "expression instead: table[idx, 0] * 2."
                    )
    return


@dataclass(frozen=True)
class JointOutputResult:
    """Results from processing joint outputs."""

    grad_input: ComputedBuffer
    captured_grads_compute: list[ComputedBuffer]
    captured_grads: list[TensorBox | None]
    mutated_grads: list[TensorBox]


def process_joint_outputs(
    all_joint_outputs: SubgraphResults, num_placeholders: int
) -> JointOutputResult:
    """Process joint outputs and extract various buffers needed for lowering

    Args:
        all_joint_outputs: List of all the outputs from build_subgraphs
        num_placeholders: The number of placeholder inputs, used to skip over unused backward compute buffers

    Returns:
        JointOutputResult containing processed buffers and gradients
    """
    if not isinstance(all_joint_outputs, list):
        raise AssertionError(f"Expected list, got {type(all_joint_outputs)}")
    if all_joint_outputs[0] is None:
        raise AssertionError("joint_subgraph_buffer is None - this is a bug!")

    joint_buffer = all_joint_outputs[0]
    other_grads = all_joint_outputs[num_placeholders - 1 :]

    # outer_grads has the structure: Len(other_buffer_grads) if buffer doesn't require grad than it will be None
    # We only grab the buffers that require grad for inlining into kernel
    grads_compute = [buf for buf in other_grads if buf is not None]

    def get_out(buf):
        if buf is None:
            return None
        if not isinstance(buf, ComputedBuffer):
            raise AssertionError(f"Expected ComputedBuffer, got {type(buf)}")
        if buf.name is None:
            raise AssertionError("ComputedBuffer name must not be None")
        return TensorBox.create(V.graph.get_buffer(buf.name))

    grads_out = [get_out(x) for x in other_grads]
    mutated_grads = [buf for buf in grads_out if buf is not None]

    return JointOutputResult(
        grad_input=joint_buffer,
        captured_grads_compute=grads_compute,
        captured_grads=grads_out,
        mutated_grads=mutated_grads,
    )


# TODO: We probably also need a layout constraint?
@register_lowering(
    torch.ops.higher_order.flex_attention_backward, type_promotion_kind=None
)
def flex_attention_backward(*args, **kwargs):
    """Lowering for the flex_attention_backward op in triton"""
    (
        query,
        key,
        value,
        out,
        logsumexp,
        grad_out,
        grad_logsumexp,
        fw_graph,
        joint_graph,
        block_mask,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    ) = args
    if query.get_device().type == "mps":
        raise NotImplementedError(
            "flex_attention backward is not yet supported on MPS. "
            "Use torch.no_grad() for inference."
        )
    (
        _,  # q_length
        _,  # kv_length
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        dq_write_order,
        dq_write_order_full,
        dq_kv_order,
        dq_kv_order_spt,
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
        mask_graph,
    ) = block_mask

    (
        query,
        key,
        value,
        logsumexp,
        grad_out,
        kv_num_blocks,
        kv_indices,
        full_kv_num_blocks,
        full_kv_indices,
        q_num_blocks,
        q_indices,
        full_q_num_blocks,
        full_q_indices,
        dq_write_order,
        dq_write_order_full,
        dq_kv_order,
    ) = maybe_realize(
        [
            query,
            key,
            value,
            logsumexp,
            grad_out,
            kv_num_blocks,
            kv_indices,
            full_kv_num_blocks,
            full_kv_indices,
            q_num_blocks,
            q_indices,
            full_q_num_blocks,
            full_q_indices,
            dq_write_order,
            dq_write_order_full,
            dq_kv_order,
        ]
    )

    device = query.get_device()
    dtype = query.get_dtype()
    Bq, Hq, seq_len_q, qk_head_dim = query.get_size()
    Bkv, Hkv, seq_len_kv, v_head_dim = value.get_size()

    if not V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv) | sympy.Eq(Bkv, 1)):
        raise AssertionError(
            f"Bq and Bkv must be broadcastable. Got Bq={Bq} and Bkv={Bkv}"
        )

    kernel_options, backend = _sanitize_kernel_options_for_triton(kernel_options)
    user_kernel_options = kernel_options.copy()
    is_gfx950 = (
        bool(torch.version.hip)
        and device.type == "cuda"
        and torch.cuda.get_device_properties(device).gcnArchName.split(":", 1)[0]
        == "gfx950"
    )
    rocm_requests = rocm_backward._normalize_rocm_backward_options(
        kernel_options, is_gfx950=is_gfx950
    )
    if backend == "FLASH":
        _check_flash_supported_scalar_captures(
            score_mod_other_buffers, mask_mod_other_buffers, backward=True
        )
        score_mod_other_buffers = realize_captures_for_cutedsl(score_mod_other_buffers)
        mask_mod_other_buffers = realize_captures_for_cutedsl(mask_mod_other_buffers)

    # Add check for mixed dtypes
    if query.dtype != key.dtype or query.dtype != value.dtype:
        raise ValueError(
            f"Backward pass with mixed query, key, and value dtype is not supported, "
            f"got query.dtype={query.dtype}, key.dtype={key.dtype}, "
            f"and value.dtype={value.dtype}"
        )
    # Mark symbols in custom kernel options as static shapes and add guards.
    kernel_options = {
        k: V.graph.sizevars.guard_int(v) if isinstance(v, sympy.Symbol) else v
        for k, v in kernel_options.items()
    }
    set_float32_precision(kernel_options, query.get_dtype())
    kernel_options.setdefault("PRESCALE_QK", False)
    kernel_options.setdefault("ROWS_GUARANTEED_SAFE", False)
    kernel_options.setdefault("BLOCKS_ARE_CONTIGUOUS", False)
    kernel_options.setdefault("WRITE_DQ", True)
    seq_q_divisible = can_skip_boundary_checks(seq_len_q, SPARSE_Q_BLOCK_SIZE)
    seq_kv_divisible = can_skip_boundary_checks(seq_len_kv, SPARSE_KV_BLOCK_SIZE)
    if seq_q_divisible and seq_kv_divisible:
        kernel_options.setdefault("IS_DIVISIBLE", True)
    else:
        kernel_options.setdefault("IS_DIVISIBLE", False)

    if backend == "FLYDSL":
        flydsl_result = create_flydsl_flex_attention_backward_kernel(
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            scale,
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
            fw_subgraph=fw_graph,
            mask_graph=mask_graph,
            score_mod_other_buffers=list(score_mod_other_buffers),
            mask_mod_other_buffers=list(mask_mod_other_buffers),
            kv_num_blocks=kv_num_blocks,
            kv_indices=kv_indices,
            full_kv_num_blocks=full_kv_num_blocks,
            full_kv_indices=full_kv_indices,
            dq_accum_fp32=cast(
                bool,
                kernel_options.get(
                    "bwd_FLYDSL_DQ_ACCUM_FP32",
                    kernel_options.get("FLYDSL_DQ_ACCUM_FP32", True),
                ),
            ),
        )
        if flydsl_result is not None:
            return flydsl_result

    fwd_placeholder_inps = [
        create_placeholder(name, dtype, device)
        for name, dtype in [
            ("score", dtype),
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    fw_subgraph_buffer = build_subgraph_buffer(
        fwd_placeholder_inps + list(score_mod_other_buffers), fw_graph
    )
    freeze_irnodes(fw_subgraph_buffer)

    joint_placeholder_inps = fwd_placeholder_inps + [
        create_placeholder("grad_score_mod", dtype, device)
    ]
    # Sometimes we have weird unused nodes here
    joint_graph.graph_module.graph.eliminate_dead_code()
    _fuse_nested_index_backward(joint_graph.graph_module)

    # It is hard to raise nice errors for some joint graphs during subgraph lowering
    # This lets us do some checks before attempting to lower
    validate_joint_graph(joint_graph.graph_module.graph)

    all_joint_outputs = build_subgraph_buffer(
        joint_placeholder_inps + list(score_mod_other_buffers),
        joint_graph,
    )

    freeze_irnodes(all_joint_outputs)

    joint_outputs = process_joint_outputs(
        all_joint_outputs, len(joint_placeholder_inps)
    )

    mask_graph_placeholder_inps = [
        create_placeholder(name, dtype, query.get_device())
        for name, dtype in [
            ("b", torch.int32),
            ("h", torch.int32),
            ("m", torch.int32),
            ("n", torch.int32),
        ]
    ]
    mask_graph_buffer = build_subgraph_buffer(
        mask_graph_placeholder_inps + list(mask_mod_other_buffers), mask_graph
    )
    freeze_irnodes(mask_graph_buffer)

    if _use_flex_flash_attention_backward(
        fw_graph,
        mask_graph,
        backend=backend,
        joint_outputs=joint_outputs,
        score_mod_other_buffers=score_mod_other_buffers,
    ):
        needs_block_mask = not is_trivial_mask_graph(mask_graph.graph_module)
        if grad_logsumexp is not None:
            (grad_logsumexp,) = maybe_realize([grad_logsumexp])

        score_is_trivial = is_trivial_score_graph(fw_graph.graph_module)
        return create_flex_flash_attention_backward_kernel(
            query,
            key,
            value,
            out,
            logsumexp,
            grad_out,
            grad_logsumexp,
            scale,
            kernel_options,
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
            fw_subgraph_buffer=None if score_is_trivial else fw_subgraph_buffer,
            joint_subgraph_buffer=None
            if score_is_trivial
            else joint_outputs.grad_input,
            score_mod_other_buffers=list(score_mod_other_buffers),
            mask_graph_buffer=mask_graph_buffer if needs_block_mask else None,
            mask_mod_other_buffers=list(mask_mod_other_buffers),
            q_num_blocks=q_num_blocks if needs_block_mask else None,
            q_indices=q_indices if needs_block_mask else None,
            full_q_num_blocks=full_q_num_blocks if needs_block_mask else None,
            full_q_indices=full_q_indices if needs_block_mask else None,
            dq_write_order=dq_write_order if needs_block_mask else None,
            dq_write_order_full=dq_write_order_full if needs_block_mask else None,
            dq_kv_order=dq_kv_order if needs_block_mask else None,
            dq_kv_order_spt=dq_kv_order_spt,
        )

    # Construct layout with stride order matching K
    key_size = [Bq, Hkv, seq_len_kv, qk_head_dim]
    key_strides = infer_dense_strides(key_size, key.get_stride())

    layout_broadcasted_k = FixedLayout(
        key.get_device(),
        key.get_dtype(),
        key_size,
        stride=[sympy.sympify(s) for s in key_strides],
    )

    # Create delta which will is needed for the bwd's kernel
    mul_delta = lowerings[aten.mul](out, grad_out)
    delta = lowerings[aten.sum](mul_delta, axis=-1)
    delta = lowerings[prims.convert_element_type](delta, torch.float32)
    if grad_logsumexp is not None:
        grad_lse_exp2 = lowerings[aten.mul](grad_logsumexp, 1 / math.log(2))
        grad_lse_exp2 = ExternKernel.require_contiguous(grad_lse_exp2)
        delta = lowerings[aten.sub](delta, grad_lse_exp2)
        delta = ExternKernel.require_contiguous(delta)
        delta, grad_lse_exp2 = maybe_realize([delta, grad_lse_exp2])
    else:
        delta = ExternKernel.require_contiguous(delta)
        (delta,) = maybe_realize([delta])

    # # see NOTE:[TritonTemplates with multiple outputs]
    query_size = [Bq, Hq, seq_len_q, qk_head_dim]
    grad_query_strides = infer_dense_strides(query_size, query.get_stride())
    grad_query = empty_strided(
        query_size,
        stride=[sympy.sympify(s) for s in grad_query_strides],
        dtype=query.get_dtype(),
        device=query.get_device(),
    )

    # Construct output layout with stride order matching value
    value_size = [Bq, Hkv, seq_len_kv, v_head_dim]
    value_strides = infer_dense_strides(value_size, value.get_stride())

    broadcasted_grad_value = empty_strided(
        value_size,
        stride=[sympy.sympify(s) for s in value_strides],
        dtype=value.get_dtype(),
        device=value.get_device(),
    )

    kernel_options.setdefault("SM_SCALE", scale)

    # Determine GQA factor
    gqa_shared_heads = FloorDiv(Hq, Hkv)
    kernel_options.setdefault("GQA_SHARED_HEADS", gqa_shared_heads)

    # Inside of Triton kernel, only apply partial masking if partial blocks are computed.
    # full_kv_num_blocks is torch.zeros([1, 1, 1]) if partial blocks are not computed.
    has_full_blocks = full_kv_num_blocks is not None
    kernel_options.setdefault("HAS_FULL_BLOCKS", has_full_blocks)
    if not has_full_blocks:
        full_kv_num_blocks, full_kv_indices, full_q_num_blocks, full_q_indices = (
            empty(0, device=query.get_device()) for _ in range(4)
        )

    set_head_dim_values(kernel_options, qk_head_dim, v_head_dim, V.graph.sizevars)

    SPARSE_Q_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_Q_BLOCK_SIZE)
    SPARSE_KV_BLOCK_SIZE = V.graph.sizevars.guard_int(SPARSE_KV_BLOCK_SIZE)

    choices: list[Any] = []

    dkdv_choices: list[Any] = []
    dq_choices: list[Any] = []
    dkdv_input_nodes = None
    dq_input_nodes = None
    partial_grad_value = None
    dkdv_options = None
    split_dkdv = False
    dkdv_layout = layout_broadcasted_k
    layout_grad_query = FixedLayout(
        query.get_device(),
        query.get_dtype(),
        query_size,
        stride=[sympy.sympify(s) for s in grad_query_strides],
    )

    dtype = query.get_dtype()
    head_dim = V.graph.sizevars.guard_int(query.get_size()[-1])
    configs: list[FlexBwDConfig] = V.choices.get_flex_attention_bwd_configs(
        head_dim,
        dtype,
        query.get_device().type,
        V.graph.sizevars.guard_int(v_head_dim),
    )

    # Default config for warp specialization
    num_consumer_groups, num_buffers_warp_spec = 0, 0
    invalid_block_options: dict[str, Any] | None = None

    original_kernel_options = kernel_options.copy()
    default_num_xccs = _default_num_xccs(device)
    hinted_work_items: list[sympy.Expr] = []
    bwd_input_nodes = [
        query,
        key,
        value,
        logsumexp,
        delta,
        grad_out,
        grad_query,
        broadcasted_grad_value,
        kv_num_blocks,
        kv_indices,
        q_num_blocks,
        q_indices,
        full_kv_num_blocks,
        full_kv_indices,
        full_q_num_blocks,
        full_q_indices,
    ]
    bwd_subgraphs = [
        fw_subgraph_buffer,
        joint_outputs.grad_input,
        mask_graph_buffer,
        joint_outputs.captured_grads_compute,
    ]
    bwd_mutated_inputs = [
        grad_query,
        broadcasted_grad_value,
        *joint_outputs.mutated_grads,
    ]

    for conf in configs:
        # Performance tuning
        # Triton heuristics
        cur_kernel_options = rocm_backward._get_rocm_backward_config_options(
            original_kernel_options, is_gfx950=is_gfx950
        )
        cur_kernel_options.setdefault("num_warps", conf.num_warps)
        cur_kernel_options.setdefault("num_stages", conf.num_stages)

        if cur_kernel_options.get("num_consumer_groups", False):
            cur_kernel_options.setdefault("num_consumer_groups", num_consumer_groups)
            cur_kernel_options.setdefault(
                "num_buffers_warp_spec", num_buffers_warp_spec
            )

        # Intel GPU enables TMA by default
        cur_kernel_options.setdefault("USE_TMA", bool(torch.xpu.is_available()))

        if cur_kernel_options["USE_TMA"] and not can_use_tma(query, key, value):
            cur_kernel_options["USE_TMA"] = False

        if is_gfx950:
            cur_kernel_options["ROCM_D256_PANEL_DOTS"] = (
                rocm_backward._use_rocm_d256_panel_dots(
                    is_gfx950,
                    dtype,
                    head_dim,
                    V.graph.sizevars.guard_int(v_head_dim),
                    cur_kernel_options,
                )
            )

        # Shrink default tiles to fit smaller pow2 sparse block sizes;
        # user-pinned tiles and non-pow2 sparse sizes still error out below.
        block_m1, block_n1 = conf.block_m1, conf.block_n1
        block_m2, block_n2 = conf.block_m2, conf.block_n2
        if len(configs) == 1 and all(
            is_power_of_2(s) and s >= 16
            for s in (SPARSE_Q_BLOCK_SIZE, SPARSE_KV_BLOCK_SIZE)
        ):
            block_m1 = min(block_m1, SPARSE_Q_BLOCK_SIZE)
            block_n1 = min(block_n1, SPARSE_KV_BLOCK_SIZE)
            block_m2 = min(block_m2, SPARSE_Q_BLOCK_SIZE)
            block_n2 = min(block_n2, SPARSE_KV_BLOCK_SIZE)
            # Kernel static asserts: BLOCK_N1 % BLOCK_M1 == BLOCK_M2 % BLOCK_N2 == 0
            block_m1 = min(block_m1, block_n1)
            block_n2 = min(block_n2, block_m2)
        cur_kernel_options.setdefault("BLOCK_M1", block_m1)
        cur_kernel_options.setdefault("BLOCK_N1", block_n1)
        cur_kernel_options.setdefault("BLOCK_M2", block_m2)
        cur_kernel_options.setdefault("BLOCK_N2", block_n2)

        # Blocksparse options
        cur_kernel_options.setdefault("SPARSE_Q_BLOCK_SIZE", SPARSE_Q_BLOCK_SIZE)
        cur_kernel_options.setdefault("SPARSE_KV_BLOCK_SIZE", SPARSE_KV_BLOCK_SIZE)

        if (
            cur_kernel_options["SPARSE_KV_BLOCK_SIZE"] % cur_kernel_options["BLOCK_N1"]
            != 0
            or cur_kernel_options["SPARSE_Q_BLOCK_SIZE"]
            % cur_kernel_options["BLOCK_M1"]
            != 0
            or cur_kernel_options["SPARSE_KV_BLOCK_SIZE"]
            % cur_kernel_options["BLOCK_N2"]
            != 0
            or cur_kernel_options["SPARSE_Q_BLOCK_SIZE"]
            % cur_kernel_options["BLOCK_M2"]
            != 0
            # Kernel static asserts; validate here for a friendly error.
            or cur_kernel_options["BLOCK_N1"] % cur_kernel_options["BLOCK_M1"] != 0
            or cur_kernel_options["BLOCK_M2"] % cur_kernel_options["BLOCK_N2"] != 0
        ):
            invalid_block_options = cur_kernel_options
            if len(configs) == 1:
                raise_flex_kernel_options_error(
                    "backward",
                    cur_kernel_options,
                    ("BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2"),
                    SPARSE_Q_BLOCK_SIZE,
                    SPARSE_KV_BLOCK_SIZE,
                )
            continue

        # ROCm specific kernargs
        for attrib in ["kpack", "matrix_instr_nonkdim", "waves_per_eu"]:
            if hasattr(conf, attrib):
                if (
                    (
                        rocm_requests.d192_panel_phase_requested is True
                        and head_dim == 192
                        or rocm_requests.d96_panel_phase_requested is True
                        and head_dim == 96
                    )
                    and is_gfx950
                    and dtype == torch.bfloat16
                ):
                    cur_kernel_options.setdefault(attrib, getattr(conf, attrib))
                else:
                    cur_kernel_options[attrib] = getattr(conf, attrib)

        if is_gfx950:
            cur_kernel_options["ROCM_XCD_SNAKE"] = len(
                configs
            ) == 1 and rocm_backward._use_rocm_xcd_snake(
                is_gfx950,
                query,
                key,
                value,
                cur_kernel_options,
                is_trivial_score_graph(fw_graph.graph_module),
                rocm_backward._is_rocm_simple_causal_mask_graph(
                    mask_graph.graph_module
                ),
                bool(score_mod_other_buffers or mask_mod_other_buffers),
            )

        backward_template = (
            rocm_backward.flex_attention_backward_template
            if rocm_backward._use_rocm_backward_template(is_gfx950, cur_kernel_options)
            else flex_attention_backward_template
        )
        hinted = None
        if backward_template is flex_attention_backward_template:
            q_pids = (
                CeilDiv(seq_len_q, cur_kernel_options["BLOCK_M2"]) * gqa_shared_heads
            )
            num_pids = q_pids + CeilDiv(seq_len_kv, cur_kernel_options["BLOCK_N1"])
            num_programs = num_pids * Bq * Hkv
            hinted = _set_num_xccs(
                cur_kernel_options, default_num_xccs, num_programs, device
            )

        error = backward_template.maybe_append_choice(
            choices=choices,
            input_nodes=bwd_input_nodes,
            layout=layout_broadcasted_k,  # We use store_output only for grad_key
            subgraphs=bwd_subgraphs,
            mutated_inputs=bwd_mutated_inputs,
            call_sizes=query.get_size() + key.get_size()[1:3],
            **cur_kernel_options,
        )
        if error is None and hinted is not None:
            hinted_work_items.append(hinted)

        if is_gfx950:
            rocm_plan = rocm_backward.create_backward_plan(
                bwd_input_nodes,
                cur_kernel_options=cur_kernel_options,
                user_kernel_options=user_kernel_options,
                rocm_requests=rocm_requests,
                out=out,
                backend=backend,
                single_config=len(configs) == 1,
                fw_graph=fw_graph.graph_module,
                mask_graph=mask_graph.graph_module,
                block_mask=block_mask,
                grad_logsumexp=grad_logsumexp,
                score_mod_other_buffers=score_mod_other_buffers,
                mask_mod_other_buffers=mask_mod_other_buffers,
                bwd_subgraphs=bwd_subgraphs,
                dkdv_layout=dkdv_layout,
                layout_grad_query=layout_grad_query,
            )
            dkdv_choices = rocm_plan.dkdv_choices
            dq_choices = rocm_plan.dq_choices
            dkdv_input_nodes = rocm_plan.dkdv_input_nodes
            dq_input_nodes = rocm_plan.dq_input_nodes
            partial_grad_value = rocm_plan.partial_grad_value
            dkdv_options = rocm_plan.dkdv_options
            split_dkdv = rocm_plan.split_dkdv
            dkdv_layout = rocm_plan.dkdv_layout

    _guard_num_xccs(hinted_work_items)

    fused_choices = tuple(choices)
    choices, separate_dq = _append_flex_attention_backward_choices(
        choices,
        configs,
        bwd_input_nodes,
        bwd_subgraphs,
        layout_broadcasted_k,
        original_kernel_options,
        SPARSE_Q_BLOCK_SIZE,
        SPARSE_KV_BLOCK_SIZE,
        mutated_inputs=bwd_mutated_inputs,
        split_available=bool(dkdv_choices and dq_choices),
    )

    if (
        config.max_autotune
        and is_gfx950
        and len(choices) == len(fused_choices)
        and all(actual is default for actual, default in zip(choices, fused_choices))
    ):
        rocm_backward.append_backward_autotune_choices(
            choices,
            bwd_input_nodes,
            cur_kernel_options=original_kernel_options,
            user_kernel_options=user_kernel_options,
            rocm_requests=rocm_requests,
            out=out,
            backend=backend,
            fw_graph=fw_graph.graph_module,
            mask_graph=mask_graph.graph_module,
            block_mask=block_mask,
            grad_logsumexp=grad_logsumexp,
            score_mod_other_buffers=score_mod_other_buffers,
            mask_mod_other_buffers=mask_mod_other_buffers,
            bwd_subgraphs=bwd_subgraphs,
            dkdv_layout=dkdv_layout,
            layout_grad_query=layout_grad_query,
        )

    if not choices and invalid_block_options is not None:
        raise_flex_kernel_options_error(
            "backward",
            invalid_block_options,
            ("BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2"),
            SPARSE_Q_BLOCK_SIZE,
            SPARSE_KV_BLOCK_SIZE,
        )

    score_mod_other_buffers = maybe_realize(score_mod_other_buffers)
    mask_mod_other_buffers = maybe_realize(mask_mod_other_buffers)

    inputs_for_autotuning = (
        bwd_input_nodes
        + list(score_mod_other_buffers)
        + list(mask_mod_other_buffers)
        + joint_outputs.mutated_grads
    )
    input_gen_fns = {
        8: create_num_blocks_fake_generator(kv_indices),  # kv_num_blocks
        9: create_indices_fake,
        10: create_num_blocks_fake_generator(q_indices),  # q_num_blocks
        11: create_indices_fake,
        12: create_num_blocks_fake_generator(full_kv_indices),  # full_kv_num_blocks
        13: create_indices_fake,
        14: create_num_blocks_fake_generator(full_q_indices),  # full_q_num_blocks
        15: create_indices_fake,
    }

    if separate_dq:
        if dkdv_input_nodes is None:
            raise AssertionError("Expected dK/dV inputs for separate backward phases")
        choices = dkdv_choices
        inputs_for_autotuning = dkdv_input_nodes

    autotune_name = "flex_attention_backward"
    if any(isinstance(choice, RocmBackwardChoiceCaller) for choice in choices):
        input_gen_fns.update(
            prepare_backward_benchmark_requests(
                choices,
                bwd_input_nodes,
                causal=rocm_backward._is_rocm_simple_causal_mask_graph(
                    mask_graph.graph_module
                ),
            )
        )
        autotune_name = "flex_attention_backward_rocm_autotune"

    # Custom input generators disable deferred selection, as required by split choices.
    broadcasted_grad_key, backward_choice = autotune_select_algorithm(
        autotune_name,
        choices,
        # Autotuning materializes benchmark tensors. Scalar shape captures stay
        # in subgraph_inps below for dependency tracking and codegen.
        [x for x in inputs_for_autotuning if is_tensor_ir_node(x)],
        dkdv_layout if separate_dq else layout_broadcasted_k,
        input_gen_fns=input_gen_fns,
    )  # [Bq, Hkv, seq_len_kv, k_head_dim]

    # need subgraph inputs and outputs to analyze all symints used in flex attention
    broadcasted_grad_key.data.data.subgraph_inps = list(score_mod_other_buffers) + list(
        mask_mod_other_buffers
    )
    broadcasted_grad_key.data.data.subgraph_outs = get_bwd_subgraph_outputs(
        fw_subgraph_buffer, mask_graph_buffer, joint_outputs
    )

    if isinstance(backward_choice, RocmBackwardChoiceCaller):
        grad_query = backward_choice.output_grad_query()
        dq_buffer = grad_query.data
        if not isinstance(dq_buffer, StorageBox) or not isinstance(
            dq_buffer.data, TritonTemplateBuffer
        ):
            raise AssertionError("Expected a Triton template buffer for dQ")
        dq_buffer.data.subgraph_inps = list(mask_mod_other_buffers)
        dq_buffer.data.subgraph_outs = [
            *get_bwd_subgraph_outputs(
                fw_subgraph_buffer, mask_graph_buffer, joint_outputs
            )
        ]

    if separate_dq:
        if dq_input_nodes is None:
            raise AssertionError("Expected dQ inputs for separate backward phases")
        grad_query, _ = autotune_select_algorithm(
            "flex_attention_backward_dq",
            dq_choices,
            dq_input_nodes,
            layout_grad_query,
            input_gen_fns=input_gen_fns,
        )
        grad_query.data.data.subgraph_inps = list(mask_mod_other_buffers)
        grad_query.data.data.subgraph_outs = get_bwd_subgraph_outputs(
            fw_subgraph_buffer, mask_graph_buffer, joint_outputs
        )
        if split_dkdv:
            if partial_grad_value is None or dkdv_options is None:
                raise AssertionError("Expected split dK/dV buffer and options")
            owner_size = [
                Bq,
                Hkv,
                dkdv_options["ROCM_GQA_SPLITS"],
                seq_len_kv,
                qk_head_dim,
            ]
            grad_key_owners = lowerings[aten.reshape](broadcasted_grad_key, owner_size)
            grad_value_owners = lowerings[aten.reshape](partial_grad_value, owner_size)
            broadcasted_grad_key = lowerings[aten.sum](grad_key_owners, axis=2)
            broadcasted_grad_key = lowerings[aten.mul](
                broadcasted_grad_key, dkdv_options["SM_SCALE"]
            )
            broadcasted_grad_key = to_dtype(broadcasted_grad_key, key.get_dtype())
            broadcasted_grad_value = to_dtype(
                lowerings[aten.sum](grad_value_owners, axis=2), value.get_dtype()
            )

    if V.graph.sizevars.evaluate_expr(sympy.Eq(Bq, Bkv)):
        grad_key = broadcasted_grad_key
        grad_value = broadcasted_grad_value
    else:
        if not V.graph.sizevars.evaluate_expr(sympy.Gt(Bq, 1) & sympy.Eq(Bkv, 1)):
            raise AssertionError(
                f"Bq and Bkv must broadcastable. "
                f"Got Bq={V.graph.sizevars.evaluate_expr(Bq)} "
                f"and Bkv={V.graph.sizevars.evaluate_expr(Bkv)}"
            )
        grad_key = lowerings[aten.sum](broadcasted_grad_key, axis=0, keepdims=True)
        grad_value = lowerings[aten.sum](broadcasted_grad_value, axis=0, keepdims=True)

    # Cast captured grads to match original buffer dtypes. Gradients are accumulated
    # in fp32 for precision, then cast to the original dtype (e.g., bf16) here.
    captured_grads = tuple(
        to_dtype(g, orig.get_dtype())
        if g is not None and g.get_dtype() != orig.get_dtype()
        else g
        for g, orig in zip(joint_outputs.captured_grads, score_mod_other_buffers)
    )

    return (grad_query, grad_key, grad_value, captured_grads)


def get_bwd_subgraph_outputs(
    subgraph_buffer: SubgraphResults,
    mask_graph_buffer: SubgraphResults,
    joint_outputs: JointOutputResult,
) -> list[ComputedBuffer | TensorBox | None]:
    subgraph_buffer = (
        subgraph_buffer if isinstance(subgraph_buffer, Sequence) else [subgraph_buffer]
    )
    mask_graph_buffer = (
        mask_graph_buffer
        if isinstance(mask_graph_buffer, Sequence)
        else [mask_graph_buffer]
    )
    joint_output_buffers = [
        joint_outputs.grad_input,
        *joint_outputs.captured_grads_compute,
        *joint_outputs.captured_grads,
        *joint_outputs.mutated_grads,
    ]

    return [*subgraph_buffer, *mask_graph_buffer, *joint_output_buffers]
